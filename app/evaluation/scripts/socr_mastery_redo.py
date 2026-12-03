from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from app.common.benchmark_case_store import BenchmarkCaseStore
from app.common.code_runner import DockerCodeRunner
from app.evaluation.backends import ModalBackend, ModelProtocolError, OpenAIBackend
from app.evaluation.generation.student import (
    ControlledStudentSystem,
    StudentGenerationError,
    StudentProfileStore,
    StudentStateSampler,
)
from app.evaluation.generation.tutor import (
    PrecomputedPlanStore,
    SocraticRepairTutorSystem,
)
from app.evaluation.models import (
    EvaluationCodeExecution,
    EvaluationRound,
    EvaluationSessionResult,
)
from app.evaluation.storage import JsonlStore


class ResumeTeacherPlanInPlaceCLI:
    """
    Repair the existing teacher-plan evaluation IN PLACE.

    - Finds sessions in socraticrepair_teacherplan.jsonl that were stopped at
      tests_passed while pedagogical mastery was incomplete.
    - Preserves every existing round and appends only continuation rounds.
    - Replaces only successfully completed session rows in the SAME JSONL file.
    - Then invokes the normal resumable scorer on that SAME file, so existing
      (session_id, round_index) scores are skipped and only new turns are judged.
    """

    def __init__(self) -> None:
        self.root = Path(__file__).resolve().parents[3]

    def run(self) -> None:
        args = self._arguments()
        load_dotenv(self.root / ".env")

        sessions = JsonlStore(args.input).read_models(EvaluationSessionResult)
        if not sessions:
            raise RuntimeError(f"No sessions found in {args.input}")

        self._validate_unique_sessions(sessions)
        original_round_counts = {s.session_id: len(s.rounds) for s in sessions}
        targets = [s for s in sessions if self._needs_resume(s)]

        print(f"Teacher-plan dialogue file: {args.input}")
        print(f"Sessions in file: {len(sessions)}")
        print(f"Premature tests_passed sessions needing continuation: {len(targets)}")
        for session in targets:
            mastery = session.rounds[-1].mastery_after
            remaining = mastery.undemonstrated_step_ids if mastery else []
            print(
                f"- {session.case_id} | {session.student_variant.value} | "
                f"rounds={len(session.rounds)}/{session.max_rounds} | "
                f"remaining={remaining}"
            )

        if args.dry_run:
            return

        if not targets:
            print("Nothing to resume. No dialogue file changes made.")
            if not args.no_score:
                self._score_only_missing(args=args, newly_added_tutor_turns=0)
            return

        if not DockerCodeRunner.is_available():
            raise RuntimeError("Docker is required. Start Docker Desktop first.")

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=180.0)

        profile_store = StudentProfileStore(
            path=args.student_profiles,
            backend=OpenAIBackend(
                client=client,
                model=os.getenv(
                    "EVAL_STUDENT_PROFILE_MODEL",
                    os.environ["STUDENT_PROFILE_MODEL"],
                ),
                reasoning_effort="minimal",
            ),
        )
        student_generator = OpenAIBackend(
            client=client,
            model=os.getenv("EVAL_STUDENT_MODEL", os.environ["STUDENT_LLM_MODEL"]),
            reasoning_effort="low",
        )
        student_verifier = OpenAIBackend(
            client=client,
            model=os.getenv(
                "EVAL_STUDENT_VERIFIER_MODEL",
                os.environ["TURN_VERIFIER_LLM_MODEL"],
            ),
            reasoning_effort="medium",
        )
        tutor_backend = ModalBackend()

        cases = {case.case_id: case for case in BenchmarkCaseStore(args.cases).load()}
        plan_store = PrecomputedPlanStore(args.plans)
        target_cases = [cases[s.case_id] for s in targets if s.case_id in cases]
        if len(target_cases) != len(targets):
            missing = sorted({s.case_id for s in targets if s.case_id not in cases})
            raise RuntimeError(f"Unknown case IDs in dialogue file: {missing}")
        plan_store.require_cases(target_cases)

        def resume_one(session: EvaluationSessionResult) -> EvaluationSessionResult:
            case = cases[session.case_id]

            student = ControlledStudentSystem(
                generator=student_generator,
                verifier=student_verifier,
                profile_store=profile_store,
                code_runner=DockerCodeRunner(),
                max_attempts=args.student_attempts,
            )
            tutor = SocraticRepairTutorSystem(
                backend=tutor_backend,
                project_root=self.root,
                precomputed_plan_store=plan_store,
            )

            # Refuse to silently change the original experimental configuration.
            if student.config_id != session.student_config_id:
                raise RuntimeError(
                    "Student config differs from original session.\n"
                    f"original: {session.student_config_id}\n"
                    f"current:  {student.config_id}"
                )
            if tutor.config_id != session.tutor_config_id:
                raise RuntimeError(
                    "Tutor config differs from original session.\n"
                    f"original: {session.tutor_config_id}\n"
                    f"current:  {tutor.config_id}"
                )

            student.start_case(case, session.student_variant)
            tutor.start_case(case)

            original_plan = session.tutor_metadata.get("plan")
            current_plan = tutor.plan.model_dump(mode="json") if tutor.plan else None
            if original_plan != current_plan:
                raise RuntimeError(
                    f"Teacher plan changed for {session.case_id}; refusing to resume."
                )

            last = session.rounds[-1]
            if last.mastery_after is None:
                raise RuntimeError(
                    f"Session {session.session_id} has no final mastery state."
                )
            if last.code_execution is None or not last.code_execution.passed:
                raise RuntimeError(
                    f"Session {session.session_id} says tests_passed but its last "
                    "round has no passing execution evidence."
                )

            # Restore program-owned mastery exactly where the old harness stopped.
            tutor.demonstrated = set(last.mastery_after.demonstrated_step_ids)

            rounds = [r.model_copy(deep=True) for r in session.rounds]
            current_code = session.final_code
            current_code_passed = True
            sampler = StudentStateSampler(session.student_state_seed)

            for zero_based_round_index in range(len(rounds), session.max_rounds):
                history = tuple(rounds)
                target_state = sampler.state_for_turn(
                    case_id=session.case_id,
                    variant=session.student_variant,
                    round_index=zero_based_round_index,
                )

                try:
                    student_turn, execution_result = student.generate_turn(
                        history=history,
                        target_state=target_state,
                        is_first_turn=False,
                    )
                except (ModelProtocolError, StudentGenerationError) as error:
                    raise RuntimeError(
                        f"Student continuation failed at round "
                        f"{zero_based_round_index + 1}: {error}"
                    ) from error

                if student_turn.proposed_code.strip():
                    current_code = student_turn.proposed_code
                    current_code_passed = bool(
                        execution_result is not None and execution_result.passed
                    )

                record = EvaluationRound(
                    round_index=zero_based_round_index + 1,
                    mastery_before=tutor.mastery_state(),
                    student=student_turn,
                    code_execution=EvaluationCodeExecution.from_result(
                        execution_result
                    ),
                )

                try:
                    record.tutor = tutor.generate_turn(
                        history=history,
                        student_turn=student_turn,
                        latest_code_execution=execution_result,
                        current_working_code=current_code,
                    )
                    record.mastery_after = tutor.mastery_state()
                except ModelProtocolError as error:
                    raise RuntimeError(
                        f"Tutor continuation failed at round "
                        f"{zero_based_round_index + 1}: {error}"
                    ) from error

                rounds.append(record)

                mastery = record.mastery_after
                mastery_complete = bool(
                    mastery is not None and not mastery.undemonstrated_step_ids
                )
                if current_code_passed and mastery_complete:
                    # Keep the experiment's existing success label. The difference is
                    # that we now require both passing code and completed mastery before
                    # allowing this tests_passed termination.
                    return session.model_copy(
                        deep=True,
                        update={
                            "solved": True,
                            "termination_reason": "tests_passed",
                            "final_code": current_code,
                            "tutor_metadata": tutor.metadata(),
                            "rounds": rounds,
                        },
                    )

            final_mastery = rounds[-1].mastery_after if rounds else None
            remaining = (
                final_mastery.undemonstrated_step_ids
                if final_mastery is not None
                else []
            )
            raise RuntimeError(
                f"Reached max_rounds={session.max_rounds} without both passing code "
                f"and complete mastery. remaining={remaining}"
            )

        # Keep the original row order. Successful recoveries are committed to the
        # SAME file immediately on the main thread, making the file itself the
        # session-level checkpoint. Failed recoveries leave their old row untouched.
        current_by_id = {s.session_id: s for s in sessions}
        ordered_ids = [s.session_id for s in sessions]
        successful: dict[str, EvaluationSessionResult] = {}
        failures: dict[str, str] = {}

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures: dict[Future[EvaluationSessionResult], EvaluationSessionResult] = {
                executor.submit(resume_one, session): session for session in targets
            }
            finished = 0
            for future in as_completed(futures):
                original = futures[future]
                try:
                    resumed = future.result()
                except Exception as error:
                    failures[original.session_id] = f"{type(error).__name__}: {error}"
                    print(
                        f"[resume] FAILED {original.case_id} | "
                        f"{original.student_variant.value}: {failures[original.session_id]}",
                        flush=True,
                    )
                    continue

                # Sanity: all original rounds must be byte-equivalent at the model-dump
                # level. We only allow appending rounds, never changing old ones.
                if len(resumed.rounds) <= len(original.rounds):
                    raise RuntimeError(
                        f"Recovery for {original.session_id} did not append any rounds."
                    )
                for i, old_round in enumerate(original.rounds):
                    if resumed.rounds[i].model_dump(
                        mode="json"
                    ) != old_round.model_dump(mode="json"):
                        raise RuntimeError(
                            f"Recovery attempted to modify existing round {i + 1} "
                            f"for {original.session_id}."
                        )

                current_by_id[resumed.session_id] = resumed
                successful[resumed.session_id] = resumed
                self._write_in_place(
                    path=args.input,
                    ordered_ids=ordered_ids,
                    sessions_by_id=current_by_id,
                )

                finished += 1
                print(
                    f"[resume] committed {finished}/{len(targets)} | "
                    f"{resumed.case_id} | {resumed.student_variant.value} | "
                    f"rounds {len(original.rounds)} -> {len(resumed.rounds)}",
                    flush=True,
                )

        # Re-read from disk: this is now the authoritative corrected experiment file.
        corrected = JsonlStore(args.input).read_models(EvaluationSessionResult)
        remaining_targets = [s for s in corrected if self._needs_resume(s)]

        newly_added_tutor_turns = 0
        newly_added_rounds = 0
        for session in corrected:
            old_count = original_round_counts.get(
                session.session_id, len(session.rounds)
            )
            if len(session.rounds) > old_count:
                newly_added_rounds += len(session.rounds) - old_count
                newly_added_tutor_turns += sum(
                    1 for r in session.rounds[old_count:] if r.tutor is not None
                )

        print("\nRecovery summary")
        print("----------------")
        print(f"Successfully completed in place: {len(successful)}/{len(targets)}")
        print(f"New continuation rounds appended: {newly_added_rounds}")
        print(f"New valid Tutor turns appended: {newly_added_tutor_turns}")
        print(f"Still premature tests_passed sessions: {len(remaining_targets)}")
        print(f"Dialogue file updated IN PLACE: {args.input}")

        if failures:
            print("\nFailed continuations (their original rows were NOT modified):")
            for session_id, message in failures.items():
                session = current_by_id[session_id]
                print(
                    f"- {session.case_id} | {session.student_variant.value} | {message}"
                )
            print("Rerun the same command to retry only sessions still incomplete.")

        if args.no_score:
            print("\nSkipping judging because --no-score was supplied.")
            return

        # Only judge if every requested continuation succeeded. This prevents mixing
        # a partially repaired experiment with a new summary by accident.
        if remaining_targets:
            print(
                "\nNOT scoring yet because some premature sessions remain. "
                "Rerun this script until the count reaches 0."
            )
            return

        self._score_only_missing(
            args=args,
            newly_added_tutor_turns=newly_added_tutor_turns,
        )

    def _score_only_missing(
        self, *, args: argparse.Namespace, newly_added_tutor_turns: int
    ) -> None:
        score_path = args.scores_dir / args.input.stem / "turn_scores.jsonl"
        if not score_path.exists():
            raise RuntimeError(
                f"Existing score file not found: {score_path}\n"
                "Refusing to score because that would judge the entire dialogue set."
            )

        sessions = JsonlStore(args.input).read_models(EvaluationSessionResult)
        all_tutor_keys = {
            (session.session_id, record.round_index)
            for session in sessions
            for record in session.rounds
            if record.tutor is not None
        }
        existing_score_keys = self._read_score_keys(score_path)
        pending_keys = all_tutor_keys - existing_score_keys
        stale_score_keys = existing_score_keys - all_tutor_keys

        if stale_score_keys:
            raise RuntimeError(
                f"Existing score file contains {len(stale_score_keys)} score(s) whose "
                "turns are not present in the dialogue file. Refusing to continue."
            )

        print("\nScoring guard")
        print("-------------")
        print(f"Existing scored turns: {len(existing_score_keys)}")
        print(f"Tutor turns now in dialogue file: {len(all_tutor_keys)}")
        print(f"Missing turn scores: {len(pending_keys)}")

        # Existing scores may cover the original dialogue file while continuation
        # turns were appended during an earlier recovery invocation. Therefore the
        # total number of pending scores can legitimately exceed the number of Tutor
        # turns generated in THIS invocation.
        #
        # Safety condition: every pending score must correspond to a later round than
        # the already-scored rounds for that same session. This ensures that we only
        # score appended continuation turns rather than accidentally rescoring or
        # replacing an old turn.

        max_scored_round_by_session: dict[str, int] = {}

        for session_id, round_index in existing_score_keys:
            max_scored_round_by_session[session_id] = max(
                round_index,
                max_scored_round_by_session.get(session_id, -1),
            )

        unsafe_pending = []

        for session_id, round_index in pending_keys:
            previous_max = max_scored_round_by_session.get(session_id)

            if previous_max is not None and round_index <= previous_max:
                unsafe_pending.append((session_id, round_index, previous_max))

        if unsafe_pending:
            preview = unsafe_pending[:10]
            raise RuntimeError(
                "Safety check failed: some missing scores are not continuation rounds. "
                f"Examples: {preview}"
            )

        print(
            f"Verified {len(pending_keys)} missing score(s) are continuation turns "
            "after the previously scored dialogue rounds."
        )

        if not pending_keys:
            print(
                "No new Tutor turns need judging. Existing scores are already complete."
            )
            return

        print(
            f"Judging ONLY these {len(pending_keys)} previously unscored turn(s) and "
            f"appending them to: {score_path}"
        )
        command = [
            sys.executable,
            "-m",
            "app.evaluation.scripts.score_test_dialogues",
            "--input",
            str(args.input),
            "--workers",
            str(args.score_workers),
        ]
        subprocess.run(command, cwd=self.root, check=True)

        # Final duplicate/completeness check after the normal scorer finishes.
        final_score_keys = self._read_score_keys(score_path)
        if len(final_score_keys) != len(all_tutor_keys):
            missing_after = all_tutor_keys - final_score_keys
            print(
                f"WARNING: {len(missing_after)} Tutor turn(s) are still unscored. "
                "Run the same script again; the scorer is resumable."
            )
        else:
            print(
                f"Scoring complete: {len(final_score_keys)} unique turn scores, "
                "with old scores preserved and only continuation scores appended."
            )

    @staticmethod
    def _read_score_keys(path: Path) -> set[tuple[str, int]]:
        keys: set[tuple[str, int]] = set()
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                row: dict[str, Any] = json.loads(line)
                key = (str(row["session_id"]), int(row["round_index"]))
                if key in keys:
                    raise RuntimeError(
                        f"Duplicate existing score at {path}:{line_number}: {key}"
                    )
                keys.add(key)
        return keys

    @staticmethod
    def _needs_resume(session: EvaluationSessionResult) -> bool:
        if session.termination_reason != "tests_passed" or not session.rounds:
            return False
        mastery = session.rounds[-1].mastery_after
        return bool(mastery is not None and mastery.undemonstrated_step_ids)

    @staticmethod
    def _write_in_place(
        *,
        path: Path,
        ordered_ids: list[str],
        sessions_by_id: dict[str, EvaluationSessionResult],
    ) -> None:
        # Atomic replacement of the SAME path. The .tmp file exists only during the
        # write and is immediately replaced; no second experiment/output file remains.
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as file:
            for session_id in ordered_ids:
                file.write(sessions_by_id[session_id].model_dump_json())
                file.write("\n")
        # Windows/OneDrive can reject an atomic os.replace() even when the
        # destination file itself is writable. Copy the completed temporary
        # file over the existing JSONL instead.
        with temp.open("rb") as src, path.open("wb") as dst:
            while chunk := src.read(1024 * 1024):
                dst.write(chunk)
            dst.flush()

        temp.unlink()

    @staticmethod
    def _validate_unique_sessions(sessions: list[EvaluationSessionResult]) -> None:
        seen: set[str] = set()
        for session in sessions:
            if session.session_id in seen:
                raise RuntimeError(
                    f"Duplicate session_id in dialogue file: {session.session_id}"
                )
            seen.add(session.session_id)

    def _arguments(self) -> argparse.Namespace:
        parser = argparse.ArgumentParser(
            description=(
                "Continue prematurely stopped SocraticRepair teacher-plan dialogues IN "
                "PLACE, then append judge scores only for newly generated Tutor turns."
            )
        )
        parser.add_argument(
            "--input",
            type=Path,
            default=self.root
            / "data"
            / "evaluation"
            / "test_dialogues"
            / "socraticrepair_teacherplan.jsonl",
        )
        parser.add_argument(
            "--cases",
            type=Path,
            default=self.root
            / "data"
            / "processed"
            / "splits"
            / "test"
            / "benchmark_cases.jsonl",
        )
        parser.add_argument(
            "--plans",
            type=Path,
            default=self.root
            / "data"
            / "evaluation"
            / "teacher_plans"
            / "test_plans.jsonl",
        )
        parser.add_argument(
            "--student-profiles",
            type=Path,
            default=self.root
            / "data"
            / "evaluation"
            / "test_dialogues"
            / "student_profiles.jsonl",
        )
        parser.add_argument(
            "--scores-dir",
            type=Path,
            default=self.root / "data" / "evaluation" / "scores",
        )
        parser.add_argument("--student-attempts", type=int, default=3)
        parser.add_argument("--workers", type=int, default=8)
        parser.add_argument("--score-workers", type=int, default=8)
        parser.add_argument("--dry-run", action="store_true")
        parser.add_argument(
            "--no-score",
            action="store_true",
            help="Continue dialogues but do not invoke the judge scorer yet.",
        )
        args = parser.parse_args()
        if args.student_attempts < 1:
            parser.error("--student-attempts must be at least 1")
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        if args.score_workers < 1:
            parser.error("--score-workers must be at least 1")
        return args


if __name__ == "__main__":
    ResumeTeacherPlanInPlaceCLI().run()

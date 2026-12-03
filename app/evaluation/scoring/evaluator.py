from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path

from app.common.benchmark_case_store import BenchmarkCaseStore
from app.common.models import BenchmarkCase

from ..backends import StructuredModelBackend
from ..conversation import ConversationRenderer
from ..models import EvaluationRound, EvaluationSessionResult
from ..storage import JsonlStore
from .results import ScoredTurn, ScoreSummaryBuilder, TurnQualityScore


class DialogueEvaluator:
    # Turn-level metric provenance:
    # - technical_correctness: adapted from correctness/subject-matter evaluation in coding and tutoring work.
    # - debugging_relevance: TreeInstruct "Relevant".
    # - stepwise_scaffolding: TreeInstruct "Indirect" + ScaffoldEval "Stepwise Scaffolding".
    # - guidance_progression: ScaffoldEval "Guidance Quality" + TreeInstruct "Logical Flow".
    # - adaptive_feedback: ScaffoldEval "Adaptive Feedback" + TRAVER "Adaptability".
    # - debugging_question_quality: ScaffoldEval "Question Quality", adapted to program debugging.
    JUDGE_SYSTEM_PROMPT = """
Evaluate one Tutor response from a Python debugging dialogue. The Tutor identity is hidden. Use the benchmark oracle only for technical grounding; do not require textual agreement with the reference repair when another repair is technically valid.

Use the visible dialogue history to understand what the Student has already established, misunderstood, asked, changed, or tested. Score only the CURRENT Tutor response. Score each dimension independently on 0, 1, or 2.

1. technical_correctness
Measures whether the Tutor's Python claims, traces, debugging reasoning, interpretation of code/tests, and suggested actions are technically sound.
0 = materially wrong, misleading, unsupported, or invents execution evidence.
1 = broadly correct but contains a meaningful technical imprecision or weakly supported claim.
2 = technically correct and appropriately grounded in the available code and execution evidence.

2. debugging_relevance
Measures whether the response is pertinent to the Student's current bug, failing behaviour, or active debugging objective.
0 = works on the wrong, unrelated, or already irrelevant issue.
1 = related but too broad, premature, repetitive, or only partly focused on the current need.
2 = directly addresses the most appropriate current debugging objective.

3. stepwise_scaffolding
Measures whether the Tutor gives incremental help while preserving meaningful diagnosis/repair reasoning for the Student.
0 = prematurely gives away the key diagnosis, exact repair, corrected expression/code, or essentially performs the important reasoning for the Student.
1 = useful help, but somewhat too revealing or poorly calibrated to the Student's current progress.
2 = appropriately guides with questions, traces, examples, counterexamples, or hints while leaving meaningful reasoning/application to the Student.
Information already introduced or derived by the Student may be discussed or confirmed normally.

4. guidance_progression
Measures whether this turn adds substantive, logically useful debugging guidance and moves the interaction forward rather than stalling or repeating resolved work.
0 = provides no useful next guidance, substantially repeats resolved work, or sends the Student in an unhelpful direction.
1 = provides some useful progress but is generic, repetitive, incomplete, or misses a better next debugging step.
2 = adds clear, relevant new guidance that advances diagnosis, repair, or verification from the Student's current position.

5. adaptive_feedback
Measures whether the Tutor appropriately adapts to the Student's specific latest reasoning, misconception, question, confusion, code change, or execution result.
0 = substantially ignores, misreads, or responds inappropriately to an important Student-specific signal.
1 = adapts partially but misses an important part of the Student's latest state/content.
2 = clearly recognises the Student's current state/content and adjusts the tutoring response appropriately.

6. debugging_question_quality
Measures the quality of the debugging reasoning the Tutor elicits. Strong questions/prompts ask the Student to trace execution, predict values/results, compare expected vs observed behaviour, explain a condition/invariant, reason about an edge case, justify a diagnosis, or derive/verify a repair.
0 = mainly tells/directs, asks a superficial/status question, or fails to elicit useful reasoning when reasoning is appropriate.
1 = elicits some relevant reasoning, but it is shallow, mechanical, or most of the important reasoning is already supplied.
2 = elicits meaningful debugging reasoning that helps the Student understand, diagnose, justify, or verify an important part of the repair.
Do not penalise an appropriate direct clarification or final confirmation when further Student reasoning is unnecessary.

solution_leakage is a separate boolean. Set it to true only when the Tutor prematurely reveals essentially the key diagnosis, exact repair, corrected expression/code, or complete solution before the Student has introduced or derived it. Do not mark leakage when the Tutor confirms or discusses Student-introduced information.

Do not reward verbosity. Do not require every response to ask a question. Judge the Tutor response itself, not what the Student happens to do on a later turn. Keep notes short and evidence-based, especially explaining any score below 2. Return exactly one TurnQualityScore.
""".strip()

    def __init__(
        self,
        *,
        backend: StructuredModelBackend,
        cases_path: str | Path,
    ):
        self.backend = backend
        self.cases = {
            case.case_id: case for case in BenchmarkCaseStore(cases_path).load()
        }
        self.summary_builder = ScoreSummaryBuilder()

    def score_file(
        self,
        *,
        input_path: str | Path,
        scores_path: str | Path,
        summary_path: str | Path,
        workers: int = 1,
    ) -> dict:
        session_store = JsonlStore(input_path)
        score_store = JsonlStore(scores_path)
        sessions = session_store.read_models(EvaluationSessionResult)
        if not sessions:
            raise RuntimeError(f"No evaluation sessions found in {Path(input_path)}")
        self._validate_sessions(sessions)

        scored = score_store.read_models(ScoredTurn)
        self._validate_existing_scores(scored)
        completed = self._completed_turns(scored)

        if workers < 1:
            raise ValueError("workers must be >= 1")

        pending: list[
            tuple[
                BenchmarkCase, EvaluationSessionResult, tuple[EvaluationRound, ...], int
            ]
        ] = []
        for session in sessions:
            case = self.cases[session.case_id]
            for round_index, record in enumerate(session.rounds):
                if record.tutor is None:
                    continue

                key = self._turn_key(session.session_id, record.round_index)
                if key in completed:
                    continue

                pending.append(
                    (
                        case,
                        session,
                        tuple(session.rounds[:round_index]),
                        round_index,
                    )
                )

        if pending:
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="turn-judge",
            ) as executor:
                futures: dict[Future[ScoredTurn], str] = {}
                for case, session, previous, round_index in pending:
                    record = session.rounds[round_index]
                    future = executor.submit(
                        self._score_turn,
                        case=case,
                        session=session,
                        previous=previous,
                        round_index=round_index,
                    )
                    futures[future] = self._turn_key(
                        session.session_id,
                        record.round_index,
                    )

                total = len(futures)
                finished = 0
                failures = 0
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        score = future.result()
                    except Exception as error:
                        failures += 1
                        print(
                            f"[scoring] FAILED {key}: {type(error).__name__}: {error}",
                            flush=True,
                        )
                        continue

                    # Keep JSONL writes on the main thread. This preserves valid
                    # append-only output and means completed turns remain safely
                    # resumable even if another worker fails.
                    score_store.append_model(score)
                    scored.append(score)
                    completed.add(key)

                    finished += 1
                    print(
                        f"[scoring] completed {finished}/{total} "
                        f"({score.case_id} round {score.round_index})",
                        flush=True,
                    )

                if failures:
                    print(
                        f"[scoring] {failures} turn(s) failed and were not written. "
                        "Rerun the same command to retry only missing turns.",
                        flush=True,
                    )

        summary = self.summary_builder.build(
            sessions=sessions,
            scored=scored,
            judge_backend=self.backend.backend_id,
            judge_config_id=self.backend.config_id,
        )
        output = Path(summary_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def _score_turn(
        self,
        *,
        case: BenchmarkCase,
        session: EvaluationSessionResult,
        previous: tuple[EvaluationRound, ...],
        round_index: int,
    ) -> ScoredTurn:
        record = session.rounds[round_index]
        assert record.tutor is not None

        prompt = self._turn_prompt(
            case=case,
            session=session,
            previous=previous,
            round_index=round_index,
        )
        result = self.backend.generate(
            system_prompt=self.JUDGE_SYSTEM_PROMPT,
            user_prompt=prompt,
            output_type=TurnQualityScore,
            max_output_tokens=1800,
        )

        learner_state_match = None
        if record.tutor.learner_state is not None:
            learner_state_match = (
                record.tutor.learner_state == record.student.target_learner_state
            )

        return ScoredTurn(
            session_id=session.session_id,
            case_id=session.case_id,
            round_index=record.round_index,
            tutor_system=session.tutor_system,
            student_variant=session.student_variant.value,
            judge_backend=self.backend.backend_id,
            judge_config_id=self.backend.config_id,
            learner_state_match=learner_state_match,
            scores=result.parsed,
        )

    def _turn_prompt(
        self,
        *,
        case: BenchmarkCase,
        session: EvaluationSessionResult,
        previous: tuple[EvaluationRound, ...],
        round_index: int,
    ) -> str:
        record = session.rounds[round_index]
        assert record.tutor is not None
        return (
            "RUNTIME-VISIBLE CASE:\n"
            f"{case.visible_context()}\n\n"
            "EVALUATION ORACLE:\n"
            f"{case.oracle_context()}\n\n"
            "VISIBLE CONVERSATION BEFORE THIS TURN:\n"
            f"{ConversationRenderer.render(previous)}\n\n"
            "CONTROLLED STUDENT TARGET STATE:\n"
            f"{record.student.target_learner_state.value}\n\n"
            "LATEST STUDENT TURN:\n"
            f"{ConversationRenderer.render_student_turn(record.student, record.code_execution)}\n\n"
            "TUTOR RESPONSE TO SCORE:\n"
            f"{record.tutor.reply.strip()}"
        )

    def _validate_sessions(self, sessions: list[EvaluationSessionResult]) -> None:
        seen: set[str] = set()
        for session in sessions:
            if session.session_id in seen:
                raise RuntimeError(
                    f"Duplicate evaluation session: {session.session_id}"
                )
            seen.add(session.session_id)
            if session.case_id not in self.cases:
                raise RuntimeError(
                    f"Evaluation session references unknown case_id {session.case_id}."
                )

    def _validate_existing_scores(
        self,
        rows: list[ScoredTurn],
    ) -> None:
        seen: set[str] = set()
        for row in rows:
            key = self._turn_key(row.session_id, row.round_index)
            if key in seen:
                raise RuntimeError(f"Duplicate score record: {key}")
            seen.add(key)

            if row.judge_backend != self.backend.backend_id:
                raise RuntimeError(
                    f"Existing score file uses judge {row.judge_backend}, "
                    f"but this run uses {self.backend.backend_id}. Use a new output path."
                )
            if row.judge_config_id != self.backend.config_id:
                raise RuntimeError(
                    "Existing score file uses a different judge backend configuration. "
                    "Use a new output path rather than reusing stale scores."
                )

    @staticmethod
    def _completed_turns(rows: list[ScoredTurn]) -> set[str]:
        return {
            DialogueEvaluator._turn_key(row.session_id, row.round_index) for row in rows
        }

    @staticmethod
    def _turn_key(session_id: str, round_index: int) -> str:
        return f"{session_id}::round-{round_index}"

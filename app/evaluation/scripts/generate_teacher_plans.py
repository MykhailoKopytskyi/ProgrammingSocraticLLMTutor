from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from app.agents.offline.offline_plan_verifier_agent import OfflinePlanVerifierAgent
from app.agents.offline.offline_planner_agent import OfflinePlannerAgent
from app.common.benchmark_case_store import BenchmarkCaseStore
from app.common.models import BenchmarkCase
from app.evaluation.models import RuntimePlan, RuntimePlanStep
from app.training_data_generation.plan_generation import (
    PlanGenerator,
)


class GenerateTeacherPlansCLI:
    """Generate oracle-verified evaluation plans using the training-time planner stack."""

    DEFAULT_WORKERS = 4

    def __init__(self) -> None:
        self.root = Path(__file__).resolve().parents[3]
        self._thread_local = threading.local()

    def run(self) -> None:
        args = self._arguments()
        load_dotenv(self.root / ".env")

        planner_model = args.planner_model or os.environ["PLANNER_LLM_MODEL"]
        verifier_model = args.verifier_model or os.environ["PLAN_VERIFIER_LLM_MODEL"]

        cases = BenchmarkCaseStore(args.cases).load()
        if args.limit is not None:
            cases = cases[: args.limit]
        if not cases:
            raise RuntimeError(f"No evaluation cases found in {args.cases}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        completed = self._completed_case_ids(args.output)
        pending = [case for case in cases if case.case_id not in completed]

        print(f"Planner model:  {planner_model}")
        print(f"Verifier model: {verifier_model}")
        print(f"Output:         {args.output}")
        print(f"Cases:          {len(cases)} total, {len(pending)} pending")

        if not pending:
            print("All requested teacher plans are already generated.")
            return

        failures: list[dict[str, str]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures: dict[Future[dict], BenchmarkCase] = {
                executor.submit(
                    self._generate_one,
                    case,
                    planner_model,
                    verifier_model,
                    args.max_attempts,
                ): case
                for case in pending
            }

            for future in as_completed(futures):
                case = futures[future]
                try:
                    row = future.result()
                except (
                    Exception
                ) as error:  # keep successful plans even if one case fails
                    failure = {
                        "case_id": case.case_id,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    failures.append(failure)
                    print(f"[FAILED] {case.case_id}: {failure['error']}")
                    continue

                self._append_jsonl(args.output, row)
                completed.add(case.case_id)
                print(
                    f"[OK] {case.case_id} | attempts={row['attempts']} | "
                    f"steps={len(row['runtime_plan']['steps'])}"
                )

        if failures:
            failures_path = args.output.with_name(args.output.stem + "_failures.jsonl")
            for failure in failures:
                self._append_jsonl(failures_path, failure)
            raise RuntimeError(
                f"{len(failures)} plan(s) failed. Successful plans were preserved in "
                f"{args.output}; failures were written to {failures_path}. Rerun the same "
                "command to retry missing cases."
            )

        print(f"Saved {len(cases)} verified teacher plans to: {args.output}")

    def _generate_one(
        self,
        case: BenchmarkCase,
        planner_model: str,
        verifier_model: str,
        max_attempts: int,
    ) -> dict:
        generator = self._generator_for_thread(
            planner_model=planner_model,
            verifier_model=verifier_model,
            max_attempts=max_attempts,
        )
        verified = generator.generate(case)

        full_plan = verified.output.plan
        runtime_plan = RuntimePlan(
            plan_summary=full_plan.plan_summary,
            steps=[
                RuntimePlanStep(
                    step_id=step.step_id,
                    target_concept=step.target_concept,
                    guiding_question=step.guiding_question,
                    expected_answer=step.expected_answer,
                )
                for step in full_plan.steps
            ],
        )

        return {
            "case_id": case.case_id,
            "source": case.source,
            "planner_model": planner_model,
            "verifier_model": verifier_model,
            "planner_reasoning_effort": "medium",
            "verifier_reasoning_effort": "medium",
            "attempts": verified.attempts,
            "verification": verified.verification.model_dump(mode="json"),
            # Keep the full offline plan for auditability; this includes related_bug_ids.
            "full_plan": full_plan.model_dump(mode="json"),
            # This is exactly the schema supplied to the trained Tutor at evaluation time.
            "runtime_plan": runtime_plan.model_dump(mode="json"),
        }

    def _generator_for_thread(
        self,
        *,
        planner_model: str,
        verifier_model: str,
        max_attempts: int,
    ) -> PlanGenerator:
        key = (planner_model, verifier_model, max_attempts)
        cached = getattr(self._thread_local, "generator_cache", {})
        if key in cached:
            return cached[key]

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=180.0)
        generator = PlanGenerator(
            planner=OfflinePlannerAgent(llm=client, model=planner_model),
            verifier=OfflinePlanVerifierAgent(llm=client, model=verifier_model),
            max_attempts=max_attempts,
        )
        cached[key] = generator
        self._thread_local.generator_cache = cached
        return generator

    @staticmethod
    def _completed_case_ids(path: Path) -> set[str]:
        completed: set[str] = set()
        if not path.exists():
            return completed
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                case_id = str(row["case_id"])
                if case_id in completed:
                    raise ValueError(
                        f"Duplicate case_id {case_id!r} in {path} line {line_number}"
                    )
                # Validate that an existing row can actually be reused by evaluation.
                RuntimePlan.model_validate(row["runtime_plan"])
                completed.add(case_id)
        return completed

    @staticmethod
    def _append_jsonl(path: Path, row: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _arguments(self) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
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
            "--output",
            type=Path,
            default=self.root
            / "data"
            / "evaluation"
            / "teacher_plans"
            / "test_plans.jsonl",
        )
        parser.add_argument(
            "--planner-model",
            default=None,
            help="Defaults to PLANNER_LLM_MODEL from .env (training-time default).",
        )
        parser.add_argument(
            "--verifier-model",
            default=None,
            help="Defaults to PLAN_VERIFIER_LLM_MODEL from .env.",
        )
        parser.add_argument("--max-attempts", type=int, default=3)
        parser.add_argument("--workers", type=int, default=self.DEFAULT_WORKERS)
        parser.add_argument("--limit", type=int, default=None)
        args = parser.parse_args()

        if args.max_attempts < 1:
            parser.error("--max-attempts must be at least 1")
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be at least 1")
        return args


if __name__ == "__main__":
    GenerateTeacherPlansCLI().run()

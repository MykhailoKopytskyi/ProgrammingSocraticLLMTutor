# SocraticRepair

Code for training and evaluating a Socratic tutor for Python debugging. This checkout includes the pipeline and learner-state validation predictions. Reproducing the paper's exact results requires the original experiment files.

**Data requests.** We may be able to share the dataset on request, depending on what we can distribute. Email [kopitskyi.michail.49025@gmail.com](mailto:kopitskyi.michail.49025@gmail.com) or [Mykhailo.Kopytskyi@warwick.ac.uk](mailto:Mykhailo.Kopytskyi@warwick.ac.uk) and include which data you need.

## Install

Run from the repository root. Local checks used Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Optional analysis dependencies:

```bash
python -m pip install matplotlib scikit-learn   # confusion matrix
python -m pip install scipy                    # paired Wilcoxon p-values in rec.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The shell examples below use Bash syntax.

### Recompute the included validation results

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("val_learner_state/val_learner_state")
for epoch in (1, 2):
    with (root / f"epoch{epoch}_predictions.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    correct = sum(row["gold_state"] == row["predicted_state"] for row in rows)
    print(f"Epoch {epoch}: {correct}/{len(rows)} = {correct / len(rows):.2%}")
PY
```

Expected accuracy is **93.52%** for epoch 1 and **94.05%** for epoch 2, on the same 1,126 validation turns. The held-out results use separate files.

```bash
python -m scripts.show_confusion val_learner_state/val_learner_state/epoch2_predictions.jsonl
```

Set `MPLBACKEND=Agg` for a headless check.

## How the pipeline fits together

```mermaid
flowchart TD
    A["Four source datasets"] --> B["Normalised benchmark cases"]
    B --> C["Final grouped train, validation, and test split files"]
    C --> D["Verified plans, profiles, and synthetic dialogues"]
    D --> E["Curated PLAN and TUTOR JSONL inputs"]
    E --> F["Qwen LoRA adapter"]
    C --> G["Held-out cases and verified teacher plans"]
    F --> H["Three evaluation conditions"]
    E --> H
    G --> H
    H --> I["Dialogue JSONL and turn scores"]
    I --> J["Matched statistics and paper tables"]
```

[`app/preprocessing/`](app/preprocessing) builds cases. [`app/training_data_generation/`](app/training_data_generation) generates plans, profiles, and dialogues. [`app/evaluation/`](app/evaluation) runs and judges the held-out sessions. Shared schemas, prompts, and code execution live in [`app/common/`](app/common) and [`app/agents/`](app/agents).

Use the original split files and prepared examples for the paper setup. The checkout has no command for the final cross-dataset grouping and manual review, or for converting accepted dialogues into the final training files.

### Docker and model configuration

Start Docker and build the image used to run candidate code against tests.

```bash
docker build -f docker/Dockerfile -t multi-debug-sandbox:latest .
```

Set credentials and model IDs in your shell or a private `.env` at the repository root. Use the original model IDs if you have them.

| Stage | Configuration |
| --- | --- |
| Preprocessing | `OPENAI_API_KEY`, `DATA_LLM_MODEL`, and `PYMETA_TRANSLATION_MODEL`, `PYMETA_REPAIR_MODEL`, `PYMETA_BUG_ANNOTATION_MODEL`, `PYMETA_TEST_MODEL`, `PYMETA_VERIFIER_MODEL`. Each PyMETA agent also accepts an optional matching `_REASONING_EFFORT` variable. |
| Synthetic generation | `OPENAI_API_KEY` by default. For the optional Gemini path, use `LLM_PROVIDER=gemini` and `GEMINI_API_KEY`. Set `PLANNER_LLM_MODEL`, `PLAN_VERIFIER_LLM_MODEL`, `STUDENT_PROFILE_MODEL`, `STUDENT_LLM_MODEL`, `TUTOR_LLM_MODEL`, `TURN_VERIFIER_LLM_MODEL`, and `DIALOGUE_VERIFIER_LLM_MODEL`. |
| Teacher plans | `OPENAI_API_KEY` and either `PLANNER_LLM_MODEL` and `PLAN_VERIFIER_LLM_MODEL` or the two model CLI flags. |
| Held-out dialogue generation | `OPENAI_API_KEY`, `STUDENT_PROFILE_MODEL`, `STUDENT_LLM_MODEL`, and `TURN_VERIFIER_LLM_MODEL`. Keep those three fallback variables set even if you also specify the corresponding `EVAL_STUDENT_*_MODEL` overrides. The baseline defaults to `gpt-4o-2024-11-20` and accepts `EVAL_GPT4O_MODEL`. |
| Scoring | `OPENAI_API_KEY`. Use `--judge-model`, `--reasoning-effort`, and `--workers` to record the run settings. The script parses CLI defaults before loading `.env`, so set any default overrides in the shell or use flags. |

API stages can incur charges and log full prompts and responses. Keep credentials and logs out of commits. The agents write `agent_full_dump.log`, while the ignore rule has a leading dot.

## 1. Preprocess benchmark cases

| Source | Input and processing | Output |
| --- | --- | --- |
| Multi_debug | Downloads the TreeInstruct archive through Google Drive, parses the one-, two-, and three-bug variants, and generates tests. It checks test coverage metadata against the known bugs, requires the reference code to pass, and requires the buggy code to fail. | `data/processed/multi_debug.jsonl` |
| Intro_prog | Loads `koutch/intro_prog` with the `dublin_repair` configuration. It deduplicates annotated submissions, assigns source-local partitions by assignment, wraps the source tests for pytest, and generates bug annotations. | `data/processed/intro_prog/{train,validation,test}.jsonl` |
| QuixBugs | Downloads the upstream archive, adapts its tests to the runner, checks the buggy and trusted solutions, and generates a single bug annotation per accepted case. Its source-local split uses seed 42. | `data/processed/quixbugs/{train,validation,test}.jsonl` |
| PyMETA | Reads the local `data/raw/pymeta/pymeta_best_400.csv` shortlist. It filters to error rows, translates the problem, builds a student-aligned repair, annotates bugs, generates tests, and submits the case with execution evidence to a verifier. The code expects fields including `error_category`, `questionId`, `attemptstepid`, `question`, `studentAnswer`, and `exceptedAnswer` with that spelling. | `data/processed/pymeta.jsonl` |

```bash
MAX_CASES=1 python -m scripts.preprocess
# After checking the outputs, run without MAX_CASES for a full pass.
```

The command runs all four preprocessors. `MAX_CASES` can apply separately to source splits. Use a disposable copy for a first run. The downloaders replace incomplete raw extraction directories and the preprocessors append accepted cases.

See [`BenchmarkCase`](app/common/models.py) for the case schema. The paper uses a separate combined split. Downstream commands expect these files.

```text
data/processed/splits/
  train/benchmark_cases.jsonl
  validation/benchmark_cases.jsonl
  test/benchmark_cases.jsonl
```

## 2. Generate dialogues and prepare training examples

```bash
MAX_CASES=1 STUDENT_STATE_SEED=0 python -m scripts.generate_training_data
```

This command reads the **validation** split. It writes `data/generated/val-dialogues.jsonl` and `data/generated/val-failed_dialogues.txt`. A missing input produces zero dialogues without an error. Reruns skip both accepted and recorded failed dialogue IDs.

The generator checks a plan against the reference repair, builds a student profile, and runs three student variants. It verifies turns, runs proposed code against tests, and checks the completed dialogue. Offline records track cumulative progress. Evaluation tracks each demonstrated step separately.

## 3. Fine-tune and serve the model

Place the curated training inputs at the exact paths read by [`scripts/train.py`](scripts/train.py).

| File | Expected content |
| --- | --- |
| `data/prepared_training/planner_examples-train.jsonl` | **419** rows with `task: "PLAN"` |
| `data/prepared_training/tutor_examples_step_assessments.jsonl` | **8,183** rows with `task: "TUTOR"` |

Rows require `id`, `task`, `prompt_messages`, and an assistant `completion`. The script repeats plan rows twice and trains Qwen2.5-Coder-7B-Instruct for two epochs with LoRA and assistant-only loss. See the script for the full configuration.

With a configured Modal account and the two files in place:

```bash
modal run scripts/train.py::main
```

Training uses an H100 and writes to the `socraticrepair-checkpoints` volume under `qwen25coder7b-socraticrepair/`. It resumes from an existing checkpoint there.

For evaluation, the service uses the **epoch-2 adapter** at `qwen25coder7b-socraticrepair/epoch-2-adapter` in that volume. It also expects the `socraticrepair-hf-cache` volume and requests an L40S.

```bash
modal deploy -m app.evaluation.scripts.serve_socraticrepair_eval
```

Both SocraticRepair evaluation modes read the system prompt from the **first nonblank row of each prepared training file**, even with a deployed adapter. For evaluation alone, those files can each contain a single `prompt_messages` row with the original system prompt. The GPT-4o baseline uses a prompt in the code.

## 4. Run held-out evaluation

Begin with a small run in a separate output directory. Use the same held-out cases, student configuration, and profile cache across conditions when comparing them.

```bash
cases=data/processed/splits/test/benchmark_cases.jsonl
run=data/evaluation/smoke

python -m app.evaluation.scripts.generate_teacher_plans \
  --cases "$cases" --output "$run/test_plans.jsonl" --limit 1 --workers 1

python -m app.evaluation.scripts.generate_test_dialogues \
  --tutor gpt4o --cases "$cases" --output-dir "$run/dialogues" --limit 1 --workers 1

python -m app.evaluation.scripts.generate_test_dialogues \
  --tutor socraticrepair --cases "$cases" --output-dir "$run/dialogues" --limit 1 --workers 1

python -m app.evaluation.scripts.generate_test_dialogues \
  --tutor socraticrepair_teacherplan --cases "$cases" --plans "$run/test_plans.jsonl" \
  --output-dir "$run/dialogues" --limit 1 --workers 1
```

The conditions use GPT-4o, SocraticRepair with learned plans, and SocraticRepair with verified plans. Runtime plans have 3–8 steps named `step_1` through `step_N`. The full run targets 159 dialogues per condition. From turn nine onward, the sampler draws only Correct or Comprehension. A fixed seed controls sampled states, while generated replies can vary.

The baseline stops when the code passes. SocraticRepair also requires all plan steps to be demonstrated.

Score saved dialogues after generation:

```bash
python -m app.evaluation.scripts.score_test_dialogues \
  --input "$run/dialogues/socraticrepair_teacherplan.jsonl" \
  --cases "$cases" --output-dir "$run/scores" --workers 1

python -m app.evaluation.scripts.score_test_dialogues \
  --input "$run/dialogues/gpt4o.jsonl" \
  --cases "$cases" --output-dir "$run/scores" --workers 1

python -m scripts.compare_scores \
  "$run/scores/socraticrepair_teacherplan/turn_scores.jsonl" \
  "$run/scores/gpt4o/turn_scores.jsonl" --expected-dialogues 3
```

The scorer writes `turn_scores.jsonl` and `summary.json` and resumes by session ID and round. Check for failed calls and use a fresh directory when changing judges. `compare_scores` gives descriptive results. Use `rec.py` for paired tests and rates based on all sessions.

### Recovery for older teacher-plan logs

```bash
python -m app.evaluation.scripts.socr_mastery_redo \
  --input path/to/socraticrepair_teacherplan.jsonl --dry-run
```

This finds sessions that stopped at `tests_passed` with incomplete mastery. Live recovery rewrites the input. Work on a copy. With custom paths, use `--no-score` and run scoring separately with explicit `--cases` and `--output-dir`. Automatic scoring uses its default paths.

## 5. Recalculate the reported statistics

```bash
python rec.py path/to/evaluation-archive.zip --out evaluation_repro
```

The filename can differ from the original `data(10).zip`. The ZIP must contain these **exact internal paths**, with no outer directory prefix.

```text
data/evaluation/scores/socraticrepair_teacherplan/turn_scores.jsonl
data/evaluation/scores/gpt4o/turn_scores.jsonl
data/evaluation/test_dialogues/socraticrepair_teacherplan.jsonl
data/evaluation/test_dialogues/gpt4o.jsonl
data/evaluation/test_dialogues/socraticrepair.jsonl
data/evaluation/teacher_plans/test_plans.jsonl
data/processed/splits/test/benchmark_cases.jsonl
```

The script writes dialogue outcomes, matched tutor scores, learner-state and bug-count breakdowns, and planner inventories. Install SciPy for Wilcoxon p-values. Technical plan-error counts and human–judge Cohen's κ require the original decisions and paired annotations.

## Verification and known limits

| Check | Result on this snapshot |
| --- | --- |
| Package setup and import | Python 3.12 with the declared dependencies. All 73 Python files compiled. The 72 import-safe modules loaded, and the plot CLI ran headlessly. |
| Upstream data | Loaded **40 QuixBugs** and **150 Multi_debug** cases. Streamed an Intro_prog sample from each upstream split. |
| Preprocessing, synthetic generation, and evaluation orchestration | Synthetic tests passed for all four case preprocessors, plan retries, dialogue generation, all three evaluation conditions, profile reuse, scoring, resume, and the recovery dry run. |
| Validation and reporting | Recomputed all four saved validation summaries. Both reporting CLIs passed on synthetic fixtures with 53 cases and three variants. |
| Live training, serving, and evaluation | Modal definitions loaded. Live API, Docker, and GPU runs remain untested. The final training files and adapter are separate inputs. |
| Small archive edge case | `rec.py` raises a `TypeError` if a bug-count group has no matched scored dialogues. A complete synthetic fixture with all three groups passed. Use the full archive for reporting. |
| Runtime protocol handling | The tutor can flag an invalid mastery transition while retaining the demonstrated step. |
| Automated test suite | `pytest` collected no tests from this archive. The local checks above used disposable fixtures outside the repository. |

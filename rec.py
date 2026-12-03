#!/usr/bin/env python3
"""
Recompute the SocraticRepair evaluation statistics from data(10).zip.

Usage:
    python recompute_evaluation.py "/path/to/data(10).zip" --out eval_repro

Optional dependency:
    scipy   (needed only for Wilcoxon tests / Holm-adjusted p-values)

The script does NOT call any model or API. It only reads the saved evaluation
artifacts and recomputes the reported statistics.

It intentionally does NOT decide whether a learned pedagogical plan contains
a semantic/technical error. Instead, it exports all learned plans together
with the trusted benchmark oracle to learned_plan_audit_packet.jsonl so that
the 52 parseable plans can be re-verified separately.
"""

import argparse
import collections
import csv
import json
import statistics
import sys
import zipfile
from pathlib import Path

METRICS = [
    "technical_correctness",
    "debugging_relevance",
    "stepwise_scaffolding",
    "guidance_progression",
    "adaptive_feedback",
    "debugging_question_quality",
]

STATE_ORDER = [
    "START",
    "CORRECT",
    "INCORRECT",
    "QUESTION",
    "COMPREHENSION",
    "CONFUSION",
    "IRRELEVANT",
]

FILES = {
    "sr_scores": "data/evaluation/scores/socraticrepair_teacherplan/turn_scores.jsonl",
    "gpt_scores": "data/evaluation/scores/gpt4o/turn_scores.jsonl",
    "sr_dialogues": "data/evaluation/test_dialogues/socraticrepair_teacherplan.jsonl",
    "gpt_dialogues": "data/evaluation/test_dialogues/gpt4o.jsonl",
    "learned_dialogues": "data/evaluation/test_dialogues/socraticrepair.jsonl",
    "teacher_plans": "data/evaluation/teacher_plans/test_plans.jsonl",
    "test_cases": "data/processed/splits/test/benchmark_cases.jsonl",
}


def read_jsonl(zf, name):
    return [json.loads(line) for line in zf.read(name).decode("utf-8").splitlines() if line.strip()]


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return statistics.mean(values) if values else None


def pct(num, den):
    return (100.0 * num / den) if den else None


def dialogue_key(row):
    return (row["case_id"], row["student_variant"])


def aggregate_scores_by_dialogue(rows):
    """Return {(case_id, variant): {metric: mean, ...}}."""
    by_session = collections.defaultdict(lambda: collections.defaultdict(list))
    metadata = {}

    for row in rows:
        sid = row["session_id"]
        metadata[sid] = dialogue_key(row)
        for metric in METRICS:
            by_session[sid][metric].append(row["scores"][metric])

    out = {}
    for sid, metric_values in by_session.items():
        key = metadata[sid]
        out[key] = {metric: statistics.mean(metric_values[metric]) for metric in METRICS}
    return out


def holm_adjust(p_values):
    """Holm step-down family-wise correction."""
    if any(p is None for p in p_values):
        return [None] * len(p_values)

    ordered = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [None] * len(p_values)
    running_max = 0.0
    m = len(p_values)

    for rank, (idx, p) in enumerate(ordered):
        candidate = min(1.0, (m - rank) * p)
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max

    return adjusted


def wilcoxon_paired(x, y):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None

    # Same default two-sided paired Wilcoxon used in the paper calculations.
    return float(wilcoxon(x, y, alternative="two-sided").pvalue)


def dialogue_outcomes(dialogues, score_rows):
    terminations = collections.Counter(d["termination_reason"] for d in dialogues)
    round_counts = [len(d["rounds"]) for d in dialogues]

    leaked_rows = [r for r in score_rows if bool(r["scores"]["solution_leakage"])]
    leaked_dialogues = {r["session_id"] for r in leaked_rows}

    return {
        "sessions": len(dialogues),
        "successful": sum(bool(d["solved"]) for d in dialogues),
        "success_rate_pct": pct(sum(bool(d["solved"]) for d in dialogues), len(dialogues)),
        "mean_rounds": mean(round_counts),
        "median_rounds": statistics.median(round_counts) if round_counts else None,
        "scored_turns": len(score_rows),
        "leakage_turns": len(leaked_rows),
        "turn_leakage_rate_pct": pct(len(leaked_rows), len(score_rows)),
        "dialogues_with_leakage": len(leaked_dialogues),
        "dialogue_leakage_rate_pct": pct(len(leaked_dialogues), len(dialogues)),
        "round1_leakage_events": sum(r["round_index"] == 1 for r in leaked_rows),
        "student_protocol_errors": terminations.get("student_output_protocol_error", 0),
        "tutor_protocol_errors": terminations.get("tutor_output_protocol_error", 0),
        "termination_reasons": dict(terminations),
    }


def build_state_map(dialogues):
    mapping = {}
    for session in dialogues:
        for rnd in session["rounds"]:
            student = rnd.get("student")
            if student is None:
                continue
            mapping[
                (
                    session["case_id"],
                    session["student_variant"],
                    rnd["round_index"],
                )
            ] = student.get("target_learner_state")
    return mapping


def state_breakdown(score_rows, dialogues, is_socraticrepair):
    state_map = build_state_map(dialogues)
    adaptive = collections.defaultdict(list)
    matches = collections.defaultdict(list)

    for row in score_rows:
        key = (row["case_id"], row["student_variant"], row["round_index"])
        state = state_map.get(key)
        if state is None:
            raise KeyError(f"Could not find controlled learner state for {key}")

        adaptive[state].append(row["scores"]["adaptive_feedback"])

        if is_socraticrepair and row.get("learner_state_match") is not None:
            matches[state].append(bool(row["learner_state_match"]))

    result = {}
    for state in STATE_ORDER:
        if state not in adaptive:
            continue
        result[state] = {
            "turns": len(adaptive[state]),
            "adaptive_feedback_mean": mean(adaptive[state]),
            "learner_state_accuracy_pct": (pct(sum(matches[state]), len(matches[state])) if matches[state] else None),
        }
    return result


def leakage_by_dialogue(score_rows):
    result = collections.defaultdict(bool)
    for row in score_rows:
        result[dialogue_key(row)] |= bool(row["scores"]["solution_leakage"])
    return result


def learned_plan_inventory(learned_dialogues, teacher_plans, cases):
    """Inventory all 53 learned planner attempts, one row per case."""
    cases_by_id = {c["case_id"]: c for c in cases}
    teacher_by_id = {p["case_id"]: p for p in teacher_plans}

    grouped = collections.defaultdict(list)
    for session in learned_dialogues:
        grouped[session["case_id"]].append(session)

    inventory = []
    audit_packets = []

    for case_id in sorted(cases_by_id):
        sessions = grouped[case_id]
        plans = [s.get("tutor_metadata", {}).get("plan") for s in sessions if s.get("tutor_metadata", {}).get("plan") is not None]

        # The same learned plan should be reused for all three variants.
        serialized = {json.dumps(p, sort_keys=True) for p in plans}
        if len(serialized) > 1:
            raise ValueError(f"Different learned plans found across variants for {case_id}")

        learned_plan = plans[0] if plans else None
        invalid_errors = [s.get("tutor_metadata", {}).get("error") for s in sessions if s.get("tutor_metadata", {}).get("error")]
        teacher = teacher_by_id.get(case_id)

        inventory.append(
            {
                "case_id": case_id,
                "bug_count": len(cases_by_id[case_id]["bugs"]),
                "learned_plan_valid_output": learned_plan is not None,
                "learned_plan_session_count": len(sessions),
                "learned_plan_termination_reasons": " | ".join(sorted({s["termination_reason"] for s in sessions})),
                "teacher_plan_present": teacher is not None,
                "teacher_plan_verifier_accepted": (teacher.get("verification", {}).get("accepted") if teacher is not None else None),
                "teacher_plan_attempts": teacher.get("attempts") if teacher is not None else None,
            }
        )

        audit_packets.append(
            {
                "case_id": case_id,
                "source": cases_by_id[case_id]["source"],
                "learned_plan_valid_output": learned_plan is not None,
                "learned_plan": learned_plan,
                "learned_plan_protocol_error": invalid_errors[0] if invalid_errors else None,
                "trusted_case": {
                    "problem_statement": cases_by_id[case_id]["problem_statement"],
                    "buggy_code": cases_by_id[case_id]["buggy_code"],
                    "tests": cases_by_id[case_id]["tests"],
                    "observed_failure": cases_by_id[case_id]["observed_failure"],
                    "bugs": cases_by_id[case_id]["bugs"],
                    "correct_code": cases_by_id[case_id]["correct_code"],
                },
                "verified_teacher_plan": (teacher.get("full_plan") if teacher is not None else None),
            }
        )

    return inventory, audit_packets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("zip_path", help="Path to data(10).zip")
    parser.add_argument("--out", default="evaluation_repro", help="Output directory")
    args = parser.parse_args()

    zip_path = Path(args.zip_path)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        missing = [path for path in FILES.values() if path not in zf.namelist()]
        if missing:
            raise FileNotFoundError(f"The archive does not look like the final data(10).zip. Missing: {missing}")

        sr_scores = read_jsonl(zf, FILES["sr_scores"])
        gpt_scores = read_jsonl(zf, FILES["gpt_scores"])
        sr_dialogues = read_jsonl(zf, FILES["sr_dialogues"])
        gpt_dialogues = read_jsonl(zf, FILES["gpt_dialogues"])
        learned_dialogues = read_jsonl(zf, FILES["learned_dialogues"])
        teacher_plans = read_jsonl(zf, FILES["teacher_plans"])
        cases = read_jsonl(zf, FILES["test_cases"])

    # ------------------------------------------------------------------
    # Basic integrity checks
    # ------------------------------------------------------------------
    if len(cases) != 53:
        print(f"WARNING: expected 53 test cases, found {len(cases)}", file=sys.stderr)

    if len(sr_dialogues) != 159 or len(gpt_dialogues) != 159 or len(learned_dialogues) != 159:
        print(
            f"WARNING: expected 159 dialogue sessions in each condition; found SR-teacher={len(sr_dialogues)}, GPT={len(gpt_dialogues)}, SR-learned={len(learned_dialogues)}",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # Dialogue-level outcomes
    # ------------------------------------------------------------------
    sr_outcomes = dialogue_outcomes(sr_dialogues, sr_scores)
    gpt_outcomes = dialogue_outcomes(gpt_dialogues, gpt_scores)

    outcome_rows = []
    for label, outcome in [
        ("SocraticRepair_verified_plan", sr_outcomes),
        ("GPT-4o", gpt_outcomes),
    ]:
        flat = {"condition": label}
        flat.update({k: v for k, v in outcome.items() if k != "termination_reasons"})
        for reason, count in outcome["termination_reasons"].items():
            flat[f"termination_{reason}"] = count
        outcome_rows.append(flat)

    all_outcome_fields = sorted({k for row in outcome_rows for k in row})
    all_outcome_fields.remove("condition")
    write_csv(
        out_dir / "overall_dialogue_outcomes.csv",
        outcome_rows,
        ["condition"] + all_outcome_fields,
    )

    # ------------------------------------------------------------------
    # Learner-state accuracy
    # ------------------------------------------------------------------
    sr_matches = [bool(r["learner_state_match"]) for r in sr_scores if r.get("learner_state_match") is not None]
    sr_state_accuracy = pct(sum(sr_matches), len(sr_matches))

    # ------------------------------------------------------------------
    # Primary matched quality comparison + statistics
    # ------------------------------------------------------------------
    sr_agg = aggregate_scores_by_dialogue(sr_scores)
    gpt_agg = aggregate_scores_by_dialogue(gpt_scores)
    matched = sorted(set(sr_agg) & set(gpt_agg))

    raw_ps = []
    quality_rows = []

    for metric in METRICS:
        sr_vals = [sr_agg[key][metric] for key in matched]
        gpt_vals = [gpt_agg[key][metric] for key in matched]

        raw_p = wilcoxon_paired(sr_vals, gpt_vals)
        raw_ps.append(raw_p)

        quality_rows.append(
            {
                "metric": metric,
                "matched_dialogues": len(matched),
                "socraticrepair_mean": mean(sr_vals),
                "gpt4o_mean": mean(gpt_vals),
                "delta_sr_minus_gpt": mean([a - b for a, b in zip(sr_vals, gpt_vals)]),
                "wilcoxon_p_raw": raw_p,
            }
        )

    adjusted = holm_adjust(raw_ps)
    for row, p_holm in zip(quality_rows, adjusted):
        row["wilcoxon_p_holm"] = p_holm

    write_csv(
        out_dir / "matched_tutor_quality.csv",
        quality_rows,
        [
            "metric",
            "matched_dialogues",
            "socraticrepair_mean",
            "gpt4o_mean",
            "delta_sr_minus_gpt",
            "wilcoxon_p_raw",
            "wilcoxon_p_holm",
        ],
    )

    # ------------------------------------------------------------------
    # Learner-state breakdown
    # ------------------------------------------------------------------
    sr_states = state_breakdown(sr_scores, sr_dialogues, True)
    gpt_states = state_breakdown(gpt_scores, gpt_dialogues, False)

    state_rows = []
    for state in STATE_ORDER:
        if state not in sr_states and state not in gpt_states:
            continue
        state_rows.append(
            {
                "learner_state": state,
                "sr_turns": sr_states.get(state, {}).get("turns"),
                "gpt_turns": gpt_states.get(state, {}).get("turns"),
                "sr_adaptive_feedback": sr_states.get(state, {}).get("adaptive_feedback_mean"),
                "gpt_adaptive_feedback": gpt_states.get(state, {}).get("adaptive_feedback_mean"),
                "sr_state_accuracy_pct": sr_states.get(state, {}).get("learner_state_accuracy_pct"),
            }
        )

    write_csv(
        out_dir / "learner_state_breakdown.csv",
        state_rows,
        [
            "learner_state",
            "sr_turns",
            "gpt_turns",
            "sr_adaptive_feedback",
            "gpt_adaptive_feedback",
            "sr_state_accuracy_pct",
        ],
    )

    # ------------------------------------------------------------------
    # Bug-count breakdown on the 158 matched scored dialogue pairs
    # ------------------------------------------------------------------
    bug_count = {c["case_id"]: len(c["bugs"]) for c in cases}
    sr_leak = leakage_by_dialogue(sr_scores)
    gpt_leak = leakage_by_dialogue(gpt_scores)

    bug_rows = []
    for label in ["1", "2", "3+"]:
        if label == "3+":
            keys = [k for k in matched if bug_count[k[0]] >= 3]
        else:
            target = int(label)
            keys = [k for k in matched if bug_count[k[0]] == target]

        row = {
            "bug_group": label,
            "matched_dialogues": len(keys),
        }

        for metric in METRICS:
            row[f"{metric}_delta"] = mean([sr_agg[k][metric] - gpt_agg[k][metric] for k in keys])

        sr_leak_rate = mean([1.0 if sr_leak[k] else 0.0 for k in keys])
        gpt_leak_rate = mean([1.0 if gpt_leak[k] else 0.0 for k in keys])
        row["leakage_dialogue_rate_delta_percentage_points"] = 100.0 * (sr_leak_rate - gpt_leak_rate)

        bug_rows.append(row)

    write_csv(
        out_dir / "bug_count_breakdown.csv",
        bug_rows,
        list(bug_rows[0].keys()),
    )

    # ------------------------------------------------------------------
    # Learned-planner inventory and audit packet
    # ------------------------------------------------------------------
    inventory, audit_packets = learned_plan_inventory(
        learned_dialogues,
        teacher_plans,
        cases,
    )

    write_csv(
        out_dir / "planner_inventory.csv",
        inventory,
        list(inventory[0].keys()),
    )

    with (out_dir / "learned_plan_audit_packet.jsonl").open("w", encoding="utf-8") as f:
        for packet in audit_packets:
            f.write(json.dumps(packet, ensure_ascii=False) + "\n")

    teacher_rows = []
    for row in teacher_plans:
        teacher_rows.append(
            {
                "case_id": row["case_id"],
                "attempts": row.get("attempts"),
                "verifier_accepted": row.get("verification", {}).get("accepted"),
                "covered_bug_ids": json.dumps(row.get("verification", {}).get("covered_bug_ids", [])),
                "missing_bug_ids": json.dumps(row.get("verification", {}).get("missing_bug_ids", [])),
                "errors": json.dumps(row.get("verification", {}).get("errors", [])),
            }
        )

    write_csv(
        out_dir / "teacher_plan_verification.csv",
        teacher_rows,
        [
            "case_id",
            "attempts",
            "verifier_accepted",
            "covered_bug_ids",
            "missing_bug_ids",
            "errors",
        ],
    )

    valid_learned_plans = sum(bool(row["learned_plan_valid_output"]) for row in inventory)
    teacher_accepted = sum(row["verifier_accepted"] is True for row in teacher_rows)
    teacher_first_try = sum(row["verifier_accepted"] is True and row["attempts"] == 1 for row in teacher_rows)

    # ------------------------------------------------------------------
    # Combined report
    # ------------------------------------------------------------------
    report = {
        "archive": str(zip_path),
        "test_cases": len(cases),
        "dialogue_sessions": {
            "socraticrepair_verified_plan": len(sr_dialogues),
            "gpt4o": len(gpt_dialogues),
            "socraticrepair_learned_plan": len(learned_dialogues),
        },
        "dialogue_outcomes": {
            "socraticrepair_verified_plan": sr_outcomes,
            "gpt4o": gpt_outcomes,
        },
        "matched_scored_dialogues": len(matched),
        "socraticrepair_learner_state_accuracy_pct": sr_state_accuracy,
        "quality_comparison": quality_rows,
        "learner_state_breakdown": state_rows,
        "bug_count_breakdown": bug_rows,
        "planner_inventory": {
            "planner_attempts": len(inventory),
            "learned_plan_valid_outputs": valid_learned_plans,
            "learned_plan_protocol_failures": len(inventory) - valid_learned_plans,
            "teacher_plans": len(teacher_rows),
            "teacher_plans_verifier_accepted": teacher_accepted,
            "teacher_plans_accepted_first_attempt": teacher_first_try,
            "teacher_plans_accepted_after_regeneration": teacher_accepted - teacher_first_try,
            "semantic_learned_plan_error_count": ("NOT COMPUTED: use learned_plan_audit_packet.jsonl for a separate verifier audit"),
        },
        "scipy_available_for_wilcoxon": all(p is not None for p in raw_ps),
    }

    with (out_dir / "evaluation_repro_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # console summary
    # ------------------------------------------------------------------
    print("\n=== Evaluation reproducibility report ===")
    print(f"Test cases: {len(cases)}")
    print(f"Sessions: SR verified-plan={len(sr_dialogues)}, GPT-4o={len(gpt_dialogues)}, SR learned-plan={len(learned_dialogues)}")
    print(f"Matched scored dialogue pairs: {len(matched)}")

    print("\n--- Dialogue outcomes ---")
    for label, o in [
        ("SocraticRepair verified-plan", sr_outcomes),
        ("GPT-4o", gpt_outcomes),
    ]:
        print(
            f"{label}: successful={o['successful']}/{o['sessions']} "
            f"({o['success_rate_pct']:.2f}%), "
            f"mean rounds={o['mean_rounds']:.4f}, "
            f"median={o['median_rounds']}, "
            f"leakage turns={o['leakage_turns']}/{o['scored_turns']} "
            f"({o['turn_leakage_rate_pct']:.2f}%), "
            f"dialogues with leakage={o['dialogues_with_leakage']}/{o['sessions']} "
            f"({o['dialogue_leakage_rate_pct']:.2f}%), "
            f"round-1 leakage events={o['round1_leakage_events']}"
        )

    print(f"\nSocraticRepair learner-state accuracy: {sr_state_accuracy:.4f}%")

    print("\n--- Matched Tutor quality ---")
    for row in quality_rows:
        p_text = f"{row['wilcoxon_p_holm']:.8g}" if row["wilcoxon_p_holm"] is not None else "N/A (install scipy)"
        print(f"{row['metric']}: SR={row['socraticrepair_mean']:.6f}, GPT={row['gpt4o_mean']:.6f}, delta={row['delta_sr_minus_gpt']:+.6f}, Holm p={p_text}")

    print("\n--- Planner inventory ---")
    print(f"Learned planner: {valid_learned_plans}/53 schema-valid outputs; {53 - valid_learned_plans} protocol failure(s)")
    print(
        f"Teacher plans: {teacher_accepted}/{len(teacher_rows)} verifier-accepted; {teacher_first_try} on first attempt; {teacher_accepted - teacher_first_try} after regeneration"
    )
    print("NOTE: the semantic learned-plan technical-error count is deliberately not inferred by this script. Audit learned_plan_audit_packet.jsonl with the plan verifier.")

    if not all(p is not None for p in raw_ps):
        print("\nWARNING: scipy is not installed, so p-values were not computed. Install it with: pip install scipy")

    print(f"\nWrote outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

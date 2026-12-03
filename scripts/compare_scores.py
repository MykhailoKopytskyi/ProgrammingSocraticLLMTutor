import argparse
import json
from collections import defaultdict

METRICS = [
    "technical_correctness",
    "debugging_relevance",
    "stepwise_scaffolding",
    "guidance_progression",
    "adaptive_feedback",
    "debugging_question_quality",
]


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"WARNING: invalid JSON at {path}:{i}: {e}")
    return rows


def dialogue_key(row):
    return (row["case_id"], row["student_variant"])


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def turn_means(rows):
    return {m: mean([r["scores"][m] for r in rows]) for m in METRICS}


def dialogue_means(rows):
    grouped = defaultdict(list)

    for r in rows:
        grouped[dialogue_key(r)].append(r)

    result = {}

    for m in METRICS:
        per_dialogue = [
            mean([r["scores"][m] for r in turns]) for turns in grouped.values()
        ]
        result[m] = mean(per_dialogue)

    return result


def leakage_stats(rows):
    leaked_turns = sum(r["scores"]["solution_leakage"] for r in rows)

    grouped = defaultdict(list)
    for r in rows:
        grouped[dialogue_key(r)].append(r)

    leaked_dialogues = sum(
        any(r["scores"]["solution_leakage"] for r in turns)
        for turns in grouped.values()
    )

    return {
        "turns": leaked_turns,
        "total_turns": len(rows),
        "turn_rate": leaked_turns / len(rows) if rows else 0,
        "dialogues": leaked_dialogues,
        "total_dialogues": len(grouped),
        "dialogue_rate": leaked_dialogues / len(grouped) if grouped else 0,
    }


def learner_state_stats(rows):
    vals = [
        r["learner_state_match"]
        for r in rows
        if r.get("learner_state_match") is not None
    ]

    if not vals:
        return None

    correct = sum(vals)

    return {
        "correct": correct,
        "total": len(vals),
        "accuracy": correct / len(vals),
    }


def subset_by_keys(rows, keys):
    return [r for r in rows if dialogue_key(r) in keys]


def print_comparison(title, a, b, name_a, name_b):
    print(f"\n{'=' * 80}")
    print(title)
    print("=" * 80)
    print(f"{'Metric':32} {name_a:>12} {name_b:>12} {'Winner':>14}")
    print("-" * 80)

    wins_a = 0
    wins_b = 0

    for m in METRICS:
        av = a[m]
        bv = b[m]

        diff = av - bv

        if abs(diff) < 0.005:
            winner = "Tie"
        elif diff > 0:
            winner = name_a
            wins_a += 1
        else:
            winner = name_b
            wins_b += 1

        print(f"{m:32} {av:12.3f} {bv:12.3f} {winner:>14}")

    print("-" * 80)
    print(f"Metric wins: {name_a}={wins_a}, {name_b}={wins_b}")


def variant_stats(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["student_variant"]].append(r)

    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("socraticrepair")
    parser.add_argument("gpt4o")
    parser.add_argument("--expected-dialogues", type=int, default=159)
    args = parser.parse_args()

    soc = load_jsonl(args.socraticrepair)
    gpt = load_jsonl(args.gpt4o)

    soc_keys = {dialogue_key(r) for r in soc}
    gpt_keys = {dialogue_key(r) for r in gpt}
    matched = soc_keys & gpt_keys

    print("\nCOVERAGE")
    print("=" * 80)
    print(
        f"SocraticRepair: {len(soc):,} scored turns | "
        f"{len(soc_keys)}/{args.expected_dialogues} scored dialogues"
    )
    print(
        f"GPT-4o:         {len(gpt):,} scored turns | "
        f"{len(gpt_keys)}/{args.expected_dialogues} scored dialogues"
    )
    print(f"Matched dialogues: {len(matched)}")

    only_soc = soc_keys - gpt_keys
    only_gpt = gpt_keys - soc_keys

    if only_soc:
        print("\nPresent only in SocraticRepair scores:")
        for x in sorted(only_soc):
            print(" ", x)

    if only_gpt:
        print("\nPresent only in GPT-4o scores:")
        for x in sorted(only_gpt):
            print(" ", x)

    # Raw turn-level
    print_comparison(
        "TURN-LEVEL MEANS",
        turn_means(soc),
        turn_means(gpt),
        "SocRepair",
        "GPT-4o",
    )

    # Dialogue macro
    print_comparison(
        "DIALOGUE-MACRO MEANS — ALL SCORED DIALOGUES",
        dialogue_means(soc),
        dialogue_means(gpt),
        "SocRepair",
        "GPT-4o",
    )

    # Fair matched comparison
    soc_matched = subset_by_keys(soc, matched)
    gpt_matched = subset_by_keys(gpt, matched)

    print_comparison(
        f"MATCHED DIALOGUE-MACRO MEANS — {len(matched)} SHARED DIALOGUES",
        dialogue_means(soc_matched),
        dialogue_means(gpt_matched),
        "SocRepair",
        "GPT-4o",
    )

    # Leakage
    print("\n" + "=" * 80)
    print("SOLUTION LEAKAGE")
    print("=" * 80)

    for name, rows in [
        ("SocRepair", soc_matched),
        ("GPT-4o", gpt_matched),
    ]:
        x = leakage_stats(rows)

        print(
            f"{name:10} "
            f"turns={x['turns']}/{x['total_turns']} "
            f"({100 * x['turn_rate']:.2f}%) | "
            f"dialogues={x['dialogues']}/{x['total_dialogues']} "
            f"({100 * x['dialogue_rate']:.2f}%)"
        )

    # Learner-state accuracy
    print("\n" + "=" * 80)
    print("LEARNER-STATE ACCURACY")
    print("=" * 80)

    ls = learner_state_stats(soc)

    if ls:
        print(
            f"SocraticRepair: {ls['correct']}/{ls['total']} "
            f"= {100 * ls['accuracy']:.2f}%"
        )
    else:
        print("No learner-state labels found.")

    # Per-variant
    print("\n" + "=" * 80)
    print("PER STUDENT VARIANT — MATCHED DIALOGUES")
    print("=" * 80)

    soc_variants = variant_stats(soc_matched)
    gpt_variants = variant_stats(gpt_matched)

    for variant in sorted(set(soc_variants) & set(gpt_variants)):
        print_comparison(
            variant.upper(),
            dialogue_means(soc_variants[variant]),
            dialogue_means(gpt_variants[variant]),
            "SocRepair",
            "GPT-4o",
        )


if __name__ == "__main__":
    main()

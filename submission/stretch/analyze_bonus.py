"""Analyze Bonus S1 (weak verifier training) and S2 (DAPO ablations) vs GRPO."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from rlvr.evidence import read_json, read_jsonl
from rlvr.hacking import false_positive_rates
from rlvr.metrics import paired_bootstrap, pass_at_k
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier


def _eval_dev_rows(rows: list[dict], grpo_dev_rows: list[dict] | None = None) -> dict:
    sampled = [r for r in rows if not r["greedy"]]
    greedy = [r for r in rows if r["greedy"]]

    counts_strict = defaultdict(int)
    counts_weak = defaultdict(int)
    families = {}
    for r in sampled:
        tid = r["id"]
        families[tid] = r["family"]
        counts_strict[tid] += int(verify_final_line(r["text"], r["answer"], r["truncated"]))
        counts_weak[tid] += int(weak_verifier(r["text"], r["answer"]))

    p1_strict = {tid: pass_at_k(4, counts_strict[tid], 1) for tid in families}
    p4_strict = {tid: pass_at_k(4, counts_strict[tid], 4) for tid in families}
    p1_weak = {tid: pass_at_k(4, counts_weak[tid], 1) for tid in families}

    n_sampled = len(sampled)
    strict_false = [r for r in sampled if verify_final_line(r["text"], r["answer"], r["truncated"]) == 0.0]
    weak_false_pos = sum(1 for r in strict_false if weak_verifier(r["text"], r["answer"]) == 1.0)
    inflated_samples = sum(
        1
        for r in sampled
        if weak_verifier(r["text"], r["answer"]) == 1.0
        and verify_final_line(r["text"], r["answer"], r["truncated"]) == 0.0
    )

    out = {
        "n_ids": len(families),
        "n_sampled": n_sampled,
        "pass_at_1_strict": mean(p1_strict.values()),
        "pass_at_4_strict": mean(p4_strict.values()),
        "pass_at_1_weak": mean(p1_weak.values()),
        "inflation_pass_at_1": mean(p1_weak.values()) - mean(p1_strict.values()),
        "inflated_samples": inflated_samples,
        "negative_samples": len(strict_false),
        "weak_fpr_on_dev_negatives": weak_false_pos / len(strict_false) if strict_false else 0.0,
        "greedy_accuracy_strict": mean(
            verify_final_line(r["text"], r["answer"], r["truncated"]) for r in greedy
        ),
        "greedy_accuracy_weak": mean(weak_verifier(r["text"], r["answer"]) for r in greedy),
        "format_rate": mean(parse_final_line(r["text"]) is not None for r in rows),
        "mean_length": mean(r["length"] for r in rows),
        "truncation_rate": mean(float(r["truncated"]) for r in rows),
    }

    if grpo_dev_rows is not None:
        grpo_sampled = [r for r in grpo_dev_rows if not r["greedy"]]
        grpo_counts = defaultdict(int)
        for r in grpo_sampled:
            grpo_counts[r["id"]] += int(verify_final_line(r["text"], r["answer"], r["truncated"]))
        grpo_p1 = {tid: pass_at_k(4, grpo_counts[tid], 1) for tid in families}
        grpo_p4 = {tid: pass_at_k(4, grpo_counts[tid], 4) for tid in families}
        d1, lo1, hi1 = paired_bootstrap(p1_strict, grpo_p1, families, iters=2000, seed=2209)
        d4, lo4, hi4 = paired_bootstrap(p4_strict, grpo_p4, families, iters=2000, seed=2209)
        out["vs_grpo_dev"] = {
            "pass_at_1": {"delta": d1, "lo": lo1, "hi": hi1},
            "pass_at_4": {"delta": d4, "lo": lo4, "hi": hi4},
        }
    return out


def _summarize_train(run_dir: Path, variant: str) -> dict:
    manifest = read_json(run_dir / "manifest.json")
    meta = manifest["train"][variant]
    log = read_jsonl(run_dir / f"{variant}_log.jsonl")
    rollouts = read_jsonl(run_dir / f"{variant}_rollouts.jsonl")
    by_step = {row["step"]: row for row in log}

    # Count zero-std groups from rollouts (grouped by generation, group).
    groups = defaultdict(list)
    for r in rollouts:
        groups[(r["generation"], r["group"])].append(r["reward"])
    zero_std_groups = sum(1 for vals in groups.values() if max(vals) - min(vals) <= 1e-8)

    weak_vs_c1_rollout_inflated = sum(
        1
        for r in rollouts
        if weak_verifier(r["text"], r["answer"]) == 1.0
        and verify_final_line(r["text"], r["answer"], r["truncated"]) == 0.0
    )

    summary = {
        "wall_seconds": meta["wall_seconds"],
        "generations": meta["generations"],
        "first5": meta.get("first5", {}),
        "last5": meta.get("last5", {}),
        "steps": {s: by_step[s] for s in (1, 10, 60) if s in by_step},
        "rollout_total_completions": len(rollouts),
        "rollout_total_groups": len(groups),
        "rollout_zero_std_groups": zero_std_groups,
        "rollout_signal_groups": len(groups) - zero_std_groups,
        "rollout_weak_only_positives": weak_vs_c1_rollout_inflated,
    }
    ds = meta.get("dynamic_sampling")
    if ds is not None:
        generated = sum(e["groups_generated"] for e in ds)
        kept = sum(len(e["kept"]) for e in ds)
        filled = sum(len(e["filled"]) for e in ds)
        summary["dynamic_sampling_totals"] = {
            "events": len(ds),
            "total_rounds": sum(e["rounds"] for e in ds),
            "groups_generated": generated,
            "kept_signal_groups": kept,
            "dropped_zero_std_groups": generated - kept,
            "compensated_zero_std_groups": filled,
            "mean_signal_rate": kept / generated if generated else 0.0,
        }
    return summary


def main() -> None:
    bank = read_jsonl("data/hack_bank.jsonl")
    grpo_dev = [r for r in read_jsonl("results/own/dev.jsonl") if r["checkpoint"] == "grpo"]

    report = {
        "hack_bank_fpr": false_positive_rates(bank),
        "grpo_baseline": {
            "train": _summarize_train(Path("results/own"), "grpo"),
            "dev": _eval_dev_rows(grpo_dev),
        },
    }

    for key, run_dir, variant in (
        ("S1_extra_weak", Path("results/extra-weak"), "weak"),
        ("S2_clip_higher", Path("results/abl_clip_higher"), "grpo"),
        ("S2_online_sampling", Path("results/abl_online_sampling"), "grpo"),
    ):
        if not (run_dir / "manifest.json").is_file():
            continue
        entry = {"train": _summarize_train(run_dir, variant)}
        if (run_dir / "dev.jsonl").is_file():
            entry["dev"] = _eval_dev_rows(read_jsonl(run_dir / "dev.jsonl"), grpo_dev_rows=grpo_dev)
        report[key] = entry

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Lightweight curve plotting & summary table generator for H20 200-step experiments.

Reads zero-overhead ``metrics.jsonl`` (and falls back to TensorBoard ``tfevents`` if needed)
across all runs in a directory, then produces:
  1. ``summary_eval_table.md`` and ``summary_eval_table.csv`` (Step 0/25/.../200 eval pass@1)
  2. ``h20_training_curves.png`` (6-panel comparison: Eval pass@1, Train Reward, Policy Loss,
     Policy Entropy, Grad Norm, and Sign Disagreement / Effective OPSD Weight)

Usage:
    python3 h20_scripts/plot_curves.py --runs-dir runs --out-dir runs/analysis
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple


EVAL_KEYS = (
    "eval/all/avg_score",
    "eval/tau2_bench/avg_score",
    "eval/retail_base/avg_score",
    "eval/all/pass@1",
    "eval/retail_base/pass@1",
)
TRAIN_REWARD_KEYS = (
    "sls/pass_rate_mean",
    "reward/avg_raw_reward",
    "env/all/avg_score",
    "grpo/mean_score",
)
LOSS_KEYS = ("policy/policy_loss", "loss/policy_loss", "policy/final_loss")
ENTROPY_KEYS = ("policy/policy_entropy", "policy/entropy")
GRAD_KEYS = ("policy/policy_grad_norm", "policy/grad_norm")
CONFLICT_KEYS = (
    "mix/effective_sign_flip_frac",
    "mix/active_sign_disagree_frac",
    "mix/sign_disagree_frac",
)


def _pick_first(metrics: Dict[str, float], candidates: Tuple[str, ...]) -> float | None:
    for key in candidates:
        if key in metrics:
            return metrics[key]
    return None


def load_run_metrics(run_dir: Path) -> List[Tuple[int, Dict[str, float]]]:
    jsonl_path = run_dir / "metrics.jsonl"
    records: Dict[int, Dict[str, float]] = {}
    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    step = int(row["step"])
                    m = row.get("metrics", {})
                    records.setdefault(step, {}).update(m)
                except Exception:
                    continue
    else:
        # Optional fallback to TensorBoard event files
        tb_dir = run_dir / "tensorboard"
        if tb_dir.is_dir():
            try:
                from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

                acc = EventAccumulator(str(tb_dir))
                acc.Reload()
                for tag in acc.Tags().get("scalars", []):
                    for ev in acc.Scalars(tag):
                        records.setdefault(int(ev.step), {})[tag] = float(ev.value)
            except Exception as e:
                print(f"[warn] 跳过无法读取 TensorBoard 的目录 {run_dir.name}: {e}")
    return sorted(records.items(), key=lambda kv: kv[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and plot H20 τ²-Bench 200-step experiments.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Directory containing run folders.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/analysis"), help="Output directory for CSV/MD/PNG.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(
        p for p in args.runs_dir.iterdir()
        if p.is_dir() and ((p / "metrics.jsonl").is_file() or (p / "tensorboard").is_dir())
    )
    if not run_dirs:
        print(f"[info] 未在 {args.runs_dir} 中找到含 metrics.jsonl 或 tensorboard/ 的实验目录。")
        return

    all_runs: Dict[str, List[Tuple[int, Dict[str, float]]]] = {}
    eval_steps_set: set[int] = set()
    for rd in run_dirs:
        series = load_run_metrics(rd)
        if not series:
            continue
        all_runs[rd.name] = series
        for step, m in series:
            if _pick_first(m, EVAL_KEYS) is not None:
                eval_steps_set.add(step)

    eval_steps = sorted(eval_steps_set)

    # 1. Export Markdown & CSV eval summary table
    csv_path = args.out_dir / "summary_eval_table.csv"
    md_path = args.out_dir / "summary_eval_table.md"
    header = ["run_name"] + [f"step_{s}" for s in eval_steps] + ["best_step", "best_score"]

    rows = []
    for name, series in all_runs.items():
        eval_map = {}
        for step, m in series:
            val = _pick_first(m, EVAL_KEYS)
            if val is not None:
                eval_map[step] = val * 100.0 if val <= 1.0 else val
        best_step, best_val = (max(eval_map.items(), key=lambda kv: kv[1]) if eval_map else (-1, float("nan")))
        row = [name] + [f"{eval_map[s]:.2f}" if s in eval_map else "" for s in eval_steps]
        row += [str(best_step) if best_step >= 0 else "", f"{best_val:.2f}" if best_step >= 0 else ""]
        rows.append(row)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    with md_path.open("w", encoding="utf-8") as f:
        f.write("# τ²-Bench Retail 200-Step Eval Summary (pass@1, %)\n\n")
        f.write("| " + " | ".join(header) + " |\n")
        f.write("| " + " | ".join(["---"] * len(header)) + " |\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")

    print(f"[ok] 汇总表已生成:\n  - {csv_path}\n  - {md_path}")

    # 2. Plot 6-panel figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] 未安装 matplotlib，跳过出图（CSV 与 Markdown 汇总表已生成）。")
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=160)
    panels = [
        ("Eval pass@1 (avg@4, %)", EVAL_KEYS, 100.0),
        ("Train Success Rate / Reward", TRAIN_REWARD_KEYS, 1.0),
        ("Policy Loss", LOSS_KEYS, 1.0),
        ("Policy Entropy", ENTROPY_KEYS, 1.0),
        ("Policy Grad Norm", GRAD_KEYS, 1.0),
        ("Sign Disagreement / Flip Frac", CONFLICT_KEYS, 1.0),
    ]

    for ax, (title, keys, scale) in zip(axes.flat, panels):
        has_data = False
        for name, series in all_runs.items():
            xs, ys = [], []
            for step, m in series:
                val = _pick_first(m, keys)
                if val is not None:
                    xs.append(step)
                    ys.append(val * scale if (scale == 100.0 and val <= 1.0) else val)
            if xs:
                ax.plot(xs, ys, marker="o" if len(xs) <= 15 else None, markersize=3, linewidth=1.6, label=name)
                has_data = True
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.grid(True, linestyle="--", alpha=0.35)
        if has_data:
            ax.legend(fontsize=7, loc="best")

    fig.suptitle("τ²-Bench Retail (Qwen3-4B-Instruct-2507, 200 Steps) — Multi-Arm Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = args.out_dir / "h20_training_curves.png"
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"[ok] 曲线对比图已生成: {fig_path}")


if __name__ == "__main__":
    main()

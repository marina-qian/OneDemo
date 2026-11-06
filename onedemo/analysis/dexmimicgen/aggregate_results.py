"""Aggregate completed DexMimicGen Option-PPO training summaries."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def aggregate(root):
    groups = {}
    for path in Path(root).glob("*/training_summary.json"):
        result = json.loads(path.read_text())
        if not result.get("completed"):
            continue
        args = result["args"]
        evaluations = [row["eval_success"] for row in result["history"] if row["eval_success"] is not None]
        if not evaluations:
            continue
        task = Path(args["config"]).stem
        seed = args["seed"]
        members = groups.setdefault(task, {})
        if seed in members:
            raise ValueError(f"duplicate completed run for {task} seed {seed}")
        members[seed] = {"seed": seed, "best": max(evaluations), "last": evaluations[-1], "run": str(path.parent)}
    rows = []
    for task, members in sorted(groups.items()):
        runs = list(members.values())
        rows.append({"task": task, "runs": len(runs), "seeds": sorted(members),
                     "best_mean": statistics.mean(run["best"] for run in runs),
                     "last_mean": statistics.mean(run["last"] for run in runs),
                     "best_std": statistics.stdev(run["best"] for run in runs) if len(runs) > 1 else 0.0,
                     "members": runs})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default="runs/dexmimicgen_option_ppo")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    rows = aggregate(args.runs_root)
    if not rows:
        parser.error("no completed training summaries with evaluation results found")
    output = Path(args.output_dir or str(Path(args.runs_root) / "results"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("task", "runs", "seeds", "best_mean", "best_std", "last_mean"))
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
    print(output)


if __name__ == "__main__":
    main()

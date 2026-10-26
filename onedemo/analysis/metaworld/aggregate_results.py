#!/usr/bin/env python3
"""Aggregate five-seed Meta-World results into a table and learning curve."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil

import numpy as np


RUN_TEMPLATE = "metaworld_{task}_v3_disjoint_option_ppo_200k_s{seed}"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN_ROOT = ROOT / "runs/metaworld_15tasks_option_ppo_200k_u16_least_motion"
DEFAULT_BASELINE = ROOT / "data/metaworld/baselines/modem_v2_3seeds/completed_tasks_3seeds.csv"
DEFAULT_CONFIG_DIR = ROOT / "train_configs/metaworld"


def load_task_configs(config_dir):
    """Read the task roster and evaluation schedules from training configs."""
    tasks = []
    for path in sorted(config_dir.glob("*.json")):
        config = json.loads(path.read_text())
        env_name = config["env_name"]
        training = config["training"]
        num_updates = training["num_updates"]
        eval_every = training.get("eval_every", 1)
        if type(num_updates) is not int or num_updates < 1:
            raise ValueError("{} needs a positive integer training.num_updates".format(path))
        if type(eval_every) is not int or eval_every < 1:
            raise ValueError("{} needs a positive integer training.eval_every".format(path))
        if not training.get("eval_at_start", True) or not training.get("eval_zero_residual_baselines", False):
            raise ValueError("{} needs initial and zero-residual evaluations for result tables".format(path))
        expected_updates = sorted({0, num_updates, *range(eval_every, num_updates + 1, eval_every)})
        tasks.append({
            "task_key": env_name.removesuffix("-v3").replace("-", "_"),
            "env_name": env_name,
            "config_path": str(path.resolve()),
            "expected_updates": expected_updates,
        })
    if not tasks:
        raise ValueError("no task configs found in {}".format(config_dir))
    if len({task["task_key"] for task in tasks}) != len(tasks):
        raise ValueError("duplicate environment names in {}".format(config_dir))
    return sorted(tasks, key=lambda task: task["task_key"])


def mean_ci95(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    half_width = (
        float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
        if len(values) > 1
        else 0.0
    )
    return mean, half_width


def curve_mean_ci(curves):
    curves = np.asarray(curves, dtype=np.float64)
    mean = curves.mean(axis=0)
    sem = (
        curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
        if len(curves) > 1 else np.zeros_like(mean)
    )
    return mean, np.clip(mean - 1.96 * sem, 0.0, 1.0), np.clip(mean + 1.96 * sem, 0.0, 1.0)


def baseline_for_tasks(report, task_keys):
    """Average only matching tasks within each baseline seed, then across seeds."""
    curves = report["task_seed_curves"]
    seed_curves = [
        np.mean([curves[task.replace("_", "-")][str(seed)] for task in task_keys], axis=0)
        for seed in report["seeds"]
    ]
    return curve_mean_ci(seed_curves)


def load_run(run_root, task_key, seed, expected_updates, run_template):
    run_dir = run_root / run_template.format(task=task_key, seed=seed)
    summary_path = run_dir / "training_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("missing completed run summary: {}".format(summary_path))
    summary = json.loads(summary_path.read_text())
    evaluations = summary.get("evaluations", [])
    if not evaluations:
        raise ValueError("run has no evaluations: {}".format(summary_path))
    updates = [int(row["update"]) for row in evaluations]
    if updates != expected_updates:
        raise ValueError(
            "{} has evaluation updates {}, expected {}".format(
                run_dir.name, updates, expected_updates
            )
        )
    interactions = np.asarray(
        [float(row["global_step"]) for row in evaluations], dtype=np.float64
    )
    successes = np.asarray(
        [float(row["success"]) for row in evaluations], dtype=np.float64
    )
    if np.any(np.diff(interactions) <= 0.0):
        if not (interactions[0] == 0.0 and np.all(np.diff(interactions[1:]) > 0.0)):
            raise ValueError("{} has non-increasing global steps".format(run_dir.name))

    zero_residual = {
        int(row["update"]): row
        for row in summary.get("zero_residual_evaluations", [])
    }
    if sorted(zero_residual) != expected_updates:
        raise ValueError(
            "{} has mismatched zero-residual evaluations".format(run_dir.name)
        )
    best_success = float(successes.max())
    best_index = int(np.flatnonzero(successes == best_success)[0])
    best_update = updates[best_index]
    return {
        "task_key": task_key,
        "seed": int(seed),
        "run_dir": str(run_dir),
        "updates": updates,
        "interactions": interactions,
        "successes": successes,
        "naive_success": float(zero_residual[0]["success"]),
        "learned_zero_residual_success": float(
            zero_residual[best_update]["success"]
        ),
        "best_success": best_success,
        "best_update": best_update,
        "interactions_to_best": float(interactions[best_index]),
        "final_success": float(successes[-1]),
        "final_interactions": float(interactions[-1]),
    }


def metric_summary(runs, key):
    mean, ci95 = mean_ci95([run[key] for run in runs])
    return {"mean": mean, "ci95": ci95}


def format_percent(metric):
    return "{:.1f} ± {:.1f}%".format(
        100.0 * metric["mean"], 100.0 * metric["ci95"]
    )


def format_interactions(metric):
    return "{:,.0f} ± {:,.0f}".format(metric["mean"], metric["ci95"])


def write_task_table(rows, output_prefix):
    markdown_path = output_prefix.parent / (output_prefix.name + "_task_table.md")
    csv_path = output_prefix.parent / (output_prefix.name + "_task_table.csv")
    header = (
        "Values are mean ± 95% CI across seeds.\n\n"
        "| Task | Naive replay | Learned segmentation, zero residual | "
        "Best eval success | Final eval success | Interactions to best | "
        "Final interactions |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = [header]
    for row in rows:
        lines.append(
            "| {label} | {naive} | {learned} | {best} | {final} | "
            "{to_best} | {final_steps} |\n".format(
                label=row["label"],
                naive=format_percent(row["naive_success"]),
                learned=format_percent(row["learned_zero_residual_success"]),
                best=format_percent(row["best_success"]),
                final=format_percent(row["final_success"]),
                to_best=format_interactions(row["interactions_to_best"]),
                final_steps=format_interactions(row["final_interactions"]),
            )
        )
    markdown = "".join(lines)
    markdown_path.write_text(markdown)
    print(markdown, end="")

    metric_keys = (
        "naive_success",
        "learned_zero_residual_success",
        "best_success",
        "final_success",
        "interactions_to_best",
        "final_interactions",
    )
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["task_key", "task"]
            + [value for key in metric_keys for value in (key + "_mean", key + "_ci95")]
        )
        for row in rows:
            writer.writerow(
                [row["task_key"], row["label"]]
                + [value for key in metric_keys for value in (row[key]["mean"], row[key]["ci95"])]
            )
    return markdown_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument(
        "--compare-baseline", action="store_true",
        help="include the saved three-seed MoDem reports and generate per-task comparison plots",
    )
    parser.add_argument(
        "--config-dir", default=str(DEFAULT_CONFIG_DIR),
        help="training config directory defining the tasks and expected evaluation updates",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--run-template", default=RUN_TEMPLATE)
    parser.add_argument("--tasks", nargs="+", help="task keys or environment names, e.g. pick-place-v3")
    parser.add_argument("--exclude-task", action="append", default=[])
    parser.add_argument("--max-interactions", type=float)
    parser.add_argument("--grid-points", type=int, default=201)
    parser.add_argument("--baseline-csv")
    parser.add_argument(
        "--method-label",
        default="OneDemo (ours; Meta-World v3)",
        help="method name shown in the figure legend (seed count is appended)",
    )
    parser.add_argument(
        "--baseline-label",
        default="MoDem (reproduction; Meta-World v2)",
    )
    parser.add_argument(
        "--baseline-seeds",
        type=int,
        help="baseline seed count shown in the legend",
    )
    parser.add_argument(
        "--title",
        help="optional figure title (single-task plots use the task name by default)",
    )
    parser.add_argument(
        "--per-task-plots",
        action="store_true",
        help=(
            "also write one OneDemo-vs-baseline learning-curve figure per task; "
            "requires --baseline-csv and its matching JSON report"
        ),
    )
    parser.add_argument(
        "--baseline-json",
        help=(
            "baseline report containing task_seed_curves (default: --baseline-csv "
            "with a .json suffix)"
        ),
    )
    parser.add_argument(
        "--output-prefix",
        help="defaults to <run-root>/results/aggregate, or comparison_<N>v<M> with --compare-baseline",
    )
    args = parser.parse_args()

    run_root = Path(args.run_root).expanduser().resolve()
    if args.compare_baseline:
        args.baseline_csv = args.baseline_csv or str(DEFAULT_BASELINE)
        if args.baseline_seeds is None:
            args.baseline_seeds = 3
        args.per_task_plots = True
    if args.output_prefix is None:
        name = (
            "comparison_{}v{}".format(len(args.seeds), args.baseline_seeds)
            if args.compare_baseline else "aggregate"
        )
        args.output_prefix = str(run_root / "results" / name)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique seed IDs")
    if args.grid_points < 2:
        parser.error("--grid-points must be at least 2")
    if args.baseline_csv and not Path(args.baseline_csv).expanduser().is_file():
        parser.error("baseline CSV not found: {}".format(args.baseline_csv))
    config_dir = Path(args.config_dir).expanduser().resolve()
    configured_tasks = load_task_configs(config_dir)
    excluded = set(args.exclude_task)
    selected_tasks = (
        {name.removesuffix("-v3").replace("-", "_") for name in args.tasks}
        if args.tasks else {row["task_key"] for row in configured_tasks}
    )
    unknown = selected_tasks - {row["task_key"] for row in configured_tasks}
    if unknown:
        parser.error("unknown tasks: {}".format(", ".join(sorted(unknown))))
    task_rows = [
        row for row in configured_tasks
        if row["task_key"] in selected_tasks and row["task_key"] not in excluded
    ]
    if not task_rows:
        raise ValueError("no tasks remain after exclusions")

    runs_by_task = {}
    all_runs = []
    table_rows = []
    for task in task_rows:
        task_key = task["task_key"]
        runs = [
            load_run(
                run_root,
                task_key,
                seed,
                task["expected_updates"],
                args.run_template,
            )
            for seed in args.seeds
        ]
        runs_by_task[task_key] = runs
        all_runs.extend(runs)
        table_rows.append(
            {
                "task_key": task_key,
                "label": task_key.replace("_", " ").title(),
                "naive_success": metric_summary(runs, "naive_success"),
                "learned_zero_residual_success": metric_summary(
                    runs, "learned_zero_residual_success"
                ),
                "best_success": metric_summary(runs, "best_success"),
                "final_success": metric_summary(runs, "final_success"),
                "interactions_to_best": metric_summary(
                    runs, "interactions_to_best"
                ),
                "final_interactions": metric_summary(runs, "final_interactions"),
            }
        )

    common_max = (
        float(args.max_interactions)
        if args.max_interactions is not None
        else min(run["final_interactions"] for run in all_runs)
    )
    if common_max <= 0.0:
        raise ValueError("maximum interaction count must be positive")
    interaction_grid = np.linspace(0.0, common_max, int(args.grid_points))
    task_seed_curves = {}
    for task_key, runs in runs_by_task.items():
        task_seed_curves[task_key] = {
            run["seed"]: np.interp(
                interaction_grid, run["interactions"], run["successes"]
            )
            for run in runs
        }
    task_mean_curves = {
        task_key: np.mean([curves[seed] for seed in args.seeds], axis=0)
        for task_key, curves in task_seed_curves.items()
    }
    seed_mean_curves = np.asarray(
        [
            np.mean(
                [task_seed_curves[row["task_key"]][seed] for row in task_rows],
                axis=0,
            )
            for seed in args.seeds
        ],
        dtype=np.float64,
    )
    mean = seed_mean_curves.mean(axis=0)
    sem = (
        seed_mean_curves.std(axis=0, ddof=1) / np.sqrt(len(args.seeds))
        if len(args.seeds) > 1
        else np.zeros_like(mean)
    )
    lower = np.clip(mean - 1.96 * sem, 0.0, 1.0)
    upper = np.clip(mean + 1.96 * sem, 0.0, 1.0)

    output_prefix = Path(args.output_prefix).expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    per_task_dir = output_prefix.parent / (output_prefix.name + "_per_task")
    if args.per_task_plots:
        if not args.baseline_csv:
            raise ValueError("--per-task-plots requires --baseline-csv")
        per_task_dir.mkdir(parents=True, exist_ok=True)
    table_markdown, table_csv = write_task_table(table_rows, output_prefix)

    curve_csv = output_prefix.with_suffix(".csv")
    with curve_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["environment_interactions", "mean_success", "ci95_lower", "ci95_upper"]
        )
        writer.writerows(zip(interaction_grid, mean, lower, upper))

    report = {
        "schema_version": 1,
        "run_root": str(run_root),
        "task_config_directory": str(config_dir),
        "task_configs": {row["task_key"]: row["config_path"] for row in task_rows},
        "tasks": [row["task_key"] for row in task_rows],
        "seeds": args.seeds,
        "table_ci": "normal_1.96_sem_across_seeds",
        "curve_ci": "normal_1.96_sem_across_seed_level_task_means",
        "curve_common_max_interactions": common_max,
        "baseline_csv": (
            str(Path(args.baseline_csv).expanduser().resolve())
            if args.baseline_csv
            else None
        ),
        "baseline_label": args.baseline_label if args.baseline_csv else None,
        "baseline_seeds": args.baseline_seeds if args.baseline_csv else None,
        "method_label": args.method_label,
        "environment_interactions": interaction_grid.tolist(),
        "mean_success": mean.tolist(),
        "ci95_lower": lower.tolist(),
        "ci95_upper": upper.tolist(),
        "task_mean_curves": {
            key: value.tolist() for key, value in task_mean_curves.items()
        },
        "seed_mean_curves": {
            str(seed): value.tolist()
            for seed, value in zip(args.seeds, seed_mean_curves)
        },
        "task_table": table_rows,
        "outputs": {
            "task_table_markdown": str(table_markdown),
            "task_table_csv": str(table_csv),
            "curve_csv": str(curve_csv),
            "per_task_directory": (
                str(per_task_dir) if args.per_task_plots else None
            ),
        },
    }
    output_prefix.with_suffix(".json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.5,
            "axes.labelsize": 12,
            "axes.titlesize": 9,
            "axes.linewidth": 0.8,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    option_color = "#0072B2"
    baseline_color = "#D55E00"
    figure, axis = plt.subplots(figsize=(7.0, 3.45), constrained_layout=True)
    axis.fill_between(
        interaction_grid,
        lower,
        upper,
        color=option_color,
        alpha=0.16,
        linewidth=0,
        zorder=1,
    )
    axis.plot(
        interaction_grid,
        mean,
        color=option_color,
        linewidth=2.2,
        label="{} (n={})".format(args.method_label, len(args.seeds)),
        zorder=3,
    )
    baseline_x = None
    if args.baseline_csv:
        baseline_path = Path(args.baseline_csv).expanduser().resolve()
        with baseline_path.open(newline="") as handle:
            baseline_rows = list(csv.DictReader(handle))
        baseline_x = np.asarray(
            [float(row["environment_interactions"]) for row in baseline_rows]
        )
        baseline_mean = np.asarray(
            [float(row["mean_success"]) for row in baseline_rows]
        )
        baseline_lower = np.asarray(
            [float(row["ci95_lower"]) for row in baseline_rows]
        )
        baseline_upper = np.asarray(
            [float(row["ci95_upper"]) for row in baseline_rows]
        )
        if len(task_rows) != len(configured_tasks) or config_dir != DEFAULT_CONFIG_DIR:
            baseline_json = (
                Path(args.baseline_json).expanduser().resolve()
                if args.baseline_json else baseline_path.with_suffix(".json")
            )
            baseline_report = json.loads(baseline_json.read_text())
            baseline_x = np.asarray(baseline_report["environment_interactions"], dtype=np.float64)
            baseline_mean, baseline_lower, baseline_upper = baseline_for_tasks(
                baseline_report, [row["task_key"] for row in task_rows],
            )
        axis.fill_between(
            baseline_x,
            baseline_lower,
            baseline_upper,
            color=baseline_color,
            alpha=0.14,
            linewidth=0,
            zorder=1,
        )
        axis.plot(
            baseline_x,
            baseline_mean,
            color=baseline_color,
            linewidth=2.0,
            linestyle="--",
            dashes=(4.5, 2.2),
            label=(
                "{} (n={})".format(args.baseline_label, args.baseline_seeds)
                if args.baseline_seeds is not None
                else args.baseline_label
            ),
            zorder=3,
        )

    tick_step = 25_000.0
    display_max = np.ceil(common_max / tick_step) * tick_step
    if baseline_x is not None:
        display_max = min(
            display_max, np.ceil(float(baseline_x.max()) / tick_step) * tick_step
        )
    axis.set(
        xlabel="Environment steps",
        ylabel="Success rate" if len(task_rows) == 1 else "Mean success rate",
        xlim=(0.0, display_max),
        ylim=(0.0, 1.0),
    )
    legend_title = "{}-task mean ± 95% CI".format(len(task_rows))
    if args.title:
        legend_title = "{} · mean ± 95% CI".format(args.title)
    elif len(task_rows) == 1:
        legend_title = "{} · mean ± 95% CI".format(
            task_rows[0]["task_key"].replace("_", " ").title()
        )
    axis.xaxis.set_major_locator(MultipleLocator(2.0 * tick_step))
    axis.xaxis.set_minor_locator(MultipleLocator(tick_step))
    axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "0" if value == 0 else "{:g}k".format(value / 1000.0))
    )
    axis.yaxis.set_major_locator(MultipleLocator(0.2))
    axis.grid(True, which="major", color="#D6D6D6", linewidth=0.6, alpha=0.75)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(direction="out", length=3.5, width=0.8)
    axis.tick_params(axis="x", which="minor", length=2.0, width=0.6)
    legend = axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        title=legend_title,
        title_fontsize=11,
        frameon=False,
        borderaxespad=0.0,
        columnspacing=1.8,
        handlelength=2.8,
    )
    if args.title or len(task_rows) == 1:
        legend.get_title().set_fontweight("semibold")
    figure.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    if args.per_task_plots:
        baseline_json_path = (
            Path(args.baseline_json).expanduser().resolve()
            if args.baseline_json
            else Path(args.baseline_csv).expanduser().resolve().with_suffix(".json")
        )
        if not baseline_json_path.is_file():
            raise FileNotFoundError(
                "missing baseline per-task report: {}".format(baseline_json_path)
            )
        baseline_report = json.loads(baseline_json_path.read_text())
        baseline_task_curves = baseline_report.get("task_seed_curves", {})
        baseline_task_x = np.asarray(
            baseline_report["environment_interactions"], dtype=np.float64
        )
        baseline_seed_ids = [str(seed) for seed in baseline_report["seeds"]]

        per_task_plot_data = []
        for task in task_rows:
            task_key = task["task_key"]
            task_label = task_key.replace("_", " ").title()
            baseline_task_key = task_key.replace("_", "-")
            if baseline_task_key not in baseline_task_curves:
                raise KeyError(
                    "baseline report lacks task_seed_curves for {}".format(
                        baseline_task_key
                    )
                )

            ours_mean, ours_lower, ours_upper = curve_mean_ci(
                [
                    task_seed_curves[task_key][seed]
                    for seed in args.seeds
                ]
            )
            task_baseline_curves = baseline_task_curves[baseline_task_key]
            baseline_task_mean, baseline_task_lower, baseline_task_upper = (
                curve_mean_ci(
                    [task_baseline_curves[seed] for seed in baseline_seed_ids]
                )
            )
            per_task_plot_data.append(
                {
                    "task_key": task_key,
                    "task_label": task_label,
                    "ours_mean": ours_mean,
                    "ours_lower": ours_lower,
                    "ours_upper": ours_upper,
                    "baseline_mean": baseline_task_mean,
                    "baseline_lower": baseline_task_lower,
                    "baseline_upper": baseline_task_upper,
                }
            )

            task_figure, task_axis = plt.subplots(
                figsize=(7.0, 3.45), constrained_layout=True
            )
            task_axis.fill_between(
                interaction_grid,
                ours_lower,
                ours_upper,
                color=option_color,
                alpha=0.16,
                linewidth=0,
                zorder=1,
            )
            task_axis.plot(
                interaction_grid,
                ours_mean,
                color=option_color,
                linewidth=2.2,
                label="{} (n={})".format(args.method_label, len(args.seeds)),
                zorder=3,
            )
            task_axis.fill_between(
                baseline_task_x,
                baseline_task_lower,
                baseline_task_upper,
                color=baseline_color,
                alpha=0.14,
                linewidth=0,
                zorder=1,
            )
            task_axis.plot(
                baseline_task_x,
                baseline_task_mean,
                color=baseline_color,
                linewidth=2.0,
                linestyle="--",
                dashes=(4.5, 2.2),
                label="{} (n={})".format(
                    args.baseline_label, len(baseline_seed_ids)
                ),
                zorder=3,
            )
            task_axis.set(
                xlabel="Environment steps",
                ylabel="Success rate",
                xlim=(0.0, display_max),
                ylim=(0.0, 1.0),
            )
            task_axis.xaxis.set_major_locator(MultipleLocator(2.0 * tick_step))
            task_axis.xaxis.set_minor_locator(MultipleLocator(tick_step))
            task_axis.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda value, _: (
                        "0" if value == 0 else "{:g}k".format(value / 1000.0)
                    )
                )
            )
            task_axis.yaxis.set_major_locator(MultipleLocator(0.2))
            task_axis.grid(
                True,
                which="major",
                color="#D6D6D6",
                linewidth=0.6,
                alpha=0.75,
            )
            task_axis.set_axisbelow(True)
            task_axis.spines["top"].set_visible(False)
            task_axis.spines["right"].set_visible(False)
            task_axis.tick_params(direction="out", length=3.5, width=0.8)
            task_axis.tick_params(axis="x", which="minor", length=2.0, width=0.6)
            task_legend = task_axis.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=2,
                title="{} · mean ± 95% CI".format(task_label),
                title_fontsize=11,
                frameon=False,
                borderaxespad=0.0,
                columnspacing=1.8,
                handlelength=2.8,
            )
            task_legend.get_title().set_fontweight("semibold")
            task_output = per_task_dir / task_key
            task_figure.savefig(
                task_output.with_suffix(".png"), dpi=300, bbox_inches="tight"
            )
            task_figure.savefig(
                task_output.with_suffix(".pdf"), bbox_inches="tight"
            )
            plt.close(task_figure)

        if len(per_task_plot_data) == 1:
            # Reuse the single-task layout, whose labels and legend fit one panel.
            task_output = per_task_dir / per_task_plot_data[0]["task_key"]
            grid_output = output_prefix.parent / (output_prefix.name + "_per_task_grid")
            for suffix in (".png", ".pdf"):
                shutil.copyfile(task_output.with_suffix(suffix), grid_output.with_suffix(suffix))
            return

        columns = min(5, len(per_task_plot_data))
        rows = int(np.ceil(len(per_task_plot_data) / columns))
        grid_figure, grid_axes = plt.subplots(
            rows,
            columns,
            figsize=(16.0, 8.5) if len(per_task_plot_data) == 15 else (16.0, 3.0 * rows + 2.0),
            sharex=True,
            sharey=True,
        )
        legend_handles = None
        legend_labels = None
        axes = np.asarray(grid_axes).reshape(-1)
        for axis in axes[len(per_task_plot_data):]:
            axis.set_visible(False)
        for axis, task_data in zip(axes, per_task_plot_data):
            axis.fill_between(
                interaction_grid,
                task_data["ours_lower"],
                task_data["ours_upper"],
                color=option_color,
                alpha=0.16,
                linewidth=0,
                zorder=1,
            )
            axis.plot(
                interaction_grid,
                task_data["ours_mean"],
                color=option_color,
                linewidth=2.0,
                label="{} (n={})".format(args.method_label, len(args.seeds)),
                zorder=3,
            )
            axis.fill_between(
                baseline_task_x,
                task_data["baseline_lower"],
                task_data["baseline_upper"],
                color=baseline_color,
                alpha=0.14,
                linewidth=0,
                zorder=1,
            )
            axis.plot(
                baseline_task_x,
                task_data["baseline_mean"],
                color=baseline_color,
                linewidth=1.8,
                linestyle="--",
                dashes=(4.5, 2.2),
                label="{} (n={})".format(
                    args.baseline_label, len(baseline_seed_ids)
                ),
                zorder=3,
            )
            axis.set_title(task_data["task_label"], fontsize=16.0, fontweight="normal")
            axis.set_xlim(0.0, display_max)
            axis.set_ylim(0.0, 1.0)
            axis.xaxis.set_major_locator(MultipleLocator(50_000.0))
            axis.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda value, _: (
                        "0" if value == 0 else "{:g}k".format(value / 1000.0)
                    )
                )
            )
            axis.yaxis.set_major_locator(MultipleLocator(0.2))
            axis.grid(
                True,
                which="major",
                color="#D6D6D6",
                linewidth=0.6,
                alpha=0.75,
            )
            axis.set_axisbelow(True)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.tick_params(direction="out", length=3.5, width=0.8, labelsize=13.0)
            if legend_handles is None:
                legend_handles, legend_labels = axis.get_legend_handles_labels()

        grid_figure.supxlabel("Environment steps", fontsize=17, fontweight="semibold", y=0.080)
        grid_figure.supylabel("Success rate", fontsize=17, fontweight="semibold", x=0.020)
        grid_figure.legend(
            legend_handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.012),
            ncol=2,
            frameon=False,
            fontsize=19,
            columnspacing=2.0,
            handlelength=3.2,
        )
        grid_figure.subplots_adjust(
            left=0.065,
            right=0.99,
            top=0.96,
            bottom=0.18,
            wspace=0.10,
            hspace=0.27,
        )
        grid_output = output_prefix.parent / (output_prefix.name + "_per_task_grid")
        grid_figure.savefig(
            grid_output.with_suffix(".png"), dpi=300, bbox_inches="tight"
        )
        grid_figure.savefig(grid_output.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(grid_figure)


if __name__ == "__main__":
    main()

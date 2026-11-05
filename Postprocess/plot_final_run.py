'''
Generates the comparison plots for the models run by the final pipeline.

It discovers whatever exists under Postprocess/final_run_out/ instead of assuming a
fixed set of models and strategies, because the output layout carries several axes now:
validation mode, model, threshold strategy, sample-weight setting, and -- for
context-limited models such as TabICL -- the context fraction. A run that only covers
part of that space still plots.

One figure per metric per threshold strategy, one line per model, so that models are
compared against each other and against the baseline of accepting everyone.

The graphics are written to Postprocess/final_run_graphics/.
'''

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_ROOT = Path("Postprocess/final_run_out")
FIG_ROOT = Path("Postprocess/final_run_graphics")

# metric key -> (baseline key or None, y-axis label)
METRICS = {
    "model_monthly_profits":        ("baseline_monthly_profits",        "Monthly profit"),
    "model_cumulative_profits":     ("baseline_cumulative_profits",     "Cumulative profit"),
    "model_profitability_values":   ("baseline_profitability_values",   "Profitability"),
    "model_sim_monthly_profits":    ("baseline_sim_monthly_profits",    "Simulated monthly profit"),
    "model_sim_cumulative_profits": ("baseline_sim_cumulative_profits", "Simulated cumulative profit"),
    "acceptance_rate_values":       (None,                              "Acceptance rate"),
    "ROC_AUC_values":               (None,                              "ROC AUC"),
    "thresholds":                   (None,                              "Threshold"),
}

STRATEGY_LABELS = {
    "ts0": "Profit maximization",
    "ts1": "Profitability maximization",
    "ts2": "Betas profit method",
    "ts3": "FPR equals FNR method",
    "ts4": "Betas profitability method",
}


def _compact(part: str) -> str:
    """`ctx25000` -> `25k`, para a legenda caber sem disputar espaço com a curva."""
    if part.startswith("ctx") and part[3:].isdigit():
        size = int(part[3:])
        return f"{size // 1000}k" if size % 1000 == 0 else part[3:]
    return part


def discover(
    mode: str, sw: str, exclude: tuple[str, ...] = ()
) -> dict[str, list[tuple[str, dict]]]:
    """
    Walk the output tree and group runs by threshold strategy.

    Args:
        exclude: substrings matched against the run label; a hit drops the run. Serve
            para tirar do gráfico uma configuração que existe em disco mas não entra na
            comparação — sem apagar o resultado, que custou horas para produzir.

    Returns:
        {strategy_dir: [(label, output_dict), ...]} where label names the model, plus
        the context fraction when the directory carries one.
    """
    runs: dict[str, list[tuple[str, dict]]] = {}
    root = OUT_ROOT / mode
    if not root.is_dir():
        raise FileNotFoundError(
            f"No results under {root}. Run Pipelines/pipe_sa_clf.py first."
        )

    for path in sorted(root.glob("*/*/*/**/*_output.json")):
        parts = path.relative_to(root).parts
        model, strategy, sw_dir = parts[0], parts[1], parts[2]
        if sw_dir != sw:
            continue
        # Context-limited models add one more level, e.g. .../with_sw/n50/
        extra = parts[3:-1]
        label = f"{model} ({'/'.join(map(_compact, extra))})" if extra else model
        if any(pattern in label for pattern in exclude):
            continue
        with open(path) as file:
            runs.setdefault(strategy, []).append((label, json.load(file)))
    return runs


def plot(mode: str, sw: str, exclude: tuple[str, ...] = ()) -> None:
    runs = discover(mode, sw, exclude)
    if not runs:
        raise FileNotFoundError(f"No runs matched mode={mode}, sample weights={sw}.")

    out_dir = FIG_ROOT / mode / sw
    os.makedirs(out_dir, exist_ok=True)
    written = 0

    for strategy, entries in sorted(runs.items()):
        strategy_name = STRATEGY_LABELS.get(strategy, strategy)
        for metric, (baseline_key, y_label) in METRICS.items():
            present = [(lbl, d) for lbl, d in entries if metric in d]
            if not present:
                continue

            fig, ax = plt.subplots(figsize=(10, 6))
            for label, data in sorted(present):
                ax.plot(data[metric], label=label, marker="o", markersize=3)

            # The baseline -- accepting every applicant -- does not depend on the model
            if baseline_key and baseline_key in present[0][1]:
                ax.plot(present[0][1][baseline_key], label="Baseline (accept all)",
                        linestyle="--", color="black")

            ax.set_xlabel("Iteration (months)")
            ax.set_ylabel(y_label)
            ax.set_title(f"{y_label} by model — {strategy_name} ({mode}, {sw})")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / f"{strategy}_{metric}.png", dpi=150)
            plt.close(fig)
            written += 1

    models = sorted({lbl for entries in runs.values() for lbl, _ in entries})
    print(f"{written} figures written to {out_dir}")
    print(f"strategies: {', '.join(sorted(runs))}")
    print(f"models: {', '.join(models)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the final run results")
    parser.add_argument("--mode", default="OOT", choices=["OOT", "OOS"])
    parser.add_argument("--sw", default="with_sw", choices=["with_sw", "no_sw"])
    parser.add_argument(
        "--exclude", nargs="*", default=[], metavar="PADRAO",
        help="drop runs whose label contains any of these substrings, "
             "e.g. --exclude 'TabICL (10k)' 'TabPFN-v3 (10k)'",
    )
    args = parser.parse_args()
    plot(args.mode, args.sw, tuple(args.exclude))

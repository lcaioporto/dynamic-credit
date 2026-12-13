import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def plot_comparison_dashboard(model1, model2, strategy='ts2', mode='OOT', output_dir=None, root_dir=None):
    """
    Plots a 2x2 comparison dashboard comparing model1 and model2 across:
    1. Simulated Monthly Profit
    2. Simulated ROI (%)
    3. ROC AUC Over Time
    4. Acceptance Rate Over Time
    Both With SW and Without SW variants are included for each model.
    """
    if root_dir is None:
        if os.path.exists("Postprocess/final_run_out"):
            root_dir = "."
        elif os.path.exists("final_run_out"):
            root_dir = ".."
        else:
            root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    # Construct paths for both models
    base_dir_m1 = os.path.join(root_dir, f"Postprocess/final_run_out/{mode}/{model1}/{strategy}")
    base_dir_m2 = os.path.join(root_dir, f"Postprocess/final_run_out/{mode}/{model2}/{strategy}")

    json_m1_w = os.path.join(base_dir_m1, "with_sw", f"{model1}_output.json")
    json_m1_no = os.path.join(base_dir_m1, "no_sw", f"{model1}_output.json")
    json_m2_w = os.path.join(base_dir_m2, "with_sw", f"{model2}_output.json")
    json_m2_no = os.path.join(base_dir_m2, "no_sw", f"{model2}_output.json")

    # Validate that all required JSON files exist
    missing = []
    for p, desc in [
        (json_m1_w, f"{model1} with_sw"),
        (json_m1_no, f"{model1} no_sw"),
        (json_m2_w, f"{model2} with_sw"),
        (json_m2_no, f"{model2} no_sw")
    ]:
        if not os.path.exists(p):
            missing.append(f"{desc} ({p})")

    if missing:
        print(f"Error: Missing output JSON file(s) for comparison {model1} vs {model2}:")
        for m in missing:
            print(f"  - {m}")
        return None

    data_m1_w = load_json(json_m1_w)
    data_m1_no = load_json(json_m1_no)
    data_m2_w = load_json(json_m2_w)
    data_m2_no = load_json(json_m2_no)

    # Reconstruct title info following the pattern in plot_dashboard_sw.py
    strategy_name_raw = data_m1_w.get('strategy_name', 'unknown')
    strategy_val = data_m1_w.get('strategy_value', 0)

    strat_desc = strategy
    if strategy_name_raw == 'economic':
        s_map = {
            0: "Profit maximization",
            1: "Profitability maximization",
            2: "Betas method to maximize profit",
            3: "FPR=FNR method",
            4: "Betas method to maximize profitability"
        }
        strat_desc = s_map.get(strategy_val, f"Economic {strategy_val}")
    elif strategy_name_raw == 'top_x':
        strat_desc = f"Top {int(strategy_val * 100)}%"

    # X-axis iterations
    iterations = data_m1_w.get('x_axis', list(range(len(data_m1_w['ROC_AUC_values']))))

    # Create figure (2x2 grid matching the pattern, omitting the bottom 2 graphics)
    fig, axs = plt.subplots(2, 2, figsize=(22, 16))

    # Global Title
    fig.suptitle(
        f"Evaluation Dashboard: {model1} vs {model2}\n"
        f"Strategy: {strat_desc}",
        fontsize=22, fontweight='bold', y=0.98
    )

    # Line style configuration for clear visual distinction:
    # Model 1 uses Blue tones; Model 2 uses Orange/Red tones.
    # Without SW uses dashed lines (--); With SW uses solid lines (-).
    series_configs = [
        {
            'label': f"{model1} (Without SW)",
            'data': data_m1_no,
            'color': '#1f77b4',  # Steel blue
            'marker': 'o',
            'linestyle': '--',
            'linewidth': 2
        },
        {
            'label': f"{model1} (With SW)",
            'data': data_m1_w,
            'color': '#08306b',  # Deep navy
            'marker': 's',
            'linestyle': '-',
            'linewidth': 2
        },
        {
            'label': f"{model2} (Without SW)",
            'data': data_m2_no,
            'color': '#ff7f0e',  # Bright orange
            'marker': '^',
            'linestyle': '--',
            'linewidth': 2
        },
        {
            'label': f"{model2} (With SW)",
            'data': data_m2_w,
            'color': '#b30000',  # Crimson red
            'marker': 'D',
            'linestyle': '-',
            'linewidth': 2
        }
    ]

    # 1. Simulated Monthly Profit (Top-Left)
    ax1 = axs[0, 0]
    ax1.set_title("Simulated Monthly Profit", fontsize=14, fontweight='semibold')
    for cfg in series_configs:
        ax1.plot(
            iterations,
            cfg['data']['model_sim_monthly_profits'],
            label=cfg['label'],
            color=cfg['color'],
            marker=cfg['marker'],
            linestyle=cfg['linestyle'],
            linewidth=cfg['linewidth']
        )
    ax1.set_ylabel("Simulated Monthly Profit ($)", fontsize=12)
    ax1.set_xlabel("Iteration (Months)", fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='best', fontsize=11, framealpha=0.9)

    # 2. Simulated ROI (%) (Top-Right)
    ax2 = axs[0, 1]
    ax2.set_title("Simulated ROI (%)", fontsize=14, fontweight='semibold')
    for cfg in series_configs:
        roi_vals = [x * 100 for x in cfg['data']['model_sim_profitability_values']]
        ax2.plot(
            iterations,
            roi_vals,
            label=cfg['label'],
            color=cfg['color'],
            marker=cfg['marker'],
            linestyle=cfg['linestyle'],
            linewidth=cfg['linewidth']
        )
    ax2.axhline(0, color='black', linewidth=1)
    ax2.set_ylabel("Simulated ROI (%)", fontsize=12)
    ax2.set_xlabel("Iteration (Months)", fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='best', fontsize=11, framealpha=0.9)

    # 3. ROC AUC Over Time (Bottom-Left)
    ax3 = axs[1, 0]
    ax3.set_title("ROC AUC Over Time", fontsize=14, fontweight='semibold')
    for cfg in series_configs:
        ax3.plot(
            iterations,
            cfg['data']['ROC_AUC_values'],
            label=cfg['label'],
            color=cfg['color'],
            marker=cfg['marker'],
            linestyle=cfg['linestyle'],
            linewidth=cfg['linewidth']
        )
    ax3.set_ylabel("ROC AUC Score", fontsize=12)
    ax3.set_xlabel("Iteration (Months)", fontsize=12)
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend(loc='best', fontsize=11, framealpha=0.9)

    # 4. Acceptance Rate Over Time (Bottom-Right)
    ax4 = axs[1, 1]
    ax4.set_title("Acceptance Rate Over Time", fontsize=14, fontweight='semibold')
    for cfg in series_configs:
        acc_rate_vals = [x * 100 for x in cfg['data']['acceptance_rate_values']]
        ax4.plot(
            iterations,
            acc_rate_vals,
            label=cfg['label'],
            color=cfg['color'],
            marker=cfg['marker'],
            linestyle=cfg['linestyle'],
            linewidth=cfg['linewidth']
        )
    ax4.set_ylabel("Acceptance Rate (%)", fontsize=12)
    ax4.set_xlabel("Iteration (Months)", fontsize=12)
    ax4.grid(True, linestyle='--', alpha=0.6)
    ax4.legend(loc='best', fontsize=11, framealpha=0.9)

    # Set integer ticks on X-axis for all subplots
    for ax in axs.flat:
        ax.set_xticks(iterations)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Determine output path
    if output_dir is None:
        output_dir = os.path.join(root_dir, f"Postprocess/final_run_out/{mode}")
    os.makedirs(output_dir, exist_ok=True)

    out_filename = f"{model1}_vs_{model2}_{strategy}_dashboard_comparison.png"
    out_path = os.path.join(output_dir, out_filename)

    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Dashboard successfully saved to: {out_path}")
    return out_path

def main():
    parser = argparse.ArgumentParser(
        description="Plot dashboard comparing two models (e.g. XGB vs XGB_AFT or LR vs CPH)"
    )
    parser.add_argument(
        '--pair',
        type=str,
        default='all',
        choices=['all', 'xgb_vs_xgb_aft', 'lr_vs_cph'],
        help="Model pair to compare: 'all' (both pairs), 'xgb_vs_xgb_aft', or 'lr_vs_cph' (default: all)"
    )
    parser.add_argument(
        '--strategy',
        type=str,
        default='ts2',
        help="Strategy folder name (e.g., ts2, ts4) (default: ts2)"
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='OOT',
        help="Validation mode (OOT or OOS) (default: OOT)"
    )
    parser.add_argument(
        '--model1',
        type=str,
        default=None,
        help="Custom first model name (e.g., XGB, LR)"
    )
    parser.add_argument(
        '--model2',
        type=str,
        default=None,
        help="Custom second model name (e.g., XGB_AFT, CPH)"
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help="Directory where the generated dashboard PNGs should be saved (default: Postprocess/final_run_out/{mode})"
    )
    args = parser.parse_args()

    # If custom model1 and model2 are provided, run that pair
    if args.model1 and args.model2:
        pairs = [(args.model1, args.model2)]
    elif args.pair == 'xgb_vs_xgb_aft':
        pairs = [('XGB', 'XGB_AFT')]
    elif args.pair == 'lr_vs_cph':
        pairs = [('LR', 'CPH')]
    else:  # 'all'
        pairs = [('XGB', 'XGB_AFT'), ('LR', 'CPH')]

    strategies = ['ts2', 'ts4'] if args.strategy == 'all' else [args.strategy]

    for strat in strategies:
        for m1, m2 in pairs:
            print(f"\nGenerating dashboard for {m1} vs {m2} (Strategy: {strat}, Mode: {args.mode})...")
            plot_comparison_dashboard(
                model1=m1,
                model2=m2,
                strategy=strat,
                mode=args.mode,
                output_dir=args.output_dir
            )

if __name__ == "__main__":
    main()


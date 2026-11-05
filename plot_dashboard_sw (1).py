import argparse
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser(description="Plot dashboard comparing With SW vs Without SW")
    parser.add_argument('--model', type=str, required=True, help="Model name (e.g., XGB, LR, XGB_AFT, CPH)")
    parser.add_argument('--strategy', type=str, required=True, help="Strategy folder name (e.g., ts2, top30)")
    parser.add_argument('--mode', type=str, default='OOT', help="Validation mode (OOT or OOS)")
    parser.add_argument('--ctx', type=str, default='', help="Context subfolder of foundation models (e.g., ctx30000)")
    args = parser.parse_args()

    model = args.model
    strategy = args.strategy
    mode = args.mode

    # Paths
    base_dir = f"Postprocess/final_run_out/{mode}/{model}/{strategy}"
    path_with_sw = os.path.join(base_dir, "with_sw", args.ctx)
    path_no_sw = os.path.join(base_dir, "no_sw", args.ctx)

    json_with_sw = os.path.join(path_with_sw, f"{model}_output.json")
    json_no_sw = os.path.join(path_no_sw, f"{model}_output.json")

    if not os.path.exists(json_with_sw) or not os.path.exists(json_no_sw):
        print(f"Error: Could not find output JSON files in {base_dir}. Ensure both with_sw and no_sw runs have completed.")
        return

    data_w = load_json(json_with_sw)
    data_no = load_json(json_no_sw)

    # Reconstruct precise title
    use_cv = data_w.get('use_cv', True)
    cv_str = "True" if use_cv else "False"
    
    # Map strategy nicely
    strategy_name_raw = data_w.get('strategy_name', 'unknown')
    strategy_val = data_w.get('strategy_value', 0)
    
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
        strat_desc = f"Top {int(strategy_val*100)}%"

    fig = plt.figure(figsize=(24, 24))
    
    # Global Title
    fig.suptitle(f"Comprehensive Evaluation Dashboard: With SW vs Without SW\n"
                 f"Model: {model} | Mode: {mode} | CV Used: {cv_str} | Strategy: {strat_desc}",
                 fontsize=24, fontweight='bold', y=0.95)

    iterations = range(len(data_w['ROC_AUC_values']))
    n_iters = len(iterations)
    
    # Helper for trendline
    def add_trendline(ax, x, y, color):
        valid = ~np.isnan(y)
        if sum(valid) > 1:
            z = np.polyfit(np.array(x)[valid], np.array(y)[valid], 1)
            p = np.poly1d(z)
            ax.plot(x, p(x), color=color, linestyle=":", alpha=0.5)

    # Financial Trajectory
    ax1 = fig.add_subplot(3, 2, 1)
    ax1.set_title("Financial Trajectory: Real vs. Simulated Monthly Profit", fontsize=14)
    ax1.plot(iterations, data_no['model_monthly_profits'], color='green', marker='o', label='Without SW (Real)', linewidth=2)
    ax1.plot(iterations, data_w['model_monthly_profits'], color='blue', marker='s', label='With SW (Real)', linewidth=2)
    ax1.set_ylabel("Real Monthly Profit ($)", fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax1_twin = ax1.twinx()
    ax1_twin.plot(iterations, data_no['model_sim_monthly_profits'], color='green', linestyle='--', label='Without SW (Simulated)', alpha=0.8, linewidth=2)
    ax1_twin.plot(iterations, data_w['model_sim_monthly_profits'], color='blue', linestyle='--', label='With SW (Simulated)', alpha=0.8, linewidth=2)
    ax1_twin.set_ylabel("Simulated Monthly Profit ($)", fontsize=12)
    
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper left')

    # Capital Efficiency
    ax2 = fig.add_subplot(3, 2, 2)
    ax2.set_title("Capital Efficiency: Real vs. Simulated ROI (%)", fontsize=14)
    ax2.plot(iterations, [x*100 for x in data_no['model_profitability_values']], color='green', marker='o', label='Without SW ROI (Real)', linewidth=2)
    ax2.plot(iterations, [x*100 for x in data_w['model_profitability_values']], color='blue', marker='s', label='With SW ROI (Real)', linewidth=2)
    ax2.plot(iterations, [x*100 for x in data_no['model_sim_profitability_values']], color='green', linestyle='--', label='Without SW ROI (Simulated)', linewidth=2, alpha=0.8)
    ax2.plot(iterations, [x*100 for x in data_w['model_sim_profitability_values']], color='blue', linestyle='--', label='With SW ROI (Simulated)', linewidth=2, alpha=0.8)
    ax2.set_ylabel("ROI (%)", fontsize=12)
    ax2.axhline(0, color='black', linewidth=1)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='upper left')

    # Rank-Ordering Degradation
    ax3 = fig.add_subplot(3, 2, 3)
    ax3.set_title("Rank-Ordering Degradation: ROC AUC Over Time", fontsize=14)
    ax3.plot(iterations, data_no['ROC_AUC_values'], color='green', marker='o', label='Without SW ROC AUC', linewidth=2)
    ax3.plot(iterations, data_w['ROC_AUC_values'], color='blue', marker='s', label='With SW ROC AUC', linewidth=2)
    ax3.set_ylabel("ROC AUC Score", fontsize=12)
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend(loc='upper left')

    # Portfolio Size
    ax4 = fig.add_subplot(3, 2, 4)
    ax4.set_title("Portfolio Size: Acceptance Rate Drift", fontsize=14)
    ax4.plot(iterations, [x*100 for x in data_no['acceptance_rate_values']], color='green', marker='o', label='Without SW Acceptance Rate (%)', linewidth=2)
    ax4.plot(iterations, [x*100 for x in data_w['acceptance_rate_values']], color='blue', marker='s', label='With SW Acceptance Rate (%)', linewidth=2)
    ax4.set_ylabel("Acceptance Rate (%)", fontsize=12)
    ax4.grid(True, linestyle='--', alpha=0.6)
    ax4.legend(loc='upper right')

    # Calculate Risk Density Data over iterations
    bad_rate_only_no = []
    bad_rate_only_w = []

    for i in iterations:
        f_no = os.path.join(path_no_sw, f"iterations/{model}_it{i}_test.parquet")
        f_w = os.path.join(path_with_sw, f"iterations/{model}_it{i}_test.parquet")
        
        if not os.path.exists(f_no) or not os.path.exists(f_w):
            bad_rate_only_no.append(np.nan)
            bad_rate_only_w.append(np.nan)
            continue
            
        df_no = pd.read_parquet(f_no)[['id', 'score', 'label']]
        df_w = pd.read_parquet(f_w)[['id', 'score']]
        
        df_merged = pd.merge(df_no, df_w, on='id', suffixes=('_no', '_w'))
        
        thresh_no = data_no['thresholds'][i]
        thresh_w = data_w['thresholds'][i]
        
        # Approve means score < threshold
        appr_no = df_merged['score_no'] < thresh_no
        appr_w = df_merged['score_w'] < thresh_w
        
        disagree_no_appr = appr_no & (~appr_w)
        disagree_w_appr = appr_w & (~appr_no)
        
        br_no = df_merged.loc[disagree_no_appr, 'label'].mean() * 100 if disagree_no_appr.sum() > 0 else np.nan
        br_w = df_merged.loc[disagree_w_appr, 'label'].mean() * 100 if disagree_w_appr.sum() > 0 else np.nan
        
        bad_rate_only_no.append(br_no)
        bad_rate_only_w.append(br_w)

    # Risk Density
    ax5 = fig.add_subplot(3, 2, 5)
    ax5.set_title("Risk Density: Bad Rate in Disagreement Zones", fontsize=14)
    ax5.plot(iterations, bad_rate_only_no, color='orange', marker='o', label='Only Without SW Approved (With SW Rejected)', linewidth=2)
    ax5.plot(iterations, bad_rate_only_w, color='cyan', marker='s', label='Only With SW Approved (Without SW Rejected)', linewidth=2)
    
    add_trendline(ax5, iterations, bad_rate_only_no, 'orange')
    add_trendline(ax5, iterations, bad_rate_only_w, 'cyan')
    
    ax5.set_xlabel("Iteration (Months)", fontsize=12)
    ax5.set_ylabel("Actual Bad Rate (Default %)", fontsize=12)
    ax5.grid(True, linestyle='--', alpha=0.6)
    ax5.legend(loc='upper left')

    # Score Discrepancy Map
    ax6 = fig.add_subplot(3, 2, 6)
    last_iter = n_iters - 1
    
    f_no = os.path.join(path_no_sw, f"iterations/{model}_it{last_iter}_test.parquet")
    f_w = os.path.join(path_with_sw, f"iterations/{model}_it{last_iter}_test.parquet")
    
    if os.path.exists(f_no) and os.path.exists(f_w):
        df_no = pd.read_parquet(f_no)[['id', 'score', 'label']]
        df_w = pd.read_parquet(f_w)[['id', 'score']]
        df_merged = pd.merge(df_no, df_w, on='id', suffixes=('_no', '_w'))
        
        thresh_no = data_no['thresholds'][last_iter]
        thresh_w = data_w['thresholds'][last_iter]
        
        mask_paid = df_merged['label'] == 0
        mask_default = df_merged['label'] == 1
        
        ax6.set_title(f"Score Discrepancy Map (Iteration {last_iter})", fontsize=14)
        ax6.scatter(df_merged.loc[mask_paid, 'score_no'], df_merged.loc[mask_paid, 'score_w'], color='royalblue', alpha=0.3, s=10, label='Paid')
        ax6.scatter(df_merged.loc[mask_default, 'score_no'], df_merged.loc[mask_default, 'score_w'], color='crimson', alpha=0.5, s=15, label='Default')
        
        lims = [
            min(ax6.get_xlim()[0], ax6.get_ylim()[0]),
            max(ax6.get_xlim()[1], ax6.get_ylim()[1])
        ]
        ax6.plot(lims, lims, 'k--', alpha=0.75, zorder=0, label='y = x')
        
        ax6.axvline(thresh_no, color='green', linestyle=':', linewidth=2, label='Without SW Cutoff')
        ax6.axhline(thresh_w, color='blue', linestyle=':', linewidth=2, label='With SW Cutoff')
        
        # Danger Zone: Approved by Without SW (score_no < thresh_no) AND Rejected by With SW (score_w > thresh_w)
        # Adding rectangle
        rect = patches.Rectangle((lims[0], thresh_w), thresh_no - lims[0], lims[1] - thresh_w, 
                               linewidth=0, edgecolor=None, facecolor='orange', alpha=0.15, label='Danger Zone (No SW Appr, With SW Rej)')
        ax6.add_patch(rect)
        
        ax6.set_xlabel("Without SW Model Score", fontsize=12)
        ax6.set_ylabel("With SW Model Score", fontsize=12)
        ax6.grid(True, linestyle='--', alpha=0.6)
        
        # Avoid overlapping legend
        handles, labels = ax6.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax6.legend(by_label.values(), by_label.keys(), loc='upper left')

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(base_dir, f"{model}_dashboard_SW_comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Dashboard successfully saved to: {out_path}")

if __name__ == "__main__":
    main()


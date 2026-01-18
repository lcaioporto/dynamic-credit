'''
This script generates performance visualizations for the models executed in the final pipeline: Logistic Regression, Cox Proportional Hazards, XGBoost, and Random Survival Forest. 
By reading data from Postprocess/final_run_out/, it produces a set of plots tracking five metrics: monthly profit, cumulative profit, profitability, acceptance rate, and ROC AUC. 
These metrics are analyzed across all iterations for five distinct threshold definition strategies (Profit Maximization, Profitability Maximization, Betas Profit Method, FPR Equals FNR Method and Betas Profitability Method).
The graphics are created under a new directory Postprocess/final_run_graphics/.
'''

import json
import matplotlib.pyplot as plt
import os

# Load data from the four JSON files
thresholds = ['t0', 't1', 't2', 't3', 't4']
data = {}
models_dirs = ["LR", "CPH", "XGB", "RSF_AUSC"]
models_names = ["LR", "CPH", "XGB", "RSF_AUSC"]
models_fig_name = ["LR", "CPH", "XGB", "RSF_AUSC"]
features = ["model_monthly_profits", "model_cumulative_profits", "model_profitability_values", "acceptance_rate_values", "ROC_AUC_values"]
baseline_features = ["baseline_monthly_profits", "baseline_cumulative_profits", "baseline_profitability_values", "", ""]
feature_y_axis_label = ["Monthly Profit", "Cumulative Profit", "Profitability", "Acceptance Rate", "ROC AUC"]

# Define labels for each threshold
threshold_labels = {
    't0': "Profit Maximization",
    't1': "Profitability Maximization",
    't2': "Betas Profit Method",
    't3': "FPR Equals FNR Method",
    't4': "Betas Profitability Method"
}

for i in range(len(features)):
    feature = features[i]
    baseline_feature = baseline_features[i]
    y_axis_label = feature_y_axis_label[i]
    for model_dir, model_name, model_fig_name in zip(models_dirs, models_names, models_fig_name):
        for threshold in thresholds:
            filepath = f"Postprocess/final_run_out/{model_dir}/{threshold}/{model_name}_output.json"
            with open(filepath, 'r') as file:
                data[threshold] = json.load(file)

        # Extract cumulative profits for each threshold and the baseline
        feat_vals = {threshold: data[threshold][feature] for threshold in thresholds}
        if baseline_feature != "":
            baseline_feat_vals = data['t0'][baseline_feature]  # Baseline is the same for all

        # Plot the cumulative profits
        plt.figure(figsize=(10, 6))

        for threshold in thresholds:
            plt.plot(feat_vals[threshold], label=threshold_labels[threshold])

        if baseline_feature != "":
            plt.plot(baseline_feat_vals, label="Baseline", linestyle="--", color="black")

        # Add labels, title, and legend
        plt.xlabel("Months")
        plt.ylabel(y_axis_label)
        plt.title(f"{y_axis_label} by Threshold Definition Strategy for {model_fig_name} model")
        plt.legend()
        plt.grid(True)
        
        # Save the plot
        output_dir = f"Postprocess/final_run_graphics/{model_dir}/"
        os.makedirs(output_dir, exist_ok=True)
        output_path = f"{output_dir}/{model_name}_{feature}.png"
        plt.savefig(output_path, dpi=300)
        plt.tight_layout()
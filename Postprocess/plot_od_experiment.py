'''
This script reads the content of two JSON files (Postprocess/od_experiment_out/RSF_AUSC/RSF_AUSC_ROC_AUC_values.json and Postprocess/od_experiment_out/RSF_punctual/RSF_punctual_ROC_AUC_values.json),
which represent the results of the output definition experiment for the RSF model, and plots a graphic to facilitate the visualization of the performance comparison.
The final graphic will be saved as Postprocess/od_experiment_graphics/od_experiment.png.
'''

import json
import matplotlib.pyplot as plt
import os

os.makedirs("Postprocess/od_experiment_graphics/", exist_ok=True)

def load_auc_values(file_path):
    """Loads the ROC_AUC_values list from a given JSON file."""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            return data.get("ROC_AUC_values", [])
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return []

# Define the file paths
path_ausc = "Postprocess/od_experiment_out/RSF_AUSC/RSF_AUSC_ROC_AUC_values.json"
path_punctual = "Postprocess/od_experiment_out/RSF_punctual/RSF_punctual_ROC_AUC_values.json"

# Load the data
auc_ausc = load_auc_values(path_ausc)
auc_punctual = load_auc_values(path_punctual)

# Plotting
plt.figure(figsize=(10, 6))

# Plot RSF AUSC
plt.plot(range(len(auc_ausc)), auc_ausc, label='RSF AUSC', marker='o', linestyle='-')

# Plot RSF Punctual
plt.plot(range(len(auc_punctual)), auc_punctual, label='RSF Punctual', marker='s', linestyle='--')

# Formatting the graph
plt.xlabel("Months")
plt.ylabel("ROC AUC Value")
plt.title("Model Performance Comparison: RSF AUSC vs. RSF Punctual")
plt.legend()
plt.grid(True, alpha=0.3)

# Show the plot and save it
plt.tight_layout()
plt.savefig("Postprocess/od_experiment_graphics/od_experiment.png", dpi=300)
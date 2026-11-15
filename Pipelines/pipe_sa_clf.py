import pandas as pd
import sys
sys.path.append('.')
from Pipelines.functions.utils import Utils
from Pipelines.functions.sa_functions import SAModel
from Pipelines.functions.clf_functions import ClfModel
from Pipelines.functions.cph_wrapper import CPHLifelinesWrapper
from sklearn.linear_model import LogisticRegression
from Pipelines.functions.xgboost_aft_wrapper import XGBoostAFTSurvivalWrapper
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import time
from credit_simulation import CreditSimulation
import numpy as np
import subprocess
import os
import json

# Include flags
import argparse
parser = argparse.ArgumentParser(description="Final experiment")
validation_group = parser.add_mutually_exclusive_group(required=True)
validation_group.add_argument(
    '--oot', 
    action='store_true', 
    help="Use hyperparameters defined with Out-of-Time (OOT) tuning strategy."
)
validation_group.add_argument(
    '--oos', 
    action='store_true', 
    help="Use hyperparameters defined with Out-of-Sample (OOS) tuning strategy."
)
# Optional boolean flag for top X percent
parser.add_argument(
    '--top_x',
    action='store_true',
    help="If passed, the model will accept the top proportion of best loans. Defaults to False if omitted."
)
# Optional boolean flag for fast execution
model_selection_group = parser.add_mutually_exclusive_group()
model_selection_group.add_argument(
    '--skip_xgb_aft',
    action='store_true',
    help="If passed, excludes the computationally expensive XGB_AFT model."
)
model_selection_group.add_argument(
    '--only_xgb_aft',
    action='store_true',
    help="If passed, runs the script ONLY for the Ranger Survival Forest (XGB_AFT) model."
)
model_selection_group.add_argument(
    '--only_cph',
    action='store_true',
    help="If passed, runs the script ONLY for the CPH model."
)

parser.add_argument(
    '--sample',
    action='store_true',
    help="If passed, only a small part of the data will be used. Useful for fast testing."
)

parser.add_argument(
    '--no_cv',
    action='store_true',
    help="If passed, disables the cross-validation score generation and falls back to predicting on the train data it just trained on."
)

parser.add_argument(
    '--manual_params',
    action='store_true',
    help="If passed, uses a hardcoded set of manual hyperparameters for fast testing instead of reading from JSON files."
)

parser.add_argument(
    '--no_sw',
    action='store_true',
    help="If passed, ignores sample weights during model training. Otherwise, sample weights are applied by default."
)

args = parser.parse_args()
OOT = args.oot
TOP_X_PERCENT = args.top_x
SKIP_XGB_AFT = args.skip_xgb_aft
ONLY_XGB_AFT = args.only_xgb_aft
ONLY_CPH = args.only_cph
SAMPLE = args.sample
USE_CV = not args.no_cv
MANUAL_PARAMS = args.manual_params
USE_SW = not args.no_sw

print(f"Selected Mode: {'OOT' if OOT else 'OOS'}")
print(f"Cross-Validation Predict for Train Scores: {'Enabled' if USE_CV else 'Disabled'}")
print(f"Sample Weights: {'Enabled' if USE_SW else 'Disabled'}")
print(f"Hyperparameters Source: {'Manual (Fast Test)' if MANUAL_PARAMS else 'JSON Tuning Files'}")
if TOP_X_PERCENT is False:
    print("Running final experiment for all Threshold Strategies.")
else:
    print(f"Running final experiment with a fixed acceptance strategy of top X%.")

if SKIP_XGB_AFT:
    print("Skipping the XGB_AFT model.")
if ONLY_XGB_AFT:
    print("Running ONLY the XGB_AFT model.")
if ONLY_CPH:
    print("Running ONLY the CPH model.")

# Verify possible GPU disponibility for the XGBoost
try:
    subprocess.check_output('nvidia-smi')
    gpu_available = True
    print(">> GPU detected. XGBoost will run on CUDA.")
except Exception:
    gpu_available = False
    print(">> No GPU detected. XGBoost will run on CPU.")

# Define the device
xgb_device = 'cuda' if gpu_available else 'cpu'

mode_str = "OOT" if OOT else "OOS"
sw_str = "with_sw" if USE_SW else "no_sw"
tuning_dir = f"Tuning/tuning_out/{mode_str}/{sw_str}"

def load_params(model_name: str) -> dict:
    """Helper function to load the tuned hyper-parameters from JSON."""
    file_path = os.path.join(tuning_dir, model_name, "best_params.json")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Hyperparameters file not found at {file_path}. Run the tuning script first.")
    
    with open(file_path, 'r') as file:
        return json.load(file)

MODELS = []

if MANUAL_PARAMS:
    # Use lightweight parameters for fast testing
    if not ONLY_XGB_AFT and not ONLY_CPH:
        lr_params = {"C": 1.0, "tol": 1e-4}
        cph_params = {"penalizer": 0.1, "l1_ratio": 0.5}
        xgb_params = {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1}
    elif ONLY_CPH:
        cph_params = {"penalizer": 0.1, "l1_ratio": 0.5}
    if not SKIP_XGB_AFT and not ONLY_CPH:
        xgbaft_params = {"n_estimators": 50, "learning_rate": 0.1, "max_depth": 4, "aft_loss_distribution": "normal"}
else:
    # Load dynamic params from JSON
    if not ONLY_XGB_AFT and not ONLY_CPH:
        lr_params = load_params("LR")
        cph_params = load_params("CPH")
        xgb_params = load_params("XGB")
    elif ONLY_CPH:
        cph_params = load_params("CPH")
    if not SKIP_XGB_AFT and not ONLY_CPH:
        xgbaft_params = load_params("XGB_AFT")

if not ONLY_XGB_AFT and not ONLY_CPH:
    # Merge with static params
    lr_params.update({
        "n_jobs": -1, 
        "max_iter": 2400, 
        "random_state": 42, 
        "class_weight": 'balanced'
    })

    xgb_params.update({
        "n_jobs": -1, 
        "random_state": 42, 
        "device": xgb_device
    })

    # CPH requires no additional static parameters

    # Initialize the base MODELS list
    MODELS.extend([
        ("LR", LogisticRegression(**lr_params), 1),
        ("CPH", CPHLifelinesWrapper(**cph_params), 0),
        ("XGB", XGBClassifier(**xgb_params), 1)
    ])
elif ONLY_CPH:
    MODELS.append(("CPH", CPHLifelinesWrapper(**cph_params), 0))

# Handle XGB_AFT conditionally
if not SKIP_XGB_AFT and not ONLY_CPH:
    xgbaft_params.update({
        "n_jobs": -1, 
        "random_state": 42,
        "device": xgb_device
    })
    MODELS.append(("XGB_AFT", XGBoostAFTSurvivalWrapper(**xgbaft_params), 0))

INPUT_PATH = '../data/LCData_accptd-processed.parquet'
PLOT_SURVIVAL_CURVE: bool = False         # If set to True, the simulation will print the predicted survival curves in each iteration
N_SURV_FUNC: int = 5000                   # Only useful when PLOT_SURVIVAL_CURVE is set to true; defines the number of functions that will appear on the graphics
TERM60: bool = 0                          # Selects the contract length of the observations considered in the experiment. Could be either 36 (TERM60 = 0) or 60 (TERM60 = 1)
DEFAULTER_HARM_FACTOR = 1                 # Includes a multiplier to the prejudice caused by defaulters
START_DATE = pd.to_datetime('2012-09-01')
FINAL_DATE = pd.to_datetime('2016-03-01')
FIRST_TEST_DATE = pd.to_datetime('2014-10-01')
# Y_GAP is the possible time gap (in months) between the end of the X_train vector and the date in which y_train is defined
# Values must be either 1 or 4
# This was used in previous tests, but not anymore - could be interesting to test the impact of incorporating or not the recent 
# data to the models (censored data) and evaluate if SA methods could benefit from it
Y_GAP = 1

class CreditScoringPipeline():
    def __init__(
            self, input_path: str = INPUT_PATH, models: list = MODELS,
            plot_survival_curve: bool = PLOT_SURVIVAL_CURVE,
            n_surv_func: int = N_SURV_FUNC, sample: bool = SAMPLE, term60: bool = TERM60
            ):
        self.models: list = models
        self.n_surv_func: int = n_surv_func
        self.input_path: str = input_path
        self.plot_survival_curve: bool = plot_survival_curve
        self.sample: bool = sample
        self.term60: bool = term60
        self.data: pd.DataFrame = None

    def presetting_data(self):
        '''
        Read the data from the source, drop useless columns, create new features using the existing ones,
        convert columns to pandas date type and select the data by term.
        '''
        # Reading data
        self.data = pd.read_parquet(self.input_path) # 1076751 non-defaulters (label=0), 266246 defaulters (label=1)
        if self.sample: self.data = self.data.sample(frac=0.01, random_state=42)

        # Dropping useless column 'verification_status'
        self.data.drop(columns=['verification_status'], inplace=True)

        # Convert to pandas date type
        self.data['issue_d'] = pd.to_datetime(self.data['issue_d'], format='%b-%Y')
        self.data['last_pymnt_d'] = pd.to_datetime(self.data['last_pymnt_d'], format='%b-%Y')

        # Select by term
        self.data = self.data[self.data["term60"] == self.term60]
        self.data.drop(columns=["term60"], inplace=True)
        
        R = 0.1523 # Mean of profitability of good payers within the period '2012-09' to '2014-05'
        self.data['sim_profit'] = np.where(self.data['label'] == 0, 1.0, -1.0 / R)
        self.data['sim_loan_amnt'] = 1.0

        # Increase the defaulter harm
        if DEFAULTER_HARM_FACTOR != 1:
            self.data['profit'] = np.where(
                self.data['label'] == 1,
                self.data['profit'] * DEFAULTER_HARM_FACTOR,
                self.data['profit']
            )
        self.data['title'] = self.data['title'].str.strip().str.lower()

        # Removing wrongly labeled data (presented negative profit but was considered a good payer)
        inconsistent_mask = (self.data['label'] == 0) & (self.data['profit'] < 0)
        print(f"Dropping {inconsistent_mask.sum()} rows with negative profit marked as good payers.")
        self.data = self.data.loc[~inconsistent_mask].reset_index(drop=True)

        issue_d_censoring_date = self.data['issue_d'].max() # 2018-12-01
        print(f"The last issued loan was registered on: {issue_d_censoring_date.date()}")
        last_pymnt_censoring_date = self.data['last_pymnt_d'].max()
        print(f"The last date captured by the database is (considering max of last_pymnt_d): {last_pymnt_censoring_date.date()}") # 2019-03
        
        # There is a list of 60 observations that present NaN values at all the following features in our experiments period:
        # 'mo_sin_rcnt_tl', 'num_accts_ever_120_pd', 'num_actv_bc_tl', 'num_actv_rev_tl', 'num_bc_tl', 'num_il_tl', 'num_op_rev_tl', 'num_rev_tl_bal_gt_0',
        # 'num_tl_30dpd', 'num_tl_90g_dpd_24m', 'num_tl_op_past_12m', 'tot_coll_amt', 'tot_cur_bal', 'tot_hi_cred_lim', 'total_il_high_credit_limit', 'total_rev_hi_lim'
        # To avoid noisy data, these 60 will be removed
        # And there is one unique outlier in which both 'mo_sin_rcnt_rev_tl_op' and 'mo_sin_rcnt_rev_tl_op' are NaN. It will also be removed.
        self.data = self.data.dropna(subset=['num_accts_ever_120_pd', 'mo_sin_rcnt_rev_tl_op'])

    def parsing_data(self):
        '''
        Based on predefined criterias, this function parses the data into numeric, binary,
        one hot encoder and target encoder features.
        '''
        # Define binary features
        binary_features = self.data.select_dtypes(include=['int']).columns
        binary_features = binary_features.drop(['label'])

        # Define numeric features
        numeric_features = self.data.select_dtypes(include=['float']).columns
        # Remove 'int_rate', 'profit' and 'installment'
        numeric_features = numeric_features.drop(['int_rate', 'profit', 'installment', 'sim_profit', 'sim_loan_amnt'])

        # Define categorical features
        categorical_features = self.data.select_dtypes(include=['object']).columns
        # Remove 'sub_grade' and 'grade'
        categorical_features = categorical_features.difference(['sub_grade', 'grade'])
        # Less or equal 7 classes - use one hot encoder
        ohe_cat_feats = [col for col in categorical_features if len(self.data[col].unique()) <= 7]
        # More than 7 classes - use target encoder
        te_cat_feats = [col for col in categorical_features if len(self.data[col].unique()) > 7]
        te_cat_feats.remove('id')

        print(f"Numeric features: {numeric_features}")
        print(f"OHE categorical features: {ohe_cat_feats}")
        print(f"TE categorical features: {te_cat_feats}")
        print(f"Binary features: {binary_features}")

        return (numeric_features, ohe_cat_feats, te_cat_feats, binary_features)

    def main(self):
        '''
        This function applies the credit simulation for each model in the list self.models
        '''
        self.presetting_data()
        numeric_features, ohe_cat_feats, te_cat_feats, binary_features = self.parsing_data()
        if TOP_X_PERCENT:
                strategy_name = "top_x"
                strategies_to_test = [0.3, 0.5, 0.7]
        
        else:
            strategy_name = "economic"
            # Threshold definition strategies:
            #   0 - Profit maximization
            #   1 - Profitability maximization
            #   2 - Betas method to maximize profit
            #   3 - FPR=FNP method
            #   4 - Betas method to maximize profitability
            strategies_to_test = [2, 4]

        for model_name, model, is_clf in self.models:
            for strategy_val in strategies_to_test:
                # Print the model name
                print('='*50)
                print(f'Model: {model}')
                print(f'Model Name: {model_name}')
            
                val_str = f"top{int(strategy_val*100)}" if strategy_name == "top_x" else f"ts{strategy_val}"
                mode_str = "OOT" if OOT else "OOS"
                sw_str = "with_sw" if USE_SW else "no_sw"
                OUT_DIR_ROOT = f'Postprocess/final_run_out/{mode_str}/{model_name}/{val_str}/{sw_str}'

                # Define the preprocessor pipeline
                if is_clf:
                    pipeline_preprocessor = Utils.set_preprocessor_pipeline(numeric_features, ohe_cat_feats, te_cat_feats, binary_features)
                else:
                    # For SA models we ignore target encoder features due to the format of the y values (time, censoring indicator)
                    pipeline_preprocessor = Utils.set_preprocessor_pipeline(numeric_features, ohe_cat_feats, [], binary_features)

                # Define the pipeline
                pipeline = Pipeline(
                    [
                        ("preprocessor", pipeline_preprocessor),
                        ("model", model),
                    ]
                )

                if is_clf:
                    model_instance: ClfModel = ClfModel(model_name, pipeline, self.data)
                else:
                    model_instance: SAModel = SAModel(model_name, pipeline, self.data, n_surv_func=self.n_surv_func)
                
                print(f"STRATEGY: {strategy_name.upper()} | VALUE: {strategy_val}")
                
                print(f"DEFAULTERS HARM: {DEFAULTER_HARM_FACTOR}")
                credit_simulation_instance = CreditSimulation(
                    model=model_instance,
                    is_sa=(not is_clf),
                    plot_surv_curve=self.plot_survival_curve,
                    strategy_name=strategy_name,
                    strategy_value=strategy_val,
                    start_date=START_DATE,
                    first_test_date=FIRST_TEST_DATE,
                    final_date=FINAL_DATE,
                    y_gap=Y_GAP,
                    is_sample=self.sample,
                    is_term60=TERM60,
                    defaulter_harm_factor=DEFAULTER_HARM_FACTOR,
                    out_dir_root=OUT_DIR_ROOT,
                    use_cv=USE_CV,
                    use_sw=USE_SW
                )
                # Simulate the credit rolling through time
                credit_simulation_instance.credit_simulation()

                # Finish iteration
                print(f'{model_name} with {strategy_name} strategy {strategy_val} finished.')
                print('='*50)

if __name__ == "__main__":
    # Initialize the time counter
    start_time = time.time()

    # Create the CreditScoringPipeline instance
    cs_pipeline_instance = CreditScoringPipeline()
    cs_pipeline_instance.main()

    # Finish the time counter
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.2f} seconds, {(elapsed_time/60):.2f} minutes, {(elapsed_time/(60*60)):.2f} hours.")
import pandas as pd
import sys
sys.path.append('.')
from Pipelines.functions.utils import Utils
from Pipelines.functions.sa_functions import SAModel
from Pipelines.functions.clf_functions import ClfModel
from Pipelines.functions.cph_wrapper import CPHLifelinesWrapper
from sklearn.linear_model import LogisticRegression
from Pipelines.functions.tabicl_wrapper import TabICLWeighted
from Pipelines.functions.tabpfn_wrapper import TabPFNWeighted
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
rsf_group = parser.add_mutually_exclusive_group()
rsf_group.add_argument(
    '--skip_rsf',
    action='store_true',
    help="If passed, excludes the computationally expensive RSF model."
)
rsf_group.add_argument(
    '--only_rsf',
    action='store_true',
    help="If passed, runs the script ONLY for the Ranger Survival Forest (RSF) model."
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

# TabICL: in-context learning model. It has no hyper-parameters to tune, so it never
# reads from Tuning/tuning_out/. What it needs instead is a context budget.
tabicl_group = parser.add_mutually_exclusive_group()
tabicl_group.add_argument(
    '--tabicl',
    action='store_true',
    help="If passed, includes the TabICL classifier alongside the other models."
)
tabicl_group.add_argument(
    '--only_tabicl',
    action='store_true',
    help="If passed, runs the script ONLY for TabICL."
)
tabpfn_group = parser.add_mutually_exclusive_group()
tabpfn_group.add_argument(
    '--tabpfn',
    action='store_true',
    help="If passed, includes the TabPFN v3 classifier. Its weights are gated behind a "
         "one-time licence acceptance: set TABPFN_TOKEN, see https://ux.priorlabs.ai"
)
tabpfn_group.add_argument(
    '--only_tabpfn',
    action='store_true',
    help="If passed, runs the script ONLY for TabPFN v3."
)
parser.add_argument(
    '--tabpfn_version',
    type=str,
    default='v3',
    choices=['v2', 'v2.5', 'v2.6', 'v3'],
    help="Which TabPFN generation to run. Each needs its own licence acceptance. Their "
         "design regimes differ a lot: v2 targets ~10k rows, v2.5 50k, v3 1M at 200 features."
)
parser.add_argument(
    '--context_size',
    type=int,
    default=None,
    help="Rows of training data placed in the TabICL context. Omit to use the whole "
         "training set, which will exhaust memory on the later iterations. The saturation "
         "sweep steps this in fixed increments up to the ceiling measured on your hardware "
         "-- with a 16 GB card that is roughly 10000, 20000, 30000."
)
parser.add_argument(
    '--input_path',
    type=str,
    default='../data/LCData_accptd-processed.parquet',
    help="Path to the processed parquet. Override it to run against a fixture instead of the real dataset."
)
parser.add_argument(
    '--tabicl_n_estimators',
    type=int,
    default=8,
    help="Number of TabICL ensemble views. Compute dial, not a fit to the data: 4 halves the cost."
)

args = parser.parse_args()
OOT = args.oot
TOP_X_PERCENT = args.top_x
SKIP_RSF = args.skip_rsf
ONLY_RSF = args.only_rsf
SAMPLE = args.sample
USE_CV = not args.no_cv
MANUAL_PARAMS = args.manual_params
USE_SW = not args.no_sw
ONLY_TABICL = args.only_tabicl
USE_TABICL = args.tabicl or ONLY_TABICL
ONLY_TABPFN = args.only_tabpfn
USE_TABPFN = args.tabpfn or ONLY_TABPFN
TABICL_N_ESTIMATORS = args.tabicl_n_estimators
TABPFN_VERSION = args.tabpfn_version
INPUT_PATH = args.input_path

if args.context_size is not None and args.context_size <= 0:
    parser.error("--context_size must be positive.")
# The ceiling is a latency curve rather than a wall: with offload_mode the bottleneck
# tensor can spill to CPU or disk. Measured on a 16 GB RTX 4090 with 69 columns, peak
# VRAM is about 6.8 GB fixed plus 0.082 GB per thousand rows of context PLUS queries.
MAX_CONTEXT = args.context_size

print(f"Selected Mode: {'OOT' if OOT else 'OOS'}")
print(f"Cross-Validation Predict for Train Scores: {'Enabled' if USE_CV else 'Disabled'}")
print(f"Sample Weights: {'Enabled' if USE_SW else 'Disabled'}")
print(f"Hyperparameters Source: {'Manual (Fast Test)' if MANUAL_PARAMS else 'JSON Tuning Files'}")
if TOP_X_PERCENT is False:
    print("Running final experiment for all Threshold Strategies.")
else:
    print(f"Running final experiment with a fixed acceptance strategy of top X%.")

if SKIP_RSF:
    print("Skipping the RSF model.")
if ONLY_RSF:
    print("Running ONLY the RSF model.")
if ONLY_TABICL:
    print("Running ONLY the TabICL model.")
if ONLY_TABPFN:
    print(f"Running ONLY the TabPFN {TABPFN_VERSION} model.")
if USE_TABICL:
    print(
        f"TabICL context: {f'{MAX_CONTEXT:,} rows' if MAX_CONTEXT else 'full training set'}"
        f" | ensemble views: {TABICL_N_ESTIMATORS}"
    )

# Verify possible GPU disponibility for the XGBoost.
# `nvidia-smi` answering only proves a driver is present: the device may still be busy
# with another process, and XGBoost then dies mid-run with cudaErrorDevicesUnavailable.
# Probe an actual allocation so a busy GPU degrades to CPU instead of failing.
def _gpu_is_usable() -> bool:
    try:
        subprocess.check_output('nvidia-smi')
    except Exception:
        print(">> No GPU detected. Falling back to CPU.")
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("torch reports no CUDA device")
        torch.zeros(1, device='cuda')
        return True
    except ImportError:
        # No torch to probe with; trust nvidia-smi as before
        return True
    except Exception as exc:
        print(f">> GPU present but unusable ({type(exc).__name__}). Falling back to CPU.")
        return False

gpu_available = _gpu_is_usable()
print(f">> XGBoost will run on {'CUDA' if gpu_available else 'CPU'}.")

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

# Which model families to build. TabICL reads no tuning JSON, so --only_tabicl also
# spares us from requiring best_params.json files that may not exist yet.
ONLY_FM = ONLY_TABICL or ONLY_TABPFN
RUN_CLF_TRIO = not (ONLY_RSF or ONLY_FM)
RUN_RSF = not (SKIP_RSF or ONLY_FM)

MODELS = []

if MANUAL_PARAMS:
    # Use lightweight parameters for fast testing
    if RUN_CLF_TRIO:
        lr_params = {"C": 1.0, "tol": 1e-4}
        cph_params = {"penalizer": 0.1, "l1_ratio": 0.5}
        xgb_params = {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1}
    if RUN_RSF:
        rsf_params = {"n_estimators": 50, "mtry": 5, "min_node_size": 10, "max_depth": 4}
else:
    # Load dynamic params from JSON
    if RUN_CLF_TRIO:
        lr_params = load_params("LR")
        cph_params = load_params("CPH")
        xgb_params = load_params("XGB")
    if RUN_RSF:
        rsf_params = load_params("RSF")

if RUN_CLF_TRIO:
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

# Handle RSF conditionally. The import is deferred because skranger ships a compiled
# extension: running a classifier alone should not require it to be importable.
if RUN_RSF:
    from Pipelines.functions.rangersf_wrapper import RangerForestSurvivalWrapper
    rsf_params.update({
        "n_jobs": -1, 
        "seed": 42
    })
    MODELS.append(("RSF", RangerForestSurvivalWrapper(**rsf_params), 0))

# TabICL enters as a classifier (is_clf=1), so it receives the full preprocessor,
# target encoders included. Its own TransformToNumerical is a no-op on the float array
# the ColumnTransformer produces, and it only ordinal-encodes categoricals and
# mean-imputes NaN anyway -- both weaker than what the existing preprocessor does.
if USE_TABICL:
    MODELS.append((
        "TabICL",
        TabICLWeighted(
            max_context=MAX_CONTEXT,
            random_state=42,
            n_estimators=TABICL_N_ESTIMATORS,
            device='cuda' if gpu_available else 'cpu',
        ),
        1
    ))

# TabPFN v3 enters the same way. Both foundation models share the context-sampling
# machinery, so only the underlying estimator differs.
if USE_TABPFN:
    # Named by generation so the output of one version never lands on another's
    MODELS.append((
        f"TabPFN-{TABPFN_VERSION}",
        TabPFNWeighted(
            model_version=TABPFN_VERSION,
            max_context=MAX_CONTEXT,
            random_state=42,
            n_estimators=TABICL_N_ESTIMATORS,
            device='cuda' if gpu_available else 'cpu',
        ),
        1
    ))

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
# Mean profitability of good payers within '2012-09' to '2014-05'. It sets how much a
# defaulter costs relative to what a good payer earns in the simulated economics.
PROFITABILITY_R = 0.1523
SIM_PROFIT_DEFAULTER = -1.0 / PROFITABILITY_R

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
        
        self.data['sim_profit'] = np.where(self.data['label'] == 0, 1.0, SIM_PROFIT_DEFAULTER)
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
                if model_name == "TabICL" or model_name.startswith("TabPFN"):
                    # Named by the context size, which is what drives the result, so
                    # the sweep's runs never collide and the plots label them apart
                    ctx = MAX_CONTEXT if MAX_CONTEXT else 'full'
                    OUT_DIR_ROOT = f'{OUT_DIR_ROOT}/ctx{ctx}'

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
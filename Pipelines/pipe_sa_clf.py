import pandas as pd
import sys
sys.path.append('.')
from Pipelines.functions.utils import Utils
from Pipelines.functions.sa_functions import SAModel
from Pipelines.functions.clf_functions import ClfModel
from Pipelines.functions.cph_wrapper import CPHLifelinesWrapper
from sklearn.linear_model import LogisticRegression
from Pipelines.functions.rangersf_wrapper import RangerForestSurvivalWrapper
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import time
from credit_simulation import CreditSimulation
import numpy as np
import argparse
import subprocess

parser = argparse.ArgumentParser()

# Including the od (output definition) flag - if set, restricts the experiment time window and focus only on performance evaluation with ROC AUC
# This is used to run the experiment to select the best approach to the RSF output definition 
parser.add_argument(
    '--od',
    dest='od_experiment',
    action='store_true',
    help='If present, run the output-definition (point vs AUC) experiment.'
)
args = parser.parse_args()
if args.od_experiment:
    print("Running output-definition experiment")
    OD_EXPERIMENT: bool = True
else:
    print("Running final experiment")
    OD_EXPERIMENT: bool = False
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

# On the OD Experiment only the two RSF approaches are tested
# All hyper-parameters were defined according the results given by the tuning script
# The last value of the tuple is a binary indicating if it is a classifier (1) or a SA model (0)
if OD_EXPERIMENT:
    MODELS = [
        ("RSF_punctual", RangerForestSurvivalWrapper(split_rule='logrank', sample_fraction=0.3, n_estimators=400, mtry=9, min_node_size=18, max_depth=14, seed=42, n_jobs=-1), 0),
        ("RSF_AUSC", RangerForestSurvivalWrapper(split_rule='logrank', sample_fraction=0.3, n_estimators=400, mtry=9, min_node_size=18, max_depth=14, seed=42, n_jobs=-1), 0)
    ]
else:
    MODELS = [
        ("LR", LogisticRegression(n_jobs=-1, max_iter=2400, C=9.999999999999999e-05, tol=0.001, random_state=42, class_weight='balanced'), 1),
        ("CPH_AUSC", CPHLifelinesWrapper(penalizer=0.004641588833612777, l1_ratio=0.1), 0),
        ("XGB", XGBClassifier(subsample=0.7, reg_lambda=1.2, reg_alpha=0.4, n_estimators=5500, learning_rate=0.0007, max_depth=5, gamma=0.1, colsample_bytree=0.7, min_child_weight=6, scale_pos_weight=5, random_state=42, n_jobs=-1, device=xgb_device), 1),
        ("RSF_AUSC", RangerForestSurvivalWrapper(split_rule='logrank', sample_fraction=0.3, n_estimators=400, mtry=9, min_node_size=18, max_depth=14, seed=42, n_jobs=-1), 0)
    ]

INPUT_PATH = '../data/LCData_accptd-processed.parquet'
PLOT_SURVIVAL_CURVE: bool = False         # If set to True, the simulation will print the predicted survival curves in each iteration
N_SURV_FUNC: int = 5000                   # Only useful when PLOT_SURVIVAL_CURVE is set to true; defines the number of functions that will appear on the graphics
SAMPLE: bool = False                      # If set to True, only part of the whole data will be used - useful to make fast tests
TERM60: bool = 0                          # Selects the contract length of the observations considered in the experiment. Could be either 36 (TERM60 = 0) or 60 (TERM60 = 1)
DEFAULTER_HARM_FACTOR = 1                 # Includes a multiplier to the prejudice caused by defaulters
if OD_EXPERIMENT:
    START_DATE = pd.to_datetime('2012-09-01')
    FINAL_DATE = pd.to_datetime('2014-05-01')
else:
    START_DATE = pd.to_datetime('2012-09-01')
    FINAL_DATE = pd.to_datetime('2016-03-01')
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

        # Dropping useless columns
        self.data.drop(columns=['verification_status'], inplace=True)

        # New feature: loan_amnt/annual_inc
        self.data['loan_amnt/annual_inc'] = np.where(
            self.data['annual_inc'] != 0,
            self.data['loan_amnt']/self.data['annual_inc'],
            999999
        )

        # Convert to pandas date type
        self.data['issue_d'] = pd.to_datetime(self.data['issue_d'], format='%b-%Y')
        self.data['last_pymnt_d'] = pd.to_datetime(self.data['last_pymnt_d'], format='%b-%Y')

        # Select by term
        self.data = self.data[self.data["term60"] == self.term60]
        self.data.drop(columns=["term60"], inplace=True)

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
        numeric_features = numeric_features.drop(['int_rate', 'profit', 'installment'])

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
        # Threshold definition strategies:
        #   0 - Profit maximization
        #   1 - Profitability maximization
        #   2 - Betas method to maximize profit
        #   3 - FPR=FNP method
        #   4 - Betas method to maximize profitability
        if OD_EXPERIMENT:
            thresholds_to_test = [0]
        else:
            thresholds_to_test = [0, 1, 2, 3, 4] 
        for model_name, model, is_clf in self.models:
            for threshold_definition in thresholds_to_test:
                # Print the model name
                print('='*50)
                print(f'Model: {model}')
                print(f'Model Name: {model_name}')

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
                
                if not OD_EXPERIMENT:
                    print(f"THRESHOLD DEFINITION: {threshold_definition}")
                else:
                    print(f"PRELIMINARY EXPERIMENT")
                print(f"DEFAULTERS HARM: {DEFAULTER_HARM_FACTOR}")
                credit_simulation_instance = CreditSimulation(
                    model=model_instance,
                    is_sa=(not is_clf),
                    plot_surv_curve=self.plot_survival_curve,
                    threshold_definition=threshold_definition,
                    start_date=START_DATE,
                    final_date=FINAL_DATE,
                    y_gap=Y_GAP,
                    is_sample=self.sample,
                    is_term60=TERM60,
                    defaulter_harm_factor=DEFAULTER_HARM_FACTOR,
                    od_experiment=OD_EXPERIMENT
                )
                # Simulate the credit rolling through time
                credit_simulation_instance.credit_simulation()

                # Finish iteration
                print(f'{model} with threshold {threshold_definition} finished.')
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
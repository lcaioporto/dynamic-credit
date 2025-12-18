import pandas as pd
import sys
sys.path.append('.')
from Pipelines.functions.utils import Utils
from Pipelines.functions.sa_functions import SAModel
from Pipelines.functions.clf_functions import ClfModel
from Pipelines.functions.cph_wrapper import CPHLifelinesWrapper
from sklearn.linear_model import LogisticRegression
# from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
# from sksurv.ensemble import RandomSurvivalForest
from Pipelines.functions.rangersf_wrapper import RangerForestSurvivalWrapper
# from sksurv.linear_model import IPCRidge
# from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import time
from credit_simulation import CreditSimulation
import numpy as np

# List all models to be tested
# Their hyper-parameters are defined according the result given by the tuning
# The last value of the tuple is a binary indicating if it is a classifier (1) or a SA model (0)
MODELS = [
    # ("CoxPH_gradient", CoxPHSurvivalAnalysis(alpha=100), 0),
    # ("LR", LogisticRegression(n_jobs=-1, max_iter=2400, C=1.623776739188721, tol=9.999999999999999e-06, random_state=42, class_weight='balanced'), 1),
    # ("LR_to_define_time_params", LogisticRegression(n_jobs=-1, max_iter=1000, random_state=42), 1),
    # ("IPCRidge", IPCRidge(alpha=100, tol=0.0001, random_state=42), 0),
    ("CPH", CPHLifelinesWrapper(penalizer=1.4677992676220695, l1_ratio=0.6), 0),
    # ("CPH_AUSC", CPHLifelinesWrapper(penalizer=1.4677992676220695, l1_ratio=0.6), 0),
    # ("CPH", CoxPHSurvivalAnalysis(alpha=10, tol=0.01), 0),
    # ("Cox's PH_to_define_time_params", CoxPHSurvivalAnalysis(alpha=100), 0),
    # ("Cox's net PH", CoxnetSurvivalAnalysis(fit_baseline_model=True, tol=0.0001, l1_ratio=1, alphas=None), 0),
    # ("XGB", XGBClassifier(subsample=0.7, reg_lambda=1.2, reg_alpha=0.2, n_estimators=3100, learning_rate=0.0049, max_depth=5, gamma=0.3, colsample_bytree=0.9, random_state=42, n_jobs=-1, device='cuda'), 1),
    # ("RSF_punctual", RandomSurvivalForest(max_depth=4, min_samples_split=10, min_samples_leaf=90, n_estimators=200, bootstrap=True, random_state=42, n_jobs=-1), 0),
    # ("RSF_AUSC", RandomSurvivalForest(max_depth=4, min_samples_split=10, min_samples_leaf=90, n_estimators=200, bootstrap=True, random_state=42, n_jobs=-1), 0),
    # ("RSF_punctual", RangerForestSurvivalWrapper(split_rule='logrank', sample_fraction=0.3, n_estimators=100, mtry=10, min_node_size=10, max_depth=3, n_jobs=-1), 0),
    # ("RSF_AUSC", RangerForestSurvivalWrapper(split_rule='logrank', sample_fraction=0.3, n_estimators=100, mtry=10, min_node_size=10, max_depth=3, n_jobs=-1), 0)
    # ("RSF_grad_diff", RandomSurvivalForest(max_depth=4, min_samples_split=10, min_samples_leaf=90, n_estimators=200, bootstrap=True, random_state=42, n_jobs=-1), 0),
    ]

INPUT_PATH = '../data/LCData_accptd-processed.parquet'
PLOT_SURVIVAL_CURVE: bool = False         # If set to True, the simulation will print the predicted survival curves in each iteration
N_SURV_FUNC: int = 5000                   # Only useful when PLOT_SURVIVAL_CURVE is set to true; defines the number of functions that will appear on the graphics
SAMPLE: bool = False                      # If set to True, only part of the whole data will be used - useful to make fast tests
TERM60: bool = 0                          # Selects the contract length of the observations considered in the experiment. Could be either 36 (TERM60 = 0) or 60 (TERM60 = 1)
DEFAULTER_HARM_FACTOR = 1                 # Includes a multiplier to the prejudice caused by defaulters
PRESETTING_EXPERIMENT: bool = False       # If set to True, restricts the time window used to the simulation - used to define the RSF output technique (either AUSC or punctual)
if PRESETTING_EXPERIMENT:
    START_DATE = pd.to_datetime('2012-08-01')
    FINAL_DATE = pd.to_datetime('2014-05-01')
else:
    START_DATE = pd.to_datetime('2012-08-01')
    FINAL_DATE = pd.to_datetime('2018-12-01')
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
        # Standard data
        self.models: list = models
        self.n_surv_func: int = n_surv_func
        self.input_path: str = input_path
        self.plot_survival_curve: bool = plot_survival_curve
        self.sample: bool = sample
        self.term60: bool = term60
        # Default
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

        # Remove censored observations
        issue_d_censoring_date = self.data['issue_d'].max() # 2018-12-01
        print(f"The last issued loan was registered on: {issue_d_censoring_date}")
        last_pymnt_censoring_date = self.data['last_pymnt_d'].max()
        print(f"The last date captured by the database is (considering max of last_pymnt_d): {last_pymnt_censoring_date}") # 2019-03

        # Only keep the data that is not completely censured - they had at least four observable months
        temp = self.data[self.data['last_pymnt_d'] < issue_d_censoring_date].copy() # Being conservative and cutting by the last issue date
        removed_due_censoring_count = len(self.data) - len(temp)
        print(f"Removed {removed_due_censoring_count} samples due censoring.")
        print(f"Comparing lengths:\nOriginal: {len(self.data)}\nNew: {len(temp)}")
        self.data = temp # Updating the original data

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
        if PRESETTING_EXPERIMENT:
            thresholds_to_test = [0]
        else:
            thresholds_to_test = [0, 1, 2, 3, 4] 
        for model_name, model, clf in self.models:
            for threshold_definition in thresholds_to_test:
                # Print the model name
                print('='*50)
                print(f'Model: {model}')
                print(f'Model Name: {model_name}')

                # Define the preprocessor pipeline
                if clf:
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

                if clf:
                    model_instance: ClfModel = ClfModel(model_name, pipeline, self.data)
                else:
                    model_instance: SAModel = SAModel(model_name, pipeline, self.data, n_surv_func=self.n_surv_func)
                
                if not PRESETTING_EXPERIMENT:
                    print(f"THRESHOLD DEFINITION: {threshold_definition}.")
                else:
                    print(f"PRELIMINARY EXPERIMENT")
                print(f"DEFAULTERS HARM: {DEFAULTER_HARM_FACTOR}")
                credit_simulation_instance = CreditSimulation(
                    model=model_instance, sa=(not clf), plot_surv_curve=self.plot_survival_curve, threshold_definition=threshold_definition,
                    start_date=START_DATE, final_date=FINAL_DATE, y_gap=Y_GAP, is_sample=self.sample, is_term60=TERM60,
                    defaulter_harm_factor=DEFAULTER_HARM_FACTOR, presetting_experiment=PRESETTING_EXPERIMENT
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
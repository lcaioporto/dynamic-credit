import os
import numpy as np
os.environ['PYTHONHASHSEED'] = '42'
np.random.seed(42)
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
import sys
sys.path.append('.')
from Pipelines.functions.clf_functions import ClfModel
from Pipelines.functions.sa_functions import SAModel
from Pipelines.functions.cph_wrapper import CPHLifelinesWrapper
from Pipelines.functions.xgboost_aft_wrapper import XGBoostAFTSurvivalWrapper
from time_cv import GroupTimeSeriesSplit
from OOTWrappers import TimeCensoredClassifierWrapper, TimeCensoredSurvivalWrapper
from scipy.stats import loguniform, uniform, randint
from Pipelines.functions.utils import Utils
import subprocess

# Global variables
import argparse
parser = argparse.ArgumentParser(description="Model tuning")
validation_group = parser.add_mutually_exclusive_group(required=True)
validation_group.add_argument(
    '--oot', 
    action='store_true', 
    help="Run the tuning using an OOT cross-validation strategy (GroupTimeSeriesSplit)."
)
validation_group.add_argument(
    '--oos', 
    action='store_true', 
    help="Run the tuning using an OOS cross-validation strategy (KFold)."
)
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
    '--no_sw',
    action='store_true',
    help="If passed, sample weights will be ignored during training."
)

args = parser.parse_args()
OOT = args.oot
SKIP_XGB_AFT = args.skip_xgb_aft
ONLY_XGB_AFT = args.only_xgb_aft
ONLY_CPH = args.only_cph
SAMPLE = args.sample
NO_SW = args.no_sw
if OOT:
    print(f"Running tuning with the OOT cross-validation strategy")
else:
    print(f"Running tuning with the OOS cross-validation strategy")
if SKIP_XGB_AFT: print("Skipping the XGB_AFT model.")
if ONLY_XGB_AFT: print("Running ONLY the XGB_AFT model.")
if ONLY_CPH: print("Running ONLY the CPH model.")
if SAMPLE: print("Using only a small part of the data for fast testing.")
if NO_SW: print("Skipping sample weights during training.")
TYPES = [1, 0] # 0 refers to tuning SA models and 1 to tuning classifiers
if ONLY_XGB_AFT or ONLY_CPH:
    TYPES = [0] # Override to only run SA models if the flag is active
N_JOBS = -1    # Parallellism
N_ITER = 100

# Without features: grade, sub_grade and installment
MODEL_FEATURES = [
    'acc_now_delinq', 'acc_open_past_24mths',
    'annual_inc', 'avg_cur_bal',
    'bc_open_to_buy', 'bc_util', 'delinq_2yrs', 'delinq_amnt', 'dti',
    'emp_length', 'fico_range_high', 'fico_range_low', 'inq_last_6mths',
    'loan_amnt', 'mo_sin_old_il_acct',
    'mo_sin_old_rev_tl_op', 'mo_sin_rcnt_rev_tl_op', 'mo_sin_rcnt_tl',
    'mort_acc', 'mths_since_last_delinq', 'mths_since_last_major_derog',
    'mths_since_last_record', 'mths_since_recent_bc',
    'mths_since_recent_bc_dlq', 'mths_since_recent_inq',
    'mths_since_recent_revol_delinq', 'num_accts_ever_120_pd',
    'num_actv_bc_tl', 'num_actv_rev_tl', 'num_bc_sats', 'num_bc_tl',
    'num_il_tl', 'num_op_rev_tl', 'num_rev_accts', 'num_rev_tl_bal_gt_0',
    'num_sats', 'num_tl_120dpd_2m', 'num_tl_30dpd', 'num_tl_90g_dpd_24m',
    'num_tl_op_past_12m', 'open_acc', 'pct_tl_nvr_dlq', 'percent_bc_gt_75',
    'pub_rec', 'pub_rec_bankruptcies', 'revol_bal', 'revol_util',
    'tax_liens', 'tot_coll_amt', 'tot_cur_bal', 'tot_hi_cred_lim',
    'total_acc', 'total_bal_ex_mort', 'total_bc_limit',
    'total_il_high_credit_limit', 'total_rev_hi_lim', 'addr_state',
    'purpose', 'home_ownership', 'title',
    'f_initial_list_status'
    ]

META_COLUMNS = ['issue_d', 'last_pymnt_d', 'label', 'profit', 'group']
FULL_COLUMNS = list(set(MODEL_FEATURES + META_COLUMNS))

print("Importing data...")
# Read data
input_file_path = '../data/LCData_accptd-processed.parquet'
data = pd.read_parquet(input_file_path)
if SAMPLE: data = data.sample(frac=0.01, random_state=42)
print("Data successfully imported!")

print("Processing data...")

# Dropping useless column 'verification_status'
data.drop(columns=['verification_status'], inplace=True)

# Adapt date format - Transform to pandas datetime type
data['issue_d'] = pd.to_datetime(data['issue_d'], format='%b-%Y')
data['last_pymnt_d'] = pd.to_datetime(data['last_pymnt_d'], format='%b-%Y')

# Select just terms of 36 months
data = data[data["term60"] == 0]
data = data.drop(columns = ["term60"])

data['title'] = data['title'].str.strip().str.lower()

# Removing wrongly labeled data (presented negative profit but was considered a good payer)
inconsistent_mask = (data['label'] == 0) & (data['profit'] < 0)
print(f"Dropping {inconsistent_mask.sum()} rows with negative profit marked as good payers.")
data = data.loc[~inconsistent_mask].reset_index(drop=True)

# There is a list of 60 observations that present NaN values at all the following features in our experiments period:
# 'mo_sin_rcnt_tl', 'num_accts_ever_120_pd', 'num_actv_bc_tl', 'num_actv_rev_tl', 'num_bc_tl', 'num_il_tl', 'num_op_rev_tl', 'num_rev_tl_bal_gt_0',
# 'num_tl_30dpd', 'num_tl_90g_dpd_24m', 'num_tl_op_past_12m', 'tot_coll_amt', 'tot_cur_bal', 'tot_hi_cred_lim', 'total_il_high_credit_limit', 'total_rev_hi_lim'
# To avoid noisy data, these 60 will be removed
# And there is one unique outlier in which both 'mo_sin_rcnt_rev_tl_op' and 'mo_sin_rcnt_rev_tl_op' are NaN. It will also be removed.
data = data.dropna(subset=['num_accts_ever_120_pd', 'mo_sin_rcnt_rev_tl_op'])

# Classify features

# Binary features
binary_features = data.select_dtypes(include=['int']).columns
binary_features = binary_features.drop(['label'])

# Numeric features
numeric_features = data.select_dtypes(include=['float']).columns

# Remove 'int_rate', 'profit' and 'installment'
numeric_features = numeric_features.drop(['int_rate', 'profit', 'installment'])

# Categorical features
categorical_features = data.select_dtypes(include=['object']).columns
# Remove 'sub_grade' and 'grade'
categorical_features = categorical_features.difference(['sub_grade', 'grade'])
# Less or equal 7 classes - use one hot encoder
ohe_cat_feats = [col for col in categorical_features if len(data[col].unique()) <= 7]
# More than 7 classes - use target encoder
te_cat_feats = [col for col in categorical_features if len(data[col].unique()) > 7]
te_cat_feats.remove('id')
categorical_features = categorical_features.drop('id')

print(f"Numeric features: {numeric_features}")
print(f"OHE categorical features: {ohe_cat_feats}")
print(f"TE categorical features: {te_cat_feats}")
print(f"Binary features: {binary_features}")

# Group by issue day

# Associate an integer to each unique value in "issue_d" column
# in order to group all the equal values together. This will be
# used into the Time Split Cross Validation.
# Get unique date values from the "issue_d" column
date_values = data["issue_d"].unique()
# Sort the date values in descending order
date_values = np.sort(date_values)
# Create a dictionary to encode each unique date value to its index
date_encoding = {d: i for i, d in enumerate(date_values)}
# Replace the date values in the "issue_d" column with their corresponding index values
data["group"] = data["issue_d"].map(date_encoding)
# Sort the data frame by the group (and id to ensure reproducibility)
data = data.sort_values(by=['group', 'id'])

# Define cross-validation strategy based on the OOT flag
if OOT:
    cv_strategy = GroupTimeSeriesSplit(n_splits=5, test_size=1) # Time-dependent cross-validation
else:
    cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42) # Random cross-validation

print("Data sucessfully preprocessed!")

# Define train and test dates inside the validation period
X_train_start_date = pd.to_datetime('2012-09-01')
X_train_end_date = pd.to_datetime('2014-08-01')
y_train_date = X_train_end_date + pd.DateOffset(months=1) # current date
test_date = y_train_date

# Define the output directory
if OOT:
    output_dir_root = "Tuning/tuning_out/OOT"
else:
    output_dir_root = "Tuning/tuning_out/OOS"

if NO_SW:
    output_dir_root = f"{output_dir_root}/no_sw"
else:
    output_dir_root = f"{output_dir_root}/with_sw"

# Ensure the output directory exist
os.makedirs(f"{output_dir_root}", exist_ok=True)

# Prepare data for the loop - filter it within the validation period
mask_cv_period = (data['issue_d'] >= X_train_start_date) & (data['issue_d'] <= X_train_end_date)
data_cv = data.loc[mask_cv_period, FULL_COLUMNS].copy()

# Extract static elements for the 'fit' call
X_cv = data_cv                            # Contains everything
y_cv_static = data_cv['label'].to_numpy() # Only for scoring against ground truth for the classifiers
groups_cv = data_cv['group'].to_numpy()

# Verify possible GPU disponibility
try:
    subprocess.check_output('nvidia-smi')
    gpu_available = True
    print(">> GPU detected. XGBoost will run on CUDA.")
except Exception:
    gpu_available = False
    print(">> No GPU detected. XGBoost will run on CPU.")

# Define the device
xgb_device = 'cuda' if gpu_available else 'cpu'

for is_clf in TYPES:
    if is_clf:
        model_instance = ClfModel(name="", pipeline=None, data=data, train_test_columns=MODEL_FEATURES)
    else:
        model_instance = SAModel(name="", pipeline=None, data=data, train_test_columns=MODEL_FEATURES)

    model_instance.set_train_data(X_train_start_date, X_train_end_date, y_train_date, is_term60=False, hyperparameters_tuning=True)
    model_instance.set_test_data(test_date, hyperparameters_tuning=True)
    
    # y_train_censored contains information censured by y_date
    X_train, y_train_censored = model_instance.X_train, model_instance.y_train
    X_test, y_test = model_instance.X_test, model_instance.y_test

    # Define the preprocessor
    if is_clf:
        preprocessor = Utils.set_preprocessor_pipeline(numeric_features, ohe_cat_feats, te_cat_feats, binary_features)
    else:
        preprocessor = Utils.set_preprocessor_pipeline(numeric_features, ohe_cat_feats, [], binary_features)

    # Hyperparameters grid search
    lr_params = {
        "model__C": loguniform(1e-4, 1e4),
        'model__tol': loguniform(1e-5, 1e-1)
    }
    xgb_params = {
        "model__n_estimators": np.arange(100, 10000, 200),
        "model__max_depth": [2, 3, 5, 7, 9],
        "model__learning_rate": np.arange(1e-04, 1e-02 + 1e-05, 3e-04),
        "model__subsample": [0.7, 0.8, 0.9],
        "model__colsample_bytree": [0.7, 0.8, 0.9],
        "model__gamma": [0, 0.1, 0.2, 0.3, 0.4],
        "model__reg_alpha": [0, 0.1, 0.2, 0.3, 0.4], # L1 reg
        "model__reg_lambda": [1, 1.2, 1.4], # L2 reg
        "model__scale_pos_weight": randint(3, 9), # Class imbalance
        "model__min_child_weight": randint(1, 10)
    }
    cph_params = {
        'model__penalizer': loguniform(1e-2, 1e4),
    }
    n_features = X_train.shape[1]
    xgbaft_params = {
        "model__n_estimators": np.arange(100, 1000, 100),
        "model__learning_rate": np.arange(1e-03, 1e-01, 1e-02),
        "model__max_depth": [3, 5, 7, 9],
        "model__aft_loss_distribution": ["normal", "logistic", "extreme"],
        "model__subsample": [0.7, 0.8, 0.9],
        "model__colsample_bytree": [0.7, 0.8, 0.9]
    }

    # Scorers
    roc_auc_scorer = 'roc_auc'
    ausc_custom_scorer = SAModel.ausc_custom_scorer

    combinations = []
    if is_clf:
        combinations = [
            ("LR", preprocessor, LogisticRegression(n_jobs=1, max_iter=2400, class_weight='balanced'), lr_params, roc_auc_scorer),
            ("XGB", preprocessor, XGBClassifier(n_jobs=1, random_state=42, device=xgb_device), xgb_params, roc_auc_scorer),
        ]
    else:
        if ONLY_XGB_AFT:
            combinations = [
                ("XGB_AFT", preprocessor, XGBoostAFTSurvivalWrapper(n_jobs=N_JOBS, random_state=42, device=xgb_device), xgbaft_params, SAModel.ausc_custom_scorer_xgb_aft)
            ]
        elif ONLY_CPH:
            combinations = [
                ("CPH", preprocessor, CPHLifelinesWrapper(), cph_params, ausc_custom_scorer),
            ]
        else:
            combinations = [
                ("CPH", preprocessor, CPHLifelinesWrapper(), cph_params, ausc_custom_scorer),
            ]
            if not SKIP_XGB_AFT:
                combinations.append(
                    ("XGB_AFT", preprocessor, XGBoostAFTSurvivalWrapper(n_jobs=N_JOBS, random_state=42, device=xgb_device), xgbaft_params, SAModel.ausc_custom_scorer_xgb_aft)
                )
    # List to save the output (scores)
    res = pd.DataFrame(columns=['Model', 'CV Score', 'Test Score'])
    best_params = {}
    all_detailed_results = []

    for title, preprocess, model, params, scorer in combinations:
        # Define the pipeline
        base_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        
        if OOT:
            if is_clf:
                final_estimator = TimeCensoredClassifierWrapper(
                    base_estimator=base_pipeline,
                    feature_columns=MODEL_FEATURES,
                    is_term60=False,
                    use_sample_weights=not NO_SW
                )
            else:
                final_estimator = TimeCensoredSurvivalWrapper(
                    base_estimator=base_pipeline,
                    feature_columns=MODEL_FEATURES,
                    is_term60=False,
                    use_sample_weights=not NO_SW
                )
            new_params = {f"base_estimator__{k}": v for k, v in params.items()}

            # X_cv contains information of all features necessary to define the sample weights and the censured labels within the wrappers
            if is_clf:
                X_fit, y_fit = X_cv, y_cv_static
            else:
                # We need to take the y_fit from within the model_instace for the SA models due to its specific format
                # Here, the y cannot be a simple list
                X_fit, y_fit = X_cv, model_instance.y_train_true

        else: # OOS logic
            final_estimator = base_pipeline
            new_params = params
            # X_train contains only the features ready to train
            # y_train_censored contains information censured by y_date (2014-05-01)
            X_fit, y_fit = X_train, y_train_censored

            weights_fit = model_instance.sample_weights.loc[X_train.index].to_numpy()

        # Properly define the number of jobs for each model
        if (title == "XGB" and gpu_available) or (title == "CPH") or (title == "XGB_AFT"):
            cv_n_jobs = 1
            print(f"Enforcing n_jobs=1 for {title}.")
        else:
            cv_n_jobs = N_JOBS

        rs = RandomizedSearchCV(
            final_estimator,
            param_distributions=new_params,
            n_iter=N_ITER,
            scoring=scorer,
            cv=cv_strategy,
            n_jobs=cv_n_jobs,
            random_state=0,
            error_score='raise'
        )
        # Fit the random search
        print(f"Fitting RS for {title}...")
        if OOT:
            rs.fit(X_fit, y_fit, groups=groups_cv)
        else:
            if not NO_SW:
                rs.fit(X_fit, y_fit, model__sample_weight=weights_fit)
            else:
                rs.fit(X_fit, y_fit)
        
        print("Fitting finished!")

        model_dir = os.path.join(output_dir_root, title)
        os.makedirs(model_dir, exist_ok=True)
        
        # Process and save detailed CV results as CSV
        rs_df = pd.DataFrame(rs.cv_results_)
        rs_df['Model'] = title  # Keep the model name for the visual output
        
        cols = ['Model', 'params', 'mean_test_score', 'std_test_score']
        split_cols = [c for c in rs_df.columns if 'split' in c and 'test_score' in c]
        cols.extend(sorted(split_cols))
        remaining_cols = [c for c in rs_df.columns if c not in cols]
        rs_df = rs_df[cols + remaining_cols] # Reorder columns for readability
        
        detailed_txt_path = os.path.join(model_dir, "detailed_cv_results.txt")
        with open(detailed_txt_path, 'w') as f:
            f.write(rs_df.to_string())
        
        # Calculate final test scores
        if is_clf:
            y_hat_test = rs.best_estimator_.predict_proba(X_test)[:, 1]
            test_score = roc_auc_score(y_test, y_hat_test)
        else:
            test_score = scorer(rs.best_estimator_, X_test, y_test)

        cv_score = rs.best_score_
        best_index = rs.best_index_
        cv_std = rs.cv_results_['std_test_score'][best_index] # Extract stability metric

        # Clean parameters and save to JSON
        clean_params = {}
        for k, v in rs.best_params_.items():
            clean_key = k.replace('base_estimator__model__', '').replace('model__', '')
            clean_params[clean_key] = v
            
        Utils.save_dict_as_json(
            dict=clean_params,
            file_dir=model_dir,
            file_name="best_params"
        )
        
        # Save Performance Summary to JSON
        performance_summary = {
            "Model": title,
            "CV_Mean_Score": float(cv_score),
            "CV_Std_Score": float(cv_std),
            "Test_Score": float(test_score)
        }
        Utils.save_dict_as_json(
            dict=performance_summary,
            file_dir=model_dir,
            file_name="performance_summary"
        )

        print(f"Best params for {title}:\n{rs.best_params_}")
        print(f"===== Model {title} finished =====")
        
        new_row = pd.Series({'Model': title, 'CV Score': cv_score, 'Test Score': test_score})
        res = pd.concat([res, new_row.to_frame().T], ignore_index=True)
    
    print(f'\nOverall Results Summary:\n{res}\n')
    print(f"Tuning finished for {'classifiers' if is_clf else 'SA models'}!")
    print("="*50)
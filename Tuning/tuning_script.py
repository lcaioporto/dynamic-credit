import os
import numpy as np
os.environ['PYTHONHASHSEED'] = '42'
np.random.seed(42)
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, make_scorer
from sklearn.model_selection import cross_val_score, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder, OneHotEncoder
from sklearn.model_selection import KFold
import scipy.stats as stats
from sklearn.feature_selection import VarianceThreshold
# from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis, IPCRidge
# from sksurv.svm import FastSurvivalSVM, FastKernelSurvivalSVM
# from sksurv.ensemble import RandomSurvivalForest
# from skranger.ensemble import RangerForestSurvival
import sys
sys.path.append('.')
from Pipelines.functions.clf_functions import ClfModel
from Pipelines.functions.sa_functions import SAModel
from Pipelines.functions.cph_wrapper import CPHLifelinesWrapper
from Pipelines.functions.rangersf_wrapper import RangerForestSurvivalWrapper
from time_cv import GroupTimeSeriesSplit
from scipy.stats import uniform, randint, loguniform

# Global variables
import argparse
parser = argparse.ArgumentParser(description="Script for model tuning")
# Demand the --oot argument
parser.add_argument(
    '--oot', 
    type=str, 
    required=True, 
    choices=['True', 'False', 'true', 'false'],
    help="Set OOT validation strategy: True or False"
)
args = parser.parse_args()
OOT = args.oot.lower() == 'true'
print(f"Script starting with OOT set to: {OOT}")
TYPES = [1, 0] # 1 refers to tuning classifiers and 0 to tuning SA models
SAMPLE = False # If set to True, gets only part of the data - useful for fast tests
N_JOBS = -1 # Parallellism
N_ITER = 100

# Without features: grade, sub_grade and installment
TRAIN_TEST_COLUMNS = [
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
    'f_initial_list_status', 'loan_amnt/annual_inc'
    ]

# Without LC features: 'installment', 'sub_grade' and 'grade'
# Without correlated features: 'fico_range_low', 'num_rev_tl_bal_gt_0', 'open_acc', 'tot_hi_cred_lim'
# TRAIN_TEST_COLUMNS = [
#     'acc_now_delinq', 'acc_open_past_24mths',
#     'annual_inc', 'avg_cur_bal',
#     'bc_open_to_buy', 'bc_util', 'delinq_2yrs', 'delinq_amnt', 'dti',
#     'emp_length', 'fico_range_high', 'inq_last_6mths',
#     'loan_amnt', 'mo_sin_old_il_acct',
#     'mo_sin_old_rev_tl_op', 'mo_sin_rcnt_rev_tl_op', 'mo_sin_rcnt_tl',
#     'mort_acc', 'mths_since_last_delinq', 'mths_since_last_major_derog',
#     'mths_since_last_record', 'mths_since_recent_bc',
#     'mths_since_recent_bc_dlq', 'mths_since_recent_inq',
#     'mths_since_recent_revol_delinq', 'num_accts_ever_120_pd',
#     'num_actv_bc_tl', 'num_actv_rev_tl', 'num_bc_sats', 'num_bc_tl',
#     'num_il_tl', 'num_op_rev_tl', 'num_rev_accts',
#     'num_sats', 'num_tl_120dpd_2m', 'num_tl_30dpd', 'num_tl_90g_dpd_24m',
#     'num_tl_op_past_12m', 'pct_tl_nvr_dlq', 'percent_bc_gt_75',
#     'pub_rec', 'pub_rec_bankruptcies', 'revol_bal', 'revol_util',
#     'tax_liens', 'tot_coll_amt', 'tot_cur_bal',
#     'total_acc', 'total_bal_ex_mort', 'total_bc_limit',
#     'total_il_high_credit_limit', 'total_rev_hi_lim', 'addr_state',
#     'purpose', 'home_ownership', 'title',
#     'f_initial_list_status', 'loan_amnt/annual_inc'
#     ]

TRAIN_TEST_COLUMNS.append("group")

def preprocessor_pipeline(num_feats, ohe_cat_feats, te_cat_feats, bin_feats):
    """This pipeline represents an minimal pipeline that requires no
    tunning. It will return a ColumnTransformer containing pipelines
    for numerical, categorical and binary features, where the binary
    features is just a passthrough.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    ohe_transformer = Pipeline(
        steps=[
            ("ohe", OneHotEncoder(drop='first', handle_unknown="ignore")),
            ("var_thresh", VarianceThreshold(threshold=1e-4))
        ]
    )

    te_transformer = Pipeline(
        steps = [
            ("te", TargetEncoder(random_state=42))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_feats),
            ("ohe_cat", ohe_transformer, ohe_cat_feats),
            ("te_cat", te_transformer, te_cat_feats),
            ("bin", "passthrough", bin_feats),
        ]
    )
    return preprocessor

def show_dataframe(df, file_path):
    with open(file_path, 'w') as file:
        file.write(df.to_string(index=False))

def show_best_params(best_params, file_path):
    with open(file_path, 'w') as file:
        file.write("__________________________________________________\n")
        for model, params in best_params.items():
            file.write(f"Model: {model}\n")
            file.write(f"Best parameters: \n")
            for param, value in params.items():
                file.write(f"{param}: {value}\n")
            file.write("__________________________________________________\n")

def show_final_result(dfs, file_path):
    out_df = pd.DataFrame(columns=['Model', 'CV Score', 'Test Score'])
    for df in dfs:
        for i, r in df.iterrows():
            if 'tuned' in r['Model']:
                new_row = pd.Series({'Model': r['Model'], 'CV Score': f"{r['CV Score']:.5f}", 'Test Score': f"{r['Test Score']:.5f}"})
                out_df = pd.concat([out_df, new_row.to_frame().T], ignore_index=True)
    show_dataframe(out_df, file_path)

print("Importing data...")
# Read data
input_file_path = '../data/LCData_accptd-processed.parquet'
# input_file_path = '../LCData_accptd-processed.parquet' # Remote run
data = pd.read_parquet(input_file_path)
if SAMPLE: data = data.sample(frac=0.1, random_state=42)
print("Data successfully imported!")

print("Processing data...")
data.drop(columns=['verification_status'], inplace=True)
data['loan_amnt/annual_inc'] = np.where(
            data['annual_inc'] != 0,
            data['loan_amnt']/data['annual_inc'],
            999999
        )

# Adapt date format - Transform to pandas datetime type
data['issue_d'] = pd.to_datetime(data['issue_d'], format='%b-%Y')
data['last_pymnt_d'] = pd.to_datetime(data['last_pymnt_d'], format='%b-%Y')

# Select just terms of 36 months
data = data[data["term60"] == 0]
# data = data.drop(columns = ["term60", 'fico_range_low', 'num_rev_tl_bal_gt_0', 'open_acc', 'tot_hi_cred_lim']) # Use this in case of removing high-correlated features
data = data.drop(columns = ["term60"])

# Classify features

# Binary features
binary_features = data.select_dtypes(include=['int']).columns
binary_features = binary_features.drop(['label'])

# Numeric features
numeric_features = data.select_dtypes(include=['float']).columns

# Remove 'int_rate', 'profit' and 'installment'
numeric_features = numeric_features.drop(['int_rate', 'profit', 'installment'])
print(f"NUMERICAL FEATS: {list(numeric_features)}")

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

print(f"CATEGORICAL FEATS: {list(categorical_features)}")
print(f"OHE FEATS: {ohe_cat_feats}")
print(f"TE FEATS: {te_cat_feats}")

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
    cv_strategy = GroupTimeSeriesSplit(n_splits=5, gap=2, max_train_size=8, test_size=1) # Time-dependent cross-validation
else:
    cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42) # Random cross-validation

print("Data sucessfully processed!")

# Quick check for correlation
corr_matrix = data[numeric_features].corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]
print(f"High correlation features to consider dropping: {to_drop}")


for CLF in TYPES:
    if CLF:
        print("Running tuning for classifiers...")
        # Classifier tuning
        # - LogisticRegression
        # - XGBoost

        # Dates - tune in the period 2012-08 to 2015-08
        clf_X_train_start_date = pd.to_datetime('2012-08-01')
        clf_X_train_end_date = pd.to_datetime('2014-05-01')
        clf_Y_train_date = clf_X_train_end_date
        clf_test_date = clf_Y_train_date + pd.DateOffset(months=2)

        clf_model_instance = ClfModel(
                name="", pipeline=None, data=data, train_test_columns=TRAIN_TEST_COLUMNS
            )
        clf_model_instance.set_train_data(clf_X_train_start_date, clf_X_train_end_date, clf_Y_train_date)
        clf_model_instance.set_test_data(clf_test_date)
        clf_X_train, clf_y_train = clf_model_instance.X_train, clf_model_instance.y_train_true
        clf_X_test, clf_y_test = clf_model_instance.X_test, clf_model_instance.y_test

        # Define groups_train and remove it from the training data
        clf_groups_train = clf_X_train['group']
        clf_X_train.drop('group', axis='columns', inplace=True)
        clf_X_test.drop('group', axis='columns', inplace=True)

        # Evaluate the distribution of the data
        print(f"y_train: {clf_y_train}")
        n_pos = sum(clf_y_train)
        n_neg = len(clf_y_train) - n_pos
        print(f"N_neg / n_pos: {n_neg/n_pos:.4f}")
        print(f"N SAMPLES IN TRAIN: {len(clf_y_train)}.\nQUANTITY OF POSITIVE LABELS: {n_pos}.\nPERCENTAGE: {n_pos/len(clf_y_train):.2f}")
        print("_________________________________________________________________________________________")
        n_pos = sum(clf_y_test)
        print(f"y_test: {clf_y_test}")
        print(f"N SAMPLES IN TRAIN: {len(clf_y_test)}.\nQUANTITY OF POSITIVE LABELS: {n_pos}.\nPERCENTAGE: {n_pos/len(clf_y_test):.2f}")

        # Define the preprocessor
        preprocessor = preprocessor_pipeline(numeric_features, ohe_cat_feats, te_cat_feats, binary_features)
        preprocessor

        # Define the parameters dictionaries
        # Pipelines parameters
        single_te_params = {"preprocessor__cat__encoder__smooth": stats.uniform(0.20, 0.80)}
        multiple_te_params = {
            f"preprocessor__cat__{cat}__smooth": stats.uniform(0.20, 0.80)
            for cat in categorical_features
        }
        # Model's parameters
        # LR
        lr_params = {
            "classifier__C": np.logspace(-4, 4, 20), 
            'classifier__tol': np.logspace(-5, -1, 5)
        }
        # XGBoost
        xgb_params = {
            "classifier__n_estimators": np.arange(100, 10000, 200),
            "classifier__max_depth": [2, 3, 5, 7, 9],
            "classifier__learning_rate": np.arange(1e-04, 1e-02 + 1e-05, 3e-04),
            "classifier__subsample": [0.7, 0.8, 0.9],
            "classifier__colsample_bytree": [0.7, 0.8, 0.9],
            "classifier__gamma": [0, 0.1, 0.2, 0.3, 0.4],
            "classifier__reg_alpha": [0, 0.1, 0.2, 0.3, 0.4], # L1 reg
            "classifier__reg_lambda": [1, 1.2, 1.4], # L2 reg
            "classifier__scale_pos_weight": randint(3, 9), # Class imbalance
            "classifier__min_child_weight": randint(1, 10)
        }
        # Scorer
        # clf_roc_auc_scorer = make_scorer(roc_auc_score, needs_proba=True)
        clf_roc_auc_scorer = 'roc_auc'

        unique, counts = np.unique(clf_y_train, return_counts=True)

        print("Train target vector")
        for label, count in zip(unique, counts):
            print(f"Class {label}: {count}")
        print("_______________________________________________")
        if OOT:
            for train_idx, test_idx in cv_strategy.split(clf_X_train, clf_y_train, groups=clf_groups_train):
                # Extract train and test labels using NumPy indexing
                train_labels = clf_y_train[train_idx]
                test_labels = clf_y_train[test_idx]

                print(f"Train indexes: {train_idx[0]}-{train_idx[-1]}")
                print(f"Test indexes: {test_idx[0]}-{test_idx[-1]}")

                # Count occurrences of each class in train and test labels
                unique_train, counts_train = np.unique(train_labels, return_counts=True)
                unique_test, counts_test = np.unique(test_labels, return_counts=True)
                
                # Print the counts in a readable format
                print("Train Labels:")
                for label, count in zip(unique_train, counts_train):
                    print(f"Class {label}: {count}")
                
                print("Test Labels:")
                for label, count in zip(unique_test, counts_test):
                    print(f"Class {label}: {count}")
                print("____________________________________________")


        clf_combinations = [
            # LR
            # ("LR_default", preprocessor, LogisticRegression(n_jobs=N_JOBS, max_iter=1200), []),
            ("LR_tuned", preprocessor, LogisticRegression(n_jobs=N_JOBS, max_iter=2400, class_weight='balanced'), [lr_params]),
            # XGBoost
            # ("XGBoost_default", preprocessor, XGBClassifier(n_jobs=N_JOBS, random_state=42), []),
            ("XGBoost_tuned", preprocessor, XGBClassifier(n_jobs=N_JOBS, random_state=42), [xgb_params]),
        ]

        # Run random search to tune hyperparameters

        # List to save the output (scores)
        clf_res = pd.DataFrame(columns=['Model', 'CV Score', 'Test Score'])
        best_params = {}
        all_detailed_results = []

        for title, preprocess, model, params in clf_combinations:
            # Define the classifier pipeline
            clf = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", model),
                ]
            )
            if params != []:
                # Define the dictionary of parameters
                params_dict = {}
                for p in params:
                    params_dict.update(p)
                # Tune hyper-parameters in params_dict dictionary
                # using random search and times series split for cross validation
                rs = RandomizedSearchCV(
                    clf,
                    param_distributions=params_dict,
                    n_iter=N_ITER,
                    scoring=clf_roc_auc_scorer,
                    cv=cv_strategy,
                    n_jobs=N_JOBS,
                    random_state=0,
                )
                # Fit the random search
                print(f"Fitting RS for {title}...")
                if OOT:
                    rs.fit(clf_X_train, clf_y_train, groups=clf_groups_train)
                else:
                    rs.fit(clf_X_train, clf_y_train)
                print("Fitting finished!")

                rs_df = pd.DataFrame(rs.cv_results_)
                rs_df['Model'] = title
                all_detailed_results.append(rs_df)

                # Use the best estimator to predict in the test data
                clf_y_hat_test = rs.best_estimator_.predict_proba(clf_X_test)[:, 1]
                # Evaluate the performance of the best estimator using ROC AUC
                test_score = roc_auc_score(clf_y_test, clf_y_hat_test)
                # Get the cross validation score
                cv_score = rs.best_score_
                # Append the best parameters to the best_params dictionary
                best_params[title] = rs.best_params_
                
            else:
                # No params to tune, just evaluate the model using cross validation
                cv_results = cross_val_score(
                        clf,
                        clf_X_train,
                        clf_y_train,
                        groups=clf_groups_train,
                        scoring=clf_roc_auc_scorer,
                        cv=cv_strategy,
                    )
                # Get the cross validation score
                cv_score = cv_results.mean()
                # Fit the model in the training data
                clf.fit(clf_X_train, clf_y_train)
                # Evaluate the model in the test data using ROC AUC
                clf_y_hat_test = clf.predict_proba(clf_X_test)[:, 1]
                test_score = roc_auc_score(clf_y_test, clf_y_hat_test)
            
            print(f"Best params for {title}:\n{best_params[title]}")
            print(f"===== Model {title} finished =====")
            
            # Append the results
            new_row = pd.Series({'Model': title, 'CV Score': cv_score, 'Test Score': test_score})
            clf_res = pd.concat([clf_res, new_row.to_frame().T], ignore_index=True)

        # Print the results
        print(f'Clf res:\n{clf_res}\n')
        print(f'Best params: {best_params}')
        os.makedirs("temporary_out/", exist_ok=True)
        with open(f'temporary_out/clf_best_params_{OOT}.txt', 'w') as f:
            f.write(str(best_params))
            f.write("\n\n")
            f.write(clf_res.to_string())

        final_detailed_df = pd.concat(all_detailed_results, ignore_index=True)
        cols = ['Model', 'params', 'mean_test_score', 'std_test_score']
        split_cols = [c for c in final_detailed_df.columns if 'split' in c and 'test_score' in c]
        cols.extend(sorted(split_cols))
        remaining_cols = [c for c in final_detailed_df.columns if c not in cols]
        final_detailed_df = final_detailed_df[cols + remaining_cols]

        # Save to CSV
        with open(f'temporary_out/clf_detailed_results_{OOT}.txt', 'w') as f:
            f.write(final_detailed_df.to_string())

        print("Classifiers tuning finished!")
        print("="*50)

    else:
        # Survival analysis tuning
        # - Cox's PH
        # - Random Survival Forest
        print("Running tuning for the SA models...")
        # Set train and test data

        # Dates - tune in the period 2012-08 to 2015-08
        sa_start_train_date = pd.to_datetime('2012-08-01')
        sa_end_train_date = pd.to_datetime('2014-05-01')
        sa_y_train_date = sa_end_train_date
        sa_test_date = sa_end_train_date + pd.DateOffset(months=2)

        sa_model_instance = SAModel(
                name="", pipeline=None, data=data, train_test_columns=TRAIN_TEST_COLUMNS
            )
        sa_model_instance.set_train_data(sa_start_train_date, sa_end_train_date, sa_y_train_date, hyperparameters_tuning=True)
        sa_model_instance.set_test_data(sa_test_date)
        train_cov_data, train_survival_data = sa_model_instance.X_train, sa_model_instance.y_train_true
        test_cov_data, test_survival_data = sa_model_instance.X_test, sa_model_instance.y_test

        print(f"TRAIN SURVIVAL DATA: {train_survival_data}")
        cont = 0
        for i in train_survival_data:
            if i[0] == True:
                cont += 1
        print(f"N SAMPLES IN TRAIN: {len(train_survival_data)}.\nQUANTITY OF POSITIVE LABELS: {cont}. PERCENTAGE: {cont/len(train_survival_data):.2f}")
        print("_________________________________________________________________________________________")
        print(f"TEST SURVIVAL DATA: {test_survival_data}")
        cont = 0
        for i in test_survival_data:
            if i[0] == True:
                cont += 1
        print(f"N SAMPLES IN TRAIN: {len(test_survival_data)}.\nQUANTITY OF POSITIVE LABELS: {cont}. PERCENTAGE: {cont/len(test_survival_data):.2f}")

        # Define variables and parameters to tune

        # Define groups_train and remove it from the training data
        sa_groups_train = train_cov_data['group']
        train_cov_data.drop('group', axis='columns', inplace=True)
        test_cov_data.drop('group', axis='columns', inplace=True)
        n_groups = len(sa_groups_train.unique())
        print(f'N groups: {n_groups}')


        # Define the preprocessor - Ignore target encoding
        # Important observation: in the case, there's no missing values in the features previously 
        # selected for target encoding
        preprocessor = preprocessor_pipeline(numeric_features, ohe_cat_feats, [], binary_features)

        # Define the parameters dictionaries
        # Pipelines parameters
        single_te_params = {"preprocessor__cat__encoder__smooth": stats.uniform(0.20, 0.80)}
        multiple_te_params = {
            f"preprocessor__cat__{cat}__smooth": stats.uniform(0.20, 0.80)
            for cat in categorical_features
        }
        # Model's parameters

        # CPH Lifelines
        cox_params = {
            'sa__penalizer': list(np.logspace(-3, 3, 10)),
            'sa__l1_ratio': list(np.linspace(0.1, 1.0, 10))
        }

        # IPCRidge
        ipcr_params = {
            'sa__alpha': np.power(10.0, np.arange(-6, 6)),  # Regularization parameter
            'sa__tol': np.power(10.0, np.arange(-4, 0)),  # Tolerance for optimization convergence
        }

        # Cox's net PH
        coxnet_parameters = {
            'sa__alphas': [[0, 0.25, 0.5, 0.75, 1], None],  # Regularization parameter. 0 is Ridge (L2), 1 is Lasso (L1).
            'sa__l1_ratio': [0.1, 0.25, 0.5, 0.75, 1],  # The mix of L1 and L2 penalties. 0 is pure L2, 1 is pure L1.
            'sa__tol': [1e-3, 1e-4, 1e-5],  # Tolerance for stopping criteria.
        }

        # Random Survival Forest
        # rsf_params = {
        #     'sa__n_estimators': [100, 200, 300],
        #     'sa__min_samples_split': [2, 5, 10],
        #     'sa__min_samples_leaf': np.arange(0, 100, 10),
        #     'sa__max_depth': np.arange(1, 5),
        #     'sa__bootstrap': [True, False]
        # }

        # Grid for Ranger Forest Survival
        n_features = train_cov_data.shape[1]
        rsf_params = {
            "sa__n_estimators": [100, 200, 300, 400, 500, 600],
            "sa__mtry": np.arange(int(np.sqrt(n_features)), n_features // 2 + 1),
            "sa__min_node_size": np.arange(3, 21),
            "sa__max_depth": [3, 5, 8, 11, 14],
            "sa__sample_fraction": np.arange(0.3, 0.9, step=0.2),
            "sa__split_rule": ["logrank", "extratrees"]
        }

        # Fast Kernel Survival SVM
        fkssvm_params = {
            'sa__alpha': np.power(10.0, np.arange(-6, 6)),
            'sa__gamma': np.power(10.0, np.arange(-6, 6)),
            'sa__tol': np.power(10.0, np.arange(-4, 0)),
        }

        # Fast Survival SVM
        fssvm_params = {
            'sa__alpha': np.power(10.0, np.arange(-6, 6)),
            'sa__tol': np.power(10.0, np.arange(-4, 0)),
        }

        # Scorers
        punctual_custom_scorer = SAModel.punctual_custom_scorer
        ausc_custom_scorer = SAModel.ausc_custom_scorer
        svm_roc_auc_scorer = SAModel.svm_custom_scorer

        sa_combinations = [
            # Important OBS.: Let the SVM's in the final of the list
            # Cox's net PH
            # ("cox_net_default", preprocessor,  CoxnetSurvivalAnalysis(fit_baseline_model=True), [], cox_roc_auc_scorer),
            # ("cox_net_tuned", preprocessor, CoxnetSurvivalAnalysis(fit_baseline_model=True), [coxnet_parameters], cox_roc_auc_scorer),
            # Cox's PH
            # ("cox_default", preprocessor, CoxPHSurvivalAnalysis(alpha=100), [], cox_roc_auc_scorer),
            # ("cox_tuned", preprocessor, CoxPHSurvivalAnalysis(), [cox_params], punctual_custom_scorer),
            # CPH Lifelines
            # ("cox_default", preprocessor, CPHLifelinesWrapper(alpha=100), [], cox_roc_auc_scorer),
            ("cox_tuned", preprocessor, CPHLifelinesWrapper(), [cox_params], punctual_custom_scorer),
            ("rsf_tuned", preprocessor, RangerForestSurvivalWrapper(n_jobs=N_JOBS, seed=42), [rsf_params], punctual_custom_scorer),
            # Random Survival Forest
            # ("rsf_default", preprocessor, RandomSurvivalForest(n_jobs=N_JOBS, random_state=42), [], rsf_roc_auc_scorer),
            # ("rsf_tuned", preprocessor, RandomSurvivalForest(n_jobs=N_JOBS, random_state=42), [rsf_params], punctual_custom_scorer),
            # Fast Kernel Survival
            # ("fkssvm_default", preprocessor, FastKernelSurvivalSVM(max_iter=100), [], svm_roc_auc_scorer),
            # ("fkssvm_tuned", preprocessor, FastKernelSurvivalSVM(max_iter=100), [fkssvm_params], svm_roc_auc_scorer),
            # # Fast Survival SVM
            # ("fssvm_default", preprocessor, FastSurvivalSVM(max_iter=100), [], svm_roc_auc_scorer),
            # ("fssvm_tuned", preprocessor, FastSurvivalSVM(max_iter=100), [fssvm_params], svm_roc_auc_scorer),
            # ("IPCRidge_default", preprocessor, IPCRidge(random_state=42), [], svm_roc_auc_scorer),
            # ("IPCRidge_tuned", preprocessor, IPCRidge(random_state=42), [ipcr_params], svm_roc_auc_scorer)
        ]

        # Run random search

        # List to save the output (scores)
        sa_res = pd.DataFrame(columns=['Model', 'CV Score', 'Test Score'])
        best_params = {}
        all_detailed_results = []
        added = 0

        for title, preprocess, model, params, scorer in sa_combinations:
            # Define the classifier pipeline
            sa = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("sa", model),
                ]
            )
            # Add one to the month if svm
            if (('svm' in title or 'IPCRidge' in title) and not added):
                train_survival_data['diff_months'] += 1
                test_survival_data['diff_months'] += 1
                added = 1
            if ('cox' in title):
                # The lifelines library presents instability to work with parallellism
                jobs = 1
            else:
                jobs = N_JOBS
            if params != []:
                # Define the dictionary of parameters
                params_dict = {}
                for p in params:
                    params_dict.update(p)
                # Tune hyper-parameters in params_dict dictionary
                # using random search and times series split for cross validation
                rs = RandomizedSearchCV(
                    sa,
                    param_distributions=params_dict,
                    n_iter=N_ITER,
                    scoring=scorer,
                    cv=cv_strategy,
                    n_jobs=jobs,
                    random_state=0,
                    error_score='raise'
                )
                print(f"Fitting RS for {title}...")
                if OOT:
                    rs.fit(train_cov_data, train_survival_data, groups=sa_groups_train)
                else:
                    rs.fit(train_cov_data, train_survival_data)
                print("Fitting finished!")

                rs_df = pd.DataFrame(rs.cv_results_)
                rs_df['Model'] = title
                all_detailed_results.append(rs_df)

                test_score = scorer(rs.best_estimator_, test_cov_data, test_survival_data)
                cv_score = rs.best_score_
                df_cv_results = pd.DataFrame(rs.cv_results_)
                best_params[title] = rs.best_params_

            else:
                # No params to tune, just evaluate the model using cross validation
                cv_results = cross_val_score(
                        sa,
                        train_cov_data,
                        train_survival_data,
                        groups=sa_groups_train,
                        scoring=scorer,
                        cv=cv_strategy,
                    )
                cv_score = cv_results.mean()
                sa.fit(train_cov_data, train_survival_data)
                test_score = scorer(sa, test_cov_data, test_survival_data)
            
            print(f"Best params for {title}:\n{best_params[title]}")
            print(f"===== Model {title} finished =====")
            
            # Append the results
            new_row = pd.Series({'Model': title, 'CV Score': cv_score, 'Test Score': test_score})
            sa_res = pd.concat([sa_res, new_row.to_frame().T], ignore_index=True)

        print(f"SA res:\n{sa_res}\n")
        print(f"Best params: {best_params}")
        os.makedirs("temporary_out/", exist_ok=True)
        with open(f'temporary_out/sa_best_params_{OOT}.txt', 'w') as f:
            f.write(str(best_params))
            f.write("\n\n")
            f.write(sa_res.to_string())

        final_detailed_df = pd.concat(all_detailed_results, ignore_index=True)
        cols = ['Model', 'params', 'mean_test_score', 'std_test_score']
        split_cols = [c for c in final_detailed_df.columns if 'split' in c and 'test_score' in c]
        cols.extend(sorted(split_cols))
        remaining_cols = [c for c in final_detailed_df.columns if c not in cols]
        final_detailed_df = final_detailed_df[cols + remaining_cols]

        with open(f'temporary_out/sa_detailed_results_{OOT}.txt', 'w') as f:
            f.write(final_detailed_df.to_string())

        print("SA tuning finished!")

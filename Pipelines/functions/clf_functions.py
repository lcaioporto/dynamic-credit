import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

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
    'f_initial_list_status'
    ]

class ClfModel():
    '''
    Train:
        X_train: contains the features of the observations whose issue dates fall between month X_start_date and X_end_date
        y_train: contains the label of the observations in X_train defined in month y_date.
                The observation is only considered to be a defaulter if last_pymnt_d < y_date - 4 and label == 1

    Test:
        X_test: contains the features of the observations whose issue date occured on month test_date
        y_test: simply indicates whether the loan in X_test indeed became a defaulter or not (copies the column label)
    '''
    def __init__(
            self, name: str, pipeline: Pipeline, data: pd.DataFrame = None,
            train_test_columns: list = TRAIN_TEST_COLUMNS,
            ) -> None:
        # Standard data
        self.name: str = name
        self.pipeline: Pipeline = pipeline
        self.data: pd.DataFrame = data
        self.train_test_columns: list = train_test_columns
        # Training data
        self.X_train: pd.DataFrame = None
        self.y_train: np.ndarray = None
        self.y_train_true: np.ndarray = None
        self.y_train_scores: np.ndarray = None
        self.train_profit: np.ndarray = None
        self.train_loan_amnt: np.ndarray = None
        self.train_ids: np.ndarray = None
        self.train_ir: np.ndarray = None
        self.ended_loans_mask: np.ndarray = None
        self.train_sim_profit: np.ndarray = None
        self.train_sim_loan_amnt: np.ndarray = None
        # Testing data
        self.X_test: pd.DataFrame = None
        self.y_test: np.ndarray = None
        self.y_test_true: np.ndarray = None
        self.y_test_scores: np.ndarray = None
        self.test_profit: np.ndarray = None
        self.test_ids: np.ndarray = None
        self.test_ir: np.ndarray = None
        self.test_loan_amnt: np.ndarray = None
        self.test_sim_profit: np.ndarray = None
        self.test_sim_loan_amnt: np.ndarray = None

    def set_train_data(
            self, X_start_date: pd.Timestamp, X_end_date: pd.Timestamp,
            y_date: pd.Timestamp, is_term60: bool, hyperparameters_tuning: bool = False
            ) -> None:
        '''
        Set the train data for the classifier models. It also defines the sample weights used in the fit based on 
        how censured each observation is.
        '''
        # X_train
        X_train = self.data[
            (self.data['issue_d'] >= X_start_date) & (self.data['issue_d'] <= X_end_date)
        ].copy()

        # Initialize y_train
        y_train = X_train.copy()
        self.y_train_true = y_train['label'].to_numpy()

        # Get information of the X_train
        self.train_ids = X_train['id'].to_numpy()
        self.train_ir = X_train['int_rate'].to_numpy()
        self.train_loan_amnt_all = X_train['loan_amnt'].to_numpy()
        if not hyperparameters_tuning:
            self.train_sim_profit = X_train['sim_profit'].to_numpy()
            self.train_sim_loan_amnt = X_train['sim_loan_amnt'].to_numpy()

        # We can only get profit information from those who have already finished the loan - limit the data to define the threshold
        mask_cutoff_date = X_train['last_pymnt_d'] <= y_date - pd.DateOffset(months=4)
        X_train_filtered_by_cutoff_date = X_train.loc[mask_cutoff_date]

        self.train_loan_amnt = X_train_filtered_by_cutoff_date['loan_amnt'].to_numpy()

        self.train_profit = X_train_filtered_by_cutoff_date['profit'].to_numpy()

        self.y_train_true_ended_loans = X_train_filtered_by_cutoff_date['label'].to_numpy()

        self.ended_loans_mask = np.ravel(mask_cutoff_date)

        # Remove the survival parameters and columns that leak information
        self.X_train = X_train[self.train_test_columns]

        self.X_train_ended_loans = X_train_filtered_by_cutoff_date[self.train_test_columns]

        # Label: 1 if defaulter; 0 otherwise
        y_train['classification'] = (
            (y_train['last_pymnt_d'] <= y_date-pd.DateOffset(months=4)) & (y_train['label'] == 1)
        ).astype(int)

        # Define sample_weight
        issue_d = pd.to_datetime(y_train['issue_d'])
        last_pymnt = pd.to_datetime(y_train['last_pymnt_d'])

        cutoff = y_date - pd.DateOffset(months=4)

        # Contract length
        if is_term60:
            original_contract_length = 60.0
        else:
            original_contract_length = 36.0

        # Percentage of how much of the loan we have already observed in relation to the original contract length
        # Uses the difference in months between y_date and issue_d
        months_since_issue = (
            (y_date.year - issue_d.dt.year) * 12 +
            (y_date.month - issue_d.dt.month)
        ) / original_contract_length

        # Percentage of how long the loan indeed lasted in relation to the original contract length
        # Uses the difference in months between last_pymnt and issue_d
        months_since_last = (
            (last_pymnt.dt.year - issue_d.dt.year) * 12 +
            (last_pymnt.dt.month - issue_d.dt.month)
        ) / original_contract_length

        # Since issue_d can equal last_pymnt and CPH models require positive weights, we replace zeros with a small positive value
        # We also applied this to the classifiers to ensure full data consistency across models
        months_since_last = months_since_last.replace(0, 1e-6)

        # Initialize weights
        sample_weights = pd.Series(0.0, index=y_train.index)

        # Apply rules in bulk
        # Rule 1: classification == 1 OR last_pymnt ≤ cutoff -> weight = 1
        mask1 = (y_train['classification'] == 1) | (last_pymnt <= cutoff)
        sample_weights[mask1] = 1.0

        # Rule 2: last_pymnt ≥ y_date -> weight = months_since_issue
        mask2 = last_pymnt >= y_date
        sample_weights[mask2] = months_since_issue[mask2]

        # Rule 3: cutoff < last_pymnt < y_date AND profit < 0 -> weight = min(months_since_last, 0.2)
        mask3 = (last_pymnt > cutoff) & (last_pymnt < y_date)
        mask3_neg = mask3 & (y_train['profit'] < 0)
        sample_weights[mask3_neg] = np.minimum(months_since_last[mask3_neg], 0.2)

        # Rule 4: cutoff < last_pymnt < y_date AND profit ≥ 0 -> weight = 0.8
        mask3_pos = mask3 & (y_train['profit'] >= 0)
        sample_weights[mask3_pos] = 0.8

        self.sample_weights = sample_weights

        # Verify unexpected behavior
        if (self.sample_weights < 0).any():
            # Custom sample_weights logic
            print("y_date:", y_date)
            print("Samples with sample_weight < 0:")
            mask = self.sample_weights < 0
            print("classification:\n", y_train.loc[mask, 'classification'])
            print("issue_d:\n", issue_d[mask])
            print("last_pymnt:\n", last_pymnt[mask])
            raise ValueError("sample_weights contains negative values.")

        self.y_train = np.ravel(y_train[['classification']])

    def set_test_data(self, test_date: pd.Timestamp, hyperparameters_tuning: bool = False) -> None:
        '''
        Set the test data for the classifier models.
        '''
        # X_test - covariates
        X_test = self.data[
            (self.data['issue_d'] == test_date)
        ].copy()

        y_test = X_test.copy()

        # Get information of the X_test
        self.test_loan_amnt = X_test['loan_amnt'].to_numpy()
        self.test_profit = (X_test['profit']).to_numpy()
        self.test_ir = X_test['int_rate'].to_numpy()
        self.test_ids = X_test['id'].to_numpy()
        if not hyperparameters_tuning:
            self.test_sim_profit = X_test['sim_profit'].to_numpy()
            self.test_sim_loan_amnt = X_test['sim_loan_amnt'].to_numpy()

        # Remove the survival parameters and columns that leak information
        self.X_test = X_test[self.train_test_columns]
        
        # 1 if defaulter; 0 otherwise
        self.y_test = np.ravel(y_test[['label']])
        self.y_test_true = self.y_test

    def apply_output(self, use_cv: bool = True, n_splits: int = 3, use_sw: bool = True) -> None:
        '''
        Fit the pipeline and return the predicted probabilities.
        If use_cv is True, generates out-of-fold predictions for the train set.
        '''
        if self.X_train is None or self.X_test is None:
            raise ValueError("X_train and X_test should be defined before predicting.")
        
        if use_cv:
            print(f"Running {n_splits}-fold CV to generate out-of-fold train scores...")
            self.y_train_scores = np.zeros(len(self.y_train))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            
            for train_idx, val_idx in skf.split(self.X_train, self.y_train):
                cv_pipeline = clone(self.pipeline)
                X_cv_train = self.X_train.iloc[train_idx]
                y_cv_train = self.y_train[train_idx]
                X_cv_val = self.X_train.iloc[val_idx]
                
                fit_params = {}
                if use_sw and hasattr(self, 'sample_weights') and self.sample_weights is not None:
                    fit_params['model__sample_weight'] = self.sample_weights.iloc[train_idx].to_numpy()
                
                cv_pipeline.fit(X_cv_train, y_cv_train, **fit_params)
                self.y_train_scores[val_idx] = cv_pipeline.predict_proba(X_cv_val)[:, 1]
                
            self.y_train_scores_ended_loans = self.y_train_scores[self.ended_loans_mask]
            
            print("Fitting final model on full train data...")
            fit_params_full = {}
            if use_sw and hasattr(self, 'sample_weights') and self.sample_weights is not None:
                fit_params_full['model__sample_weight'] = self.sample_weights.to_numpy()
            self.pipeline.fit(self.X_train, self.y_train, **fit_params_full)
            
            self.y_test_scores = self.pipeline.predict_proba(self.X_test)[:, 1]

        else:
            print("Fitting model on full train data without CV...")
            fit_params_full = {}
            if use_sw and hasattr(self, 'sample_weights') and self.sample_weights is not None:
                fit_params_full['model__sample_weight'] = self.sample_weights.to_numpy()
            self.pipeline.fit(self.X_train, self.y_train, **fit_params_full)

            self.y_train_scores = self.pipeline.predict_proba(self.X_train)[:, 1]
            self.y_train_scores_ended_loans = self.y_train_scores[self.ended_loans_mask]
            self.y_test_scores = self.pipeline.predict_proba(self.X_test)[:, 1]
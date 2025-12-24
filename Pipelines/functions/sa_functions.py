import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from Pipelines.functions.utils import Utils
from sklearn.metrics import roc_auc_score
from Pipelines.functions.cph_wrapper import CPHLifelinesWrapper

# TRAIN_TEST_COLUMNS = [
#     'acc_now_delinq', 'acc_open_past_24mths',
#     'annual_inc', 'avg_cur_bal',
#     'bc_open_to_buy', 'bc_util', 'delinq_2yrs', 'delinq_amnt', 'dti',
#     'emp_length', 'fico_range_high', 'fico_range_low', 'inq_last_6mths',
#     'installment', 'loan_amnt', 'mo_sin_old_il_acct',
#     'mo_sin_old_rev_tl_op', 'mo_sin_rcnt_rev_tl_op', 'mo_sin_rcnt_tl',
#     'mort_acc', 'mths_since_last_delinq', 'mths_since_last_major_derog',
#     'mths_since_last_record', 'mths_since_recent_bc',
#     'mths_since_recent_bc_dlq', 'mths_since_recent_inq',
#     'mths_since_recent_revol_delinq', 'num_accts_ever_120_pd',
#     'num_actv_bc_tl', 'num_actv_rev_tl', 'num_bc_sats', 'num_bc_tl',
#     'num_il_tl', 'num_op_rev_tl', 'num_rev_accts', 'num_rev_tl_bal_gt_0',
#     'num_sats', 'num_tl_120dpd_2m', 'num_tl_30dpd', 'num_tl_90g_dpd_24m',
#     'num_tl_op_past_12m', 'open_acc', 'pct_tl_nvr_dlq', 'percent_bc_gt_75',
#     'pub_rec', 'pub_rec_bankruptcies', 'revol_bal', 'revol_util',
#     'tax_liens', 'tot_coll_amt', 'tot_cur_bal', 'tot_hi_cred_lim',
#     'total_acc', 'total_bal_ex_mort', 'total_bc_limit',
#     'total_il_high_credit_limit', 'total_rev_hi_lim', 'addr_state',
#     'sub_grade', 'purpose', 'home_ownership', 'grade', 'title',
#     'f_initial_list_status', 'loan_amnt/annual_inc'
#     ]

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

class SAModel():
    r"""
    Train:
        X_train: contains the features of the observations whose issue dates fall between month 1 (START_DATE) and end_train_date
        y_train: contains the survival label (tuple with censoring indicator and survival time) of the observations in X_train defined in month y_date.
    Test:
        X_test: contains the features of the observations whose issue date occured on month test_date
        y_test: contains tuples indicating the survival label of observations in X_test
    """
    def __init__(
            self, name: str, pipeline: Pipeline, data: pd.DataFrame,
            output_month: int = 8, train_test_columns: list = TRAIN_TEST_COLUMNS,
            n_surv_func: int = 500, svm: bool = 0
            ) -> None:
        # Standard data
        self.name: str = name
        self.data: pd.DataFrame = data
        self.pipeline: Pipeline = pipeline
        self.output_month: int = output_month
        self.svm: bool = svm
        self.train_test_columns: list = train_test_columns
        self.n_surv_func: int = n_surv_func
        # Training data
        self.X_train: pd.DataFrame = None
        self.y_train: np.ndarray = None
        self.y_train_true: np.ndarray = None
        self.y_train_scores: np.ndarray = None
        self.train_profit: pd.Series = None
        self.train_loan_amnt: pd.Series = None
        self.train_ids: pd.Series = None
        self.train_ir: pd.Series = None
        self.ended_loans_mask: list = None
        # Testing data
        self.X_test: pd.DataFrame = None
        self.y_test: np.ndarray = None
        self.y_test_true: np.ndarray = None
        self.y_test_scores: np.ndarray = None
        self.test_profit = None
        self.test_ids: pd.Series = None
        self.test_ir: pd.Series = None
        self.test_loan_amnt = None

    @staticmethod
    def punctual_custom_scorer(
            pipeline: Pipeline, X: pd.DataFrame, y_true: np.ndarray
            ) -> float:
        '''
        Define a custom scorer to evaluate the model performance. The score is defined as one minus the probability
        given by the survival curve on month 8.
        '''
        output_month = 8
        # Get the model output
        model = pipeline.named_steps['sa']
        X_transformed = pipeline.named_steps["preprocessor"].transform(X)
        train_pred_surv = model.predict_survival_function(X_transformed)
        if isinstance(model, CPHLifelinesWrapper):
            probs = 1 - train_pred_surv.iloc[output_month].to_numpy()
        else:
            probs = 1 - train_pred_surv[:, output_month]
        y_pred = Utils.quantile_normalization(probs)
        # Get the true values
        y_true = np.where(y_true['status'], 1, 0)
        # Calculate the score using the output and y_true
        score = roc_auc_score(y_true, y_pred)
        return score

    @staticmethod
    def svm_custom_scorer(
            pipeline: Pipeline, X: pd.DataFrame, y_true: np.ndarray
            ) -> float:
        '''
        Define a custom scorer to evaluate the SVM model performance.
        '''
        # Get the model output
        survival_risk = pipeline.predict(X)
        y_pred = 1 - Utils.min_max_normalization(survival_risk)
        # Get the true values
        y_true = np.where(y_true['status'], 1, 0)
        # Calculate the score using the output and y_true
        score = roc_auc_score(y_true, y_pred)
        return score
    
    @staticmethod
    def ausc_custom_scorer(
        pipeline: Pipeline, X: pd.DataFrame, y_true: np.ndarray
    ) -> None:
        '''
        Get a list of values that indicate the observations probability of becoming
        a defaulter, based on the area under survival curve. It's a number between 0 and 1, where
            - 1 indicates a defaulter,
            - 0 indicates a non-defaulter.
        '''
        train_pred_surv = pipeline.predict_survival_function(X)
        train_probs = [(1 - np.trapz(x=row.x, y=row.y)) for row in train_pred_surv]
        y_scores = Utils.min_max_normalization(train_probs)
        y_true = np.where(y_true['status'], 1, 0)
        score = roc_auc_score(y_true, y_scores)
        return score

    def set_train_data(
            self, X_start_date: pd.Timestamp, X_end_date: pd.Timestamp,
            y_date: pd.Timestamp, is_term60: bool, hyperparameters_tuning: bool = False
            ) -> None:
        '''
        Set the data to train the SA model. It also defines the sample weights used in the fit based on 
        how censured each observation is.
        '''
        # Set X_train
        X_train = self.data [
            (self.data['issue_d'] >= X_start_date) & (self.data['issue_d'] <= X_end_date)
        ].copy()

        # Extract infos from the X_train
        self.train_ids = X_train['id'].to_numpy()
        self.train_ir = X_train['int_rate'].to_numpy()

        mask_cutoff_date = X_train['last_pymnt_d'] <= y_date - pd.DateOffset(months=4)
        X_train_filtered_by_cutoff_date = X_train.loc[mask_cutoff_date]

        self.train_loan_amnt = X_train_filtered_by_cutoff_date['loan_amnt'].to_numpy()

        self.train_profit = X_train_filtered_by_cutoff_date['profit'].to_numpy()

        self.y_train_true_ended_loans = X_train_filtered_by_cutoff_date['label'].to_numpy()

        self.ended_loans_mask = np.ravel(mask_cutoff_date)

        # Remove the columns that leak information
        self.X_train = X_train[self.train_test_columns]

        # Target vector
        y_train = X_train.copy()

        if hyperparameters_tuning:
            y_train_true = y_train.rename(columns={'label': 'status'})
            y_train_true['diff_months'] = (
                (abs(y_train_true['last_pymnt_d'].dt.year - y_train_true['issue_d'].dt.year)) * 12 + y_train_true['last_pymnt_d'].dt.month - y_train_true['issue_d'].dt.month
            ).astype('<f8')
            y_train_true.loc[y_train_true['status'] == 1, 'diff_months'] += 4
            y_train_true = y_train_true[['status', 'diff_months']]
            y_train_true['status'] = (y_train_true['status'] == 1)
            y_train_true['status'] = y_train_true['status'].astype('category')
            self.y_train_true = np.array(y_train_true.to_records(index=False))
        else:
            self.y_train_true = np.ravel(y_train[['label']])

        y_train['status'] = (
            (y_train['last_pymnt_d'] <= y_date-pd.DateOffset(months=4)) & (y_train['label'] == 1)
        )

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
        months_since_last = months_since_last.replace(0, 1e-6)

        # Initialize weights
        sample_weights = pd.Series(0.0, index=y_train.index)

        # Apply rules
        # Rule 1: status == 1 OR last_pymnt ≤ cutoff -> weight = 1
        mask1 = (y_train['status'] == 1) | (last_pymnt <= cutoff)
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
        # Update the last payment date column to the true time in which the loan was lastly observed
        # If the status is set to zero, or the sample is censured (last observation occured at the current month) or it is a good payer (last observation occurred on the original value)
        # Otherwise, we know a default event ocurred and the last_pymnt_d indicates the moment in which the borrower stopped paying, although more payments were expected
        # In this last case, we consider then that the last observable date was at the moment in which the lender accepted that it would not receive more money (four months after the registered last payment date)
        y_train['last_pymnt_d'] = np.where(
            y_train['status'] == 0,
            y_train['last_pymnt_d'].apply(lambda x: min(x, y_date)),
            y_train['last_pymnt_d'] + pd.DateOffset(months=4)
        )

        # Calculate the difference in months between the updated last_pymnt_d and issue_d
        y_train['diff_months'] = (
            (abs(y_train['last_pymnt_d'].dt.year - y_train['issue_d'].dt.year)) * 12 + y_train['last_pymnt_d'].dt.month - y_train['issue_d'].dt.month
        ).astype('<f8')

        # SVM models break if zero appears on the survival times
        if self.svm:
            # Add 1 to ignore time values equal to 0
            y_train['diff_months'] += 1

        y_train = y_train[['status', 'diff_months']]
        y_train['status'] = y_train['status'].astype('category')
        self.y_train = np.array(y_train.to_records(index=False))

    def set_test_data(self, date: pd.Timestamp) -> None:
        '''
        Set the data to test the SA model.
        '''
        # Set X_test
        X_test = self.data [
            (self.data['issue_d'] == date)
        ].copy()
        # Extract infos from the X_test
        self.test_loan_amnt = X_test['loan_amnt'].to_numpy()
        self.test_profit = X_test['profit'].to_numpy()
        self.test_ir = X_test['int_rate'].to_numpy()
        self.test_ids = X_test['id'].to_numpy()
        # Remove the survival parameters and columns that leak information
        self.X_test = X_test[self.train_test_columns]

        y_test = X_test.copy()
        y_test.rename(columns={'label': 'status'}, inplace=True)
        y_test['diff_months'] = (
            (abs(y_test['last_pymnt_d'].dt.year - y_test['issue_d'].dt.year)) * 12 + y_test['last_pymnt_d'].dt.month - y_test['issue_d'].dt.month
        ).astype('<f8')
        y_test.loc[y_test['status'] == 1, 'diff_months'] += 4

        # SVM models break if zero appears on the survival times
        if self.svm:
            # Add 1 to ignore time values equal to 0
            y_test['diff_months'] += 1

        y_test = y_test[['status', 'diff_months']]

        y_test['status'] = (y_test['status'] == 1)
        y_test['status'] = y_test['status'].astype('category')
        self.y_test = np.array(y_test.to_records(index=False))
        self.y_test_true = np.where(self.y_test['status'], 1, 0)

    def get_surv_curve_sample(self) -> tuple[np.ndarray, np.ndarray]:
        '''
        Return the x and y data to plot a survival function for each observation
        based on the output of the model.
        '''
        if self.X_test is None:
            raise ValueError('Test data is not set yet.')
        pred_surv = self.pipeline.predict_survival_function(self.X_test)
        x_func = np.array([q.x for q in pred_surv[:self.n_surv_func,]])
        y_func = np.array([q.y for q in pred_surv[:self.n_surv_func,]])
        return (x_func, y_func)

    def apply_punctual_output(self) -> None:
        '''
        Get a list of values that indicate the observations probability of becoming
        a defaulter, based on the model. It's a number between 0 and 1, where
            - 1 indicates a defaulter,
            - 0 indicates a non-defaulter.
        OBS.: In the survival function returned by the method "predict_survival_function",
        each value indicates the probability of the person being alive (non-defaulter) at the corresponding time.
        So when we get the output, we calculate (1 - prob) to get
            - 1 for defaulter and
            - 0 for non-defaulter.
        Besides that, we choose the output to be the prob in the output_month (class attribute with 8 as the standard value).
        '''
        if self.X_train is None or self.X_test is None:
            raise ValueError('Train or test data is not set yet.')

        # Training data
        model = self.pipeline.named_steps['model']
        X_train_transformed = self.pipeline.named_steps["preprocessor"].transform(self.X_train)
        train_pred_surv = model.predict_survival_function(X_train_transformed)
        if isinstance(model, CPHLifelinesWrapper):
            train_probs = 1 - train_pred_surv.iloc[self.output_month].to_numpy()
        else:
            train_probs = 1 - train_pred_surv[:, self.output_month]
        self.y_train_scores = Utils.quantile_normalization(train_probs)
        self.y_train_scores_ended_loans = self.y_train_scores[self.ended_loans_mask]

        # Testing data
        X_test_transformed = self.pipeline.named_steps["preprocessor"].transform(self.X_test)
        test_pred_surv = model.predict_survival_function(X_test_transformed)

        if isinstance(model, CPHLifelinesWrapper):
            test_probs = 1 - test_pred_surv.iloc[self.output_month].to_numpy()
        else:
            test_probs = 1 - test_pred_surv[:, self.output_month]
        self.y_test_scores = Utils.quantile_normalization(test_probs)

    def apply_ausc_output(self) -> None:
        '''
        Get a list of values that indicate the observations probability of becoming
        a defaulter, based on the area under survival curve. It's a number between 0 and 1, where
            - 1 indicates a defaulter,
            - 0 indicates a non-defaulter.
        '''
        model = self.pipeline.named_steps['model']
        times = model.event_times_

        # Training data
        X_train_transformed = self.pipeline.named_steps["preprocessor"].transform(self.X_train)
        train_pred_surv = model.predict_survival_function(X_train_transformed)
        train_probs = np.array([np.trapz(y=surv, x=times) for surv in train_pred_surv])
        self.y_train_scores = Utils.quantile_normalization(train_probs)
        self.y_train_scores = 1 - self.y_train_scores
        self.y_train_scores_ended_loans = self.y_train_scores[self.ended_loans_mask]

        # Testing data
        X_test_transformed = self.pipeline.named_steps["preprocessor"].transform(self.X_test)
        test_pred_surv = model.predict_survival_function(X_test_transformed)
        test_probs = np.array([np.trapz(y=surv, x=times) for surv in test_pred_surv])
        self.y_test_scores = Utils.quantile_normalization(test_probs)
        self.y_test_scores = 1 - self.y_test_scores

    def apply_svm_output(self) -> None:
        '''
        Get a list of values that indicate the observations probability of becoming
        a defaulter, based on the SVM model.
        For the FastKernelSurvival and FastSurvival:
            - Lower ranks indicate shorter survival, higher ranks longer survival.
            - It means that:
                - Lower ranks are defaulter
                - Higher ranks are non-defaulter\n
        However, we want to higher ranks to indicate a defaulter and lower ranks to indicate a non-defaulter.
        Hence, from the maximum value, we subtract each value predicted by the model to get the desired output.
        '''
        train_survival_risk = self.pipeline.predict(self.X_train)
        self.y_train_scores = (1-Utils.min_max_normalization(train_survival_risk))
        self.y_train_scores_ended_loans = self.y_train_scores[self.ended_loans_mask]

        test_survival_risk = self.pipeline.predict(self.X_test)
        self.y_test_scores = (1-Utils.min_max_normalization(test_survival_risk))

    def apply_gradient_mean_output(self) -> None:
        '''
        Get a list of values that indicate the observations probability of becoming
        a defaulter, based on the survival function gradient mean.
        '''
        train_pred_surv = self.pipeline.predict_survival_function(self.X_train)
        train_lst_mean = [np.mean(np.gradient((1-row.y), row.x)) for row in train_pred_surv]
        self.y_train_scores = Utils.min_max_normalization(train_lst_mean)

        test_pred_surv = self.pipeline.predict_survival_function(self.X_test)
        test_lst_mean = [np.mean(np.gradient((1-row.y), row.x)) for row in test_pred_surv]
        self.y_test_scores = Utils.min_max_normalization(test_lst_mean)

    def apply_gradient_diff_output(self) -> None:
        '''
        Get a list of values that indicate the observations probability of becoming
        a defaulter, based on the gradient of the survival function.
        '''
        train_pred_surv = self.pipeline.predict_survival_function(self.X_train)
        train_gradients = [(np.gradient((1-row.y), row.x)) for row in train_pred_surv]
        self.y_train_scores = Utils.min_max_normalization(
            [(grad[self.output_month]-grad[self.output_month//2]) for grad in train_gradients]
        )
        self.y_train_scores_ended_loans = self.y_train_scores[self.ended_loans_mask]

        test_pred_surv = self.pipeline.predict_survival_function(self.X_test)
        test_gradients = [(np.gradient((1-row.y), row.x)) for row in test_pred_surv]
        self.y_test_scores = Utils.min_max_normalization(
            [(grad[self.output_month]-grad[self.output_month//2]) for grad in test_gradients]
            )

    def apply_months_diff_output(self) -> None:
        '''
        Get a list of values that indicate the observations probability of becoming
        a defaulter, based on the difference between the probabilities in 2 different months
        of the survival curve.
        '''
        train_pred_surv = self.pipeline.predict_survival_function(self.X_train)
        train_probs = [1-(row.y[12]-row.y[6]) for row in train_pred_surv]
        self.y_train_scores = Utils.min_max_normalization(train_probs)

        test_pred_surv = self.pipeline.predict_survival_function(self.X_test)
        test_probs = [1-(row.y[12]-row.y[6]) for row in test_pred_surv]
        self.y_test_scores = Utils.min_max_normalization(test_probs)
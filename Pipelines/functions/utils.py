import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from scipy.stats import beta
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
import json
from sklearn.preprocessing import QuantileTransformer
from sklearn.feature_selection import VarianceThreshold

class Utils():
    def __init__(self):
        self.x_labels: list = []

    @staticmethod
    def min_max_normalization(lst: list | np.ndarray) -> np.ndarray:
        '''
        Use min-max normalization to normalize the values in the list.
        '''
        arr = np.array(lst)
        min_value = np.min(arr)
        max_value = np.max(arr)

        if min_value == max_value:
            return [0.0] * len(lst)
        else:
            return (arr - min_value) / (max_value - min_value)

    def quantile_normalization(lst: np.ndarray):
        if not isinstance(lst, np.ndarray):
            lst = np.array(lst)
        qt = QuantileTransformer(output_distribution='uniform')
        normalized_scores = qt.fit_transform(lst.reshape(-1, 1)).flatten()
        return normalized_scores

    @staticmethod
    def set_preprocessor_pipeline(
            num_feats: list, ohe_cat_feats: list, te_cat_feats: list, bin_feats: list
            ) -> ColumnTransformer:
        '''
        This pipeline returns a ColumnTransformer containing pipelines for
            - numerical features, with Simple Imputer using the median strategy and Standard Scaler normalization;
            - categorical features, divided on One Hot Encoding and Target Encoding depending on the number of classes;
            - binary features, which is just a passthrough.
        '''
        event_time_feats = [
            'mths_since_last_delinq',         # The number of months since the borrower's last delinquency (49% of NaN)
            'mths_since_last_record',         # The number of months since the last public record          (82% of NaN)
            'mths_since_last_major_derog',    # Months since most recent 90-day or worse rating            (72% of NaN)
            'mths_since_recent_bc_dlq',       # Months since most recent bankcard delinquency              (74% of NaN)
            'mths_since_recent_revol_delinq', # Months since most recent revolving delinquency             (64% of NaN)
            'mths_since_recent_inq'           # Months since most recent inquiry                           (10% of NaN)
        ]
        
        history_time_feats = [
            'emp_length',                     # Employment length in years. Possible values are between 0 and 10 where 0 means less than one year and 10 means ten or more years. (6% of NaN)
            'num_tl_120dpd_2m',               # Number of accounts currently 120 days past due (updated in past 2 months)                                                         (4% of NaN)
            'mo_sin_old_il_acct',             # Months since oldest bank installment account opened                                                                               (4% of NaN)
            'percent_bc_gt_75'                # Percentage of all bankcard accounts > 75% of limit                                                                                (1% of NaN)
        ]

        standard_num_feats = [
            f for f in num_feats 
            if f not in event_time_feats and f not in history_time_feats
        ]

        # Fill with a relatively high value to indicate "Never Happened"
        def custom_max_imputer(arr):
            return np.max(arr)*1.5
        event_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy=custom_max_imputer, add_indicator=True)),
            ("scaler", StandardScaler())
        ])

        # Fill with 0 to indicate "No History"
        history_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True)),
            ("scaler", StandardScaler())
        ])

        # Use the median for standard metrics
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler())
        ])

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
                ("num_event", event_transformer, event_time_feats),
                ("num_hist", history_transformer, history_time_feats),
                ("num_std", numeric_transformer, standard_num_feats),
                ("ohe_cat", ohe_transformer, ohe_cat_feats),
                ("te_cat", te_transformer, te_cat_feats),
                ("bin", "passthrough", bin_feats),
            ]
        )

        return preprocessor

    @staticmethod
    def credit_policy(
            data: pd.DataFrame, pred_prob: np.ndarray, threshold: float, profit: pd.Series, loan_amnt: pd.Series, ids: pd.Series
            ) -> tuple[pd.DataFrame, int, int, float, float, float, float, float, float]:
        '''
        Return the number of people accpeted/rejected by the model
        based on the threshold pre defined and the profits related.
        The threshold must satisfy:
        - value <= threshold: indicates that value is accpeted,
        - value > threshold: indicates that value is rejected.

        Then, the function returns how many values are accepted and how many values are rejected
        into the list pred_prob. Additionally, the rejected loans are removed from the data.
        '''
        # Get the model profit
        model_profit = profit[pred_prob <= threshold].sum()
        model_expenses = loan_amnt[pred_prob <= threshold].sum()
        if model_expenses == 0:
            model_profitability = 0
        else:
            model_profitability = model_profit/model_expenses

        # Get the baseline profit
        baseline_profit = profit.sum()
        baseline_expenses = loan_amnt.sum()
        baseline_profitability = baseline_profit/baseline_expenses

        # Get the number of people accpeted and rejected
        n_acc = (pred_prob <= threshold).sum()
        n_rej = len(pred_prob) - n_acc

        # Calculate the profit per loan
        if n_acc == 0:
            model_profit_per_loan = 0
        else:
            model_profit_per_loan = (model_profit/n_acc)
        baseline_profit_per_loan = (baseline_profit/len(pred_prob))

        # Remove the rejected people from the data
        ids_to_remove = ids[pred_prob > threshold]
        data = data[~data['id'].isin(ids_to_remove)]

        return (
                data,
                n_acc,
                n_rej,
                model_profit,
                baseline_profit,
                model_profit_per_loan,
                baseline_profit_per_loan,
                model_profitability,
                baseline_profitability,
            )

    @staticmethod
    def convert_floats(obj):
        if isinstance(obj, np.float32):
            return float(obj)
        elif isinstance(obj, list):  # Convert elements in lists if necessary
            return [Utils.convert_floats(i) for i in obj]
        return obj

    @staticmethod
    def save_dict_as_json(dict: dict, file_dir: str, file_name: str) -> None:
        '''
        Save the dictionary in a file.
        '''
        with open(f'{file_dir}/{file_name}.json', 'w') as file:
            json.dump({k: Utils.convert_floats(v) for k, v in dict.items()}, file, indent=4)

    def betas_for_profit_maximization(
        y_train_scores: np.ndarray, y_train_true: np.ndarray,
        defaulters_total_profit: float, non_defaulters_total_profit: float,
        show: bool = False
    ) -> float:
        neg_samples_scores = y_train_scores[y_train_true == 0]
        pos_samples_scores = y_train_scores[y_train_true == 1]
        neg_samples_scores_bounded = np.clip(neg_samples_scores, 1e-6, 1-1e-6)
        pos_samples_scores_bounded = np.clip(pos_samples_scores, 1e-6, 1-1e-6)

        print("Fitting betas...")
        params_y0 = beta.fit(neg_samples_scores_bounded, floc=0, fscale=1)
        params_y1 = beta.fit(pos_samples_scores_bounded, floc=0, fscale=1)
        print("Betas fit finished.")

        print(f"Defaulters total profit: {defaulters_total_profit:.2f}\nNon defaulters total profit: {non_defaulters_total_profit:.2f}")

        c_good = 1
        c_bad = abs(defaulters_total_profit/non_defaulters_total_profit)

        if show:
            plt.figure(figsize=(6, 4))
            unique_scores, quantities = np.unique(y_train_scores, return_counts=True)
            # Plot histogram
            hist_y0, bins_y0, _ = plt.hist(y_train_scores[y_train_true == 0], bins=100, alpha=0.5, label=f'Non-defaulters', density=True)
            hist_y1, bins_y1, _ = plt.hist(y_train_scores[y_train_true == 1], bins=100, alpha=0.5, label=f'Defaulters', density=True)
            # Plot beta distributions
            x = np.linspace(0, 1, 100)
            n_positive = np.sum(y_train_true == 1)
            n_negative = len(y_train_true) - n_positive
            plt.plot(x, beta.pdf(x, *params_y0), label='Beta distribution for non-defaulters (y=0)', color='blue')
            plt.plot(x, beta.pdf(x, *params_y1), label='Beta distribution for defaulters (y=1)', color='red')
            plt.xlabel('Score')
            plt.ylabel('Quantity / Probability Density')
            plt.legend()
            plt.title('Beta Distributions')
            plt.grid()
            plt.show()

        print(f'Betas params:\nc_good: {c_good}\nc_bad: {c_bad:.4f}')
        def neg_profit(threshold):
            p0 = beta(*params_y0)
            p1 = beta(*params_y1)
            profit = c_good * p0.cdf(threshold) - c_bad * p1.cdf(threshold)
            return -profit

        result = minimize_scalar(neg_profit, bounds=(0, 1), method='bounded')
        threshold = result.x

        return threshold

    def betas_for_profitability_maximization(
        y_train_scores: np.ndarray, y_train_true: np.ndarray,
        defaulters_total_profit: float, defaulters_total_loan_amnt: float,
        non_defaulters_total_profit: float, non_defaulters_total_loan_amnt: float, 
        show: bool = False
    ) -> float:
        neg_samples_scores = y_train_scores[y_train_true == 0]
        pos_samples_scores = y_train_scores[y_train_true == 1]
        neg_samples_scores_bounded = np.clip(neg_samples_scores, 1e-6, 1-1e-6)
        pos_samples_scores_bounded = np.clip(pos_samples_scores, 1e-6, 1-1e-6)

        print("Fitting betas...")
        params_y0 = beta.fit(neg_samples_scores_bounded, floc=0, fscale=1)
        params_y1 = beta.fit(pos_samples_scores_bounded, floc=0, fscale=1)
        print("Betas fit finished.")

        print(f"Defaulters total profit: {defaulters_total_profit:.2f}\nNon defaulters total profit: {non_defaulters_total_profit:.2f}\nDefaulters total loan amount: {defaulters_total_loan_amnt:.2f}\nNon defaulters total loan amount: {non_defaulters_total_loan_amnt:.2f}")

        c_good = 1
        c_bad = abs((defaulters_total_profit/defaulters_total_loan_amnt)/(non_defaulters_total_profit/non_defaulters_total_loan_amnt))

        if show:
            plt.figure(figsize=(10, 6))
            unique_scores, quantities = np.unique(y_train_scores, return_counts=True)
            # Plot histogram
            hist_y0, bins_y0, _ = plt.hist(y_train_scores[y_train_true == 0], bins=100, alpha=0.5, label=f'Non-defaulters', density=True)
            hist_y1, bins_y1, _ = plt.hist(y_train_scores[y_train_true == 1], bins=100, alpha=0.5, label=f'Defaulters', density=True)
            # Plot beta distributions
            x = np.linspace(0, 1, 100)
            n_positive = np.sum(y_train_true == 1)
            n_negative = len(y_train_true) - n_positive
            plt.plot(x, beta.pdf(x, *params_y0), label='Beta distribution for non-defaulters (y=0)', color='blue')
            plt.plot(x, beta.pdf(x, *params_y1), label='Beta distribution for defaulters (y=1)', color='red')
            plt.xlabel('Score')
            plt.ylabel('Quantity / Probability Density')
            plt.legend()
            plt.title('Beta Distributions')
            plt.show()

        print(f'Betas params:\nc_good: {c_good}\nc_bad: {c_bad:.4f}')
        def neg_profit(threshold):
            p0 = beta(*params_y0)
            p1 = beta(*params_y1)
            profit = c_good * p0.cdf(threshold) - c_bad * p1.cdf(threshold)
            return -profit

        result = minimize_scalar(neg_profit, bounds=(0, 1), method='bounded')
        threshold = result.x

        return threshold

    def print_dates(
        self, X_train_start_date: pd.Timestamp, X_train_end_date: pd.Timestamp, Y_train_date: pd.Timestamp,
        test_date: pd.Timestamp, start_year: int
        ) -> None:
        '''
        Print information for the user to visualize the classifier model iteration.
        '''
        print("_________________________________________________________________________")
        print(f'X_train: {X_train_start_date.date()} to {X_train_end_date.date()}\nY_train: {Y_train_date.date()}\nTest_date: {test_date.date()}')
        print("_________________________________________________________________________")
        self.x_labels.append(
                f'X: {X_train_start_date.month + 12 * (X_train_start_date.year % start_year - 1)}-'
                f'{X_train_end_date.month + 12 * (X_train_end_date.year % start_year - 1)}\n'
                f'Y: {Y_train_date.month + 12 * (Y_train_date.year % start_year - 1)}\n'
                f'Test: {test_date.month + 12 * (test_date.year % start_year - 1)}'
                )

    @staticmethod
    def find_fpr_fnr_equal_threshold(y_true, y_scores, num_thresholds=200):
        """
        Find the threshold at which the false positive rate (FPR) and false negative rate (FNR)
        are equal (or as close as possible).

        Parameters
        ----------
        y_true : np.ndarray
            The binary labels (0 or 1), where 1 = "bad" and 0 = "good".
        y_scores : np.ndarray
            The predicted scores or probabilities for the positive class.
        num_thresholds : int, optional
            The number of thresholds to consider between 0 and 1 (inclusive).

        Returns
        -------
        float
            The threshold at which FPR and FNR are closest or equal.
        """

        # Ensure inputs are numpy arrays
        y_true = np.asarray(y_true)
        y_scores = np.asarray(y_scores)

        # Define thresholds to check
        thresholds = np.unique(np.percentile(y_scores, np.linspace(0, 100, 1000)))

        best_threshold = None
        min_diff = float('inf')

        # Calculate total positives and negatives
        total_positives = np.sum(y_true == 1)
        total_negatives = np.sum(y_true == 0)

        for thr in thresholds:
            # Predictions based on the threshold
            y_pred = (y_scores >= thr).astype(int)

            # Calculate confusion matrix components
            TP = np.sum((y_pred == 1) & (y_true == 1))
            TN = np.sum((y_pred == 0) & (y_true == 0))
            FP = np.sum((y_pred == 1) & (y_true == 0))
            FN = np.sum((y_pred == 0) & (y_true == 1))

            # Compute FPR and FNR
            # FPR = FP/(FP+TN), FNR = FN/(FN+TP)
            FPR = FP / (FP + TN) if (FP + TN) > 0 else 0.0
            FNR = FN / (FN + TP) if (FN + TP) > 0 else 0.0

            # Check how close FPR and FNR are
            diff = abs(FPR - FNR)
            if diff < min_diff:
                min_diff = diff
                best_threshold = thr

        return best_threshold

    @staticmethod
    def find_optimal_economic_threshold(
        y_scores: np.ndarray, 
        profit: np.ndarray, 
        loan_amnt: np.ndarray,
        strategy: int = 0
    ) -> float:
        '''
        This method determines the optimal credit score cutoff by constructing cumulative financial curves over the sorted population. 
        If Strategy is set to 0, the optimization will consider the profit maximization.
        If set to 1, it will consider profitability maximization.
        '''
        # Create a DataFrame for easy sorting
        df = pd.DataFrame({
            'score': y_scores,
            'profit': profit,
            'loan_amnt': loan_amnt
        })
        
        # Sort by Score (Ascending: Low Risk to High Risk)
        df = df.sort_values(by='score', ascending=True)
        
        # Calculate Cumulative Sums
        df['cum_profit'] = df['profit'].cumsum()
        
        if strategy == 0: # Total Profit Maximization
            # Find index where Total Profit is highest
            max_idx = df['cum_profit'].idxmax()
            optimal_threshold = df.loc[max_idx, 'score']
            
        elif strategy == 1: # Profitability Maximization
            df['cum_loan'] = df['loan_amnt'].cumsum()
            
            # Avoid division by zero
            df['profitability'] = np.where(
                df['cum_loan'] > 0, 
                df['cum_profit'] / df['cum_loan'], 
                0
            )
            
            # Find index where Profitability is highest
            max_idx = df['profitability'].idxmax()
            optimal_threshold = df.loc[max_idx, 'score']

        return optimal_threshold
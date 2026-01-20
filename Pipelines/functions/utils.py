import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import pyloess
from scipy.interpolate import make_interp_spline
import pickle
from collections import defaultdict
from scipy.stats import beta
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
import json
from matplotlib.collections import EventCollection
from sklearn.preprocessing import QuantileTransformer
import matplotlib.ticker as ticker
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
    def format_number_to_str(value: float) -> str:
        '''
        Given a float value, return a string representation of it with two decimal places and comma as thousands separator.
        '''
        return '{:,.2f}'.format(value)

    @staticmethod
    def str_to_float(formatted_str: str) -> float:
        '''
        Given a string representation of a float number with comma as thousands separator, return the float number.
        '''
        return float(formatted_str.replace(',', ''))

    @staticmethod
    def show_dataframe(df: pd.DataFrame, file_path: str) -> None:
        '''
        Write the dataframe in the file path.
        '''
        with open(file_path, 'w') as file:
            file.write(df.to_string(index=False))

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

    @staticmethod
    def map_scores_in_true_labels_quantity(scores: list, labels: list, dict: dict) -> None:
        '''
        Map the scores in the true labels using a dictionary.
        Each score is related to a tuple in which the first element is the number of defaulters
        and the second element is the number of non-defaulters.
        '''
        for i in range(len(scores)):
            si = round(scores[i], 2)
            li = round(labels[i], 2)
            try:
                if li == 1:
                    dict[si] = (dict[si][0] + 1, dict[si][1])
                else:
                    dict[si] = (dict[si][0], dict[si][1] + 1)
            except:
                if li == 1:
                    dict[si] = (1, 0)
                else:
                    dict[si] = (0, 1)

    @staticmethod
    def map_scores_in_vals(scores: list, vals: list, dict: dict) -> None:
        '''
        Map the scores in the input vals list. The values are summed for each score.
        '''
        for i in range(len(scores)):
            si = round(scores[i], 2)
            val = round(vals[i], 2)
            dict[si] = dict.get(si, 0) + val

    @staticmethod
    def map_scores_val_defaulter_non_defaulter(scores: list, labels: list, vals: list) -> None:
        '''
        Map the scores in the profit list. The values are summed for each score, so each one is maped
        to its respective total profit. There are two dictionaries, one for defaulters and another for non-defaulters.
        '''
        d_profit_defaulter = {}
        d_profit_non_defaulter = {}

        for i in range(len(scores)):
            si = round(scores[i], 2)
            val = round(vals[i], 2)
            li = labels[i]
            if li == 1:
                d_profit_defaulter[si] = d_profit_defaulter.get(si, 0) + val
            else:
                d_profit_non_defaulter[si] = d_profit_non_defaulter.get(si, 0) + val
        
        return (d_profit_defaulter, d_profit_non_defaulter)

    @staticmethod
    def map_scores_to_profitability(dict_profit: dict, dict_loan_amnt: dict) -> dict:
        '''
        Map the scores to the profitability.
        '''
        dict_profitability: dict = {}
        for score in dict_profit.keys():
            if dict_loan_amnt[score] == 0:
                dict_profitability[score] = 0
            else:
                dict_profitability[score] = round((dict_profit[score])/(dict_loan_amnt[score]), 2)
        return dict_profitability

    @staticmethod
    def normalize_dict(dict_to_normalize: dict, d_labels: dict) -> None:
        '''
        Normalize the values in the dictionary by the number of samples for each score. The d_dict
        is the dictionary that maps the scores into the number of defaulters and non-defaulters.
        '''
        for score in dict_to_normalize.keys():
            n_samples_per_score = d_labels[score][0] + d_labels[score][1]
            dict_to_normalize[score] = dict_to_normalize[score]/(n_samples_per_score)

    @staticmethod
    def get_monthly_infos_dicts(
            y_scores: np.ndarray, profit: pd.Series, loan_amnt: pd.Series
            ) -> tuple[dict, dict, dict, dict, list, list]:
        '''
        Get the following dictionaries:
            - monthly profitability dictionary (dict_profitability), which calculates the cumulative profitability for each score;
            - count of samples for each score (count_si);
            - monthly profit dictionary (monthly_profit), which calculates the total profit for each score;
            - monthly loan amount dictionary (monthly_loan_amnt), which calculates the total loan amount for each score.
        '''
        dict_cum_profitability = {}
        count_si = {}
        monthly_profit = {}
        monthly_loan_amnt = {}

        for i in range(len(y_scores)):
            si = round(y_scores[i], 2)
            count_si[si] = count_si.get(si, 0) + 1
            monthly_profit[si] = monthly_profit.get(si, 0) + profit[i]
            monthly_loan_amnt[si] = monthly_loan_amnt.get(si, 0) + loan_amnt[i]

        sorted_dict_score_profit = Utils.sort_dict(monthly_profit)
        sorted_dict_loan_amnt = Utils.sort_dict(monthly_loan_amnt)
        scores = list(sorted_dict_score_profit.keys())
        profits = list(sorted_dict_score_profit.values())
        loan_amnts = list(sorted_dict_loan_amnt.values())

        # Cumulative profits
        cumulative_profits = []
        cumulative_profits.append(profits[0])
        for i in range(1, len(profits)):
            cumulative_profits.append(cumulative_profits[i-1] + profits[i])

        # Cumulative loan amounts
        cumulative_loan_amnt = []
        cumulative_loan_amnt.append(loan_amnts[0])
        for i in range(1, len(loan_amnts)):
            cumulative_loan_amnt.append(cumulative_loan_amnt[i-1] + loan_amnts[i])

        # Calculate cumulative profitability: cumulative profit / cumulative loan amount for each score
        for i, key in enumerate(scores):
            if cumulative_loan_amnt[i] == 0:
                dict_cum_profitability[key] = 0
            else:
                dict_cum_profitability[key] = cumulative_profits[i] / cumulative_loan_amnt[i]

        return (dict_cum_profitability, count_si, monthly_profit, monthly_loan_amnt)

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
                n_acc, n_rej, model_profit,
                baseline_profit, model_profit_per_loan,
                baseline_profit_per_loan,
                model_profitability, baseline_profitability,
            )

    @staticmethod
    def sort_dict(d: dict) -> dict:
        '''
        Sort the dictionary by the key.
        '''
        return {k: d[k] for k in sorted(d)}

    @staticmethod
    def fit_loess(x: np.ndarray | list, y: np.ndarray | list) -> tuple[np.ndarray, np.ndarray]:
        '''
            Fit a loess curve.
        '''
        loess_result = pyloess.loess(x, y)
        x_loess = loess_result[:, 0]
        y_loess = loess_result[:, 1]

        return (x_loess, y_loess)

    @staticmethod
    def calculate_profit_mean_by_label(profit: list, label: list) -> tuple[float, float]:
        '''
        Calculate the profit mean for each label (0 or 1), given the profit list and the label list.
        '''
        profit_defaulter = 0
        profit_non_defaulter = 0
        for i in range(len(profit)):
            if label[i] == 1:
                profit_defaulter += profit[i]
            else:
                profit_non_defaulter += profit[i]

        return (np.mean(profit_defaulter), np.mean(profit_non_defaulter))

    @staticmethod
    def exp_profit_dict(
            y_scores: np.ndarray, exp_repayment: float, exp_loss: float
            ) -> dict:
        '''
        Calculate the expected profit for each observation and associate it to the score.
        The expected profit is calculated by the formula:
            - exp_profit = exp_repayment * (1-score) - exp_loss * score.
        Then, the function creates and returns a dictionary that maps each score into the respective expected profit.
        '''
        score_exp_profit = {}
        for score in y_scores:
            score = round(score, 2)
            exp_profit = exp_repayment * (1-score) - exp_loss * score
            score_exp_profit[score] = score_exp_profit.get(score, 0) + exp_profit
        return score_exp_profit

    @staticmethod
    def print_metrics_results(
            model_name: str, rel_cumulative_profit: float, rel_profitability_mean: float, mean_acc_rate: float, mean_auc: float,
            thresholds: list
            ) -> None:
        '''
        Print the metrics results for the model.
        '''
        print("______________________________________________________________________________________")
        print(f'Model: {model_name}')
        print("______________________________________________________________________________________")
        print(f'Relative Cumulative Profit: {rel_cumulative_profit:.3f}')
        print(f'Relative Profitability Mean: {rel_profitability_mean:.3f}')
        print(f'Mean Acceptance Rate: {mean_acc_rate:.3f}')
        print(f'Profit by acceptance: {(rel_cumulative_profit/mean_acc_rate):.3f}')
        print("______________________________________________________________________________________")
        print(f'ROC AUC mean: {mean_auc:.3f}')
        # print(f'Definition rate: {(1-count_equals/len(thresholds)):.3f}')
        print('_____________________________________ THRESHOLDS _____________________________________')
        print(thresholds)
        print('______________________________________________________________________________________')

    @staticmethod
    def make_object_pickle(obj: object, file_name: str) -> None:
        '''
        Make an object pickle.
        '''
        with open(f'out/{file_name}.pkl', 'wb') as f:
            pickle.dump(obj, f)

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

    @staticmethod
    def get_threshold_by_percentile(y_scores: np.array, percentile: float) -> float:
        '''
        It sees the survival function predicted by the model (in pipeline) for the input_data
        and evaluates the percentile (parameter) of the probabilities in the output_month
        for each person to define the threshold.
        In this sense the threshold is defined by:
            - 1 represents a defaulter;
            - 0 represents a non-defaulter.\n
        The idea is to approve just those who have a probability of default lower than the threshold.
        '''
        return np.percentile(y_scores, percentile)

    @classmethod
    def use_exp_profit_to_def_thresh(
            cls, train_profit: list | np.ndarray, y_train_true: list | np.ndarray, y_train_scores: list | np.ndarray
            ) -> tuple[float, float]:
        exp_loss, exp_repayment = cls.calculate_profit_mean_by_label(train_profit, y_train_true)
        print(f'Loss: {exp_loss} \n Repayment: {exp_repayment}')
        score_exp_profit = cls.exp_profit_dict(y_train_scores, exp_repayment, exp_loss)
        threshold, max_x = cls.use_profit_maximization_to_define_thresh(score_exp_profit)
        return (threshold, max_x)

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

    @classmethod
    def dict_fit_loess_and_return_max(cls, dict: dict) -> float:
        '''
        Fit a loess curve and return the maximum value.
        The input is a dictionary that maps scores in profitability.
        A loess curve is fitted in data where the x-axis is the score and the y-axis is the profitability,
        and the threshold is defined as the score such that the profitability is maximized.
        '''
        sorted_data = cls.sort_dict(dict)
        keys = list(sorted_data.keys())
        x = np.array(keys)
        y_values = [sorted_data[key] for key in keys]
        y_values = np.array(y_values)

        # Fit a LOESS model to the data
        _, y_loess = cls.fit_loess(x, y_values)

        # Find the maximum point on the LOESS curve
        max_index = np.argmax(y_loess)
        max_x = x[max_index]

        return max_x

    @classmethod
    def calculate_cumulative_profit_for_dict(cls, d_profit: dict) -> dict:
        '''
        Calculate the cumulative profit. Given a dictionary that maps scores into its respective profit,
        the cumulative profit is calculated by summing the profits of the scores in ascending order.
        '''
        d_cumulative_profit = {}
        sorted_profit_dict = cls.sort_dict(d_profit)
        scores = list(sorted_profit_dict.keys())
        d_cumulative_profit[scores[0]] = sorted_profit_dict[scores[0]]
        for i in range(1, len(scores)):
            d_cumulative_profit[scores[i]] = d_cumulative_profit[scores[i-1]] + sorted_profit_dict[scores[i]]
        return d_cumulative_profit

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
    def use_profit_maximization_to_define_thresh(
        dict_score_profit: dict, dict_score_quantity: dict,
        d_profit_defaulter: dict,d_profit_non_defaulter: dict,  show: bool = 0,
        ) -> float:
        '''
        Calculate the threshold that maximizes the profit.
        '''
        sorted_dict_score_profit = Utils.sort_dict(dict_score_profit)
        scores = list(sorted_dict_score_profit.keys())
        profits = list(sorted_dict_score_profit.values())
        cumulative_profits = []
        cumulative_profits.append(profits[0])
        for i in range(1, len(profits)):
            cumulative_profits.append(cumulative_profits[i-1] + profits[i])

        # Fit a LOESS model to the data
        x = np.array(scores)
        y = np.array(cumulative_profits)
        x_loess, y_loess = Utils.fit_loess(x, y)
        # Find the maximum point on the LOESS curve
        max_loess_cumulative_profit_index = np.argmax(y_loess)
        max_loess = scores[max_loess_cumulative_profit_index]
        # Find the maximum of the original data
        max_profit_original_index = np.argmax(cumulative_profits)
        max_profit_original = cumulative_profits[max_profit_original_index]
        max_score_original = scores[max_profit_original_index]
        threshold = max_score_original

        if show:
            # Plot
            fig, ax1 = plt.subplots()
            x = np.arange(len(scores))
            ax1.plot(x, y_loess, label='LOESS')
            ax1.plot(x, cumulative_profits, label='Cumulative Profit')
            ax1.scatter(max_loess_cumulative_profit_index, y_loess[max_loess_cumulative_profit_index], color='red', s=40, label=f'LOESS Maximum = ({max_loess:.2f}, {Utils.format_number_to_str(y_loess[max_loess_cumulative_profit_index])[:5].replace(",", ".")} MM)')
            ax1.scatter(max_profit_original_index, max_profit_original, color='green', s=40, label=f'Original Maximum = ({max_score_original:.2f}, {Utils.format_number_to_str(max_profit_original)[:5].replace(",", ".")} MM)')
            ax1.set_xlabel('Scores')
            ax1.set_ylabel('Cumulative Profit')
            ax1.set_title('Scores vs Cumulative Profit')
            # plt.grid(axis='x')
            ax1.set_xticks(x)
            ax1.set_xticklabels(scores)
            ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

            # Profits axis
            def_scores = list(d_profit_defaulter.keys())
            non_def_scores = list(d_profit_non_defaulter.keys())
            def_profit_sorted = {k: d_profit_defaulter[k] * (-1) for k in sorted(d_profit_defaulter)}
            blue_values = [def_profit_sorted.get(score, 0) for score in scores]
            red_values = [d_profit_non_defaulter.get(score, 0) for score in scores]
            # Interpolation points
            x = np.arange(len(scores))
            x_interp = np.linspace(x.min(), x.max(), 500)
            # Smooth curves using cubic spline interpolation
            blue_spline = make_interp_spline(x, blue_values, k=3)
            blue_smooth = blue_spline(x_interp)
            red_spline = make_interp_spline(x, red_values, k=3)
            red_smooth = red_spline(x_interp)
            # Plot profits
            ax2 = ax1.twinx()
            width = 0.35
            # Plotting the blue bars with higher transparency
            ax2.bar(x, blue_values, width, label='Defaulter Profit', color='blue', alpha=0.3)
            # Plotting the red bars with higher transparency
            ax2.bar(x, red_values, width, label='Non-defaulter Profit', color='red', alpha=0.3)
            # Plotting the smooth curves
            ax2.plot(x_interp, blue_smooth, color='blue', linewidth=2, alpha=0.2)
            ax2.plot(x_interp, red_smooth, color='red', linewidth=2, alpha=0.2)
            ax2.set_ylabel('Profit')
            ax2.set_xticks(x)
            ax2.set_xticklabels(scores)
            ax2.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            # Quantity
            # sorted_dict_score_quantity = Utils.sort_dict(dict_score_quantity)
            # y_quantity = np.array([sorted_dict_score_quantity[score] for score in scores])
            # ax2 = ax1.twinx()
            # ax2.bar(x, y_quantity, width=0.01, alpha=0.15, label='Quantity', align='center')
            # ax2.set_ylabel('Quantity')
            # Legend
            leg1 = ax1.legend() # loc = 'upper left'
            leg1.get_frame().set_facecolor('white')
            leg1.get_frame().set_edgecolor('black')
            leg1.get_frame().set_alpha(1)
            leg2 = ax2.legend(loc='lower right')
            leg2.get_frame().set_facecolor('white')
            leg2.get_frame().set_edgecolor('black')
            # Final adjusts
            plt.tight_layout()
            plt.gca().xaxis.set_major_locator(ticker.MaxNLocator())
            plt.show()
            plt.close()

        return threshold

    @staticmethod
    def use_profitability_to_define_thresh(
            data: dict, xlabel: str = "Scores", ylabel: str = "Profitability",
            title: str = "Profitability per threshold", file_name: str = "profitability_and_scores", show: bool = 0
        ) -> tuple[float, float]:
        # Sort the dictionary by keys
        sorted_data = Utils.sort_dict(data)
        scores = list(sorted_data.keys())
        scores = np.array(scores)
        y_values = [sorted_data[key] for key in scores]
        y_values = np.array(y_values)

        # Fit a LOESS model to the data
        x_loess, y_loess = Utils.fit_loess(scores, y_values)

        # Find the maximum point on the original curve
        max_index = np.argmax(y_values)
        max_x = scores[max_index]
        max_y = y_values[max_index]

        x_zero = -1
        for i in range(len(y_loess)):
            if y_loess[i] <= 0:
                x_zero = x_loess[i]
                break

        if show:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(1, 1, 1)
            # Plotting original data
            plt.plot(scores, y_values, linewidth=2.5, label='Original data')
            # Plotting the loess
            plt.plot(x_loess, y_loess, 'r--', linewidth=2, label='LOESS')
            # Highlight the maximum point on the LOESS curve
            plt.scatter(max_x, max_y, color='red', s=40, label=f'Maximum = ({(max_x):.2f}, {max_y:.2f})')


            for i in range(len(y_loess)-1, -1, -1):
                if y_loess[i] >= 0.06:
                    plt.scatter(x_loess[i], y_loess[i], color='purple', s=40, label=f'IP = ({(x_loess[i]):.2f}, {y_loess[i]:.2f})')
                    break

            # Adding event collection
            yevents = EventCollection(y_values, color=[0.5, 0.1, 0.47], linelength=0.02, orientation='vertical', lineoffset=-0.045)
            ax.add_collection(yevents)

            # Adding labels and title
            plt.xlabel(xlabel)
            plt.ylabel(ylabel)
            plt.title(title)

            # Finalizing
            plt.legend()
            plt.tight_layout()
            plt.gca().xaxis.set_major_locator(ticker.MaxNLocator())
            plt.grid()
            plt.show()
            # plt.savefig(f'out/{file_name}.png', dpi=fig.dpi)
            plt.close()

        return (max_x, x_zero)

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
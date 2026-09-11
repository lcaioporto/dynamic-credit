import pandas as pd
import numpy as np
from Pipelines.functions.utils import Utils
from Pipelines.functions.sa_functions import SAModel
from Pipelines.functions.clf_functions import ClfModel
from sklearn.metrics import roc_auc_score
from itertools import accumulate
import os

class CreditSimulation():
    def __init__(
            self, model: SAModel | ClfModel, is_sa: bool, start_date: pd.Timestamp, first_test_date: pd.Timestamp, y_gap: int,
            is_sample: bool, is_term60: bool, defaulter_harm_factor: float, final_date: pd.Timestamp, plot_surv_curve: bool = False,
            strategy_name: str = "economic", strategy_value: float | int = 0, out_dir_root: str = "",
            use_cv: bool = True, use_sw: bool = True, sim_profit_defaulter: float = -1.0 / 0.1523
        ) -> None:
        # Standard data
        self.use_cv = use_cv
        self.use_sw = use_sw
        self.sim_profit_defaulter = sim_profit_defaulter
        self.is_sample = is_sample
        self.strategy_name: str = strategy_name 
        self.strategy_value: float | int = strategy_value
        self.is_term60 = is_term60
        self.defaulter_harm_factor = defaulter_harm_factor
        self.model: SAModel | ClfModel = model
        self.is_sa: bool = is_sa
        self.plot_surv_curve: bool = plot_surv_curve
        self.y_gap = y_gap
        self.utils = Utils()
        # Time parameters
        self.X_train_start_date: pd.Timestamp = None
        self.X_train_end_date: pd.Timestamp = None
        self.y_train_date: pd.Timestamp = None
        self.final_date: pd.Timestamp = final_date
        self.start_date: pd.Timestamp = start_date
        self.start_year: pd.Timestamp = None
        self.start_month: pd.Timestamp = None
        self.first_test_date: pd.Timestamp = first_test_date
        # Lists
        # List of the model ROC AUC performance in each iteration
        self.AUC_list: list = []
        # List of the number of loans accepted in each iteration
        self.lst_acc: list = []
        # List of the number of loans rejected in each iteration
        self.lst_rej: list = []
        # List of the model profit in each iteration
        self.lst_model_profit: list = []
        self.lst_model_sim_profit: list = []
        # List of the baseline profit in each iteration
        self.lst_baseline_profit: list = []
        self.lst_baseline_sim_profit: list = []
        # List of the model profitability in each iteration
        self.lst_model_profitability: list = []
        self.lst_model_sim_profitability: list = []
        # List of the baseline profitability in each iteration
        self.lst_baseline_profitability: list = []
        self.lst_baseline_sim_profitability: list = []
        # List of the thresholds
        self.thresholds: list = []
        # Per-iteration diagnostics from context-limited estimators (empty for the others)
        self.context_diagnostics: list = []
        # Survival function
        self.surv_x1: np.ndarray = np.array([])
        self.surv_y1: np.ndarray = np.array([])
        self.surv_x2: np.ndarray = np.array([])
        self.surv_y2: np.ndarray = np.array([])
        self.output_dir_root = out_dir_root
        # Ensure the directories exist
        os.makedirs(f"{self.output_dir_root}", exist_ok=True)

    def set_time_params(self) -> None:
        '''
        Define initial time parameters according to y_gap and predefined variables.
        '''
        self.X_train_start_date = self.start_date
        self.y_train_date = self.first_test_date
        self.X_train_end_date = self.y_train_date - pd.DateOffset(months=self.y_gap)

        if self.X_train_end_date < self.X_train_start_date:
            raise ValueError(f"FIRST_TEST_DATE ({self.first_test_date.date()}) is too early to accommodate START_DATE ({self.start_date.date()}) and Y_GAP ({self.y_gap}).")

        initial_train_months = (self.X_train_end_date.to_period("M") - self.X_train_start_date.to_period("M")).n + 1
        print(f"Initial Training Window Size (months): {initial_train_months}, Y_TRAIN_GAP: {self.y_gap}")
        print(f"First testing iteration will occur on: {self.y_train_date.date()}")

        # String auxiliars to print running state
        self.start_year = self.X_train_start_date.year
        self.start_month = self.X_train_start_date.month

    def save_iteration_data(self, count: int) -> None:
        print("Saving iteration data...")

        os.makedirs(f"{self.output_dir_root}/iterations", exist_ok=True)

        # Save the training data
        training_df_data = pd.DataFrame({
            'id': self.model.train_ids,
            'loan_amnt': self.model.train_loan_amnt_all,
            'score': self.model.y_train_scores,
            'label': self.model.y_train_true,
            'ir': self.model.train_ir,
            'sim_profit': self.model.train_sim_profit,
            'sim_loan_amnt': self.model.train_sim_loan_amnt,
            'ended_loans_mask': self.model.ended_loans_mask
        })
        
        training_df_data['profit'] = np.nan
        mask = training_df_data['ended_loans_mask'] == 1

        # Insert the profit information in the proper positions
        training_df_data.loc[mask, 'profit'] = self.model.train_profit

        training_df_data.to_parquet(f"{self.output_dir_root}/iterations/{self.model.name}_it{count}_train.parquet", engine="pyarrow")

        # Save the testing data
        testing_df_data = pd.DataFrame({
            'id': self.model.test_ids,
            'profit': self.model.test_profit,
            'loan_amnt': self.model.test_loan_amnt,
            'score': self.model.y_test_scores,
            'label': self.model.y_test_true,
            'ir': self.model.test_ir,
            'sim_profit': self.model.test_sim_profit,
            'sim_loan_amnt': self.model.test_sim_loan_amnt,
            'roc_auc': self.AUC_list[-1]
        })
        testing_df_data.to_parquet(f"{self.output_dir_root}/iterations/{self.model.name}_it{count}_test.parquet", engine="pyarrow")

        print("Iteration data saved!")

    def save_results(self) -> None:
        '''
        Save the final results of the credit simulation for a specific model.
        '''
        acceptance_rate_list = [self.lst_acc[i] / (self.lst_acc[i] + self.lst_rej[i]) for i in range(len(self.lst_acc))]

        # Save all the main statistics obtained from the simulation
        model_output = {
            'model_name': self.model.name,
            'y_gap': self.y_gap,
            'is_sample': self.is_sample,
            'is_term60': self.is_term60,
            'use_sw': self.use_sw,
            'use_cv': self.use_cv,
            'defaulter_harm_factor': self.defaulter_harm_factor,
            'strategy_name': self.strategy_name,
            'strategy_value': self.strategy_value,
            'period': f'{self.start_date.strftime("%Y-%m")} to {self.final_date.strftime("%Y-%m")}',
            'x_axis': list(range(len(self.thresholds))),
            'thresholds': self.thresholds,
            'ROC_AUC_values': self.AUC_list,
            'acceptance_rate_values':acceptance_rate_list,
            # Real
            'model_monthly_profits': self.lst_model_profit,
            'baseline_monthly_profits': self.lst_baseline_profit,
            'model_cumulative_profits': list(accumulate(self.lst_model_profit)),
            'baseline_cumulative_profits': list(accumulate(self.lst_baseline_profit)),
            'model_profitability_values': self.lst_model_profitability,
            'baseline_profitability_values': self.lst_baseline_profitability,
            # Simulated
            'model_sim_monthly_profits': self.lst_model_sim_profit,
            'baseline_sim_monthly_profits': self.lst_baseline_sim_profit,
            'model_sim_cumulative_profits': list(accumulate(self.lst_model_sim_profit)),
            'baseline_sim_cumulative_profits': list(accumulate(self.lst_baseline_sim_profit)),
            'model_sim_profitability_values': self.lst_model_sim_profitability,
            'baseline_sim_profitability_values': self.lst_baseline_sim_profitability,
        }

        if self.context_diagnostics:
            model_output['context_diagnostics'] = self.context_diagnostics

        # Numpy scalars render as `np.float64(...)` under numpy 2, which makes the
        # printed block unparseable when reconstructing a lost output from the log --
        # and the log is the only copy when a run is interrupted after printing but
        # before the JSON lands. Normalise once so both carry the same plain numbers.
        model_output = {k: Utils.convert_floats(v) for k, v in model_output.items()}

        print("========= MODEL OUTPUT ==========")
        for key, value in model_output.items():
            print(f"{key}: {value}")
        print("=================================")
        Utils.save_dict_as_json(model_output, self.output_dir_root, f'{self.model.name}_output')

    def credit_simulation(self) -> None:
        '''
        Simulate a full memory sliding-window approach. The given model is constantly trained and tested every iteration.
        '''
        self.set_time_params()
        count: int = 0
        print(f"FINAL DATE: {self.final_date.date()}")

        # Calculate the total number of iterations to inform the user the simulation execution progress
        n_months_total = (self.final_date.to_period("M") - self.y_train_date.to_period("M")).n
        N_ITERATIONS = max(0, n_months_total + 1)

        while (self.y_train_date + pd.DateOffset(months=1)) <= self.final_date:
            # Set the limits for training and testing data
            if count > 0:
                self.y_train_date += pd.DateOffset(months=1)
                self.X_train_end_date += pd.DateOffset(months=1)
            test_date = self.y_train_date

            # Visualize dates
            self.utils.print_dates(self.X_train_start_date, self.X_train_end_date, self.y_train_date, test_date, self.start_year)

            # Define train/test data
            self.model.set_train_data(self.X_train_start_date, self.X_train_end_date, self.y_train_date, is_term60=self.is_term60)
            # Set test data
            self.model.set_test_data(test_date)

            print("Initiating fitting and predicting process...")
            print(f'Number of observations in training: {self.model.X_train.shape[0]}')
            if self.is_sa:
                n_defaulters_to_train = sum(event for event, _ in self.model.y_train)
                print(f'Number of defaulters in train to fit: {n_defaulters_to_train}')
                print(f'Ratio of defaulters in train to fit: {(n_defaulters_to_train/len(self.model.y_train)):.4f}')
            else:
                print(f'Number of defaulters in train to fit: {sum(self.model.y_train)}')
                print(f'Ratio of defaulters in train to fit: {np.mean(self.model.y_train):.4f}')

            # Choose technique to define the credit scores
            if self.is_sa:
                self.model.apply_ausc_output(use_cv=self.use_cv, use_sw=self.use_sw)
            else:
                self.model.apply_output(use_cv=self.use_cv, use_sw=self.use_sw)
            
            print("Fitting and predicting finished!")

            # Context-limited estimators expose how much of the history they actually
            # used. Without this there is no way to tell "the model is worse" apart from
            # "the model saw 5% of the data". Absent on every other estimator.
            estimator = self.model.pipeline.named_steps.get("model")
            diagnostics = getattr(estimator, "diagnostics_", None)
            if diagnostics is not None:
                self.context_diagnostics.append(diagnostics)

            self.AUC_list.append(roc_auc_score(self.model.y_test_true, self.model.y_test_scores))
            
            # To define the threshold, only loans certainly already fully observed - ended loans (X_train['last_pymnt_d'] <= y_date - pd.DateOffset(months=4)) - are considered
            if self.model.y_train_scores_ended_loans.size == 0:
                raise ValueError("There is no already labeled data in your train. Increase the training set to have usable data for the threshold definition.")


            # Simulated and all loans
            if self.is_sa:
                self.model.y_train = self.model.y_train['status']

            mask_defaulters_all = (self.model.y_train == 1)
            mask_goods_all = ~mask_defaulters_all

            # The `sim_profit` column encodes the TRUE outcome, while the masks encode what
            # is known at y_date. Mixing the two puts unconfirmed defaulters in the "good"
            # bucket carrying a large negative profit, and once they cancel out the good
            # payers the denominator of c_bad crosses zero and the threshold collapses --
            # the policy then rejects every applicant for that month. Re-derive the
            # simulated economics from the censored label so both sides of the ratio share
            # one information horizon, which is the same discipline the labels and the
            # sample weights already follow.
            sim_profit_censored = np.where(mask_defaulters_all, self.sim_profit_defaulter, 1.0)

            defaulters_total_sim_profit = sim_profit_censored[mask_defaulters_all].sum()
            non_defaulters_total_sim_profit = sim_profit_censored[mask_goods_all].sum()
            defaulters_total_sim_loan_amnt = self.model.train_sim_loan_amnt[mask_defaulters_all].sum()
            non_defaulters_total_sim_loan_amnt = self.model.train_sim_loan_amnt[mask_goods_all].sum()
            
            # Real and only ended loans
            mask_defaulters = (self.model.y_train_true_ended_loans == 1)
            mask_goods = ~mask_defaulters

            defaulters_total_profit = self.model.train_profit[mask_defaulters].sum()
            non_defaulters_total_profit = self.model.train_profit[mask_goods].sum()
            defaulters_total_loan_amnt = self.model.train_loan_amnt[mask_defaulters].sum()
            non_defaulters_total_loan_amnt = self.model.train_loan_amnt[mask_goods].sum()

            print(f'Test ROC AUC: {self.AUC_list[-1]:.4f}')

            if self.strategy_name == "top_x":
                # Accept only the top X%
                threshold = np.percentile(self.model.y_test_scores, self.strategy_value * 100)
                print(f'Defining the threshold to strictly accept the top {int(self.strategy_value * 100)}% of test loans.')
            
            elif self.strategy_name == "economic":
                if self.strategy_value == 0:
                    threshold = Utils.find_optimal_economic_threshold(
                        self.model.y_train_scores_ended_loans,
                        self.model.train_profit,
                        self.model.train_loan_amnt,
                        strategy = 0
                    )
                elif self.strategy_value == 1:
                    threshold = Utils.find_optimal_economic_threshold(
                        self.model.y_train_scores_ended_loans,
                        self.model.train_profit,
                        self.model.train_loan_amnt,
                        strategy = 1
                    )
                elif self.strategy_value == 2:
                    threshold = Utils.betas_for_profit_maximization(
                        self.model.y_train_scores,
                        self.model.y_train,
                        defaulters_total_sim_profit,
                        non_defaulters_total_sim_profit,
                        show=False
                    )
                elif self.strategy_value == 3:
                    threshold = Utils.find_fpr_fnr_equal_threshold(
                        self.model.y_train_true_ended_loans,
                        self.model.y_train_scores_ended_loans
                    )
                elif self.strategy_value == 4:
                    threshold = Utils.betas_for_profitability_maximization(
                        self.model.y_train_scores,
                        self.model.y_train,
                        defaulters_total_sim_profit,
                        defaulters_total_sim_loan_amnt,
                        non_defaulters_total_sim_profit,
                        non_defaulters_total_sim_loan_amnt,
                        show=False
                    )
                else:
                    raise ValueError("Invalid economic strategy value. It must be 0, 1, 2, 3 or 4.")
            else:
                raise ValueError(f"Unknown strategy_name: {self.strategy_name}")
            
            print(f'Selected threshold: {threshold:.4f}')
            print(f'Ratio of samples below the threshold in train {np.mean(self.model.y_train_scores_ended_loans < threshold):.4f}')
            print(f'Ratio of samples below the threshold in test {np.mean(self.model.y_test_scores < threshold):.4f}')

            # Append the threshold
            self.thresholds.append(threshold)

            # Credit policy - define accepted and rejected loans
            (
                self.model.data,
                n_acc, n_rej,
                model_profit, baseline_profit, model_profitability, baseline_profitability,
                model_sim_profit, baseline_sim_profit, model_sim_profitability, baseline_sim_profitability
            ) = Utils.credit_policy(
                    self.model.data, self.model.y_test_scores, threshold,
                    self.model.test_profit, self.model.test_loan_amnt,
                    self.model.test_sim_profit, self.model.test_sim_loan_amnt,
                    self.model.test_ids
                )

            self.save_iteration_data(count)

            # Credit lists
            self.lst_acc.append(n_acc)
            self.lst_rej.append(n_rej)
            # Real
            self.lst_model_profit.append(model_profit)
            self.lst_baseline_profit.append(baseline_profit)
            self.lst_model_profitability.append(model_profitability)
            self.lst_baseline_profitability.append(baseline_profitability)
            # Simulated
            self.lst_model_sim_profit.append(model_sim_profit)
            self.lst_baseline_sim_profit.append(baseline_sim_profit)
            self.lst_model_sim_profitability.append(model_sim_profitability)
            self.lst_baseline_sim_profitability.append(baseline_sim_profitability)

            if self.plot_surv_curve and self.is_sa:
                if count == 0:
                    self.surv_x1, self.surv_y1 = self.model.get_surv_curve_sample()
                elif self.y_train_date == self.final_date:
                    self.surv_x2, self.surv_y2 = self.model.get_surv_curve_sample()

            count += 1
            print(f'Progress: {count}/{N_ITERATIONS}')

        self.save_results()
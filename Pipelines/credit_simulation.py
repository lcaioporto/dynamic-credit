import pandas as pd
import numpy as np
from Pipelines.functions.utils import Utils
from Pipelines.functions.sa_functions import SAModel
from Pipelines.functions.clf_functions import ClfModel
from sklearn.metrics import roc_auc_score
from itertools import accumulate, zip_longest
import os
import json

class CreditSimulation():
    def __init__(
            self, model: SAModel | ClfModel, sa: bool, start_date: pd.Timestamp, y_gap: int, is_sample: bool, is_term60: bool, defaulter_harm_factor: float,
            plot_surv_curve: bool = False, final_date: pd.Timestamp = pd.to_datetime('2018-11-01'), threshold_definition: int = 0,
            presetting_experiment: bool = False
        ) -> None:
        # Standard data
        self.presetting_experiment = presetting_experiment
        self.is_sample = is_sample
        self.is_term60 = is_term60
        self.defaulter_harm_factor = defaulter_harm_factor
        self.model: SAModel | ClfModel = model
        self.sa: bool = sa
        self.threshold_definition: int = threshold_definition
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
        # self.test_gap is the number of months between the end train date and the date in which the test will be made
        self.test_gap: int = None
        # Lists
        # List of the model ROC AUC performance in each iteration
        self.AUC_list: list = []
        # List of the number of loans accepted in each iteration
        self.lst_acc: list = []
        # List of the number of loans rejected in each iteration
        self.lst_rej: list = []
        # List of the model profit in each iteration
        self.lst_model_profit: list = []
        # List of the baseline profit in each iteration
        self.lst_baseline_profit: list = []
        # List of the baseline profit per loan in each iteration
        self.lst_baseline_profit_pl: list = []
        # List of the model profit per loan in each iteration
        self.lst_model_profit_pl: list = []
        # List of the model profitability in each iteration
        self.lst_model_profitability: list = []
        # List of the baseline profitability in each iteration
        self.lst_baseline_profitability: list = []
        # List of the thresholds
        self.thresholds: list = []
        # Survival function
        self.surv_x1: np.ndarray = np.array([])
        self.surv_y1: np.ndarray = np.array([])
        self.surv_x2: np.ndarray = np.array([])
        self.surv_y2: np.ndarray = np.array([])
        # Map defaulters and non-defaulters in a list of tuples (V, N) where V is the total profit
        # of the time t, and N is the total amount of people considered in the calculus of this profit
        self.betas_dict_for_profit_maximization: dict[int, list] = {
                                    0: [],
                                    1: []
                                }
        # It follows the same idea of the self.betas_dict_for_profit_maximization, but to calculate profitability
        self.betas_dict_for_profitability_maximization: dict[int, list] = {
                                    0: [],
                                    1: []
                                }
        self.output_dir_root = f'out/{self.model.name}/t{threshold_definition}'

    def set_time_params(self) -> None:
        '''
        Define initial time parameters according to y_gap and predefined variables.
        '''
        self.X_train_start_date = self.start_date

        if self.y_gap == 4:
            if self.presetting_experiment:
                X_TRAIN_INITIAL_SIZE = 8
            else:
                X_TRAIN_INITIAL_SIZE = 32
            Y_TRAIN_GAP = 4
        elif self.y_gap == 1:
            if self.presetting_experiment:
                X_TRAIN_INITIAL_SIZE = 12
            else:
                X_TRAIN_INITIAL_SIZE = 36
            Y_TRAIN_GAP = 1
        else:
            raise ValueError("Invalid y_gap value. It must be 0 or 4.")

        self.X_train_end_date = self.X_train_start_date + pd.DateOffset(months=X_TRAIN_INITIAL_SIZE-1)

        print(f"X_TRAIN_INITIAL_SIZE: {X_TRAIN_INITIAL_SIZE}, Y_TRAIN_GAP: {Y_TRAIN_GAP}")
        # Test gap zero means that we are testing exactly on the current date 
        # It is important to note this only makes sense because Y_TRAIN_GAP = 1
        # Consequently, the data to be used on the test simulates the new applicants of the current month,
        # and we use data from until the last month to train our model and apply them to the new applicants to select who
        # to approve and who to reject
        self.test_gap = 0
        self.y_train_date = self.X_train_end_date + pd.DateOffset(months=Y_TRAIN_GAP)

        # String auxiliars to print running state
        self.start_year = self.X_train_start_date.year
        self.start_month = self.X_train_start_date.month

    def save_iteration_data(self, count: int) -> None:
        print("Saving iteration data...")

        os.makedirs(f"{self.output_dir_root}/iterations", exist_ok=True)

        # Save the training data
        training_data = {
            'id': self.model.train_ids,
            'profit': self.model.train_profit,
            'loan_amnt': self.model.train_loan_amnt,
            'score': self.model.y_train_scores,
            'label': self.model.y_train_true,
            'ir': self.model.train_ir,
            'ended_loans_mask': self.model.ended_loans_mask
        }
        # Use zip_longest to pad shorter lists with None
        # This is necessary because self.model.train_profit and self.model.train_loan_amnt are defined in a limited
        # part of the data (only those loans already finalized), making their lists shorter
        # Special care must be taken when analyzing this data to consider that the self.model.train_profit and self.model.train_loan_amnt
        # are not in the same order of the rest of the data. One must utilize the ended_loans_mask to know to which values they correspond (in order).
        rows = list(zip_longest(*training_data.values()))
        training_df_data = pd.DataFrame(rows, columns=training_data.keys())
        training_df_data.to_parquet(f"{self.output_dir_root}/iterations/{self.model.name}_it{count}_train.parquet", engine="pyarrow")

        # Save the testing data
        testing_data = {
            'id': self.model.test_ids,
            'profit': self.model.test_profit,
            'loan_amnt': self.model.test_loan_amnt,
            'score': self.model.y_test_scores,
            'label': self.model.y_test_true,
            'ir': self.model.test_ir,
            'roc_auc': self.AUC_list[-1]
        }
        testing_df_data = pd.DataFrame(testing_data)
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
            'defaulter_harm_factor': self.defaulter_harm_factor,
            'threshold_definition': self.threshold_definition,
            'period': f'{self.start_date.strftime("%Y-%m")} to {self.final_date.strftime("%Y-%m")}',
            'x_axis': list(range(len(self.thresholds))),
            'thresholds': self.thresholds,
            'ROC_AUC_values': self.AUC_list,
            'acceptance_rate_values':acceptance_rate_list,
            'model_monthly_profits': self.lst_model_profit,
            'baseline_monthly_profits': self.lst_baseline_profit,
            'model_cumulative_profits': list(accumulate(self.lst_model_profit)),
            'baseline_cumulative_profits': list(accumulate(self.lst_baseline_profit)),
            'model_profitability_values': self.lst_model_profitability,
            'baseline_profitability_values': self.lst_baseline_profitability,
        }

        print("========= MODEL OUTPUT ==========")
        for key, value in model_output.items():
            print(f"{key}: {value}")
        print("=================================")
        Utils.save_dict_as_json(model_output, self.output_dir_root, f'{self.model.name}_output')

    def credit_simulation(self) -> None:
        '''
        Simulate a full memory sliding-window approach. The given model is constantly trained and tested every iteration.
        '''
        os.makedirs(f"{self.output_dir_root}", exist_ok=True)
        self.set_time_params()
        count: int = 0
        print(f"X_TRAIN_START_DATE: {self.X_train_start_date}")
        print(f"X_TRAIN_END_DATE: {self.X_train_end_date}")
        print(f"Y TRAIN DATE (end train date): {self.y_train_date}")
        print(f"FINAL DATE: {self.final_date}")

        # Calculate the total number of iterations to inform the user the simulation execution progress
        n_months_total = (self.final_date.to_period("M") - self.y_train_date.to_period("M")).n
        N_ITERATIONS = max(0, n_months_total + 1 - (self.test_gap))

        while (self.y_train_date + pd.DateOffset(months=self.test_gap+1)) <= self.final_date:
            # Set the limits for training and testing data
            if count > 0:
                self.y_train_date += pd.DateOffset(months=1)
                self.X_train_end_date += pd.DateOffset(months=1)
            test_date = self.y_train_date + pd.DateOffset(months=self.test_gap)

            # Visualize dates
            self.utils.print_dates(self.X_train_start_date, self.X_train_end_date, self.y_train_date, test_date, self.start_year)

            # Define train/test data
            self.model.set_train_data(self.X_train_start_date, self.X_train_end_date, self.y_train_date)
            # Set test data
            self.model.set_test_data(test_date)

            # Fit the model
            print("Fitting model...")
            print(f'Number of observations in training: {self.model.X_train.shape[0]}')
            if self.sa:
                n_defaulters_to_train = 0
                for event, duration in self.model.y_train:
                    if event:
                        n_defaulters_to_train += 1
                print(f'Number of defaulters in train to fit: {n_defaulters_to_train}')
                print(f'Ratio of defaulters in train to fit: {(n_defaulters_to_train/len(self.model.y_train)):.3f}')
            else:
                print(f'Number of defaulters in train to fit: {sum(self.model.y_train)}')
                print(f'Ratio of defaulters in train to fit: {np.mean(self.model.y_train)}')

            self.model.pipeline.fit(self.model.X_train, self.model.y_train, model__sample_weight=self.model.sample_weights)
            print("Fitting finished!")

            # Choose technique to define the credit scores
            if self.sa:
                if self.model.name == "RSF_AUSC" or self.model.name == "CPH_AUSC":
                    self.model.apply_ausc_output()
                else:
                    self.model.apply_punctual_output()
            else:
                self.model.apply_output()

            self.AUC_list.append(roc_auc_score(self.model.y_test_true, self.model.y_test_scores))

            # If we are working in a presetting experiment, it is not necessary to consider any threshold-related topic
            # It means that we do not need to calculate the threshold and neither apply the credit policy
            # In this case, we simply fit the model, obtain the credit scores and then jump to the next iteration
            if self.presetting_experiment:
                count += 1
                print(f'Progress: {count}/{N_ITERATIONS}')
                print(f'ROC AUC: {self.AUC_list[-1]}')
                continue
            
            # To define the threshold, only loans certainly already fully observed - ended loans (X_train['last_pymnt_d'] <= y_date - pd.DateOffset(months=4)) - are considered
            if self.model.y_train_scores_ended_loans.size == 0:
                raise ValueError("There is no already labeled data in your train. Increase the training set to have usable data for the threshold definition.")

            # Get train monthly infos to define the thresh using the training data
            # The _dict suffix in the variable name indicates that the variable is a dictionary mapping scores (keys) to the quantity specified by the name (values)
            (train_cumulative_profitability_dict, train_quantity_per_score_dict,
            train_profit_dict, train_loan_amnt_dict
            ) = Utils.get_monthly_infos_dicts(
                self.model.y_train_scores_ended_loans, self.model.train_profit, self.model.train_loan_amnt
            )

            (train_def_profit_dict, 
            train_non_def_profit_dict
            ) = Utils.map_scores_val_defaulter_non_defaulter(
                self.model.y_train_scores_ended_loans, self.model.y_train_true_ended_loans,
                self.model.train_profit
            )

            (train_def_loan_amnt_dict,
            train_non_def_loan_amnt_dict
            ) = Utils.map_scores_val_defaulter_non_defaulter(
                self.model.y_train_scores_ended_loans, self.model.y_train_true_ended_loans,
                self.model.train_loan_amnt
            )

            print(f'Ratio of defaulters in train true ended loans: {np.mean(self.model.y_train_true_ended_loans)}')
            print(f'Test ROC AUC: {self.AUC_list[-1]}')

            if self.threshold_definition == 0:
                threshold = Utils.use_profit_maximization_to_define_thresh(
                    train_profit_dict, train_quantity_per_score_dict,
                    train_def_profit_dict, train_non_def_profit_dict, show=False
                )
            elif self.threshold_definition == 1:
                threshold, _ = Utils.use_profitability_to_define_thresh(
                    train_cumulative_profitability_dict, show=False
                )
            elif self.threshold_definition == 2:
                # Firstly, let's add the data of this current month to the betas_dict.
                defaulters_total_profit = sum(train_def_profit_dict.values())
                number_of_defaulters_considered_to_calculate_profit = sum(self.model.y_train_true_ended_loans)
                non_defaulters_total_profit = sum(train_non_def_profit_dict.values())
                number_of_non_defaulters_considered_to_calculate_profit = len(self.model.y_train_true_ended_loans) - number_of_defaulters_considered_to_calculate_profit

                new_non_defaulters_tuple = (non_defaulters_total_profit, number_of_non_defaulters_considered_to_calculate_profit)
                new_defaulters_tuple = (defaulters_total_profit, number_of_defaulters_considered_to_calculate_profit)
                self.betas_dict_for_profit_maximization[0].append(new_non_defaulters_tuple)
                self.betas_dict_for_profit_maximization[1].append(new_defaulters_tuple)

                # Use the data to define the threshold
                threshold = Utils.betas_for_profit_maximization(
                    self.model.y_train_scores_ended_loans, self.model.y_train_true_ended_loans,
                    self.betas_dict_for_profit_maximization, show=False
                )
            elif self.threshold_definition == 3:
                threshold = Utils.find_fpr_fnr_equal_threshold(
                    self.model.y_train_true_ended_loans, self.model.y_train_scores_ended_loans
                )
            elif self.threshold_definition == 4:
                defaulters_total_profit = sum(train_def_profit_dict.values())
                loan_amnt_of_defaulters_considered_to_calculate_profit = sum(train_def_loan_amnt_dict.values())
                non_defaulters_total_profit = sum(train_non_def_profit_dict.values())
                loan_amnt_of_non_defaulters_considered_to_calculate_profit = sum(train_non_def_loan_amnt_dict.values())

                new_non_defaulters_tuple = (non_defaulters_total_profit, loan_amnt_of_non_defaulters_considered_to_calculate_profit)
                new_defaulters_tuple = (defaulters_total_profit, loan_amnt_of_defaulters_considered_to_calculate_profit)
                self.betas_dict_for_profitability_maximization[0].append(new_non_defaulters_tuple)
                self.betas_dict_for_profitability_maximization[1].append(new_defaulters_tuple)

                # Use the data to define the threshold
                threshold = Utils.betas_for_profitability_maximization(
                    self.model.y_train_scores_ended_loans, self.model.y_train_true_ended_loans,
                    self.betas_dict_for_profitability_maximization, show=True
                )
            else:
                raise ValueError("Invalid threshold definition. It must be 0, 1, 2, 3 or 4.")

            print(f'Selected threshold: {threshold}')
            print(f'Ratio of samples below the threshold in train {np.mean(self.model.y_train_scores_ended_loans < threshold)}')
            print(f'Ratio of samples below the threshold in test {np.mean(self.model.y_test_scores < threshold)}')

            # Append the threshold
            self.thresholds.append(threshold)

            # Credit policy - define accepted and rejected loans
            (
                self.model.data,
                n_acc,
                n_rej,
                model_profit,
                baseline_profit,
                model_profit_pl,
                baseline_profit_pl,
                model_profitability,
                baseline_profitability
            ) = Utils.credit_policy(
                    self.model.data, self.model.y_test_scores, threshold, self.model.test_profit,
                    self.model.test_loan_amnt, self.model.test_ids
                )

            self.save_iteration_data(count)

            # Credit lists
            self.lst_acc.append(n_acc)
            self.lst_rej.append(n_rej)
            self.lst_model_profit.append(model_profit)
            self.lst_baseline_profit.append(baseline_profit)
            self.lst_model_profit_pl.append(model_profit_pl)
            self.lst_baseline_profit_pl.append(baseline_profit_pl)
            self.lst_model_profitability.append(model_profitability)
            self.lst_baseline_profitability.append(baseline_profitability)

            if self.plot_surv_curve and self.sa and self.model.name != 'IPCRidge':
                if count == 0:
                    self.surv_x1, self.surv_y1 = self.model.get_surv_curve_sample()
                elif self.y_train_date == self.final_date:
                    self.surv_x2, self.surv_y2 = self.model.get_surv_curve_sample()

            count += 1
            print(f'Progress: {count}/{N_ITERATIONS}')

        if self.presetting_experiment:
            print(f'\nROC AUC list:\n{self.AUC_list}\n')
            with open(f"{self.output_dir_root}/{self.model.name}_ROC_AUC_values.json", 'w') as f:
                json.dump(
                    {
                        'ROC_AUC_values': self.AUC_list
                    },
                    f
                )
        else:
            self.save_results()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from itertools import accumulate
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import make_interp_spline
import pyloess

class Plot():
    def __init__(self, x_labels: list | np.ndarray, x: list | np.ndarray, fig_number: int):
        self.x_labels: list | np.ndarray = x_labels
        self.x: list | np.ndarray = x
        self.fig_number: int = fig_number
    
    @staticmethod
    def plot_score_label(dict: dict, title: str, file_name: str) -> None:
        sorted_dict = Utils.sort_dict(dict)
        keys = list(sorted_dict.keys())
        blue_values = [sorted_dict[key][0] for key in keys]
        red_values = [sorted_dict[key][1] for key in keys]

        # Defining the positions on the x-axis
        x = np.arange(len(keys))

        # Interpolation points
        x_interp = np.linspace(x.min(), x.max(), 500)

        # Smooth curves using cubic spline interpolation
        blue_spline = make_interp_spline(x, blue_values, k=3)
        blue_smooth = blue_spline(x_interp)

        red_spline = make_interp_spline(x, red_values, k=3)
        red_smooth = red_spline(x_interp)

        fig = plt.figure('score_label', figsize=(12,7))

        # Width of the bars
        width = 0.35

        # Plotting the blue bars with higher transparency
        plt.bar(x, blue_values, width, label='Positive', color='blue', alpha=0.3)

        # Plotting the red bars with higher transparency
        plt.bar(x, red_values, width, label='Negative', color='red', alpha=0.3)

        # Plotting the smooth curves
        plt.plot(x_interp, blue_smooth, color='blue', linewidth=2, alpha=0.4)
        plt.plot(x_interp, red_smooth, color='red', linewidth=2, alpha=0.4)

        # Adding labels and title
        plt.xlabel('Scores')
        plt.ylabel('Quantity of pos/neg labels')
        plt.title(title)
        plt.xticks(ticks=x, labels=keys)
        plt.legend()

        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

        # Display the plot
        # plt.show()
        plt.savefig(f'out/{file_name}.png')
        plt.close()

    @staticmethod
    def plot_score_val(dict: dict, y_label: str, file_name: str, title: str, show: bool = 0) -> None:
        sorted_dict = Utils.sort_dict(dict)
        keys = list(sorted_dict.keys())
        y_values = list(sorted_dict.values())
        # Defining the positions on the x-axis
        x = np.arange(len(keys))

        # Interpolation points
        x_interp = np.linspace(x.min(), x.max(), 500)

        # Smooth curves using cubic spline interpolation
        red_spline = make_interp_spline(x, y_values, k=3)
        red_smooth = red_spline(x_interp)

        fig = plt.figure(figsize=(12, 8))

        # Width of the bars
        width = 0.35

        # Plotting the red bars with higher transparency
        plt.bar(x, y_values, width, label=y_label, color='red', alpha=0.3)

        # Plotting the smooth curves
        plt.plot(x_interp, red_smooth, color='red', linewidth=2, alpha=0.4)

        # Adding labels and title
        plt.xlabel('Scores')
        plt.ylabel(y_label)
        plt.title(title)
        plt.xticks(ticks=x, labels=keys)
        plt.legend()

        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

        plt.grid()
        # Display the plot
        if show: plt.show()
        plt.savefig(f'out/{file_name}.png')
        plt.close()

    @staticmethod
    def plot_score_profit_defaulter_non_defaulter(
            d_profit_defaulter: dict, d_profit_non_defaulter: dict, title: str, file_name: str, show: bool = 0
            ) -> None:
        '''
        Plot the profit of the defaulter and non-defaulter.
        '''
        def_scores = list(d_profit_defaulter.keys())
        non_def_scores = list(d_profit_non_defaulter.keys())
        all_scores = list(set(def_scores + non_def_scores))
        all_scores.sort()

        def_profit_sorted = {k: d_profit_defaulter[k] * (-1) for k in sorted(d_profit_defaulter)}
        blue_values = [def_profit_sorted.get(score, 0) for score in all_scores]
        red_values = [d_profit_non_defaulter.get(score, 0) for score in all_scores]

        # Defining the positions on the x-axis
        x = np.arange(len(all_scores))

        # Interpolation points
        x_interp = np.linspace(x.min(), x.max(), 500)

        # Smooth curves using cubic spline interpolation
        blue_spline = make_interp_spline(x, blue_values, k=3)
        blue_smooth = blue_spline(x_interp)

        red_spline = make_interp_spline(x, red_values, k=3)
        red_smooth = red_spline(x_interp)

        fig = plt.figure(figsize=(12, 8))

        # Width of the bars
        width = 0.35

        # Plotting the blue bars with higher transparency
        plt.bar(x, blue_values, width, label='Defaulter Profit', color='blue', alpha=0.3)

        # Plotting the red bars with higher transparency
        plt.bar(x, red_values, width, label='Non-defaulter Profit', color='red', alpha=0.3)

        # Plotting the smooth curves
        plt.plot(x_interp, blue_smooth, color='blue', linewidth=2, alpha=0.4)
        plt.plot(x_interp, red_smooth, color='red', linewidth=2, alpha=0.4)

        # Adding labels and title
        plt.xlabel('Scores')
        plt.ylabel('Profit')
        plt.title(title)
        plt.xticks(ticks=x, labels=all_scores)
        plt.legend()

        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

        # Display the plot
        if show: plt.show()

        plt.savefig(f'out/{file_name}.png', dpi=fig.dpi)
        plt.close()

    @staticmethod
    def thresh_def_profitability_factor(
            dict_score_profitability: dict, dict_score_quantity: dict, dict_profit: dict, dict_loan_amnt: dict, factor: float = 1,
            xlabel: str = 'Scores', ylabel: str = 'Profitability', title: str = 'Scores vs Profitability'
            ) -> tuple[float, float]:
        # Sort the dictionary by keys
        sorted_dict_score_profitability = Utils.sort_dict(dict_score_profitability)
        sorted_dict_score_quantity = Utils.sort_dict(dict_score_quantity)
        sorted_dict_profit = Utils.sort_dict(dict_profit)
        sorted_dict_loan_amnt = Utils.sort_dict(dict_loan_amnt)

        # Keys and x-axis
        keys = list(sorted_dict_score_profitability.keys())
        x = np.array(keys)
        
        # y-axis
        y_profitability = np.array([sorted_dict_score_profitability[key] for key in keys])
        y_quantity = np.array([sorted_dict_score_quantity[key] for key in keys])
        y_profit = np.array([sorted_dict_profit[key] for key in keys])
        y_loan_amnt = np.array([sorted_dict_loan_amnt[key] for key in keys])

        # Baseline profitability
        baseline_profitability = sum(y_profit)/sum(y_loan_amnt)

        # Cumulative profitability
        lst_cumulative_profitability = []
        for i in range(0, len(y_profit)): # range(max_index, len(y_loess))
            curr_mean_profitability = sum(y_profit[:i+1])/sum(y_loan_amnt[:i+1])
            lst_cumulative_profitability.append(curr_mean_profitability)
        
        lst_cumulative_profitability = np.array(lst_cumulative_profitability)

        # Fit a LOESS model to the data
        try:
            loess_result = pyloess.loess(x, lst_cumulative_profitability)
        except:
            return (max(x), max(x))
        x_loess = loess_result[:, 0]
        y_loess = loess_result[:, 1]

        # Find the maximum point on the LOESS curve
        max_index = np.argmax(y_loess)
        max_x = x[max_index]
        max_y = y_loess[max_index]

        fig, ax1 = plt.subplots(figsize=(12, 8))

        # Plot baseline profitability
        ax1.plot([0, 1], [baseline_profitability]*2, linewidth=2.5, color='orange', label=f'Baseline Profitability {baseline_profitability:.2f}')
        # Plotting original data
        ax1.plot(x, lst_cumulative_profitability, '-o', linewidth=2.5, label='Cumulative profitability')
        # Plotting the loess
        ax1.plot(x_loess, y_loess, 'r--', linewidth=2, label='LOESS')
        # Highlight the maximum point on the LOESS curve
        ax1.scatter(max_x, max_y, color='red', s=60, label=f'Maximum = ({(max_x):.2f}, {max_y:.2f})')

        for i in range(max_index, len(y_loess)):
            y = y_loess[i]
            if y < baseline_profitability * factor:
                threhsold = x_loess[i]
                save_y = y
                ax1.scatter(x_loess[i], y, color='green', s=60, label=f'Threshold = ({(x_loess[i]):.2f}, {y_loess[i]:.2f})')
                break
        
        # Adding labels and title
        ax1.set_xlabel(xlabel)
        ax1.set_ylabel(ylabel)
        ax1.set_title(title)
        plt.grid(axis='x')

        ax2 = ax1.twinx()
        ax2.bar(x, y_quantity, width=0.01, alpha=0.15, label='Quantity', align='center')
        ax2.set_ylabel('Quantity')

        # Finalizing
        leg1 = ax1.legend() # loc = 'upper left'
        leg1.get_frame().set_facecolor('white')
        leg1.get_frame().set_edgecolor('black')
        leg1.get_frame().set_alpha(1)

        leg2 = ax2.legend(loc='upper left')
        leg2.get_frame().set_facecolor('white')
        leg2.get_frame().set_edgecolor('black')
        # leg2.get_frame().set_alpha(1)

        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator())
        plt.show()
        plt.close()

        return (threhsold, max_x)

    def plot_credit_policy(
            self, lst_acc: list | np.ndarray, lst_rej: list | np.ndarray,
            model_name: str, duration_str: str, lst_model_profit: list | np.ndarray,
            lst_baseline_profit: list | np.ndarray, lst_model_profit_pp: list | np.ndarray,
            lst_baseline_profit_pp: list | np.ndarray, lst_model_profitability: list | np.ndarray,
            lst_baseline_profitability: list | np.ndarray, save: bool
            ) -> tuple[float, float, float]:
        '''
        Plot the graphic with the accpected and rejected people and another one with
        the profit.
        '''
        # Calculate the cumulative profit
        cumulative_model_profit = list(accumulate(lst_model_profit))
        cumulative_baseline_profit = list(accumulate(lst_baseline_profit))

        # Calculate the number of accepted / total
        lst_acc_per_total = [lst_acc[i] / (lst_acc[i] + lst_rej[i]) for i in range(len(lst_acc))]
        mean_acc_rate = np.mean(lst_acc_per_total)

        # Define the figure size
        fig = plt.figure(figsize=(10, 10))

        # First subplot: number of people accpected and rejected
        plt.subplot(3, 1, 1)
        plt.plot(self.x, lst_acc_per_total, '-o', label=f'Acceptance rate (MEAN = {abs(mean_acc_rate):.3f})')
        # plt.plot(x_labels, lst_acc, label='Accepted')
        # plt.plot(x_labels, lst_rej, label='Rejected')
        plt.title(f"{model_name} - Acceptance Rate")
        # plt.xlabel('Months')
        plt.ylabel('Amount')
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        plt.legend()
        plt.grid()

        # Second subplot: profit by month
        plt.subplot(3, 1, 2)
        # Average
        model_mean_profit_bm = Utils.format_number_to_str(np.mean(lst_model_profit))
        baseline_mean_profit_bm = Utils.format_number_to_str(np.mean(lst_baseline_profit))
        plt.plot(self.x, lst_model_profit, '-o', label=f'Model profit (MEAN = {model_mean_profit_bm})')
        plt.plot(self.x, lst_baseline_profit, '-o', label=f'Baseline profit (MEAN = {baseline_mean_profit_bm})')
        plt.title(f"{model_name} - Monthly Profit")
        # plt.xlabel('Months')
        plt.ylabel('Amount')
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        plt.legend()
        plt.grid()

        # Third subplot: profitability
        plt.subplot(3, 1, 3)
        area1 = np.trapz(y=lst_model_profitability, x=self.x)
        area2 = np.trapz(y=lst_baseline_profitability, x=self.x)
        mean1 = np.mean(lst_model_profitability)
        mean2 = np.mean(lst_baseline_profitability)
        rel_area = area1/area2
        rel_profitability_mean = abs(mean1/mean2)
        plt.plot(self.x, lst_model_profitability, '-o', label=f'Model (Area={abs(area1):.2f}, Mean={mean1:.4f})')
        plt.plot(self.x, lst_baseline_profitability, '-o', label=f'Baseline (Area={abs(area2):.2f}, Mean={mean2:.4f})')
        plt.title(f'{model_name} - Profitability (Relative mean = {rel_profitability_mean:.3f})')
        plt.xlabel('Months')
        plt.ylabel('Profitability')
        plt.legend()
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        plt.grid()
        if save: plt.savefig('out/credit_policy.png')

        # Another figure: cumulative profit
        fig_cumulative_profit = plt.figure(figsize=(6.4, 4.8))

        # Average
        rel_cumulative_profit = abs((cumulative_model_profit[-1])/(cumulative_baseline_profit[-1]))
        model_final_profit = Utils.format_number_to_str(cumulative_model_profit[-1])
        baseline_final_profit = Utils.format_number_to_str(cumulative_baseline_profit[-1])

        plt.plot(self.x, cumulative_model_profit, label=f'Model profit (FINAL = {model_final_profit})')
        plt.plot(self.x, cumulative_baseline_profit, label=f'Baseline profit (FINAL = {baseline_final_profit})')
        plt.title(f"{model_name} - Cumulative Profit")
        plt.xlabel('Months')
        plt.ylabel('Amount')
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        plt.legend(title = f'Relative profit = {rel_cumulative_profit:.3f}')
        plt.grid()
        if save: plt.savefig('out/model_cumulative_profit.png')

        # # Fourth subplot: profit per person
        # plt.subplot(4, 1, 4)

        # # Average
        # model_mean_profit_pp = format_number_to_str(np.mean(lst_model_profit_pp))
        # baseline_mean_profit_pp = format_number_to_str(np.mean(lst_baseline_profit_pp))

        # plt.plot(x_labels, lst_model_profit_pp, label=f'Model profit per person (MEAN = {model_mean_profit_pp})')
        # plt.plot(x_labels, lst_baseline_profit_pp, label=f'Baseline profit per person (MEAN = {baseline_mean_profit_pp})')
        # plt.title(f"{model_name} - Profit per person\n{duration_str}")
        # plt.xlabel('Train/Test dates')
        # plt.ylabel('Amount')
        # plt.tight_layout()
        # plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        # plt.legend()
        # plt.grid()

        return (rel_profitability_mean, mean_acc_rate, rel_cumulative_profit)

    def plot_in_many_graphics_to_compare_learning_surves(
            self, n_subplots: int, curr_sub_plot: int, AUC_list: list, title: str
            ) -> None:
        '''
        In the same plots, n differents graphics are ploted to compare SA and CLF
        models.
        '''
        plt.subplot(n_subplots, 1, curr_sub_plot)
        cum_auc = np.trapz(y=AUC_list, x=self.x_labels)
        plt.plot(self.x_labels, AUC_list, label=f"CUM_AUC={cum_auc:.2f}")
        plt.title(title)
        plt.xlabel('Train/Test dates')
        plt.ylabel('ROC AUC')
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        plt.legend()

    def plot_survival_curves(
            self, x1_func: list | np.ndarray, y1_func: list | np.ndarray, x2_func: list | np.ndarray, y2_func: list | np.ndarray,
            model_name: str, output_month: int, duration_str: str, n_surv_func: int, plotly: bool = False, save: bool = False, show: bool = False
        ) -> None:
        '''
        Plot the survival curves using whether matplotlib or plotly library.
        '''
        if plotly:
            fig = make_subplots(rows=2, cols=1)

            for i in range(len(x1_func)):
                fig.add_trace(
                    go.Scatter(x=x1_func[i], y=y1_func[i], mode='lines', line=dict(color='black', width=0.3), showlegend=False),
                    row=1, col=1
                )

            fig.update_xaxes(title_text="Month", row=1, col=1)
            fig.update_yaxes(title_text="Probability of survival", row=1, col=1)
            fig.update_layout(title_text=f"{model_name} - Initial survival curves (output_month={output_month})\n{duration_str}")

            for i in range(len(x2_func)):
                fig.add_trace(
                    go.Scatter(x=x2_func[i], y=y2_func[i], mode='lines', line=dict(color='black', width=0.3), showlegend=False),
                    row=2, col=1
                )

            fig.update_xaxes(title_text="Month", row=2, col=1)
            fig.update_yaxes(title_text="Probability of survival", row=2, col=1)
            fig.update_layout(title_text=f"{model_name} - Final survival curves (output_month={output_month})\n{duration_str}")
            
            fig.write_html(f'{model_name}_interactive_plot.html')

        else:
            plt.figure(self.fig_number, figsize=(12, 10))
            plt.subplot(2, 1, 1)
            
            plt.plot(x1_func.T, y1_func.T, alpha=0.5, color='black')
            plt.title(f"{model_name} - Initial survival curves (output_month={output_month})\n{duration_str}")
            plt.xlabel('Month')
            plt.ylabel("Probability of survival")

            plt.subplot(2, 1, 2)
            plt.plot(x2_func.T, y2_func.T, alpha=0.01, color='black')
            plt.title(f"{model_name} - Final survival curves (output_month={output_month})\n{duration_str}")
            plt.xlabel('Month')
            plt.ylabel('Probability of survival')

            plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            plt.tight_layout()
            if show: plt.show()
        
        if save: plt.savefig(f'out/{model_name}_survival_func_{n_surv_func}.png')

    def plot_graphic(
            self, y: list | np.ndarray, xlabel: str, ylabel: str, title: str, file_name: str, save: bool = False
            ) -> None:
        fig = plt.figure(figsize=(12, 8))
        plt.plot(self.x, y, '-o', label=ylabel)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        plt.grid()
        if save: plt.savefig(f'out/{file_name}.png', dpi=fig.dpi)
        plt.close()

    def plot_two_functions_in_one_graphic(
            self, y1: list | np.ndarray, y2: list | np.ndarray,
            y1_label: str, y2_label: str, y_label: str, x_label: str, title: str, file_name: str
            ) -> None:
        fig = plt.figure(figsize=(9, 6))
        area1 = np.trapz(y=y1, x=self.x)
        area2 = np.trapz(y=y2, x=self.x)
        mean1 = np.mean(y1)
        mean2 = np.mean(y2)
        rel_area = area1/area2
        plt.plot(self.x, y1, '-o', label=f'{y1_label} (Area={area1:.2f}, Mean={mean1:.2f})')
        plt.plot(self.x, y2, '-o', label=f'{y2_label} (Area={area2:.2f}, Mean={mean2:.2f})')
        plt.title(title)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.legend(title=f'Relative area = {rel_area:.2f}')
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        plt.grid()
        plt.savefig(f'out/{file_name}.png')
        plt.close()

from functions.utils import Utils
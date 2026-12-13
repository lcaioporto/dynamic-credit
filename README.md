# Censoring and Rejection in Temporal Credit Scoring: An Out-of-Time Evaluation Framework

This repository contains the source code for the out-of-time (OOT) credit scoring benchmark proposed in *"Censoring and Rejection in Temporal Credit Scoring: An Out-of-Time Evaluation Framework"*. Using 36-month peer-to-peer (P2P) loans from the Lending Club database (excluding platform-assigned grades and interest rates), the project compares classical binary classifiers—Logistic Regression (`LR`) and XGBoost (`XGB`)—against survival analysis (SA) models—Cox Proportional Hazards (`CPH`) and XGBoost Accelerated Failure Time (`XGB_AFT`).

The codebase is organized into four main stages: data preprocessing, hyperparameter tuning, the rolling temporal simulation, and results postprocessing. Across monthly full-memory retraining iterations, the framework jointly models right-censoring through a four-month default confirmation gap, permanent removal of rejected applications from subsequent training windows, uncertainty-aware temporal sample weighting, and dynamic Beta-based profit and profitability cut-off policies.

## Configuring the environment

To configure your environment, first clone this repository:
```bash
git clone https://github.com/lcaioporto/dynamic-credit.git
cd dynamic-credit
```

Ensure you are using the Python version specified in `python-version.txt` (`3.10.13`), and install the required dependencies:
```bash
pip install -r requirements.txt
```

## Data preprocessing

### Description
This stage downloads the raw Lending Club dataset from Kaggle, converts it into Parquet format for efficient storage, and constructs the cleaned modeling table (`../data/LCData_accptd-processed.parquet`). Specifically, it retains resolved obligations (`Fully Paid` and `Charged Off`), derives the default indicator, contract term flag, and nominal profit, parses the temporal fields (`issue_d` and `last_pymnt_d`), and consolidates rare loan titles. Platform-internal underwriting features (`grade`, `sub_grade`, `verification_status`, `int_rate`, and `installment`) and 60-month contracts are subsequently excluded before model fitting.

### How to run

First, download the raw Lending Club files:
```bash
python Preprocess/download.py
```

Locate `accepted_2007_to_2018Q4.csv` in the downloaded directory and move it to `../data/` (relative to the repository root). Next, convert the raw CSV file to Parquet:
```bash
python Preprocess/save_as_parquet.py
```

Finally, execute the preprocessing script to generate `../data/LCData_accptd-processed.parquet`:
```bash
python Preprocess/prep.py
```

## Hyperparameter tuning

### Description
This stage tunes each model once on the initial historical period (`2012-09-01` to `2014-08-01`, prior to the evaluation horizon) via `RandomizedSearchCV` (100 iterations), using ROC AUC as the selection criterion.

Two cross-validation protocols are supported:
- **Out-of-time (`--oot`):** Splits folds chronologically by origination month via `GroupTimeSeriesSplit` (`Tuning/time_cv.py`). Within each fold, `TimeCensoredClassifierWrapper` and `TimeCensoredSurvivalWrapper` (`Tuning/OOTWrappers.py`) dynamically construct right-censored targets and temporal sample weights using only information observable at that fold's evaluation date.
- **Out-of-sample (`--oos`):** Applies standard shuffled `KFold` cross-validation without enforcing temporal ordering.

By default, temporal sample weights are applied during fitting; passing `--no_sw` disables them. Selected hyperparameters (`best_params.json`), cross-validation summaries (`performance_summary.json`), and fold-level logs (`detailed_cv_results.txt`) are saved under `Tuning/tuning_out/{OOT,OOS}/{with_sw,no_sw}/{MODEL}/`.

### How to run

To run OOT hyperparameter tuning for all models (with and without sample weights) from the repository root:
```bash
python Tuning/tuning_script.py --oot
python Tuning/tuning_script.py --oot --no_sw
```

Optional flags include `--oos` (for OOS tuning), `--skip_xgb_aft`, `--only_xgb_aft`, `--only_cph` (to restrict model execution), and `--sample` (to run a fast smoke test on a 1% subsample).

## Temporal sliding-window pipeline and results postprocessing

### Description
`Pipelines/pipe_sa_clf.py` and `Pipelines/credit_simulation.py` implement the monthly full-memory OOT evaluation loop based on Sousa et al. (2016). Models are initially trained on 36-month loans issued between `2012-09-01` and `2014-09-01`, and then iteratively retrained and evaluated month by month from `2014-10-01` (Iteration 0) through `2016-03-01` (Iteration 17), totaling 18 rolling iterations.

At each iteration, the pipeline:
1. Constructs right-censored binary labels or survival targets $(\upsilon_i, \delta_i)$ under the four-month confirmation gap, along with temporal sample weights (unless `--no_sw` is specified), fitting all preprocessing transformers strictly inside the training window.
2. Generates unbiased training risk scores via 3-fold stratified out-of-fold cross-validation and calibrates the Beta-based profit (`ts2`) and profitability (`ts4`) acceptance thresholds.
3. Scores out-of-time test applications, records ROC AUC, acceptance rates, and standardized simulated financial metrics ($\bar{R} = 0.1523$), and permanently removes rejected applications from future training sets.

The pipeline automatically loads the tuned `best_params.json` files from `Tuning/tuning_out/` and writes iteration-level Parquet files and aggregate JSON summaries to `Postprocess/final_run_out/{OOT,OOS}/{MODEL}/{STRATEGY}/{with_sw,no_sw}/`. Postprocessing scripts in `Postprocess/` then generate the evaluation dashboards reported in the paper.

### How to run

After completing the tuning step, run the OOT simulation with and without sample weights from the repository root:
```bash
python Pipelines/pipe_sa_clf.py --oot
python Pipelines/pipe_sa_clf.py --oot --no_sw
```

Optional flags include `--oos`, `--top_x` (fixed acceptance quantiles of 30%, 50%, and 70% instead of dynamic Beta cut-offs), `--no_cv` (in-sample training scores instead of 3-fold out-of-fold scores), `--manual_params` (lightweight hardcoded hyperparameters for quick testing), `--skip_xgb_aft`, `--only_xgb_aft`, `--only_cph`, and `--sample`.

To reproduce the four 2×2 comparison dashboards presented in the paper (`LR_vs_CPH` and `XGB_vs_XGB_AFT` across `ts2` and `ts4`, saved under `Postprocess/final_run_out/OOT/`):
```bash
python Postprocess/plot_dashboard_comparison.py --pair all --strategy all --mode OOT
```

To generate an individual model diagnostic dashboard comparing weighted (`with_sw`) and unweighted (`no_sw`) variants for a specific model and strategy:
```bash
python Postprocess/plot_dashboard_sw.py --model CPH --strategy ts2 --mode OOT
```

## Main references

* Sousa, M. R., Gama, J., & Brandão, E. (2016). **A new dynamic modeling framework for credit risk assessment**. *Expert Systems with Applications*, 45, 341–351. [https://www.sciencedirect.com/science/article/abs/pii/S0957417415006843](https://www.sciencedirect.com/science/article/abs/pii/S0957417415006843)
* Verbraken, T., Bravo, C., Weber, R., & Baesens, B. (2014). **Development and application of consumer credit scoring models using profit-based classification measures**. *European Journal of Operational Research*, 238(2), 505–513.

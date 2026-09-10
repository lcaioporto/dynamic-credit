# Temporal Dynamics for Credit Risk Assessment

This repository contains the source code for a research project that explores the temporal dynamics in credit utilizing machine learning and survival analysis models. The project uses the Lending Club data to execute the experiments and is divided mainly in four parts: data preprocessing, hyper-parameters tuning, the final simulation and results postprocessing.

In practice, the models are trained to predict scores to quantify how risky it would be to lend money to them. Five different stratigies to define an acceptance threshold were utilized and tested.

## Configuring the environment

To configure your environment to run this project, you must initially clone this repository:
```
git clone https://github.com/lcaioporto/dynamic-credit.git
```

Then, ensure you have the python version specified in `python-version.txt`, and download the project dependencies:
```
pip install -r requirements.txt
```

## Data preprocessing

### Description
This step downloads the raw data, converts it into a parquet file to compress its size and runs simple transformations on the data to prepare it to run the experiments.

### How to run

First, download the Lending Club dataset. You can do this by running the `Preprocess/download.py` script:
```
python Preprocess/download.py
```
Next, locate the `accepted_2007_to_2018Q4.csv` file in the directory the archives were downloaded and move it to the `../data/` folder (relative to the repository root). To make it easier to handle this data locally, execute the following script to convert the CSV into the Parquet format:
```
python Preprocess/save_as_parquet.py
```
Then, run the preprocessing script to get the final data to be used on the experiments:
```
python Preprocess/prep.py
```

## The hyper-parameters tuning

### Description
This step utilizes a predefined time window of the data (from `2012-09-01` to `2014-05-01`) to run a Randomized Search in a grid of hyper-parameters and select the best combination for each model based on the ROC AUC. 

Two different cross-validation methods can be utilized on the search:
- Out-of-time (OOT): This approach carefully considers the time to split train and test folds, avoiding data leakage and simulating a realistic scenario. To ensure this was properly implemented, we manually modified the `split` method of the `TimeSeriesSplit` class, as you can see in the file `Tuning/time_cv.py`. Furthermore, we developed the `TimeCensoredWrapper` to ensure the data used to fit the model is correspondently censured and weighted according to the information avaible at the current date. This implementation is in `Tuning/OOTWrappers.py`.

- Out-of-sample (OOS): Uses `KFold` to randomly shuffle the data into folds, possibly not respecting the temporal order of the facts.

A specific method must be selected when running the tuning, and this is done by defining the `--oot` flag.

### How to run

To execute the hyper-parameters tuning pipeline you can simply run the following command from the root of the repository:
```
python Tuning/tuning_script.py --oot true
```
The `oot` flag stands for out-of-time and must be set. If set to `True`, the cross-validation strategy utilized in the tuning will consider the time (the `issue_d` feature) when defining the folders. If set to `False`, the cross-validation strategy will be set to `KFold` and the data will be randomly shuffled before splitting.

The results will be presented in four `.txt` archives, two for each type of model (classifiers and survival analysis) - one describing the results and another the detailed performances in each fold. Additional information will be printed out in the terminal to provide insights over the data and the steps being processed. The files will be saved under `Tuning/tuning_out/OOT/` or `Tuning/tuning_out/OOS/` depending on the selected cross-validation strategy.

## Temporal sliding-window pipeline and the results postprocessing

### Description
This pipeline simulates a temporal sliding-window that continuously trains and tests models based on the full-memory time window strategy proposed by Sousa et al. (2016). In each iteration, the model take decisions to either accept or reject new applicants based on historical data. To define the acceptance threshold, five different strategies were proposed and tested: Profit Maximization, Profitability Maximization, FPR and FNR Method, Betas Profit Method and Betas Profitability Method.

As default, the pipeline will execute for each model defined in `MODELS` (in `Pipelines/pipe_sa_clf.py`) and for each threshold definition strategy. The time window comprised by the final experiment is `2012-09-01` to `2016-03-01`. It is important to highlight that the tuning period (`2012-09-01` to `2014-05-01`) is only utilized as part of training, and it is not utilized to evaluate models' performance in order to avoid data leakage. This is defined by the `X_TRAIN_INITIAL_SIZE` varible, which forces the first test to be on `2014-06-01`. As the sliding-window moves monthly, in total the experiment comprises 21 iterations.

The pipeline itself just returns the raw results and save them under the `Postprocess/` directory. Within this directory there are scripts that can process this data to finally produce the final graphics.

### How to run

Following our methodology, you must firstly run the tuning script with the flag `--oot true` and then adapt the hyper-parameters in the script `Pipelines/pipe_sa_clf.py` according to the results (this was already done, but you can verify it manually in your machine).

Then, to run the final experiment for all models just execute from the root of the project:
```
python Pipelines/pipe_sa_clf.py
```
The results will be saved under the `Postprocess/` directory.

### The TabICL classifier

TabICL is a tabular in-context learning model. Its `fit` does not train: it memorises a
context, and prediction is a forward pass conditioned on it. Two consequences shape how
it is wired into this pipeline.

**It has no hyper-parameters to tune**, so it never reads from `Tuning/tuning_out/` and
the tuning script is not run for it. The `--oot` / `--oos` flag is still required by the
CLI, but it makes no difference for this model — run only `--oot`, since without
hyper-parameters to load both produce identical executions.

**It does not accept `sample_weight`.** There is no loss or gradient over your data, so
there is nowhere a per-observation weight could apply. The censoring weights instead
govern *which rows enter the context*, through sampling with probability proportional to
the weight, stratified by class. In expectation this estimates the same weighted
empirical risk that LR and XGBoost minimise.

Because the context is capped while the training set grows every iteration, the context
budget is a parameter of the experiment. Measure the ceiling on your hardware first, then
sweep context sizes in fixed steps up to it:

Each size writes to its own directory (`.../TabICL/ts2/with_sw/ctx10000/` and so on), so
the runs do not overwrite each other. Omitting `--context_size` uses the whole training
set as context, which will exhaust memory on the later iterations.

Peak VRAM, measured on a 16 GB RTX 4090 with 69 columns and four ensemble views, runs
about 6.8 GB fixed plus 0.082 GB per thousand rows and those rows count the context
*plus* the query batch, not the context alone. That is roughly a 90k row budget in
total, which is why `predict_batch_size` exists: the out-of-fold folds score `n/3` rows
in one call, well past the budget on the real dataset.

To run TabICL alongside the other four models, use `--tabicl` instead of `--only_tabicl`.
`--tabicl_n_estimators` controls the number of ensemble views (default 8): it is a
compute dial rather than a fit to the data, and halving it roughly halves the cost.

Every iteration records how much of the history the context actually covered — coverage,
Kish effective sample size, realised class balance — under `context_diagnostics` in the
output JSON. These exist so that a weak result can be attributed to the model rather than
to context truncation.

To visually analyze the final results, you can run the script `Postprocess/plot_final_run.py`:
```
python Postprocess/plot_final_run.py
```
The generated graphics will be saved under `Postprocess/final_run_graphics/`.

## Main references

* Sousa, M. R., Gama, J., & Brandão, E. (2016). **A new dynamic modeling framework for credit risk assessment**. *Expert Systems with Applications*, 45, 341–351. [https://www.sciencedirect.com/science/article/abs/pii/S0957417415006843?via%3Dihub](https://www.sciencedirect.com/science/article/abs/pii/S0957417415006843?via%3Dihub)
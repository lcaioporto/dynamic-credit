# Temporal Dynamics for Credit Risk Assessment

This repository contains the source code for a research project that explores the temporal dynamics in credit utilizing machine learning and survival analysis models. The project uses the Lending Club data to execute the experiments and is divided mainly in three parts: data preprocessing, hyper-parameters tuning and the final simulation.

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
This step utilizes a predefined time window of the data (from `2012-08-01` to `2014-05-01`) to run a Randomized Search in a grid of hyper-parameters and select the best combination for each model based on the ROC AUC. Two different cross-validation methods can be utilized on the search. The first one, namely out-of-time approach, carefully considers the time to split train and test folds, avoiding data leakage and simulating a realistic scenario. To ensure this was properly implemented, we manually modified the `split` method of the `TimeSeriesSplit` class, as you can see on the file `Tuning/time_cv.py`. On the other hand, the second one, namely out-of-sample, uses random shuffle to split the folds, possibly not respecting the temporal order of the facts. A specific method must be selected when running the tuning, and this is done by defining the `--oot` flag.

### How to run

To execute the hyper-parameters tuning pipeline you can simply run the following command from the root of the repository:
```
python Tuning/tuning_script.py --oot true
```
The `oot` flag stands for out-of-time and must be set. If set to `True`, the cross-validation strategy utilized in the tuning will consider the time (the `issue_d` feature) when defining the folders. If set to `False`, the cross-validation strategy will be set to `KFold` and the data will be randomly shuffled before splitting.

The results will be presented in four `.txt` archives, two for each type of model (classifiers and survival analysis) - one describing the results and another the detailed performances in each fold. Additional information will be printed in the terminal to provide insights over the data and the steps being processed.

## Temporal sliding-window pipeline

### Description
This pipeline simulates a temporal sliding window that continuously trains and tests models based on the full-memory time window strategy proposed by Sousa et al. (2016). In each iteration, the model take decisions to either accept or reject new applicants based on historical data. To define the acceptance threshold, five different strategies were proposed and tested: Profit Maximization, Profitability Maximization, FPR and FNR Method, Betas Profit Method and Betas Profitability Method.

As default, the pipeline will execute for each model defined in `MODELS` (in `Pipelines/pipe_sa_clf.py`) and for each threshold definition strategy. The time window comprised by the final experiment is `2012-08-01` to `2018-12-01`.

Based on this pipeline, we also defined a presetting experiment to select the best approach to define the output of the Random Survival Forest model. The approaches tested are the punctual outcome, where the score is given by the probability in the ninth month of the survival curve, and the AUSC, in which the score is given by the area under the survival curve. To run this experiment, just select the models to be tested (`RSF_punctual` and `RSF_AUSC`) and set the `PRESETTING_EXPERIMENT` flag to `True`. This flag is important to execute this experiment within the validation window (from `2012-08-01` to `2014-05-01`), and approach this output definition as another hyper-parameter tuning.

### How to run

Following our methodology, you must firstly run the tuning script with the flag `--oot true` and then adapt the hyper-parameters on the script `Pipelines/pipe_sa_clf.py` according to the results. Then, to execute the main pipeline carefully set the global variables in `Pipelines/pipe_sa_clf.py` and run from the root of the project:
```
python Pipelines/pipe_sa_clf.py
```

## Main references

* Sousa, M. R., Gama, J., & Brandão, E. (2016). **A new dynamic modeling framework for credit risk assessment**. *Expert Systems with Applications*, 45, 341–351. [https://www.sciencedirect.com/science/article/abs/pii/S0957417415006843?via%3Dihub](https://www.sciencedirect.com/science/article/abs/pii/S0957417415006843?via%3Dihub)
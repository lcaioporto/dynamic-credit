import numpy as np
import pandas as pd
import subprocess
from sklearn.model_selection import RandomizedSearchCV, KFold
from scipy.stats import loguniform, uniform, randint
from time_cv import GroupTimeSeriesSplit
from OOTWrappers import TimeCensoredClassifierWrapper, TimeCensoredSurvivalWrapper
from Pipelines.functions.sa_functions import SAModel

def run_dynamic_tuning(model_instance, X_start_date, X_end_date, is_clf, oot=True, use_sw=True, n_iter=15, n_jobs=-1):
    """
    Dynamically tunes the hyperparameters for the current training window.
    """
    model_name = model_instance.name
    base_pipeline = model_instance.pipeline
    feature_columns = model_instance.train_test_columns
    n_features = len(feature_columns)

    # 1. Parameter Grids
    params = {}
    if model_name == "LR":
        params = {
            "model__C": loguniform(1e-4, 1e4),
            'model__tol': loguniform(1e-5, 1e-1)
        }
    elif model_name == "XGB":
        params = {
            "model__n_estimators": np.arange(100, 10000, 200),
            "model__max_depth": [2, 3, 5, 7, 9],
            "model__learning_rate": np.arange(1e-04, 1e-02 + 1e-05, 3e-04),
            "model__subsample": [0.7, 0.8, 0.9],
            "model__colsample_bytree": [0.7, 0.8, 0.9],
            "model__gamma": [0, 0.1, 0.2, 0.3, 0.4],
            "model__reg_alpha": [0, 0.1, 0.2, 0.3, 0.4],
            "model__reg_lambda": [1, 1.2, 1.4],
            "model__scale_pos_weight": randint(3, 9),
            "model__min_child_weight": randint(1, 10)
        }
    elif model_name == "CPH":
        params = {
            'model__penalizer': loguniform(1e-2, 1e3),
            'model__l1_ratio': uniform(loc=0.1, scale=0.8)
        }
    elif model_name == "RSF":
        params = {
            "model__n_estimators": [100, 200, 300, 400],
            "model__mtry": np.arange(int(np.sqrt(n_features)), n_features // 2 + 1),
            "model__min_node_size": np.arange(3, 21),
            "model__max_depth": [3, 5, 8, 11],
            "model__sample_fraction": np.arange(0.3, 0.9, step=0.2),
            "model__split_rule": ["logrank", "extratrees"]
        }

    # 2. Check GPU for XGB
    cv_n_jobs = n_jobs
    if model_name == "XGB":
        try:
            subprocess.check_output('nvidia-smi')
            cv_n_jobs = 1  # GPU handles internal parallelization
        except Exception:
            pass
    elif model_name in ["CPH", "RSF"]:
        cv_n_jobs = 1  # Lifelines/skranger prefer sequential CV

    scorer = 'roc_auc' if is_clf else SAModel.ausc_custom_scorer

    # 3. Validation Strategy Data Setup
    if oot:
        # Extract raw metadata needed for TimeCensoredWrappers
        mask_train = (model_instance.data['issue_d'] >= X_start_date) & \
                     (model_instance.data['issue_d'] <= X_end_date)
        X_raw = model_instance.data.loc[mask_train].copy()
        
        X_raw = X_raw.sort_values(by=['issue_d', 'id'])
        
        # Build groups
        date_values = np.sort(X_raw["issue_d"].unique())
        date_encoding = {d: i for i, d in enumerate(date_values)}
        X_raw["group"] = X_raw["issue_d"].map(date_encoding)
        groups_cv = X_raw["group"].to_numpy()

        if is_clf:
            final_estimator = TimeCensoredClassifierWrapper(
                base_estimator=base_pipeline,
                feature_columns=feature_columns,
                is_term60=False,
                use_sample_weights=use_sw
            )
            y_fit = X_raw['label'].to_numpy()
        else:
            final_estimator = TimeCensoredSurvivalWrapper(
                base_estimator=base_pipeline,
                feature_columns=feature_columns,
                is_term60=False,
                use_sample_weights=use_sw
            )
            # Create dummy structured array for the RandomSearch validation layer
            y_df = X_raw.rename(columns={'label': 'status'})
            y_df['diff_months'] = 0.0
            y_df['status'] = y_df['status'] == 1
            y_fit = np.array(y_df[['status', 'diff_months']].to_records(index=False))

        X_fit = X_raw
        cv_strategy = GroupTimeSeriesSplit(n_splits=5, test_size=1)
        fit_params = {'groups': groups_cv}
        
        # Shift parameter keys for the wrapper
        final_params = {f"base_estimator__{k}": v for k, v in params.items()}

    else:
        # Out Of Sample (OOS) Setup
        final_estimator = base_pipeline
        X_fit = model_instance.X_train
        y_fit = model_instance.y_train
        cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)
        
        fit_params = {}
        if use_sw and hasattr(model_instance, 'sample_weights'):
            fit_params['model__sample_weight'] = model_instance.sample_weights.loc[X_fit.index].to_numpy()
            
        final_params = params

    # 4. Execute Randomized Search
    rs = RandomizedSearchCV(
        final_estimator,
        param_distributions=final_params,
        n_iter=n_iter,
        scoring=scorer,
        cv=cv_strategy,
        n_jobs=cv_n_jobs,
        random_state=42,
        error_score='raise'
    )
    
    rs.fit(X_fit, y_fit, **fit_params)

    # 5. Clean parameters to apply directly to the Pipeline
    clean_params = {}
    for k, v in rs.best_params_.items():
        clean_key = k.replace('base_estimator__model__', 'model__')
        clean_params[clean_key] = v

    return clean_params
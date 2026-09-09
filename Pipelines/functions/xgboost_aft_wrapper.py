import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin

class XGBoostAFTSurvivalWrapper(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=6, 
        aft_loss_distribution="normal",
        subsample=1.0,
        colsample_bytree=1.0,
        n_jobs=-1,
        random_state=42,
        device="cpu",
        **kwargs
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.aft_loss_distribution = aft_loss_distribution
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.device = device
        self.kwargs = kwargs

    def fit(self, X, y, sample_weight=None):
        # Extract time and event flexibly based on the dtype names
        # OOTWrappers uses ('event', 'time') while sa_functions uses ('status', 'diff_months')
        
        time_field = 'diff_months' if 'diff_months' in y.dtype.names else 'time'
        event_field = 'status' if 'status' in y.dtype.names else 'event'
        
        time = np.asarray(y[time_field], dtype=float)
        event = np.asarray(y[event_field], dtype=bool)

        # Prepare AFT bounds
        # Uncensored: lower = upper = time
        # Right-censored: lower = time, upper = +infinity
        y_lower = time
        y_upper = np.where(event, time, np.inf)

        # Create DMatrix and set bounds natively
        dtrain = xgb.DMatrix(X, weight=sample_weight)
        dtrain.set_float_info('label_lower_bound', y_lower)
        dtrain.set_float_info('label_upper_bound', y_upper)

        # Configure params for the low-level API
        params = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": self.aft_loss_distribution,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "n_jobs": self.n_jobs,
            "seed": self.random_state,
            "device": self.device,
            **self.kwargs
        }

        # Train the booster
        self.booster_ = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=self.n_estimators
        )
        return self

    def predict(self, X):
        dtest = xgb.DMatrix(X)
        predicted_time = self.booster_.predict(dtest)
        
        # We return the negative time so that a lower predicted survival time 
        # results in a higher risk score
        return -predicted_time
    
    def predict_expected_survival_time(self, X):
        dtest = xgb.DMatrix(X)
        return self.booster_.predict(dtest)

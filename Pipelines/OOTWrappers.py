from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted
import pandas as pd
import numpy as np

class TimeCensoredWrapperBase(BaseEstimator):
    def __init__(self, base_estimator, feature_columns, is_term60=False, use_sample_weights=True):
        self.base_estimator = base_estimator
        self.feature_columns = feature_columns
        self.is_term60 = is_term60
        self.use_sample_weights = use_sample_weights

    def fit(self, X, y=None, **kwargs):
        # Determine Observation Date (1 month after the last training sample)
        # In OOT, X contains only the training fold data.
        max_issue_d = X['issue_d'].max()
        observation_date = max_issue_d + pd.DateOffset(months=1)

        # Generate Censored Targets & Weights (Abstract method implementation)
        y_censored, weights = self._generate_censored_targets(X, observation_date)

        # Sanitize X (Keep only features)
        X_clean = X[self.feature_columns].copy()

        # Configure Sample Weights
        self.estimator_ = clone(self.base_estimator)
        fit_params = {}
        
        # Check if the base estimator is a Pipeline
        if self.use_sample_weights:
            if hasattr(self.estimator_, 'named_steps'):
                # Find the step name that accepts weights (classifier, model, or sa)
                for step_name in ['model', 'classifier', 'sa']:
                    if step_name in self.estimator_.named_steps:
                        fit_params[f'{step_name}__sample_weight'] = weights
                        break
            else:
                fit_params['sample_weight'] = weights

        # Fit the inner model
        self.estimator_.fit(X_clean, y_censored, **fit_params)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X_clean = X[self.feature_columns].copy()
        return self.estimator_.predict(X_clean)

    def predict_proba(self, X):
        check_is_fitted(self)
        X_clean = X[self.feature_columns].copy()
        return self.estimator_.predict_proba(X_clean)
    
    def _calculate_weights(self, df, y_date):
        # Common logic for weights calculation
        issue_d = df['issue_d']
        last_pymnt = df['last_pymnt_d']
        cutoff = y_date - pd.DateOffset(months=4)
        
        if self.is_term60:
            original_contract_length = 60.0
        else:
            original_contract_length = 36.0
            
        months_since_issue = (
            (y_date.year - issue_d.dt.year) * 12 +
            (y_date.month - issue_d.dt.month)
        ) / original_contract_length

        months_since_last = (
            (last_pymnt.dt.year - issue_d.dt.year) * 12 +
            (last_pymnt.dt.month - issue_d.dt.month)
        ) / original_contract_length
        # Ensure positive weights
        months_since_last = months_since_last.replace(0, 1e-6)

        sample_weights = pd.Series(0.0, index=df.index)

        # Rule 1: Default observed OR finished before cutoff
        # Note: 'status' or 'classification' must be calculated before calling this
        # We assume the derived class adds a 'target_status' column for this check
        mask1 = (df['target_status'] == 1) | (last_pymnt <= cutoff)
        sample_weights[mask1] = 1.0

        # Rule 2: Ongoing loans
        mask2 = last_pymnt >= y_date
        sample_weights[mask2] = months_since_issue[mask2]

        # Rule 3 & 4: Profit Logic
        mask3 = (last_pymnt > cutoff) & (last_pymnt < y_date)
        mask3_neg = mask3 & (df['profit'] < 0)
        sample_weights[mask3_neg] = np.minimum(months_since_last[mask3_neg], 0.2)
        mask3_pos = mask3 & (df['profit'] >= 0)
        sample_weights[mask3_pos] = 0.8
        
        return sample_weights.values


class TimeCensoredClassifierWrapper(ClassifierMixin, TimeCensoredWrapperBase):
    # Force sklearn to recognize this as a classifier
    _estimator_type = "classifier"

    # Expose the classes_ attribute (Required for roc_auc scoring)
    @property
    def classes_(self):
        if not hasattr(self, 'estimator_'):
            raise AttributeError("The estimator has not been fitted yet.")
        return self.estimator_.classes_
    
    def _generate_censored_targets(self, X_train, y_date):
        df = X_train.copy()
        
        # Classification Logic
        df['target_status'] = (
            (df['last_pymnt_d'] <= y_date - pd.DateOffset(months=4)) & (df['label'] == 1)
        ).astype(int)
        
        weights = self._calculate_weights(df, y_date)
        return df['target_status'].values, weights


class TimeCensoredSurvivalWrapper(TimeCensoredWrapperBase): # Mixin depends on library
    def _generate_censored_targets(self, X_train, y_date):
        df = X_train.copy()
        
        # SA Logic
        # Define status
        df['target_status'] = (
            (df['last_pymnt_d'] <= y_date - pd.DateOffset(months=4)) & (df['label'] == 1)
        ).astype(int)

        # Adjust last_pymnt_d
        df['adjusted_date'] = np.where(
            df['target_status'] == 0,
            df['last_pymnt_d'].apply(lambda x: min(x, y_date)), 
            df['last_pymnt_d'] + pd.DateOffset(months=4)       
        )
        
        # Calculate diff_months
        df['diff_months'] = (
            (abs(df['adjusted_date'].dt.year - df['issue_d'].dt.year)) * 12 + 
            df['adjusted_date'].dt.month - df['issue_d'].dt.month
        ).astype('<f8')

        # Create Structured Array
        y_structured = np.zeros(len(df), dtype=[('event', '?'), ('time', '<f8')])
        y_structured['event'] = df['target_status'].astype(bool)
        y_structured['time'] = df['diff_months']

        # Calculate Weights
        weights = self._calculate_weights(df, y_date)
        
        return y_structured, weights
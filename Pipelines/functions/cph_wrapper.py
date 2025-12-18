from sklearn.base import BaseEstimator, RegressorMixin
from lifelines import CoxPHFitter
import pandas as pd
import numpy as np
from lifelines.exceptions import ConvergenceError, StatisticalWarning
import warnings

class CPHLifelinesWrapper(BaseEstimator, RegressorMixin):
    '''
    This wrapper was built to adequate the format of the CPH methods from lifelines to the scikit-learn format.
    '''
    def __init__(
            self,
            baseline_estimation_method: str = 'breslow',
            penalizer=0.0,
            l1_ratio: float = 0.0
        ):
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.baseline_estimation_method = baseline_estimation_method
        self.model = None
    
    def fit(self, X, y, sample_weight=None):
        # Model being built within fit method to ensure it uses the right hyper-parameters (in case set_params was called)
        self.model = CoxPHFitter(
                    penalizer=self.penalizer,
                    l1_ratio=self.l1_ratio,
                    baseline_estimation_method=self.baseline_estimation_method
                )
        events, durations = zip(*y)
        events = np.asarray(events, dtype=int)
        durations = np.asarray(durations, dtype=float)

        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            df = pd.DataFrame(X)

        df['_event'] = events
        df['_duration'] = durations

        fit_kwargs = {
            'duration_col': '_duration',
            'event_col': '_event',
        }

        if sample_weight is not None:
            df['_sample_weights'] = np.array(sample_weight)
            fit_kwargs['weights_col'] = '_sample_weights'

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=(
                        ".*the Index constructor will not infer numeric dtypes when passed object-dtype sequences.*"
                    ),
                    # Ignoring the following warning:
                    # FutureWarning: In a future version, the Index constructor will not infer numeric dtypes when passed object-dtype sequences
                    category=FutureWarning,
                    module="lifelines.fitters.coxph_fitter"
                )

                warnings.filterwarnings(
                    "ignore",
                    message=r".*weights are not integers.*",
                    # Ignoring the following warning:
                    # StatisticalWarning: It appears your weights are not integers, possibly propensity or sampling scores then?
                    # It's important to know that the naive variance estimates of the coefficients are biased. Instead a) set `robust=True` in the call to `fit`, or b) use Monte Carlo to
                    # estimate the variances. See paper "Variance estimation when using inverse probability of treatment weighting (IPTW) with survival analysis"

                    # In my case, the weights are, indeed, not integers. This can cause errors that in practice does not affect my analysis,
                    # since I am only interested in evaluating the survival curve outcome. Obviously, this could be easily solved by simply setting
                    # robust=True when calling the fit method, but it increases significatively the time taken to run the model. Hence, in oder to
                    # easy the experiments, I decided to simply ignore this warning and proceed.
                    category=StatisticalWarning,
                    module="lifelines.fitters.coxph_fitter"
                )

                self.model.fit(df, **fit_kwargs)
        except ConvergenceError as e:
            raise ValueError(f"Convergence failed: {e}. Used hyper-parameters:\n\n l1_ratio: {self.l1_ratio}\npenalizer: {self.penalizer}\n\n")
        return self

    def predict(self, X):
        return -self.model.predict_partial_hazard(X)  # -risk for sklearn convention

    def predict_survival_function(self, X):
        return self.model.predict_survival_function(X)

    def print_summary(self):
        return self.model.print_summary()
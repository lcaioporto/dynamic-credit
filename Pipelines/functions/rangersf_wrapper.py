from skranger.ensemble import RangerForestSurvival

class RangerForestSurvivalWrapper(RangerForestSurvival):
    """
    Wrapper to fix compatibility between skranger and newer scikit-learn versions.
    It adds the missing _check_n_features method.
    """
    def _check_n_features(self, X, reset):
        n_features = X.shape[1]
        
        # If reset is True, we are in fit(), so we set the number of features
        if reset:
            self.n_features_in_ = n_features
            return

        # If reset is False, we are in predict/score, check consistency
        if not hasattr(self, "n_features_in_"):
            # Fallback if fit didn't set it (though it should have via reset=True)
            self.n_features_in_ = n_features
        
        if n_features != self.n_features_in_:
            raise ValueError(
                f"X has {n_features} features, but {self.__class__.__name__} "
                f"is expecting {self.n_features_in_} features as input."
            )
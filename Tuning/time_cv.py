from sklearn.model_selection import BaseCrossValidator, TimeSeriesSplit
from sklearn.utils import indexable
from sklearn.utils.validation import _num_samples
import numpy as np

class GroupTimeSeriesSplit(TimeSeriesSplit):
    def split(self, X, y=None, groups=None):
        X, y, groups = indexable(X, y, groups)

        unique_groups = np.unique(groups)
        group_start = {gi: np.where(groups == gi)[0].min() for gi in unique_groups}
        group_end = {gi: np.where(groups == gi)[0].max() for gi in unique_groups}
        
        n_groups = len(unique_groups)
        n_samples = _num_samples(X)
        unique_groups = np.unique(groups)
        
        n_folds = self.n_splits + 1
        test_size = (
            self.test_size if self.test_size is not None else n_groups // n_folds
        )
        
        indices = np.arange(n_samples)
        
        test_starts = range(n_groups - self.n_splits * test_size,n_groups, test_size)
        group_start = self.normalize_dict_keys(group_start)
        group_end = self.normalize_dict_keys(group_end)
        
        for test_start in test_starts:
            train_end = test_start - self.gap
            if self.max_train_size and self.max_train_size < train_end:
                yield (
                    indices[group_start[train_end - self.max_train_size - 1] : group_end[train_end - 1] + 1],
                    indices[group_start[test_start] : group_end[test_start + test_size - 1] + 1],
                )
            else:
                yield (
                    # train data
                    indices[:group_end[train_end - 1] + 1],
                    # test data
                    indices[group_start[test_start] : group_end[test_start + test_size - 1] + 1], 
                )

    def normalize_dict_keys(self, dictionary):
        # Find the minimum key in the dictionary
        min_key = min(dictionary.keys())
        
        # Normalize the key values
        normalized_dict = {}
        for key, value in dictionary.items():
            normalized_key = (key - min_key)
            normalized_dict[normalized_key] = value
        
        return normalized_dict
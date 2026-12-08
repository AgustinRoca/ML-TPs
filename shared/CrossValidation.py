import numpy as np
import matplotlib.pyplot as plt

from shared.ConfusionMatrix import ConfusionMatrix


class CrossValidation():
    """
    K-fold cross validation of a classifier on a pandas DataFrame, given the column to predict and its possible values.

    run() returns the mean error over the folds, its standard deviation, and the confusion matrix of all the folds
    together. (The best fold alone is an optimistic estimate.) With K=None it tries several K and keeps the one with
    the lowest mean error. Pass partition_indexes to evaluate on the same folds as another cross validation.
    """
    def __init__(self, K, df, category_label, category_values, classifier, error_method='accuracy',
                 partition_indexes=None, max_K=30):
        self.K = K if partition_indexes is None else len(partition_indexes)
        self.df = df
        self.category_label = category_label
        self.category_values = list(category_values)
        self.classifier = classifier
        self.error_method = error_method
        self.partition_indexes = partition_indexes
        self.MAX_K = max_K
        self.errors = []  # one per fold
        self.folds = []  # (train, test, confusion matrix) per fold
        self.confusion_matrix = None  # all the folds together

    def _get_partition_indexes(self, K):
        partition_indexes = np.arange(0, len(self.df.index))
        np.random.shuffle(partition_indexes)
        return np.array_split(partition_indexes, K)

    def _cross_validate(self, partition_indexes):
        errors = []
        folds = []
        total = ConfusionMatrix(self.category_values)
        all_positions = np.arange(0, len(self.df.index))
        for test_positions in partition_indexes:
            test = self.df.iloc[test_positions]
            train = self.df.iloc[np.setdiff1d(all_positions, test_positions)]
            self.classifier.train(train)

            confusion_matrix = ConfusionMatrix(self.category_values)
            for _, test_instance in test.iterrows():
                real_class = self.classifier.to_class(test_instance[self.category_label])
                predicted_class = self.classifier.classify(test_instance.drop(self.category_label))
                confusion_matrix.add_result(real_class, predicted_class)

            errors.append(confusion_matrix.error(self.error_method))
            folds.append((train, test, confusion_matrix))
            total.add(confusion_matrix)
        return errors, folds, total

    def run(self):
        if self.K is None:
            Ks = list(range(2, self.MAX_K, 4))
            results = []
            for k in Ks:
                partition_indexes = self._get_partition_indexes(k)
                errors, folds, total = self._cross_validate(partition_indexes)
                print(f"K = {k}, Mean Error = {np.mean(errors)} ± {np.std(errors)}, Min Error = {min(errors)}")
                results.append((np.mean(errors), k, partition_indexes, errors, folds, total))

            plt.errorbar(Ks, [result[0] for result in results], yerr=[np.std(result[3]) for result in results],
                         fmt='o', capsize=3, label="Mean error ± std")
            plt.plot(Ks, [min(result[3]) for result in results], 'x', label="Best fold")
            plt.xlabel("Cross Validation K")
            plt.ylabel("Error")
            plt.legend()
            plt.show()

            _, self.K, self.partition_indexes, self.errors, self.folds, self.confusion_matrix = \
                min(results, key=lambda result: result[0])
            print(f"Lowest mean error for K = {self.K}")
        else:
            if self.partition_indexes is None:
                self.partition_indexes = self._get_partition_indexes(self.K)
            self.errors, self.folds, self.confusion_matrix = self._cross_validate(self.partition_indexes)

        return float(np.mean(self.errors)), float(np.std(self.errors)), self.confusion_matrix

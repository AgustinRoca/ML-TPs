import numpy as np


def _ratio(numerator, denominator):
    return numerator / denominator if denominator != 0 else 0


class ConfusionMatrix():
    """Rows: real class. Columns: predicted class.

    The classes can be any hashable values (numbers, strings, pandas Intervals) in a list or an array."""

    def __init__(self, possible_values):
        self.possible_values = list(possible_values)
        self.matrix = dict()
        for real_value in self.possible_values:
            self.matrix[real_value] = dict()
            for predicted_value in self.possible_values:
                self.matrix[real_value][predicted_value] = 0
        self.results_added = 0

    def add_result(self, real_value, predicted_value):
        self.matrix[real_value][predicted_value] += 1
        self.results_added += 1

    def add(self, other):
        """Adds another matrix's results to this one (e.g. to sum the folds of a cross validation)."""
        for real_value in self.possible_values:
            for predicted_value in self.possible_values:
                self.matrix[real_value][predicted_value] += other.matrix[real_value][predicted_value]
        self.results_added += other.results_added

    def accuracy(self):
        """Share of all the results whose class was predicted right."""
        hits = sum(self.matrix[value][value] for value in self.possible_values)
        return _ratio(hits, self.results_added)

    def error(self, method='accuracy'):
        """1 - accuracy, or for another metric 1 - its average over the classes (macro average)."""
        if method == 'accuracy':
            return 1 - self.accuracy()
        return float(np.mean(list(self.calculate_errors(method).values())))

    def calculate_errors(self, method='accuracy'):
        """Per class: 1 - the metric of that class against all the others ("accuracy" is one-vs-rest here)."""
        methods = {
            'accuracy': self.calculate_accuracy,
            'precision': self.calculate_precision,
            'recall': self.calculate_recall,
            'F1 score': self.calculate_F1_score,
            'TP rate': self.calculate_TP_rate,
            'FP rate': self.calculate_FP_rate,
        }
        errors = dict()
        for value in self.possible_values:
            TP, TN, FP, FN = self.calculate_category_rates(value)
            errors[value] = 1 - methods[method](TP, TN, FP, FN)
        return errors

    def calculate_category_rates(self, value):
        """TP, TN, FP and FN of `value` against all the other classes."""
        other_values = [other for other in self.possible_values if other != value]
        TP = self.matrix[value][value]
        FN = sum(self.matrix[value][other] for other in other_values)
        FP = sum(self.matrix[other][value] for other in other_values)
        TN = sum(self.matrix[other][other2] for other in other_values for other2 in other_values)
        return TP, TN, FP, FN

    def calculate_metrics(self):
        metrics = dict()
        for value in self.possible_values:
            TP, TN, FP, FN = self.calculate_category_rates(value)
            metrics[value] = {
                'accuracy': self.calculate_accuracy(TP, TN, FP, FN),
                'precision': self.calculate_precision(TP, TN, FP, FN),
                'recall': self.calculate_recall(TP, TN, FP, FN),
                'f1': self.calculate_F1_score(TP, TN, FP, FN),
                'TPrate': self.calculate_TP_rate(TP, TN, FP, FN),
                'FPrate': self.calculate_FP_rate(TP, TN, FP, FN),
            }
        return metrics

    @staticmethod
    def calculate_accuracy(TP, TN, FP, FN):
        return _ratio(TP + TN, TP + TN + FP + FN)

    @staticmethod
    def calculate_precision(TP, TN, FP, FN):
        return _ratio(TP, TP + FP)

    @staticmethod
    def calculate_recall(TP, TN, FP, FN):
        return _ratio(TP, TP + FN)

    @staticmethod
    def calculate_F1_score(TP, TN, FP, FN):
        precision = ConfusionMatrix.calculate_precision(TP, TN, FP, FN)
        recall = ConfusionMatrix.calculate_recall(TP, TN, FP, FN)
        return _ratio(2 * precision * recall, precision + recall)

    @staticmethod
    def calculate_TP_rate(TP, TN, FP, FN):
        # The TP rate is the recall: TP / (TP + FN)
        return ConfusionMatrix.calculate_recall(TP, TN, FP, FN)

    @staticmethod
    def calculate_FP_rate(TP, TN, FP, FN):
        return _ratio(FP, FP + TN)

    def print_metrics(self):
        metrics = self.calculate_metrics()
        names = [('accuracy', 'Accuracy (this class vs the rest)'), ('precision', 'Precision'), ('recall', 'Recall'),
                 ('f1', 'F1-Score'), ('TPrate', 'TP Rate'), ('FPrate', 'FP Rate')]
        print("###############################################")
        for value in self.possible_values:
            print("Class: ", value)
            for key, name in names:
                print(f"{name}: {metrics[value][key]}")
            print("###############################################")
        for key, name in names:
            print(f"Average {name}: {np.mean([metrics[value][key] for value in self.possible_values])}")
        print("Accuracy (all the classes): ", self.accuracy())
        print("###############################################")

    def __str__(self) -> str:
        labels = [str(value) for value in self.possible_values]
        width = max([len(label) for label in labels]
                    + [len(str(count)) for row in self.matrix.values() for count in row.values()])
        lines = [' ' * width + ' |' + ''.join(f' {label:>{width}} |' for label in labels)]
        lines.append('-' * width + '-+' + ('-' * (width + 2) + '+') * len(labels))
        for value, label in zip(self.possible_values, labels):
            lines.append(f'{label:>{width}} |' + ''.join(
                f' {self.matrix[value][predicted]:>{width}} |' for predicted in self.possible_values))
        return '\n'.join(lines) + '\n'

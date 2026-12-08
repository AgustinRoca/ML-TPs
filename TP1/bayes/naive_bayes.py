import numpy as np


class NaiveBayes:
    """Naive Bayes over discrete attributes, with Laplace smoothing.

    Al ser muchas columnas (TP1 ej2 tiene una por palabra), las probabilidades son muy pequeñas y su producto puede no
    ser representable => se suman los logaritmos de las probabilidades, y las probabilidades de cada clase se
    normalizan restando el máximo antes de exponenciar.
    """

    def __init__(self, df, target_class):
        self.target_class = target_class
        target = df[target_class]

        # probabilidades a priori
        self.target_class_probs = target.value_counts() / len(target)
        self.target_class_values = target.unique()
        self.target_class_total_rows = dict()

        attributes = df.drop([target_class], axis=1)
        self.attribute_names = list(attributes.columns)
        values = attributes.to_numpy()
        self.attribute_values = np.unique(values)  # e.g. [0, 1]

        # log P(attribute = value | class), one row per value and one column per attribute
        self.attributes_log_probs = dict()
        for target_class_value in self.target_class_values:
            class_rows = values[(target == target_class_value).to_numpy()]
            total_rows = len(class_rows)
            self.target_class_total_rows[target_class_value] = total_rows
            counts = np.stack([(class_rows == value).sum(axis=0) for value in self.attribute_values])
            # Laplace correction
            relative_freqs = (counts + 1) / (total_rows + len(self.attribute_values))
            self.attributes_log_probs[target_class_value] = np.log(relative_freqs)

    def _instance_values(self, new_instance):
        if isinstance(new_instance, dict):
            values = np.array([new_instance[name] for name in self.attribute_names])
        else:  # a pandas Series indexed by attribute name
            values = new_instance[self.attribute_names].to_numpy()
        if not np.isin(values, self.attribute_values).all():
            raise ValueError(f"Attribute values must be among {self.attribute_values}")
        return np.searchsorted(self.attribute_values, values)

    # log P(a_0,...,a_n | v_i) + log P(v_i), for each class v_i
    def log_joint_probabilities(self, new_instance):
        rows = self._instance_values(new_instance)
        columns = np.arange(len(self.attribute_names))
        return {
            value: self.attributes_log_probs[value][rows, columns].sum() + np.log(self.target_class_probs[value])
            for value in self.target_class_values
        }

    # P(v_i | a_0,...,a_n) = P(a_0,...,a_n | v_i) * P(v_i) / P(a_0,...,a_n), for each class v_i
    def class_probabilities(self, new_instance):
        log_probs = self.log_joint_probabilities(new_instance)
        max_log_prob = max(log_probs.values())
        probs = {value: np.exp(log_prob - max_log_prob) for value, log_prob in log_probs.items()}
        total = sum(probs.values())
        return {value: prob / total for value, prob in probs.items()}

    # v_opt = arg max {P(v_i | a_0,...,a_n)}, with its probability. On a tie, the class seen first in the data.
    def get_optimum_class_probability(self, new_instance):
        probabilities = self.class_probabilities(new_instance)
        optimum_class = max(probabilities, key=probabilities.get)
        return optimum_class, probabilities[optimum_class]

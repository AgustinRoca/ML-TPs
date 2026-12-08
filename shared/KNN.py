import numpy as np

from shared.Classifier import Classifier


class KNN(Classifier):

    def __init__(self, K, category_label, possible_values):
        self.K = K
        self.category_label = category_label
        self.possible_values = possible_values

    def train(self, train):
        self.train_set = train
        self.feature_columns = [column for column in train.columns if column != self.category_label]
        self.train_features = train[self.feature_columns].to_numpy(dtype=float)
        self.train_classes = train[self.category_label].to_numpy()

    def classify(self, test_instance):
        distances = self.get_distances(test_instance)
        closests = np.argsort(distances, kind='stable')

        current_K = self.K
        while True:
            value_counter = dict()
            for index in closests[:current_K]:
                value = self.train_classes[index]
                value_counter[value] = value_counter.get(value, 0) + 1
            max_class_list = self.get_max_class_list(value_counter)
            # On a tie, look at one more neighbour
            if len(max_class_list) == 1 or current_K >= len(closests):
                return max_class_list[0]
            current_K += 1

    def get_max_class_list(self, dictionary):
        max_value = max(dictionary.values())
        return [k for k, v in dictionary.items() if v == max_value]

    def get_distances(self, test_instance):
        """Euclidean distance from the instance to every training row (in the training set's order)."""
        instance = test_instance[self.feature_columns].to_numpy(dtype=float)
        return np.linalg.norm(self.train_features - instance, axis=1)

    def get_attribute(self):
        return self.category_label

    def get_possible_values(self):
        return self.possible_values

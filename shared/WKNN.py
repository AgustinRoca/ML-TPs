import numpy as np

from shared.KNN import KNN


class WKNN(KNN):
    """KNN where each neighbour's vote weighs 1/distance². Neighbours at distance 0 decide alone."""

    def classify(self, test_instance):
        distances = self.get_distances(test_instance)
        closests = np.argsort(distances, kind='stable')

        current_K = self.K
        while True:
            value_counter = dict()
            dist_zero_counter = dict()
            for index in closests[:current_K]:
                value = self.train_classes[index]
                dist = distances[index]
                if dist == 0:
                    dist_zero_counter[value] = dist_zero_counter.get(value, 0) + 1
                elif not dist_zero_counter:
                    value_counter[value] = value_counter.get(value, 0) + 1 / (dist ** 2)

            if dist_zero_counter:
                return max(dist_zero_counter, key=dist_zero_counter.get)

            max_class_list = self.get_max_class_list(value_counter)
            # On a tie, look at one more neighbour
            if len(max_class_list) == 1 or current_K >= len(closests):
                return max_class_list[0]
            current_K += 1

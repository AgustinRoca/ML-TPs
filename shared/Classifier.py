from abc import ABC, abstractmethod

from shared.ConfusionMatrix import ConfusionMatrix


class Classifier(ABC):

    @abstractmethod
    def train(self, train):
        pass

    @abstractmethod
    def classify(self, new_instance):
        pass

    @abstractmethod
    def get_attribute(self):
        pass

    @abstractmethod
    def get_possible_values(self):
        pass

    def to_class(self, value):
        """The class a real (test) value belongs to: the value itself, unless the classifier groups values (in bins)."""
        return value

    def classify_set(self, test, error_method='accuracy'):
        """Classifies every row of `test` and returns (error, confusion matrix)."""
        confusion_matrix = ConfusionMatrix(self.get_possible_values())
        for _, test_instance in test.iterrows():
            real_class = self.to_class(test_instance[self.get_attribute()])
            predicted_class = self.classify(test_instance.drop(self.get_attribute()))
            confusion_matrix.add_result(real_class, predicted_class)

        return confusion_matrix.error(error_method), confusion_matrix

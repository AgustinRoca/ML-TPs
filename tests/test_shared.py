import numpy as np
import pandas as pd
import pytest

from shared.Classifier import Classifier
from shared.ConfusionMatrix import ConfusionMatrix
from shared.CrossValidation import CrossValidation
from shared.imputation import fill_from_nearest
from shared.KNN import KNN
from shared.WKNN import WKNN

# Rows: real class, columns: predicted class
KNOWN_MATRIX = [[5, 1, 0],
                [2, 3, 1],
                [0, 0, 4]]

CLASS_SETS = {
    'list': [0, 1, 2],
    'array': np.array([0, 1, 2]),
    'strings': ['Cow', 'Grass', 'Sky'],
    'intervals': list(pd.IntervalIndex.from_breaks([0, 5, 10, 15])),
}


def known_confusion_matrix(values):
    values = list(values)
    cm = ConfusionMatrix(values)
    for i, row in enumerate(KNOWN_MATRIX):
        for j, count in enumerate(row):
            for _ in range(count):
                cm.add_result(values[i], values[j])
    return cm


@pytest.mark.parametrize('name', CLASS_SETS)
def test_confusion_matrix_metrics(name):
    values = CLASS_SETS[name]
    cm = known_confusion_matrix(values)
    first, second, third = list(values)

    assert cm.results_added == 16
    assert cm.accuracy() == pytest.approx(12 / 16)
    assert cm.error() == pytest.approx(4 / 16)

    metrics = cm.calculate_metrics()
    # First class: TP 5, FN 1, FP 2, TN 8
    assert metrics[first]['precision'] == pytest.approx(5 / 7)
    assert metrics[first]['recall'] == pytest.approx(5 / 6)
    assert metrics[first]['TPrate'] == pytest.approx(5 / 6)
    assert metrics[first]['FPrate'] == pytest.approx(2 / 10)
    assert metrics[first]['accuracy'] == pytest.approx(13 / 16)
    # Second class: TP 3, FN 3, FP 1, TN 9
    assert metrics[second]['recall'] == pytest.approx(3 / 6)
    assert metrics[second]['FPrate'] == pytest.approx(1 / 10)
    # Third class: TP 4, FN 0, FP 1, TN 11
    assert metrics[third]['precision'] == pytest.approx(4 / 5)
    assert metrics[third]['FPrate'] == pytest.approx(1 / 12)

    assert cm.error('precision') == pytest.approx(1 - np.mean([5 / 7, 3 / 4, 4 / 5]))
    assert str(cm).count('\n') == 5
    cm.print_metrics()


def test_confusion_matrix_add():
    total = known_confusion_matrix([0, 1, 2])
    total.add(known_confusion_matrix([0, 1, 2]))
    assert total.results_added == 32
    assert total.matrix[1][0] == 4
    assert total.accuracy() == pytest.approx(12 / 16)


class ColumnCopier(Classifier):
    """Predicts the class as the value of a column: perfect when that column is the class."""

    def __init__(self, column):
        self.column = column
        self.trained_on = []

    def train(self, train):
        self.trained_on.append(train)

    def classify(self, new_instance):
        return new_instance[self.column]

    def get_attribute(self):
        return 'class'

    def get_possible_values(self):
        return [0, 1]


def two_class_df(n=40):
    classes = np.arange(n) % 2
    noisy = classes.copy()
    noisy[:5] = 1 - noisy[:5]  # 5 rows predicted wrong
    return pd.DataFrame({'copy': classes, 'noisy': noisy, 'class': classes})


def test_cross_validation_tests_every_row_once():
    df = two_class_df()
    classifier = ColumnCopier('noisy')
    cv = CrossValidation(4, df, 'class', [0, 1], classifier)
    mean_error, std_error, cm = cv.run()

    tested = np.concatenate([test.index.to_numpy() for _, test, _ in cv.folds])
    assert sorted(tested) == list(range(len(df)))
    for train, test, _ in cv.folds:
        assert set(train.index).isdisjoint(test.index)
        assert len(train) + len(test) == len(df)
    # The summed matrix holds every row, and the mean error is the mean of the folds' errors
    assert cm.results_added == len(df)
    assert cm.accuracy() == pytest.approx(35 / 40)
    assert mean_error == pytest.approx(np.mean(cv.errors))
    assert std_error == pytest.approx(np.std(cv.errors))


def test_cross_validation_reuses_folds():
    df = two_class_df()
    first = CrossValidation(5, df, 'class', [0, 1], ColumnCopier('noisy'))
    first.run()
    second = CrossValidation(None, df, 'class', [0, 1], ColumnCopier('copy'), partition_indexes=first.partition_indexes)
    mean_error, _, _ = second.run()
    assert second.K == 5
    assert mean_error == 0
    for (_, test_1, _), (_, test_2, _) in zip(first.folds, second.folds):
        assert list(test_1.index) == list(test_2.index)


def test_cross_validation_chooses_K():
    np.random.seed(0)
    cv = CrossValidation(None, two_class_df(), 'class', [0, 1], ColumnCopier('noisy'), max_K=12)
    cv.run()
    assert cv.K in [2, 6, 10]
    assert len(cv.errors) == cv.K


def points_df(points, classes):
    return pd.DataFrame({'x': [p[0] for p in points], 'y': [p[1] for p in points], 'class': classes})


def instance(x, y):
    return pd.Series({'x': float(x), 'y': float(y)})


def test_knn_majority_and_ties():
    train = points_df([(1, 0), (2, 0), (3, 0), (10, 0)], ['a', 'b', 'b', 'a'])
    knn = KNN(1, 'class', ['a', 'b'])
    knn.train(train)
    assert knn.classify(instance(0, 0)) == 'a'
    knn.K = 3
    assert knn.classify(instance(0, 0)) == 'b'
    # K = 2 ties (a at 1, b at 2): one more neighbour (b at 3) breaks it
    knn.K = 2
    assert knn.classify(instance(0, 0)) == 'b'


def test_wknn_weights_by_distance():
    train = points_df([(1, 0), (2, 0), (-2, 0)], ['a', 'b', 'b'])
    wknn = WKNN(3, 'class', ['a', 'b'])
    wknn.train(train)
    knn = KNN(3, 'class', ['a', 'b'])
    knn.train(train)
    # a weighs 1/1², each b 1/2²: a wins by weight, b by count
    assert wknn.classify(instance(0, 0)) == 'a'
    assert knn.classify(instance(0, 0)) == 'b'
    # A neighbour at distance 0 decides alone
    assert wknn.classify(instance(2, 0)) == 'b'


def test_fill_from_nearest_uses_only_the_features():
    df = pd.DataFrame({
        'f1': [0.0, 0.1, 5.0, 6.0],
        'f2': [0.0, 0.0, 0.0, 1.0],
        'outcome': [1, 0, 1, 1],
        'value': [np.nan, 'A', 'B', np.nan],
    })
    original = df.copy()
    filled = fill_from_nearest(df, 'value', ['f1', 'f2'])
    assert list(filled) == ['A', 'A', 'B', 'B']
    pd.testing.assert_frame_equal(df, original)


def test_fill_from_nearest_standardizes():
    # In raw units f2 (thousands) would decide; standardized, the row with the same f1 is the nearest
    df = pd.DataFrame({
        'f1': [0, 0, 1, 1, 0, 1],
        'f2': [1000, 1400, 1100, 1300, 1200, 1250],
        'value': [np.nan, 'same f1', 'other', 'other', 'same f1', 'other'],
    })
    assert fill_from_nearest(df, 'value', ['f1', 'f2'])[0] == 'same f1'

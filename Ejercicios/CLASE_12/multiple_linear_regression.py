from pandas import DataFrame
import numpy as np
from scipy import stats

from linear_regression import to_bin
from shared.Classifier import Classifier


class MultipleLinearRegressionML(Classifier):
    def __init__(self, attribute, bins = None):
        self.coef = []
        self.X = None
        self.Y = None
        self.y_attribute = attribute
        self.bins = bins

    def fit(self,X:DataFrame,Y, verbose=False):
        # On a copy: inserting the column of 1s into X would change the caller's DataFrame
        X = X.copy()
        X.insert(loc=0, column='1s', value=1)
        self.X = X
        self.Y = Y
        self.coef = np.linalg.pinv(self.X.T.dot(self.X)).dot(self.X.T).dot(self.Y)
        if verbose:
            print(f"B_0 = {self.coef[0]}; B_1 = {self.coef[1]}; B_2 = {self.coef[2]}; B_3 = {self.coef[3]}")

    def _rss_and_tss(self):
        Y_adj = self.X.dot(self.coef)
        y_mean = self.Y.mean()
        rss = 0
        tss = 0
        for y, y_adj in zip(self.Y, Y_adj):
            rss += (y-y_adj)**2
            tss += (y-y_mean)**2
        return rss, tss

    def r2(self):
        rss, tss = self._rss_and_tss()
        r2 = 1 - rss/tss
        print(f"R2 = {r2}")
        return r2

    def r2_adj(self):
        rss, tss = self._rss_and_tss()
        r2 = 1 - rss/tss
        # self.X has the column of 1s too: n - X.shape[1] = n - p - 1
        r2_adj = 1 - ((1-r2)*(self.X.shape[0]-1)/(self.X.shape[0] - self.X.shape[1]))
        print(f"R2_adj = {r2_adj}")
        return r2_adj

    def pvalue(self):
        rss, tss = self._rss_and_tss()
        n = self.X.shape[0]
        p = self.X.shape[1] - 1  # predictors, without the column of 1s

        f = ((tss - rss) / p) / (rss / (n - p - 1))
        print(f"f: {f}")

        # F distribution with p and n - p - 1 degrees of freedom
        pvalue = stats.f.sf(f, p, n - p - 1)
        print(f"p-value: {pvalue}")
        return f, pvalue

    def rss(self):
        rss, _ = self._rss_and_tss()
        print(f"RSS: {rss}")
        return rss

    def train(self, train):
        X = train.drop([self.y_attribute], axis=1)
        Y = train[self.y_attribute]
        self.fit(X, Y)

    def predict(self, new_instance):
        return self.coef[0] + self.coef[1:].dot(new_instance.to_numpy(dtype=float))

    def classify(self, new_instance):
        return to_bin(self.predict(new_instance), self.bins)

    def to_class(self, value):
        return to_bin(value, self.bins)

    def get_attribute(self):
        return self.y_attribute

    def get_possible_values(self):
        return self.bins

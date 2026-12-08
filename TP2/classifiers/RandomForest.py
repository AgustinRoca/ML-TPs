import math

import numpy as np

from classifiers.ID3Tree import ID3Tree
from shared.Classifier import Classifier


class RandomForest(Classifier):
    """ID3 trees, each trained on a bootstrap sample and choosing each split among attributes_per_split attributes
    picked at random (by default the square root of the number of attributes). The trees vote."""
    def __init__(self, attribute, attributes_possible_values, positive=1, negative=0, df=None, max_height=10,
                 trees_qty=3, attributes_per_split=None):
        self.positive = positive
        self.negative = negative
        self.attribute = attribute
        self.attributes_possible_values = attributes_possible_values
        self.max_height = max_height
        self.trees_qty = trees_qty
        self.attributes_per_split = attributes_per_split
        self.trees = []
        if df is not None:
            self.build_trees(df)

    def train(self, train):
        self.build_trees(train)

    def classify(self, new_instance):
        votes = dict()
        votes[self.positive] = 0
        votes[self.negative] = 0
        for tree in self.trees:
            votes[tree.classify(new_instance)] += 1
        if votes[self.positive] > votes[self.negative]:
            return self.positive
        else:
            return self.negative

    def get_attribute(self):
        return self.attribute

    def get_possible_values(self):
        return np.array([self.negative, self.positive])

    def build_trees(self, df):
        attributes_per_split = self.attributes_per_split
        if attributes_per_split is None:
            attributes_per_split = max(1, round(math.sqrt(len(df.columns) - 1)))
        self.trees = []
        for i in range(self.trees_qty):
            train_df = self._get_bootstrap_df(df)
            tree = ID3Tree(self.attribute, self.attributes_possible_values, self.positive, self.negative, train_df,
                           self.max_height, attributes_per_split)
            self.trees.append(tree)

    def _get_bootstrap_df(self, train_df):
        train_indexes = np.random.choice(train_df.index, len(train_df), replace=True)
        return train_df.loc[train_indexes]

    def get_avg_nodes(self):
        accum = 0
        for tree in self.trees:
            accum += tree.node_quantity
        return accum / len(self.trees)

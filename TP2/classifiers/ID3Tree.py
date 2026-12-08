import math

import numpy as np
import pandas as pd

from shared.Classifier import Classifier


class ID3Tree(Classifier):
    """ID3 decision tree for a two-valued attribute.

    attributes_per_split: if set, each split chooses among that many attributes picked at random (random forest).
    """
    def __init__(self, attribute, attributes_possible_values, positive=1, negative=0, df=None, max_height=10,
                 attributes_per_split=None):
        self.positive = positive
        self.negative = negative
        self.attribute = attribute
        self.attributes_possible_values = attributes_possible_values
        self.root = None
        self.height = 0
        self.node_quantity = 0
        self.max_height = max_height
        self.attributes_per_split = attributes_per_split
        if df is not None:
            self.root, self.node_quantity, self.height = self.build_tree(df)

    def build_tree(self, df, parent_df=None, current_height=1):
        # Casos base
        if df.empty:
            return self.ID3Node(parent_df[self.attribute].mode()[0] == self.positive), 1, 0
        if (df[self.attribute] == self.positive).all():
            return self.ID3Node(True), 1, 1
        if (df[self.attribute] == self.negative).all():
            return self.ID3Node(False), 1, 1
        attributes = df.drop(self.attribute, axis=1)
        if attributes.empty or current_height >= self.max_height:
            return self.ID3Node(df[self.attribute].mode()[0] == self.positive), 1, 1

        # Elijo raiz
        candidates = list(attributes.columns)
        if self.attributes_per_split is not None and len(candidates) > self.attributes_per_split:
            candidates = list(np.random.choice(candidates, self.attributes_per_split, replace=False))
        root = self.ID3Node(self.get_highest_gain_attribute(df, candidates))
        total_node_quantity = 1

        # Genero recursivamente los nodos hijos
        max_subtree_height = 0
        children_values = self.attributes_possible_values[root.value]
        for child_value in children_values:
            child_df = df[df[root.value] == child_value].drop(root.value, axis=1)
            child, node_quantity, subtree_height = self.build_tree(child_df, df, current_height + 2)
            if subtree_height > max_subtree_height:
                max_subtree_height = subtree_height
            total_node_quantity += node_quantity + 1
            root.add_child(child_value, child)
        return root, total_node_quantity, max_subtree_height + 2

    def train(self, df):
        self.root, self.node_quantity, self.height = self.build_tree(df)

    def classify(self, instance):
        if self.root is None:
            return None
        node = self.root
        while not node.isLeaf:
            instance_value = instance[node.value]
            if instance_value not in node.children:
                raise ValueError(f"No branch for {node.value} = {instance_value!r}")
            node = node.children[instance_value]

        return self.positive if node.value else self.negative

    def get_attribute(self):
        return self.attribute

    def get_possible_values(self):
        return np.array([self.negative, self.positive])

    def get_highest_gain_attribute(self, df, candidates):
        gains = self.calculate_gains(df, candidates)
        return gains.sort_values('gain', ascending=False, kind='stable')['column_name'].values[0]

    def calculate_gains(self, df, column_names):
        df_entropy = self.calculate_entropy(df, self.attribute)
        gains = []
        for column_name in column_names:
            gain = df_entropy
            relative_frecs = df[column_name].value_counts(normalize=True)
            for value in relative_frecs.index:
                gain -= relative_frecs.loc[value] * self.calculate_entropy(df[df[column_name] == value], self.attribute)
            gains.append([column_name, gain])
        return pd.DataFrame(data=gains, columns=['column_name', 'gain'])

    def calculate_entropy(self, df, attribute):
        entropy = 0
        relative_frecs = df[attribute].value_counts(normalize=True)
        for value in relative_frecs.index:
            p = relative_frecs.loc[value]
            entropy -= p * math.log(p, 2)
        return entropy

    class ID3Node:
        def __init__(self, val):
            self.value = val
            self.isLeaf = type(val) is bool or type(val) is np.bool_
            self.children = None

        def add_child(self, child_value, node):
            if child_value is None or node is None:
                return
            if self.children is None:
                self.children = dict()
            self.children[child_value] = node

        def __str__(self) -> str:
            if self.isLeaf:
                return f"({str(self.value)})"
            s = f"({self.value}"
            if self.children is None:
                s += ")"
            else:
                key_len = len(self.children.keys())

                for i, key in enumerate(self.children.keys()):
                    if i < key_len - 1:

                        s += f"({key}{str(self.children[key])}, "
                    else:
                        s += f"{key}{str(self.children[key])})"
            return s

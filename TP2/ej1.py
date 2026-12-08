import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classifiers.ID3Tree import ID3Tree
from classifiers.RandomForest import RandomForest
from shared.CrossValidation import CrossValidation


class Ej1():
    def __init__(self, df, attribute='Creditability'):
        print("Ej 1")

        # include_lowest: the first bin also includes its left edge (19 years is the minimum age)
        bins = [0, 4000, 8000, 11000, df['Credit Amount'].max()]
        df['Credit Amount'] = pd.cut(df['Credit Amount'], bins=bins, include_lowest=True)

        bins = [19, 48, df['Age (years)'].max()]
        df['Age (years)'] = pd.cut(df['Age (years)'], bins=bins, include_lowest=True)

        bins = [0, 24, df['Duration of Credit (month)'].max()]
        df['Duration of Credit (month)'] = pd.cut(df['Duration of Credit (month)'], bins=bins, include_lowest=True)

        self.df = df
        self.attribute = attribute

        self.attribute_possible_values = dict()
        for column_name in self.df.columns:
            self.attribute_possible_values[column_name] = self.df[column_name].unique()

   
      

        
    def run_CV(self):
        tree = ID3Tree(self.attribute, self.attribute_possible_values, max_height=41)
        cross_validation = CrossValidation(None, self.df, self.attribute, np.array([0, 1]), tree)
        mean_error, std_error, confusion_matrix = cross_validation.run()
        print(f"CV) Accuracy = {1 - mean_error} ± {std_error} (K = {cross_validation.K})")
        print("CV) Confusion matrix (all the folds): \n", confusion_matrix)

        # Accuracy against the number of nodes, on the first fold of that cross validation
        best_train, best_test, _ = cross_validation.folds[0]
        tree = ID3Tree(self.attribute, self.attribute_possible_values, df=best_train, max_height=41)
        max_height = tree.height
        heights = range(1, max_height + 1, 2)
        print('CV) Max Height possible =', tree.height)
           # ID3
        id3_nodes = []
        id3_train_precisions = []
        id3_test_precisions = []
        for height in heights:
            print('CV) Run with max height =', height)
            tree = ID3Tree(self.attribute,self.attribute_possible_values, max_height=height)
            tree.train(best_train)
            avg_error_train, confusion_matrix_train = tree.classify_set(best_train)
            avg_error_test, confusion_matrix_test = tree.classify_set(best_test)
            id3_nodes.append(tree.node_quantity)
            id3_train_precisions.append(1 - avg_error_train)
            id3_test_precisions.append(1 - avg_error_test)

         # PLOTS
        plt.plot(id3_nodes, id3_train_precisions)
        plt.scatter(id3_nodes, id3_train_precisions, label='Train')
        plt.plot(id3_nodes, id3_test_precisions)
        plt.scatter(id3_nodes, id3_test_precisions, label='Test')
        plt.xlabel('#Nodes')
        plt.ylabel('Accuracy')
        plt.title(f'Cross Validation with K = {cross_validation.K} (fold 1)')
        plt.legend()
        plt.show()    
        
    def run_id3(self):
        entries_len = len(self.df.index)      
        partition_indexes = np.arange(0, entries_len)
        np.random.shuffle(partition_indexes)
        partition = np.array_split(partition_indexes, 2)
        train = self.df.iloc[partition[0]]
        test =self.df.iloc[partition[1]]
        tree = ID3Tree(self.attribute, self.attribute_possible_values,df=train, max_height=41)
        max_height = tree.height
        heights = range(1, max_height + 1, 2)
        print('ID3) Max Height possible =', tree.height)
        avg_error_test, confusion_matrix_test = tree.classify_set(test)

        print("ID3) Confusion matrix: \n",confusion_matrix_test)
        print("ID3) Avg Accuracy = ",1-avg_error_test)

        # ID3
        id3_nodes = []
        id3_train_precisions = []
        id3_test_precisions = []
        for height in heights:
            print('ID3) Run with max height =', height)
            tree = ID3Tree(self.attribute,self.attribute_possible_values, max_height=height)
            tree.train(train)
            avg_error_train, confusion_matrix_train = tree.classify_set(train)
            avg_error_test, confusion_matrix_test = tree.classify_set(test)
            id3_nodes.append(tree.node_quantity)
            id3_train_precisions.append(1 - avg_error_train)
            id3_test_precisions.append(1 - avg_error_test)

         # PLOTS
        plt.plot(id3_nodes, id3_train_precisions)
        plt.scatter(id3_nodes, id3_train_precisions, label='Train')
        plt.plot(id3_nodes, id3_test_precisions)
        plt.scatter(id3_nodes, id3_test_precisions, label='Test')
        plt.xlabel('#Nodes')
        plt.ylabel('Accuracy')
        plt.title('ID3')
        plt.legend()
        plt.show()
        return train,test,max_height



    def run_random_forest(self,train,test,max_height):
        heights = range(1,max_height + 1, 2)
     
        forest = RandomForest(self.attribute,self.attribute_possible_values, max_height=max_height)
        forest.train(train)
      
        avg_error_test, confusion_matrix_test = forest.classify_set(test)
      
        print("RANDOM FOREST) Confusion matrix: \n",confusion_matrix_test)
        print("RANDOM FOREST) Avg Accuracy = ",1-avg_error_test)

       # RANDOM FOREST
        rf_nodes = []
        rf_train_precisions = []
        rf_test_precisions = []
        for height in heights:
            print('RANDOM FOREST) Run with max height =', height)
            forest = RandomForest(self.attribute,self.attribute_possible_values, max_height=height,trees_qty=7)
            forest.train(train)
            avg_error_train, confusion_matrix_train = forest.classify_set(train)
            avg_error_test, confusion_matrix_test = forest.classify_set(test)
            rf_nodes.append(forest.get_avg_nodes())
            rf_train_precisions.append(1 - avg_error_train)
            rf_test_precisions.append(1 - avg_error_test)
        
       

        plt.plot(rf_nodes, rf_train_precisions)
        plt.scatter(rf_nodes, rf_train_precisions, label='Train')
        plt.plot(rf_nodes, rf_test_precisions)
        plt.scatter(rf_nodes, rf_test_precisions, label='Test')
        plt.xlabel('#Nodes')
        plt.ylabel('Accuracy')
        plt.title('Random Forest')
        plt.legend()
        plt.show()

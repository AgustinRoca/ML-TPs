import matplotlib.pyplot as plt
import numpy as np

from shared.CrossValidation import CrossValidation
from shared.imputation import fill_from_nearest
from shared.KNN import KNN
from shared.WKNN import WKNN


class Ej2():

    def __init__(self, df):
        print("Ej 2")
        self.df = df
        self.data_columns = ["wordcount", "titleSentiment", "sentimentValue"]
        self.category_label = "Star Rating"
        self.category_possible_values = np.arange(1, 6)  # de 1 estrella a 5 estrellas

        self.df["titleSentiment"] = df["titleSentiment"].map({"positive": 1, "negative": 0})
        self.complete_missing_data()
        self.df[self.data_columns] = self.normalize(self.df, self.data_columns)

    def complete_missing_data(self):
        # A missing title sentiment comes from the nearest review by word count and sentiment value.
        # Not by Star Rating: that's the class KNN has to predict.
        self.df["titleSentiment"] = fill_from_nearest(self.df, "titleSentiment", ["wordcount", "sentimentValue"])

    def plot_data(self):
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')

        for category in self.category_possible_values:
            xs = self.df[self.df[self.category_label] == category][self.data_columns[0]]
            ys = self.df[self.df[self.category_label] == category][self.data_columns[2]]
            zs = self.df[self.df[self.category_label] == category][self.data_columns[1]]
            ax.scatter(xs, ys, zs, label=f"Star Rating = {category}")

        ax.set_xlabel(self.data_columns[0])
        ax.set_ylabel(self.data_columns[2])
        ax.set_zlabel(self.data_columns[1])
        ax.legend()
        plt.show()

    def normalize(self, df, columns):
        return (df[columns] - df[columns].mean()) / df[columns].std()

    def run(self, cross_validation_K=10):
        knn_errors = []
        wknn_errors = []
        Ks = range(1, len(self.df.index) - int(np.floor(len(self.df.index) / cross_validation_K)), 10)
        for K in Ks:
            print('Running with K =', K)

            # Weighted-KNN
            wknn = WKNN(K, self.category_label, self.category_possible_values)
            cross_validation_wknn = CrossValidation(cross_validation_K, self.df, self.category_label,
                                                    self.category_possible_values, wknn, error_method='precision')
            error_wknn, std_wknn, matrix_wknn = cross_validation_wknn.run()

            # KNN, on the same folds
            knn = KNN(K, self.category_label, self.category_possible_values)
            cross_validation_knn = CrossValidation(cross_validation_K, self.df, self.category_label,
                                                   self.category_possible_values, knn, error_method='precision',
                                                   partition_indexes=cross_validation_wknn.partition_indexes)
            error_knn, std_knn, matrix_knn = cross_validation_knn.run()

            knn_errors.append(error_knn)
            wknn_errors.append(error_wknn)

            print('--------------KNN--------------')
            print(matrix_knn)
            print(f'Error KNN (1 - precision): {error_knn} ± {std_knn}')
            print('--------------WKNN--------------')
            print(matrix_wknn)
            print(f'Error WKNN (1 - precision): {error_wknn} ± {std_wknn}')

        plt.plot(Ks, knn_errors)
        plt.scatter(Ks, knn_errors, label='KNN')
        plt.plot(Ks, wknn_errors)
        plt.scatter(Ks, wknn_errors, label='WKNN')

        plt.xlabel('K')
        plt.ylabel(f'Error (1 - precision), {cross_validation_K} folds')
        plt.legend()
        plt.show()

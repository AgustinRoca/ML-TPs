import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FEATURES = ['age', 'cad.dur', 'choleste']


class Kohonen():
    def __init__(self, min_vals, max_vals, map_side = 10, initial_learning_factor=0.1, initial_radius = 10):
        self.learning_factor = initial_learning_factor
        self.initial_learning_factor = initial_learning_factor
        self.radius = initial_radius
        self.initial_radius = initial_radius
        self.map_side = map_side
        self.map = []
        self.activation_map = []
        self.winner_distances_history = []
        self.reset_weights(min_vals, max_vals)

    def reset_weights(self, min_vals, max_vals):
        self.map = []
        self.activation_map = []
        min_vals = np.array(min_vals)
        max_vals = np.array(max_vals)
        for i in range(self.map_side):
            self.map.append([])
            self.activation_map.append([])
            for j in range(self.map_side):
                self.map[i].append(np.random.random(len(min_vals))*(max_vals - min_vals) + min_vals)
                self.activation_map[i].append(0)
        self.map = np.array(self.map)
        self.activation_map = np.array(self.activation_map)

    def run(self, entries: np.ndarray, epochs = 500):
        rows, columns = np.indices((self.map_side, self.map_side))
        neurons = np.stack((rows, columns), axis=-1)
        for epoch in range(epochs):
            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f'Epoch: {epoch} - Radius: {self.radius} - η: {self.learning_factor}')
            self.winner_distances_history.append([])
            for entry in entries:
                winner_i, winner_j = self.get_winner_neuron(entry, epoch)
                self.activation_map[winner_i][winner_j] += 1
                # The winner moves by η towards the entry, its neighbours within the radius by η·exp(-2d/R)
                distances = np.linalg.norm(neurons - np.array([winner_i, winner_j]), axis=2)
                neighbours = distances <= self.radius
                factors = self.learning_factor * np.exp(-2 * distances[neighbours] / self.radius)
                self.map[neighbours] -= factors[:, None] * (self.map[neighbours] - entry)

            self.learning_factor = self.initial_learning_factor * (1 - (epoch+1)/epochs)
            self.radius = (epochs - (epoch+1)) * self.initial_radius /epochs
        self.winner_distances_history = np.array(self.winner_distances_history)

    def get_winner_neuron(self, entry, epoch):
        distances = np.linalg.norm(self.map - entry, axis=2)
        if epoch is not None:
            self.winner_distances_history[epoch].append(np.amin(distances))
        i,j = np.where(distances == np.amin(distances))
        return i[0], j[0]

    def get_umatrix(self):
        umatrix = []
        for i in range(self.map_side):
            umatrix.append([])
            for j in range(self.map_side):
                umatrix[i].append(self.avg_neighbor_distance(i, j))
        umatrix = np.array(umatrix)
        return umatrix

    def avg_neighbor_distance(self, i, j):
        entry = self.map[i][j]
        min_i = i-1 if i != 0 else 0
        min_j = j-1 if j != 0 else 0
        max_i = i+1 if i != self.map_side - 1 else self.map_side - 1
        max_j = j+1 if j != self.map_side - 1 else self.map_side - 1
        neighbourhood = self.map[min_i: max_i+1, min_j: max_j+1]
        distances = np.linalg.norm(neighbourhood - entry, axis=2)
        return np.sum(distances) / (len(neighbourhood) * len(neighbourhood[0]) - 1)

    def get_illness_map(self, entries: np.ndarray, sigdz):
        """Per neuron: patients with sigdz = 1 minus patients with sigdz = 0 among those it wins.
        The entries must be normalized like the ones the map was trained with."""
        illness_map = np.zeros((self.map_side, self.map_side), dtype=int)
        for entry, sick in zip(entries, sigdz):
            i, j = self.get_winner_neuron(entry, None)
            if sick == 1:
                illness_map[i][j] += 1
            elif sick == 0:
                illness_map[i][j] -= 1
        return illness_map


def run_kohonen(df_all: pd.DataFrame, epochs=500):
    df_men = df_all[df_all['sex'] == 0]
    df_women = df_all[df_all['sex'] == 1]
    for group in [df_all, df_men, df_women]:
        df = group[FEATURES]
        mean_df = df.mean()
        std_df = df.std()
        df = (df - mean_df) / std_df  # normalizo los datos
        entries = df.to_numpy()
        mins = entries.min(axis=0)
        maxs = entries.max(axis=0)

        # Corro Kohonen
        kohonen = Kohonen(mins, maxs)
        kohonen.run(entries, epochs=epochs)
        plt.plot(kohonen.winner_distances_history.mean(axis=1))
        plt.show()

        # Hago heatmaps
        sns.set_theme()
        ax = sns.heatmap(kohonen.get_umatrix())
        ax.set_title('U-Matrix')
        plt.show()

        sns.set_theme()
        ax = sns.heatmap(kohonen.activation_map)
        ax.set_title('Activations')
        plt.show()

        # desnormalizo los datos para el heatmap
        result_map = kohonen.map * std_df.to_numpy() + mean_df.to_numpy()

        for i, label in enumerate(FEATURES):
            ax = sns.heatmap(result_map[:,:,i])
            ax.set_title(label)
            plt.show()

        # The same patients, normalized like the training data
        illness_map = kohonen.get_illness_map(entries, group['sigdz'].to_numpy())
        ax = sns.heatmap(illness_map, annot=True, fmt='d')
        ax.set_title('Illness_map')
        plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Data',
                                                                'acath_no_nan.csv')
    run_kohonen(pd.read_csv(path, sep=';'))

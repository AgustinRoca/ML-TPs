from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from shared.Classifier import Classifier

class KMeans(Classifier):
    def __init__(self, only_two=False):
        # only_two: cluster by age and choleste only (else also by cad.dur)
        self.only_two = only_two

    def _compare_kgroup(self, kgroup1,kgroup2):
        return np.count_nonzero(np.subtract(kgroup1,kgroup2))/len(kgroup1)
    
    def _calculate_centroids(self,df:pd.DataFrame):
        k_groups = df['k_group'].unique()
        centroids = np.zeros((len(k_groups),df.shape[1]))
        for i in range(len(k_groups)):
            centroids[i] = np.append(np.average(df[df['k_group'] == k_groups[i]].drop('k_group',axis=1),axis=0),k_groups[i])
        return centroids

    def _calculate_k_group(self,df:pd.DataFrame,centroids:np.ndarray):
        dists = np.empty((2,df.shape[0]))
        dists[0] = df.sub(centroids[0,:-1], axis=1).pow(2).sum(axis=1).pow(.5)
        dists[1] = centroids[0,-1]
        for i in range(1, centroids.shape[0]):
            new_dists = df.sub(centroids[i,:-1], axis=1).pow(2).sum(axis=1).pow(.5)
            ind = new_dists<dists[0]
            dists[0][ind] = new_dists[ind]
            dists[1][ind] = centroids[i,-1]
        return dists[1,:]

    def fit(self,df:pd.DataFrame,k = 2,max_iter = 1000):
        if k < 1:
            raise Exception("k must be at least 1")
        df = df.copy()
        df['k_group'] = np.random.randint(0, k, df.shape[0])
        k_group_prev = df["k_group"]
        self.centroids = self._calculate_centroids(df)
        df['k_group'] = self._calculate_k_group(df.drop('k_group',axis=1),self.centroids)
        i = 1 
        while i < max_iter and self._compare_kgroup(df['k_group'],k_group_prev) != 0:
            i += 1
            k_group_prev = df['k_group']
            self.centroids = self._calculate_centroids(df)
            df['k_group'] = self._calculate_k_group(df.drop('k_group',axis=1),self.centroids)
        return df

    def predict(self,val):
        return self._calculate_k_group(val,self.centroids)

    def plot(self, df:pd.DataFrame):
        df = df.copy()
        colors = plt.cm.get_cmap('rainbow',len(self.centroids))
        for i in range(len(self.centroids)):
            currgroup = df[df['k_group'] == self.centroids[i,-1]]
            plt.scatter(currgroup['age'],currgroup['choleste'],color=colors(i))
            plt.scatter(self.centroids[i][0],self.centroids[i][1], color='black',marker='x')
            plt.annotate(f'{int(self.centroids[i,-1])}', (self.centroids[i][0],self.centroids[i][1]))
        plt.gca().set_aspect('equal', adjustable='box')
        plt.show()
    
    def get_average_distances(self, df):
        # dists = np.empty((2,df.shape[0]))
        # dists[0] = df.sub(centroids[0,:-1], axis=1).pow(2).sum(axis=1).pow(.5)
        # dists[1] = centroids[0,-1]
        # for i in range(1, centroids.shape[0]):
        #     new_dists = df.sub(centroids[i,:-1], axis=1).pow(2).sum(axis=1).pow(.5)
        #     ind = new_dists<dists[0]
        #     dists[0][ind] = new_dists[ind]
        #     dists[1][ind] = centroids[i,-1]
        # return dists[1,:]
        avgdists = []
        k_groups = df['k_group'].unique()
        for i in range(len(k_groups)):
            centroid = self.centroids[self.centroids[:,-1] == k_groups[i],:-1]
            auxdf = df[df['k_group'] == k_groups[i]].drop('k_group',axis=1)
            avgdists.append(
                np.average(
                    auxdf.sub(centroid, axis=1).pow(2).sum(axis=1).pow(.5)
                )
            )
        return np.average(avgdists)


    def _features(self):
        return ['age', 'choleste'] if self.only_two else ['age', 'choleste', 'cad.dur']

    def train(self, train):
        df = train.copy()
        features = self._features()
        # The centroids live in normalized space: keep the training mean and std to normalize new instances too
        self.mean = df[features].mean()
        self.std = df[features].std()
        normdf = (df[features] - self.mean) / self.std

        grouped = self.fit(normdf, 5)

        df['k_group'] = grouped['k_group']
        self.classification = {}
        for g in df['k_group'].unique():
            count_0 = len(df[(df['k_group'] == g) & (df['sigdz'] == 0) ])
            count_1 = len(df[(df['k_group'] == g) & (df['sigdz'] == 1) ])
            self.classification[g] = 0 if count_0 > count_1 else 1

    def classify(self, new_instance):
        features = self._features()
        normalized = (new_instance[features].astype(float) - self.mean) / self.std
        return self.classification[self.predict(pd.DataFrame([normalized]))[0]]

    def get_attribute(self):
        return 'sigdz'

    def get_possible_values(self):
        return [0, 1]

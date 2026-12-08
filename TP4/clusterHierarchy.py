import numpy as np
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import dendrogram
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler


class Cluster():

    def __init__(self, id, elems, sick_quantity):
        self.id = id
        self.elems = elems
        self.N = len(elems)
        self.sick_quantity = sick_quantity
        self.healthy_quantity = self.N - self.sick_quantity
        self.centroid = np.average(elems, axis=0) if self.N > 0 else None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Cluster) and self.id == other.id

    def __hash__(self):
        return hash(self.id)

    def __repr__(self) -> str:
        return f"Cluster {self.id} ->({self.N})"

    @staticmethod
    def centroid_distance(c1, c2):
        return np.linalg.norm(c2.centroid - c1.centroid, ord=2)


class ClusterHierarchy():

    def __init__(self, df):
        self.is_sick_attr = 'sigdz'

        self.df = df

        print("len original = ", len(self.df.index))
        self.scaler = StandardScaler()

        self.df = self.df[self.df['tvdlm'].notnull()]
        self.df = self.df[self.df['choleste'].notnull()]
        self.df = self.df.reset_index(drop=True)
        print("df not nul: \n", self.df)
        self.expected_outputs = self.df.loc[:, self.is_sick_attr]
        self.df = self.df.loc[:, ['age', 'cad.dur', 'choleste']]
        print("Sick quantity: ", len(self.expected_outputs[self.expected_outputs == 1].index))
        print("Healthy quantity: ", len(self.expected_outputs[self.expected_outputs == 0].index))
        self.N = len(self.df.index)
        print("Len without Nans: ", self.N)
        # Cluster id -> whether it has at least as many sick patients as healthy ones (the dendrogram's colours)
        self.sick_clusters = dict()

    def init_groups(self):
        elems = self.scaler.fit_transform(self.df.to_numpy().reshape(-1, 3))
        clusters = list()
        for i in range(self.N):
            is_sick = self.expected_outputs[i] == 1
            clusters.append(Cluster(id=i, elems=np.array([elems[i]]), sick_quantity=1 if is_sick else 0))
            self.sick_clusters[i] = is_sick
        return clusters

    def build_groups(self, distance_method='centroid', plot=True):
        """Agglomerative clustering with centroid linkage on the standardized data.
        Returns the linkage matrix in scipy's format: [id 1, id 2, distance, size of the new cluster]."""
        if distance_method != 'centroid':
            raise ValueError(f"Unknown distance method '{distance_method}': only 'centroid' is implemented")

        # Slot i holds a live cluster; a merge puts the new cluster in the first slot and empties the second
        clusters = self.init_groups()
        centroids = np.array([cluster.centroid for cluster in clusters])
        alive = np.ones(self.N, dtype=bool)
        distances = cdist(centroids, centroids)
        np.fill_diagonal(distances, np.inf)

        linkages = []
        next_id = self.N
        for _ in range(self.N - 1):
            # The matrix is symmetric, so the first minimum in row-major order has i < j
            i, j = np.unravel_index(np.argmin(distances), distances.shape)
            c1 = clusters[i]
            c2 = clusters[j]
            min_distance = distances[i, j]

            new_cluster = Cluster(id=next_id, elems=np.append(c1.elems, c2.elems, axis=0),
                                  sick_quantity=c1.sick_quantity + c2.sick_quantity)
            next_id += 1
            self.sick_clusters[new_cluster.id] = new_cluster.sick_quantity >= new_cluster.healthy_quantity
            linkages.append([c1.id, c2.id, min_distance, new_cluster.N])

            clusters[i] = new_cluster
            clusters[j] = None
            alive[j] = False
            centroids[i] = new_cluster.centroid

            # Distances from the new cluster to the other live ones
            new_distances = np.linalg.norm(centroids - centroids[i], axis=1)
            new_distances[~alive] = np.inf
            new_distances[i] = np.inf
            distances[i, :] = new_distances
            distances[:, i] = new_distances
            distances[j, :] = np.inf
            distances[:, j] = np.inf

        print("Merges: ", len(linkages))
        if plot:
            self.create_dendrogram(linkages, 5, None)
        return np.array(linkages)

    def get_color(self, cluster_id):
        if self.sick_clusters.get(cluster_id):
            return "#FF0000"
        else:
            return "#00D253"

    def create_dendrogram(self, Z, p, truncate_mode=None):
        dendrogram(Z=np.array(Z), p=p, truncate_mode=truncate_mode, count_sort='ascending',
                   link_color_func=self.get_color)
        plt.show()

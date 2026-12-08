import os
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# The repository root, for the `shared` helpers
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

from clusterHierarchy import ClusterHierarchy  # noqa: E402
from kmeans import KMeans  # noqa: E402
from kohonen import run_kohonen  # noqa: E402
from logisticRegression import LogisticRegression, complete_missing_data  # noqa: E402
from shared.CrossValidation import CrossValidation  # noqa: E402

COLUMNS = ['sex', 'age', 'cad.dur', 'choleste', 'sigdz', 'tvdlm']
NO_NAN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Data', 'acath_no_nan.csv')


def read_data(path):
    return pd.read_csv(path, usecols=COLUMNS, sep=';')


#################################################################

def ejkmeans(df:pd.DataFrame,k=5):
    df = df.copy()
    only_two = True
    if only_two:
        mean_df = df[['age','choleste']].mean()
        std_df = df[['age','choleste']].std()
    else:
        mean_df = df[['age','choleste','cad.dur']].mean()
        std_df = df[['age','choleste','cad.dur']].std()
    normdf=(df-mean_df)/std_df
    normdf['sigdz'] = df['sigdz']

    kmeans = KMeans()
    if only_two:
        grouped = kmeans.fit(normdf[['age','choleste']],k)
        kmeans.plot(grouped)
    else:
        grouped = kmeans.fit(normdf[['age','choleste','cad.dur']],k)

    normdf['k_group'] = grouped['k_group']
    classification = {}
    for g in normdf['k_group'].unique():
        count_0 = len(normdf[(normdf['k_group'] == g) & (normdf['sigdz'] == 0) ])
        count_1 = len(normdf[(normdf['k_group'] == g) & (normdf['sigdz'] == 1) ])
        print(f'{count_0} y {count_1} para {g}')
        classification[g] = 0 if count_0 > count_1 else 1
    print(classification)


def ejkmeans_crossvalidation(df:pd.DataFrame):
    cross = CrossValidation(None,df,'sigdz',[0,1],KMeans())
    mean_error, std_error, confusion_matrix = cross.run()
    print(f'K = {cross.K}: accuracy = {1 - mean_error} ± {std_error}')
    print(f'Confusion matrix (all the folds):\n{confusion_matrix}')


def ejkmeans_find_k(df:pd.DataFrame):
    df = df.copy()
    only_two = True
    if only_two:
        mean_df = df[['age','choleste']].mean()
        std_df = df[['age','choleste']].std()
        normdf=(df[['age','choleste']]-mean_df)/std_df
    else:
        mean_df = df[['age','choleste','cad.dur']].mean()
        std_df = df[['age','choleste','cad.dur']].std()
        normdf=(df[['age','choleste','cad.dur']]-mean_df)/std_df

    avgdists = []

    K_RANGE = range(1,10)
    TEST_TRIES = 10
    for k in K_RANGE:
        avgdist = []
        for i in range(TEST_TRIES):
            kmeans = KMeans()
            grouped = kmeans.fit(normdf,k)
            normdf['k_group'] = grouped['k_group']
            aux_avg = kmeans.get_average_distances(normdf)
            avgdist.append(aux_avg)
        avgdists.append(np.average(avgdist))
    plt.scatter(K_RANGE,avgdists)
    plt.plot(K_RANGE,avgdists)
    plt.show()


def sex_histogrmas(df,sex,title):
    data = df[df['sex']== sex]['sigdz']

    plt.hist(data)
    plt.title(title)
    plt.show()


USAGE = """Uso: python main.py <ejercicio> <path>
  impute <acath.csv>: completa los datos faltantes y escribe Data/acath_no_nan.csv
  1 <acath.csv>: regresión logística
  2 <acath_no_nan.csv>: k-means (2-0: sólo hombres, 2-1: sólo mujeres)
  3 <acath.csv>: agrupamiento jerárquico (con las filas sin datos faltantes)
  4 <acath_no_nan.csv>: redes de Kohonen"""

if __name__ == "__main__":

    if len(sys.argv) != 3:
       print(USAGE)
       sys.exit(1)

    choice = sys.argv[1]
    path= sys.argv[2]
    if choice == "impute":
        complete_missing_data(read_data(path)).to_csv(NO_NAN_PATH, sep=';', index=False)
        print("Written", NO_NAN_PATH)
    elif choice == "1":
        df = read_data(path)
        print(df)
        sex_histogrmas(df,0,"Sigdz en sexo masculino")
        sex_histogrmas(df,1,"Sigdz en sexo femenino")
        logit = LogisticRegression(df)
        logit.ejB()
        logit.ejC()
    elif choice == "3":
        df = read_data(path)
        print(df)
        clusters_hierarchy = ClusterHierarchy(df)
        clusters_hierarchy.build_groups()
    elif choice == '2':
        df = read_data(path)
        ejkmeans_find_k(df)
        ejkmeans_crossvalidation(df)
        ejkmeans(df)
    elif choice == '2-0':
        # Masculino
        df = read_data(path)
        df = df[df['sex'] == 0]
        ejkmeans_find_k(df)
        ejkmeans_crossvalidation(df)
        ejkmeans(df,4)
    elif choice == '2-1':
        # Femenino
        df = read_data(path)
        df = df[df['sex'] == 1]
        ejkmeans_find_k(df)
        ejkmeans_crossvalidation(df)
        ejkmeans(df)
    elif choice == '4':
        run_kohonen(read_data(path))
    else:
        print(USAGE)

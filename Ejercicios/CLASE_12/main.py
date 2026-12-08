import os
import sys
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

# The repository root, for the `shared` helpers
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))

from shared.CrossValidation import CrossValidation  # noqa: E402
from linear_regression import LinearRegressionML  # noqa: E402
from multiple_linear_regression import MultipleLinearRegressionML  # noqa: E402


def ej1(df):
    # Get data
    print('Datos')
    print(df.head())
    print('Covarianza')
    print(df.cov())
    print('Correlation')
    print(df.corr())

    # Plot
    plt.scatter(df["TV"],df["Sales"],label="TV")
    plt.scatter(df["Radio"],df["Sales"],label="Radio")
    plt.scatter(df["Newspaper"],df["Sales"],label="Newspaper")

    plt.legend()
    plt.xlabel('TV/Radio/Newspaper')
    plt.ylabel('Sales')

    plt.show()

def ej2(df):
    for ad_type in df[["TV","Radio","Newspaper"]]:
        lr = LinearRegressionML('Sales')
        lr.fit(df[[ad_type]],df["Sales"])
        plt.scatter(df[ad_type],df["Sales"])
        x = np.linspace(df[ad_type].min(),df[ad_type].max(),100)
        y = lr.coef[1]*x+lr.coef[0]
        plt.plot(x, y, '-r')
        plt.title(f"RLS of {ad_type} and Sales")
        plt.xlabel(ad_type)
        plt.ylabel("Sales")
        plt.show()

def ej3(df):
    mlr = MultipleLinearRegressionML('Sales')
    mlr.fit(df[["TV","Radio","Newspaper"]],df["Sales"], verbose=True)

def ej4(df):
    X = df[["TV","Radio","Newspaper"]]
    Y = df["Sales"]
    for ad_type in X:
        x = X[[ad_type]]
        lr = LinearRegressionML('Sales')
        lr.fit(x,Y, verbose=True)
        print()
        lr.pvalue()
        print()
        lr.r2()
        print()
        lr.mse()
        print()
        lr.mae()
        print()
        lr.rss()
        print()
    print("----------------------------------------------------------")
    mlr = MultipleLinearRegressionML('Sales')
    mlr.fit(X, Y, verbose=True)
    print()
    mlr.r2()
    print()
    mlr.r2_adj()
    print()
    mlr.pvalue()
    print()
    mlr.rss()

def ej5():
    print("El ej5 es analizar la influencia de cada variable en las ventas. Esto se puede ver mirando los coeficientes de cada modelo")


def sales_bins(df):
    """The Sales ranges the regressions are evaluated on, in order: (0, 5], (5, 10], ..., (20, max]."""
    return list(pd.cut(df['Sales'], bins=[0, 5, 10, 15, 20, df['Sales'].max()]).cat.categories)


def print_cross_validation(cross_validation):
    mean_error, std_error, confusion_matrix = cross_validation.run()
    print(f"Accuracy = {1 - mean_error} ± {std_error} ({cross_validation.K} folds)")
    print("Confusion matrix (all the folds):")
    print(confusion_matrix)
    confusion_matrix.print_metrics()


def ej6(df):
    bins = sales_bins(df)
    for ad_type in df[["TV", "Radio", "Newspaper"]]:
        print(ad_type)
        lr = LinearRegressionML('Sales', bins)
        print_cross_validation(CrossValidation(10, df[[ad_type, 'Sales']], 'Sales', bins, lr))

    print("----------------------------------------------------------")
    mlr = MultipleLinearRegressionML('Sales', bins)
    print_cross_validation(CrossValidation(10, df[["TV","Radio","Newspaper","Sales"]], 'Sales', bins, mlr))


USAGE = "Uso: python main.py <Data/Advertising.csv> <ejercicio (1 a 6)>"

if __name__ == "__main__":
    if len(sys.argv) > 2:
        # The first column of the CSV is the row number
        df = pd.read_csv(sys.argv[1], index_col=0)

        if sys.argv[2] == '1':
            ej1(df)
        elif sys.argv[2] == '2':
            ej2(df)
        elif sys.argv[2] == '3':
            ej3(df)
        elif sys.argv[2] == '4':
            ej4(df)
        elif sys.argv[2] == '5':
            ej5()
        elif sys.argv[2] == '6':
            ej6(df)
        else:
            print(USAGE)
    else:
        print(USAGE)

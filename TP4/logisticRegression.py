import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from matplotlib.lines import Line2D
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

from shared.imputation import fill_from_nearest

# Columns used to fill in missing values: never the outcomes (sigdz, tvdlm)
IMPUTATION_FEATURES = ['sex', 'age', 'cad.dur']


def complete_missing_data(df):
    """Returns a copy of df with each missing value taken from the nearest patient by sex, age and cad.dur."""
    df = df.copy()
    for column in df.columns[df.isnull().any()]:
        print("Missing Category label:", column)
        df[column] = fill_from_nearest(df, column, IMPUTATION_FEATURES)
        if (df[column] == df[column].round()).all():
            df[column] = df[column].astype(int)
    return df


class LogisticRegression():
    def __init__(self, df):
        print("Ej b")

        self.df = df
        null_columns = self.df.isnull().any()
        if np.any(null_columns):
            print("Has missing values")
            print("null columnms =", null_columns)
            self.df = complete_missing_data(self.df)
        self.target_attr = 'sigdz'
        print("Target attribute: ", self.target_attr)
        self.scaler = StandardScaler()

    def plot_logit(self, result, x_test, y_test, title=None):
        params = result.params
        print("Params = ", params)

        prediction = result.predict(x_test)
        prediction_outputs = list(map(round, prediction))

        is_prediction_ok = prediction_outputs == y_test
        ages = x_test[:, 1]
        cholestes = x_test[:, 2]
        ax = plt.gca()
        colors = np.array(list(map(lambda value: 'r' if value == 1 else 'g', prediction_outputs)))

        wrong_prediction = ~is_prediction_ok
        ax.scatter(ages[is_prediction_ok], cholestes[is_prediction_ok], c=colors[is_prediction_ok], marker='o')
        ax.scatter(ages[wrong_prediction], cholestes[wrong_prediction], c=colors[wrong_prediction], marker='x')

        x_lim = ax.get_xlim()
        x1 = x_lim[0]
        x2 = x_lim[1]
        m = params[1] / -params[2]
        b = params[0] / -params[2]
        print(f"m  = {m}, b = {b}")
        y1 = m * x1 + b
        y2 = m * x2 + b

        ax.plot([x1, x2], [y1, y2], 'k--')

        plt.xlabel("Age (standardized)")
        plt.ylabel("Choleste (standardized)")
        if title:
            plt.title(title)
        handles = [Line2D([0], [0], marker='o', markerfacecolor="red", color='white', label='Predicted sigdz = 1'),
                   Line2D([0], [0], marker='o', markerfacecolor="green", color='white', label='Predicted sigdz = 0'),
                   Line2D([0], [0], marker='X', markerfacecolor="red", color='white', label='Actual sigdz = 0'),
                   Line2D([0], [0], marker='X', markerfacecolor="green", color='white', label='Actual sigdz = 1'),
                   Line2D([0], [0], linestyle='--', color="black", label='Logit')]
        plt.legend(handles=handles, loc='lower right')
        plt.show()

    def _print_cross_validation(self, errors, best_confusion_matrix, best_result):
        print(f"Cross validation accuracy = {1 - np.mean(errors)} ± {np.std(errors)} ({len(errors)} folds)")
        print("Best fold accuracy = ", 1 - min(errors))
        print("Best fold CM  = ", best_confusion_matrix)
        print("Best fold params = ", best_result.params)
        print(best_result.summary())
        print(best_result.summary2())

    def ejC(self):
        entry_columns = ['age', 'choleste']

        for sex, name, title in [(0, 'M', 'hombres'), (1, 'F', 'mujeres')]:
            print(f"\n########################## Sex = {name} ##########################\n")
            entries = self.df[self.df['sex'] == sex]
            expected_outputs = entries[self.target_attr].to_numpy()
            entries = entries.loc[:, entry_columns].to_numpy().reshape(-1, len(entry_columns))
            print(f"{name} entries len = ", len(entries))

            errors, best_confusion_matrix, best_x_train, best_y_train, best_x_test, best_y_test, best_result = \
                self.cross_validate(entries, expected_outputs, 50)
            self._print_cross_validation(errors, best_confusion_matrix, best_result)
            self.plot_logit(best_result, best_x_test, best_y_test,
                            f"Logit con sólo {title} ({len(entries)}), mejor fold")

    def ejB(self):
        print("\n########################### Ej B ###########################\n")
        expected_outputs = self.df[self.target_attr].to_numpy()
        print("Expected outputs: ", expected_outputs)
        entry_columns = ['age', 'cad.dur', 'choleste']
        print("\n\n########################################################################################\n\n")
        print("With variables: ", entry_columns)
        entries = self.df.loc[:, entry_columns].to_numpy().reshape(-1, len(entry_columns))
        print("Entries: \n", self.df[entry_columns])

        errors, best_confusion_matrix, best_x_train, best_y_train, best_x_test, best_y_test, best_result = \
            self.cross_validate(entries, expected_outputs, 50)
        self._print_cross_validation(errors, best_confusion_matrix, best_result)

        # Columns: constant, age, cad.dur, choleste
        x_train = np.delete(best_x_train, 2, axis=1)
        x_test = np.delete(best_x_test, 2, axis=1)
        print("\n############################## Without CAD.DUR (best fold) ##############################\n")
        result, accuracy, cm = self.solve_logistic_regression(x_train, best_y_train, x_test, best_y_test)
        print("params = ", result.params)
        print("accuracy = ", accuracy)
        print("cm = ", cm)
        print(result.summary())
        print(result.summary2())

        self.plot_logit(result, x_test, best_y_test, "Logit sin cad.dur, mejor fold")

    def _get_partition_indexes(self, entries, K):
        entries_len = len(entries)
        partition_indexes = np.arange(0, entries_len)
        np.random.shuffle(partition_indexes)

        return np.array_split(partition_indexes, K)

    def _get_test_and_train(self, entries, expected_outputs, partition_indexes, i):
        test_indexes = partition_indexes[i]
        x_test = entries[test_indexes]
        y_test = expected_outputs[test_indexes]
        train_indexes = np.delete(np.arange(0, len(entries)), test_indexes)
        x_train = entries[train_indexes]
        y_train = expected_outputs[train_indexes]
        return x_train, y_train, x_test, y_test

    def cross_validate(self, entries, expected_outputs, K):
        """Returns every fold's error, and the best fold's confusion matrix, data and fitted model."""
        min_error = None
        best = None
        errors = list()

        partition_indexes = self._get_partition_indexes(entries, K)

        for i in range(K):
            x_train, y_train, x_test, y_test = self._get_test_and_train(entries, expected_outputs, partition_indexes, i)
            # Standardized with the training fold's mean and std, also the test fold
            x_train = self.scaler.fit_transform(x_train)
            x_test = self.scaler.transform(x_test)
            x_train = sm.add_constant(x_train)
            x_test = sm.add_constant(x_test, has_constant='add')

            result, accuracy, cm = self.solve_logistic_regression(x_train, y_train, x_test, y_test)

            error = 1 - accuracy
            errors.append(error)
            if min_error is None or error < min_error:
                min_error = error
                best = (cm, x_train, y_train, x_test, y_test, result)

        return (errors,) + best

    def solve_logistic_regression(self, x_train, y_train, x_test, y_test):
        result = sm.Logit(y_train, x_train).fit(method='newton')

        prediction = list(map(round, result.predict(x_test)))

        cm = confusion_matrix(y_test, prediction)

        # accuracy score of the model
        accuracy = accuracy_score(y_test, prediction)
        return result, accuracy, cm

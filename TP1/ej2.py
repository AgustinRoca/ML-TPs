import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics

from bayes.naive_bayes import NaiveBayes
from shared.ConfusionMatrix import ConfusionMatrix

PRESENT = 1


class Ej2:

    def __init__(self, df):
        self.categories = ['Nacional', 'Internacional', 'Deportes', 'Salud', 'Ciencia y Tecnologia', 'Entretenimiento',
                           'Economia']
        self.classes_to_index_dic = {category: i for i, category in enumerate(self.categories)}
        self.index_to_classes_dic = dict(enumerate(self.categories))

        banned_words = ['', 'a', 'ante', 'bajo', 'con', 'contra', 'de', 'desde', 'durante', 'en', 'entre', 'hacia', 'hasta', 'mediante', 'para', 'por', 'según', 'sobre', "sin", "so", "sobre", "tras", "versus", "vía", "el", "ello", "ellos", "la", "las", "ella", "ellas", "él", "los", "lo", "le", "les", "un", "uno", "una", "unas", "del", "al", "yo", "me", "mí",
                        "conmigo", "tú", "te", "ti", "contigo", "vos", "se", "sí", "consigo", "nosotros", "vosotros", "nos", "mi", "tu", "su", "mis", "tus", "sus", "nuestro", "nuestra", "nuestros", "nuestras", "mío", "míos", "tuyo", "tuyos", "tuyas", "tuya", "suyo", "suyos", "suya", "suyas", "donde", "dónde", "que", "qué", "como", "cómo", "cuando", "cuándo", "quien", "quién", "y"]

        banned_chars = '(["\'¿?!¡[\]“:#()+-.,&])|([0-9])'

        # Hay filas con categoria nan porque esta mal el excel
        df = df[df['categoria'].isin(self.categories)]
        self.columns = None
        df = self.sample_df_by_category(df, 500, self.categories)
        df = df.sample(frac=1).reset_index(drop=True)

        for category in self.categories:
            print(
                f"Category {category}: news count = {len(df[df['categoria'] == category])}")

        # El numpy array de datos es de bytes porque sino ocupaba mucha memoria
        self.df = self.get_word_df(df, banned_words, banned_chars)

    def sample_df_by_category(self, df, sample_len, categories):
        samples = []
        for category in categories:
            category_df = df[df['categoria'] == category]
            print(f"category df_len: {len(category_df)}")
            samples.append(category_df.sample(min(sample_len, len(category_df))))
        return pd.concat(samples, ignore_index=True)

    def run(self, cross_validation_K=5):
        entries_len = len(self.df.index)
        print(f"entries len: {entries_len}, test_size: {int(entries_len / cross_validation_K)}")

        entry_indexes = np.arange(0, entries_len)
        test_indexes = np.arange(0, entries_len)
        np.random.shuffle(test_indexes)
        test_sets_indexes = np.array_split(test_indexes, cross_validation_K)

        errors = []
        confusion_matrix = ConfusionMatrix(self.categories)  # all the folds together
        # Every test headline's real category and probability per category, for the ROC curves
        real_categories = []
        probabilities = []
        for i in range(cross_validation_K):
            print(f"Cross validation iteration: {i}")
            test_df = self.df.iloc[test_sets_indexes[i]]
            train_df = self.df.iloc[np.setdiff1d(entry_indexes, test_sets_indexes[i])]
            naive_bayes = NaiveBayes(train_df, 'categoria')
            print("Categories total rows: \n", naive_bayes.target_class_total_rows)

            fold_confusion_matrix = ConfusionMatrix(self.categories)
            for _, test_instance in test_df.iterrows():
                real_category = self.index_to_classes_dic[test_instance['categoria']]
                class_probabilities = naive_bayes.class_probabilities(test_instance.drop('categoria'))
                opt_class_index = max(class_probabilities, key=class_probabilities.get)
                fold_confusion_matrix.add_result(real_category, self.index_to_classes_dic[opt_class_index])
                real_categories.append(real_category)
                probabilities.append([class_probabilities.get(self.classes_to_index_dic[category], 0.0)
                                      for category in self.categories])

            errors.append(fold_confusion_matrix.error())
            confusion_matrix.add(fold_confusion_matrix)
            print("Accuracy: ", fold_confusion_matrix.accuracy())

        print(f"Cross validation: accuracy = {1 - np.mean(errors)} ± {np.std(errors)} ({cross_validation_K} folds)")
        print("Confusion matrix (all the folds):\n", confusion_matrix)
        confusion_matrix.print_metrics()
        self.calculate_ROC(np.array(real_categories), np.array(probabilities))

    def calculate_ROC(self, real_categories, probabilities):
        thresholds = np.arange(0, 1.1, 0.1)
        aucs = []
        for i, category in enumerate(self.categories):
            # Positivo: la noticia es de esta categoria
            positive = real_categories == category
            fp_rates = []
            tp_rates = []
            for threshold in thresholds:
                predicted = probabilities[:, i] > threshold
                TP = np.sum(predicted & positive)
                FN = np.sum(~predicted & positive)
                FP = np.sum(predicted & ~positive)
                TN = np.sum(~predicted & ~positive)
                tp_rates.append(TP / (TP + FN) if TP + FN != 0 else 0)
                fp_rates.append(FP / (FP + TN) if FP + TN != 0 else 0)
            auc = metrics.auc(fp_rates, tp_rates)
            print(f"{category} AUC: {auc}")
            aucs.append(auc)
            plt.plot(fp_rates, tp_rates, '-o', label=category)
        print("Average AUC: ", np.mean(aucs))

        plt.plot([0, 1], [0, 1], '--b', label="Clasificador aleatorio")
        plt.title("ROC")
        plt.xlabel("False Positive's Rate")
        plt.ylabel("True Positive's Rate")
        plt.legend(loc='lower right')
        plt.show()

    def get_word_df(self, df, banned_words, banned_chars):
        df = df.assign(words=df.apply(lambda row: self.tokenize_news(
            row['titular'], banned_words, banned_chars), axis=1))
        news_word_lists = df['words'].tolist()
        categories_list = df['categoria'].tolist()

        all_words = set([item for sublist in news_word_lists for item in sublist])
        all_words_dic = dict(zip(all_words, range(len(all_words))))
        columns_size = len(all_words) + 1
        category_index = columns_size - 1
        rows = np.zeros((len(news_word_lists), columns_size), dtype='byte')
        for (i, news_word_list) in enumerate(news_word_lists):
            for word in news_word_list:
                rows[i, all_words_dic[word]] = PRESENT
            rows[i, category_index] = self.classes_to_index_dic[categories_list[i]]

        self.columns = list(all_words)
        self.columns.append('categoria')

        return pd.DataFrame(rows, columns=self.columns)

    def tokenize_news(self, titular, banned_words, banned_chars):
        tokens = titular.lower().split()
        tokens = [re.sub(banned_chars, '', word) for word in tokens]
        filtered = set(filter(lambda token: token not in banned_words, tokens))
        return filtered

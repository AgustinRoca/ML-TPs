import os

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, load
from bayes.naive_bayes import NaiveBayes
from classifiers.ID3Tree import ID3Tree
from classifiers.RandomForest import RandomForest

BRITISH = os.path.join(ROOT, 'TP1', 'Datos', 'PreferenciasBritanicos.xlsx')
ATTRIBUTES = ['scones', 'cerveza', 'wiskey', 'avena', 'futbol']


def british_df():
    return pd.read_excel(BRITISH, usecols=ATTRIBUTES + ['Nacionalidad'])


def by_hand(df, new_instance):
    """P(class | instance) with Laplace smoothing, multiplying the probabilities directly."""
    probabilities = {}
    for value, rows in df.groupby('Nacionalidad'):
        probability = len(rows) / len(df)
        for attribute in ATTRIBUTES:
            probability *= ((rows[attribute] == new_instance[attribute]).sum() + 1) / (len(rows) + 2)
        probabilities[value] = probability
    total = sum(probabilities.values())
    return {value: probability / total for value, probability in probabilities.items()}


@pytest.mark.parametrize('new_instance, expected_class, expected_probability', [
    ({'scones': 1, 'cerveza': 0, 'wiskey': 1, 'avena': 1, 'futbol': 0}, 'E', 0.7639887181632509),
    ({'scones': 0, 'cerveza': 1, 'wiskey': 1, 'avena': 0, 'futbol': 1}, 'I', 0.8317268190077328),
])
def test_naive_bayes_british_preferences(new_instance, expected_class, expected_probability):
    df = british_df()
    naive_bayes = NaiveBayes(df, 'Nacionalidad')
    opt_class, probability = naive_bayes.get_optimum_class_probability(new_instance)
    assert opt_class == expected_class
    assert probability == pytest.approx(expected_probability)
    expected = by_hand(df, new_instance)
    for value, value_probability in naive_bayes.class_probabilities(new_instance).items():
        assert value_probability == pytest.approx(expected[value])
    # A pandas row works like a dict
    assert naive_bayes.get_optimum_class_probability(pd.Series(new_instance))[0] == expected_class


def test_naive_bayes_rejects_unknown_values():
    naive_bayes = NaiveBayes(british_df(), 'Nacionalidad')
    with pytest.raises(ValueError):
        naive_bayes.get_optimum_class_probability({'scones': 2, 'cerveza': 0, 'wiskey': 1, 'avena': 1, 'futbol': 0})


def tennis():
    df = pd.read_csv(os.path.join(ROOT, 'TP2', 'Data', 'juega_tenis.csv')).drop('Dia', axis=1)
    possible_values = {column: df[column].unique() for column in df.columns}
    return df, possible_values


def test_id3_play_tennis():
    df, possible_values = tennis()
    tree = ID3Tree('Juega', possible_values, positive='si', negative='no', df=df)
    assert tree.root.value == 'Pronostico'
    assert tree.root.children['nublado'].value is True or tree.root.children['nublado'].value == np.True_
    error, cm = tree.classify_set(df)
    assert error == 0
    assert cm.results_added == len(df)


def test_id3_max_height_and_random_candidates():
    df, possible_values = tennis()
    stump = ID3Tree('Juega', possible_values, positive='si', negative='no', df=df, max_height=1)
    assert stump.root.isLeaf
    assert stump.classify(df.iloc[0].drop('Juega')) == 'si'  # the majority
    np.random.seed(1)
    forest = RandomForest('Juega', possible_values, positive='si', negative='no', df=df, trees_qty=5)
    assert len(forest.trees) == 5
    assert forest.classify(df.iloc[0].drop('Juega')) in ['si', 'no']


def test_german_credit_bins_have_every_row():
    df = pd.read_csv(os.path.join(ROOT, 'TP2', 'Data', 'german_credit.csv'))
    ej1 = load(os.path.join('TP2', 'ej1.py'), 'tp2_ej1').Ej1(df)
    for column in ['Credit Amount', 'Age (years)', 'Duration of Credit (month)']:
        assert not ej1.df[column].isna().any(), column


def test_reviews_title_sentiment_filled_without_star_rating():
    df = pd.read_csv(os.path.join(ROOT, 'TP2', 'Data', 'reviews_sentiment.csv'), sep=';',
                     usecols=['wordcount', 'titleSentiment', 'sentimentValue', 'Star Rating'])
    missing = df['titleSentiment'].isna()
    assert missing.any()
    ej2 = load(os.path.join('TP2', 'ej2.py'), 'tp2_ej2').Ej2(df.copy())
    assert not ej2.df['titleSentiment'].isna().any()
    assert list(ej2.df['Star Rating']) == list(df['Star Rating'])

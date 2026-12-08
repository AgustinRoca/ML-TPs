import os

import pandas as pd
import pytest
import statsmodels.api as sm

from conftest import ROOT, load
from linear_regression import LinearRegressionML, to_bin
from multiple_linear_regression import MultipleLinearRegressionML
from shared.CrossValidation import CrossValidation

ADVERTISING = os.path.join(ROOT, 'Ejercicios', 'CLASE_12', 'Data', 'Advertising.csv')
MEDIA = ['TV', 'Radio', 'Newspaper']


def advertising():
    return pd.read_csv(ADVERTISING, index_col=0)


@pytest.mark.parametrize('medium', MEDIA)
def test_simple_regression_matches_statsmodels(medium):
    df = advertising()
    lr = LinearRegressionML('Sales')
    lr.fit(df[[medium]], df['Sales'])
    ols = sm.OLS(df['Sales'], sm.add_constant(df[[medium]])).fit()
    assert lr.coef == pytest.approx(list(ols.params))
    assert lr.errors == pytest.approx(list(ols.bse))
    assert lr.pvalue() == pytest.approx(ols.pvalues[medium], rel=1e-6, abs=1e-300)
    assert lr.r2() == pytest.approx(ols.rsquared)
    assert lr.rss() == pytest.approx(ols.ssr)


def test_multiple_regression_matches_statsmodels():
    df = advertising()
    X = df[MEDIA]
    mlr = MultipleLinearRegressionML('Sales')
    mlr.fit(X, df['Sales'])
    assert list(X.columns) == MEDIA  # the column of 1s goes into a copy
    ols = sm.OLS(df['Sales'], sm.add_constant(X)).fit()
    assert list(mlr.coef) == pytest.approx(list(ols.params))
    assert mlr.r2() == pytest.approx(ols.rsquared)
    assert mlr.r2_adj() == pytest.approx(ols.rsquared_adj)
    f, pvalue = mlr.pvalue()
    assert f == pytest.approx(ols.fvalue)
    assert pvalue == pytest.approx(ols.f_pvalue, rel=1e-6)
    assert mlr.rss() == pytest.approx(ols.ssr)


def test_sales_bins():
    df = advertising()
    bins = load(os.path.join('Ejercicios', 'CLASE_12', 'main.py'), 'clase12_main').sales_bins(df)
    assert [(b.left, b.right) for b in bins] == [(0, 5), (5, 10), (10, 15), (15, 20), (20, df['Sales'].max())]
    assert to_bin(7, bins) == bins[1]
    assert to_bin(10, bins) == bins[1]
    assert to_bin(-3, bins) == bins[0]
    assert to_bin(100, bins) == bins[-1]


@pytest.mark.parametrize('classifier, columns', [
    (LinearRegressionML, ['TV']),
    (MultipleLinearRegressionML, MEDIA),
])
def test_regressions_cross_validate_on_bins(classifier, columns):
    df = advertising()
    bins = load(os.path.join('Ejercicios', 'CLASE_12', 'main.py'), 'clase12_main').sales_bins(df)
    cv = CrossValidation(5, df[columns + ['Sales']], 'Sales', bins, classifier('Sales', bins))
    mean_error, std_error, cm = cv.run()
    assert cm.results_added == len(df)
    assert 0 <= mean_error < 1

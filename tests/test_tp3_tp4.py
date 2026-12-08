import os

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage

from conftest import ROOT, load
from StepSimplePerceptron import StepSimplePerceptron
from clusterHierarchy import ClusterHierarchy
from kmeans import KMeans
from kohonen import Kohonen, run_kohonen
from logisticRegression import complete_missing_data


def two_blobs(n, separation, seed):
    rng = np.random.default_rng(seed)
    first = rng.normal([1, 1], 0.3, size=(n, 2))
    second = rng.normal([1 + separation, 1 + separation], 0.3, size=(n, 2))
    return np.concatenate([first, second]), np.array([-1] * n + [1] * n)


def test_perceptron_separable():
    entries, outputs = two_blobs(20, 3, seed=0)
    perceptron = StepSimplePerceptron()
    weights, error = perceptron.fit(entries, outputs, 0.01, 100, plot=False)
    assert error == 0
    assert list(perceptron.predict(entries)) == list(outputs)
    # The history starts with the initial weights, not with an alias of the final ones
    assert list(perceptron.weights_history[0]) == [0, 0, 1]


def test_perceptron_pocket_keeps_the_best_weights():
    entries, outputs = two_blobs(30, 0.5, seed=1)  # overlapping: not separable
    perceptron = StepSimplePerceptron()
    weights, error = perceptron.fit(entries, outputs, 0.01, 5, plot=False)
    assert error > 0
    # predict() uses the returned (best) weights: its squared error is the one reported
    assert np.sum((perceptron.predict(entries) - outputs) ** 2) == error
    assert list(perceptron.weights) == list(weights)


def test_svm_pixels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    np.random.seed(0)
    ej2 = load(os.path.join('TP3', 'ej2.py'), 'tp3_ej2').Ej2(max_pixels_per_class=100)
    assert ej2.df['Class'].value_counts().max() <= 100
    assert not ej2.df.duplicated().any()
    assert ej2.run(kernels=('linear',), cs=(1,)) == ('linear', 1)
    assert (tmp_path / 'out_linear_1.png').exists()
    assert (tmp_path / 'out_linear_1_google.png').exists()


def acath(path='acath.csv'):
    return pd.read_csv(os.path.join(ROOT, 'TP4', 'Data', path), sep=';',
                       usecols=['sex', 'age', 'cad.dur', 'choleste', 'sigdz', 'tvdlm'])


def test_imputation_fills_everything_and_keeps_ints():
    df = acath()
    assert df['choleste'].isna().any()
    filled = complete_missing_data(df)
    assert not filled.isna().any().any()
    assert filled['choleste'].dtype.kind == 'i'
    # Rows that had every value are unchanged
    complete = df.dropna().index
    pd.testing.assert_frame_equal(filled.loc[complete].astype(float), df.loc[complete].astype(float))


def test_kmeans_classifies_normalized_instances():
    rng = np.random.default_rng(2)
    n = 60
    sick = np.array([0] * n + [1] * n)
    df = pd.DataFrame({
        'age': np.where(sick == 1, 70, 40) + rng.normal(0, 2, 2 * n),
        'choleste': np.where(sick == 1, 300, 200) + rng.normal(0, 5, 2 * n),
        'cad.dur': np.where(sick == 1, 100, 10) + rng.normal(0, 3, 2 * n),
        'sigdz': sick,
    })
    np.random.seed(2)
    kmeans = KMeans()
    kmeans.train(df)
    predictions = [kmeans.classify(row.drop('sigdz')) for _, row in df.iterrows()]
    # The two groups are far apart, so every cluster is pure
    assert predictions == list(sick)


def brute_force_centroid_linkage(points):
    clusters = {i: [i] for i in range(len(points))}
    merges = []
    next_id = len(points)
    while len(clusters) > 1:
        best = None
        ids = sorted(clusters)
        for a_position, a in enumerate(ids):
            for b in ids[a_position + 1:]:
                distance = np.linalg.norm(points[clusters[a]].mean(axis=0) - points[clusters[b]].mean(axis=0))
                if best is None or distance < best[0]:
                    best = (distance, a, b)
        distance, a, b = best
        clusters[next_id] = clusters.pop(a) + clusters.pop(b)
        merges.append(({a, b}, distance, len(clusters[next_id])))
        next_id += 1
    return merges


def test_hierarchy_matches_brute_force():
    rng = np.random.default_rng(3)
    n = 25
    df = pd.DataFrame({
        'sex': rng.integers(0, 2, n),
        # Real values, so that no two distances tie
        'age': rng.uniform(30, 80, n),
        'cad.dur': rng.uniform(0, 200, n),
        'choleste': rng.uniform(150, 350, n),
        'sigdz': rng.integers(0, 2, n),
        'tvdlm': rng.integers(0, 2, n).astype(float),
    })
    df.loc[3, 'choleste'] = np.nan  # dropped, like the rows without choleste in acath
    hierarchy = ClusterHierarchy(df)
    linkages = hierarchy.build_groups(plot=False)

    kept = df.dropna().reset_index(drop=True)
    data = kept[['age', 'cad.dur', 'choleste']].to_numpy(dtype=float)
    points = (data - data.mean(axis=0)) / data.std(axis=0)
    expected = brute_force_centroid_linkage(points)
    assert len(linkages) == len(kept) - 1
    for (id_1, id_2, distance, size), (expected_ids, expected_distance, expected_size) in zip(linkages, expected):
        assert {int(id_1), int(id_2)} == expected_ids
        assert distance == pytest.approx(expected_distance)
        assert size == expected_size
    assert linkages[:, 2] == pytest.approx(linkage(points, method='centroid')[:, 2])
    # The root's colour: whether at least half of the patients are sick
    root = 2 * len(kept) - 2
    assert hierarchy.sick_clusters[root] == (kept['sigdz'].sum() >= len(kept) / 2)
    with pytest.raises(ValueError):
        hierarchy.build_groups('average', plot=False)


def test_kohonen_update_matches_the_formula():
    np.random.seed(4)
    kohonen = Kohonen([0, 0, 0], [1, 1, 1], map_side=5, initial_learning_factor=0.1, initial_radius=3)
    entry = np.array([0.2, 0.7, 0.4])
    before = kohonen.map.copy()
    distances = np.linalg.norm(before - entry, axis=2)
    winner = np.unravel_index(np.argmin(distances), distances.shape)
    expected = before.copy()
    for i in range(5):
        for j in range(5):
            d = np.hypot(i - winner[0], j - winner[1])
            if d <= 3:
                expected[i, j] -= 0.1 * np.exp(-2 * d / 3) * (before[i, j] - entry)
    kohonen.run(np.array([entry]), epochs=1)
    assert kohonen.map == pytest.approx(expected)
    assert kohonen.activation_map[winner] == 1


def test_kohonen_illness_map_counts_every_patient():
    np.random.seed(5)
    entries = np.random.normal(size=(40, 3))
    sigdz = np.random.randint(0, 2, 40)
    kohonen = Kohonen(entries.min(axis=0), entries.max(axis=0), map_side=4)
    kohonen.run(entries, epochs=3)
    assert kohonen.activation_map.sum() == 3 * 40
    assert kohonen.get_illness_map(entries, sigdz).sum() == (sigdz == 1).sum() - (sigdz == 0).sum()


def test_run_kohonen():
    np.random.seed(6)
    run_kohonen(acath('acath.csv').dropna().iloc[:60], epochs=2)

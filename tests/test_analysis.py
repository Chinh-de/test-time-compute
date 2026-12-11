import numpy as np

from ttc import analysis as A


def item(key, prm):
    return {"key": key, "prm": prm}


def test_weighted_beats_majority_vote():
    items = [item("a", 0.1), item("a", 0.1), item("b", 0.9), item(None, 1.0)]
    assert A.majority(items) == "a"
    assert A.weighted(items) == "b"


def test_difficulty_bins_easy_first():
    assert list(A.difficulty_bins([0.9, 0.7, 0.5, 0.3, 0.1])) == [1, 2, 3, 4, 5]


def test_compute_optimal_picks_best_strategy_per_bin():
    bins = np.array([1] * 10 + [2] * 10)
    acc = {(A.BON, 4): (bins == 1).astype(float), ("Beam (M=4)", 4): (bins == 2).astype(float),
           ("Beam (M=4)", 16): np.ones(20), (A.MAJORITY, 4): np.ones(20)}
    assert A.compute_optimal(acc, bins, 4).mean() == 1.0   # đúng chiến lược cho từng bin
    assert A.compute_optimal(acc, bins, 2 ** 2).shape == (20,)


def test_n_equivalent_matches_paper_points():
    assert round(A.n_equivalent(14, 22)) == 16
    assert round(A.n_equivalent(14, 0.79)) == 63


def test_labels_and_lookahead_cost():
    assert A.search_labels(0, 16, 4) == ["Beam (M=4)", "Beam (M=√N)"]
    assert A.search_labels(1, 64, 8) == ["Lookahead-1 (M=√N)"]

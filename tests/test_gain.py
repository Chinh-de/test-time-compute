import numpy as np

from ttc.experiment import gain_over_uniform, oracle_gains
from ttc.gain import greedy_allocate, predict_gains, state_features


def test_greedy_gives_budget_to_highest_gain():
    gains = np.array([[0.0] * 4, [0.5] * 4, [0.1] * 4])
    assert greedy_allocate(gains, total=24).tolist() == [4, 16, 4]
    assert greedy_allocate(gains, total=1000).tolist() == [16, 16, 16]


def test_greedy_per_token_prefers_cheap_question():
    gains = np.full((2, 4), 0.5)
    cost = np.array([[10.0] * 4, [1.0] * 4])
    assert greedy_allocate(gains, total=16, cost=cost).tolist() == [4, 12]


def test_state_features_shape_and_values():
    answers = np.array([[0, 0, 1, -1]])
    prm = np.array([[0.5, 0.5, 1.0, 0.9]])
    state = state_features(answers, prm, np.ones((1, 4), int))
    assert state.shape == (1, 1, 9)
    assert state[0, 0, 1] == 0.5 and state[0, 0, 2] == 1.0 and state[0, 0, 6] == 0.75


def test_predicted_gain_does_not_use_own_fold_labels():
    rng = np.random.default_rng(0)
    features, ok = rng.random((2, 10, 6, 9)), rng.random((2, 10, 6)) < 0.5
    folds = [np.arange(5), np.arange(5, 10)]
    changed = ok.copy()
    changed[:, folds[0]] = ~changed[:, folds[0]]
    assert np.allclose(predict_gains(features, ok, folds)[:, folds[0]],
                       predict_gains(features, changed, folds)[:, folds[0]])


def test_oracle_gains_sees_past_a_flat_step():
    curve = np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 0.5]])
    assert oracle_gains(curve, step=1).tolist() == [[0.5, 1.0, 0.0], [0.0, 0.0, 0.0]]


def test_gain_over_uniform_is_zero_when_budget_covers_everything():
    play = {"ok": np.ones((4, 8), bool), "tokens": np.tile(np.arange(1, 9), (4, 1))}
    out = gain_over_uniform([play], [np.zeros((4, 2))], [np.arange(2), np.arange(2, 4)], [8])
    assert np.allclose(out[8], 0)

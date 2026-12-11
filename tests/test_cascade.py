import numpy as np

from ttc.cascade import cascade, cross_fit, mixture


def test_cascade_stops_at_first_confident_level_and_sums_cost():
    correct = np.array([[True, False], [True, True]])
    confidence = np.array([[0.9, 0.2], [0.9, 0.9]])
    tokens = np.array([[10, 10], [40, 40]])
    ok, cost, level = cascade(correct, confidence, tokens, 0.5)
    assert ok.tolist() == [True, True]
    assert cost.tolist() == [10, 50]
    assert level.tolist() == [0, 1]


def test_cascade_runs_to_last_level_when_never_confident():
    ok, cost, level = cascade(np.ones((3, 1), bool), np.zeros((3, 1)), np.ones((3, 1)), 0.5)
    assert level.tolist() == [2] and cost.tolist() == [3]


def test_mixture_interpolates_between_configs():
    correct = np.array([[0, 1], [1, 1]], bool)
    tokens = np.array([[10, 10], [30, 30]])
    acc, cost = mixture(correct, tokens, 20)
    assert acc.tolist() == [0.5, 1.0] and cost == 20
    assert mixture(correct, tokens, 5)[0].tolist() == [0, 1]


def test_cross_fit_beats_mixture_when_confidence_is_informative():
    # câu dễ: beam nhỏ đã đúng và chắc; câu khó: chỉ beam lớn đúng, beam nhỏ không chắc
    easy = 20
    correct = np.zeros((2, 40), bool)
    correct[0, :easy] = True
    correct[1] = True
    confidence = np.zeros((2, 40))
    confidence[0, :easy] = 0.95
    confidence[0, easy:] = 0.3
    tokens = np.zeros((2, 40))
    tokens[0], tokens[1] = 10, 40
    folds = np.array_split(np.random.default_rng(0).permutation(40), 2)
    out = cross_fit(correct, confidence, tokens, [0.5, 0.9], budget=40, folds=folds)
    acc, _ = mixture(correct, tokens, out["cost"].mean())
    assert out["adaptive"].mean() == 1.0 > acc.mean()
    assert out["cost"].mean() == 30


def test_beam_outcome_weighted_vote():
    from ttc.full500 import beam_outcome
    row = {"tokens": 99, "finals": [{"text": r"\boxed{3}", "score": 0.4},
                                    {"text": r"\boxed{2}", "score": 0.3},
                                    {"text": r"\boxed{2}", "score": 0.3}]}
    ok, share, best, tokens = beam_outcome(row, "2")
    assert ok and abs(share - 0.6) < 1e-9 and best == 0.4 and tokens == 99

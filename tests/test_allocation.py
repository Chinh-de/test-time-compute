import numpy as np

from ttc.allocation import replay, share_budget, stop_times
from ttc.experiment import at_same_tokens, bootstrap, replays, run_signal


def test_replay_weighted_vote():
    # đáp án 0 (sai, 0.4) rồi đáp án 1 (đúng, 0.3 + 0.3): đáp án 1 vượt ở mẫu thứ 3
    play = replay(np.array([[False, True, True]]), np.array([[0, 1, 1]]),
                  np.array([[0.4, 0.3, 0.3]]), np.array([[1, 2, 3]]))
    assert play["ok"].tolist() == [[False, False, True]]
    assert np.allclose(play["share"], [[1.0, 0.4 / 0.7, 0.6]])
    assert play["tokens"].tolist() == [[1, 3, 6]]


def test_stop_times():
    signal = np.array([[0.0, 0.9, 0.9, 0.9], [0.0, 0.0, 0.0, 0.0]])
    assert stop_times(signal, 0.5, step=2).tolist() == [2, 4]


def test_share_budget_gives_leftover_to_open_questions():
    rng = np.random.default_rng(0)
    assert share_budget(np.array([2, 64, 64]), 22, rng).tolist() == [2, 10, 10]
    assert share_budget(np.array([2, 3]), 100, rng).tolist() == [2, 3]
    assert share_budget(np.array([8, 8, 8]), 10, rng).sum() == 10


def test_adaptive_beats_uniform_when_signal_is_informative():
    # câu 0 dễ (mọi mẫu đúng, điểm cao), câu 1 khó (đúng 1/4, mẫu đúng có điểm cao)
    n = 32
    correct = np.zeros((20, n), bool)
    correct[:10] = True
    correct[10:, :2] = True
    answers = np.where(correct, 0, 1)
    prm = np.where(correct, 0.95, 0.05)
    plays = list(replays(correct, answers, prm, np.ones((20, n), int), repeats=20))
    result = run_signal(plays, "best", [8])[8]
    assert result["adaptive"].mean() > result["uniform"].mean()
    assert result["n"][10:].mean() > result["n"][:10].mean()


def test_bootstrap_of_constant():
    assert np.allclose(bootstrap(np.full(10, 0.2), resamples=100), 0.2)


def test_at_same_tokens_interpolates():
    curve = np.array([[0.0, 1.0]]), np.array([10.0, 20.0])
    assert at_same_tokens(curve, 15).tolist() == [0.5]

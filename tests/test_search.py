"""Kiểm tra thuật toán search bằng model giả, không cần GPU."""
import pytest

from ttc.search import beam_search


class FakePolicy:
    """Mỗi bước là một chữ số; kết thúc sau `depth` bước. Mỗi bước tốn 2 token."""

    def __init__(self, depth=3):
        self.depth = depth

    def generate(self, queries, n, temperature, max_tokens, stop):
        out = []
        for _, prefix in queries:
            level = prefix.count("\n\n")
            out.append([{"text": f"{k}\n\n", "ntok": 2, "eos": level + 1 >= self.depth} for k in range(n)])
        return out


class FakePRM:
    """Điểm = chữ số của bước cuối / 10: tiền tố kết thúc bằng số lớn được chấm cao."""

    def score(self, problems, solutions):
        return [[int(s.split()[-1]) / 10] for s in solutions]


def run(**kw):
    return beam_search(["q1", "q2"], FakePolicy(kw.pop("depth", 3)), FakePRM(), **kw)


def test_keeps_top_nodes_and_counts_tokens():
    result = run(N=4, M=2)[0]
    first_round = [n for n in result["tree"] if n["round"] == 0]
    assert [n["kept"] for n in first_round] == [False, False, True, True]   # giữ N // M = 2
    assert result["n_final"] == 4
    assert result["gen_tokens"] == 2 * len(result["tree"]) == 2 * 12
    assert all(f["nsteps"] == 3 for f in result["finals"])


def test_max_rounds_keeps_unfinished():
    result = run(N=4, M=2, depth=99, max_rounds=2)[0]
    assert result["n_final"] == 4


def test_max_tokens_ends_solution():
    result = run(N=2, M=1, depth=99, max_tokens=4)[0]
    assert result["finals"] and all(f["nsteps"] == 2 for f in result["finals"])


@pytest.mark.parametrize("k", [1, 3])
def test_lookahead_costs_more_tokens(k):
    plain, ahead = run(N=4, M=2)[0], run(N=4, M=2, lookahead=k)[0]
    assert ahead["gen_tokens"] > plain["gen_tokens"]
    assert ahead["n_final"] == plain["n_final"]
    assert all(f["nsteps"] == 3 for f in ahead["finals"])   # rollout không làm dài lời giải

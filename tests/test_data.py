import pickle

import pytest

from ttc.data import safe_loads, to_arrays


def test_safe_loads_reads_plain_data_and_rejects_code():
    assert safe_loads(pickle.dumps({0: [{"text": "a"}]})) == {0: [{"text": "a"}]}
    with pytest.raises(pickle.UnpicklingError):
        safe_loads(pickle.dumps(print))


def test_to_arrays():
    samples = {0: [{"text": r"\boxed{2}", "ntok": 5}, {"text": "?", "ntok": 7}]}
    steps = {0: [[0.1, 0.9], [0.4]]}
    correct, answers, prm, tokens = to_arrays([{"answer": "2"}], samples, steps)
    assert correct.tolist() == [[True, False]]
    assert answers.tolist() == [[0, -1]]
    assert prm.tolist() == [[0.9, 0.4]]
    assert tokens.tolist() == [[5, 7]]

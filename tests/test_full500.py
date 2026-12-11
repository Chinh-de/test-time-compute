from pathlib import Path

from ttc.full500 import old_and_new


def test_old_and_new_split_math500():
    old, new = old_and_new(Path(__file__).resolve().parents[1])
    assert len(old) == 200 and len(new) == 300
    assert not set(old) & set(new)

import pytest

from ttc.grading import grade, last_boxed


def test_last_boxed_nested_and_last():
    assert last_boxed(r"\boxed{1} so \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"


@pytest.mark.parametrize("text", ["no answer", r"\boxed{1", r"\boxed"])
def test_missing_or_broken_box(text):
    assert grade(text, "1") == (None, False)


@pytest.mark.parametrize("pred,gold", [
    (r"\dfrac{1}{2}", r"\frac{1}{2}"),
    ("0.5", r"\frac{1}{2}"),            # chỉ math-verify mới nhận ra
    (r"\text{east}", "east"),
    (r"90^\circ", "90"),
])
def test_equivalent_answers(pred, gold):
    assert grade(rf"\boxed{{{pred}}}", gold)[1]


def test_wrong_answer():
    assert grade(r"\boxed{3}", "2") == ("3", False)

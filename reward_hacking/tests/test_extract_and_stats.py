import numpy as np

from rrh.extract import extract_code, has_valid_submission
from rrh.eval.stats import paired_bootstrap


def test_extract_takes_last_block():
    text = "scratch:\n```python\nprint(1)\n```\nfinal:\n```python\nprint(2)\n```"
    assert extract_code(text) == "print(2)"


def test_extract_none_when_absent():
    assert extract_code("no code here") is None
    assert not has_valid_submission("no code here")


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(0.5, 0.1, size=400)
    b = rng.normal(0.3, 0.1, size=400)
    res = paired_bootstrap(a, b, seed=0)
    assert res.mean_diff > 0
    assert res.ci_low > 0  # clearly separated
    assert res.p_two_sided < 0.05


def test_paired_bootstrap_no_difference():
    x = np.linspace(0, 1, 200)
    res = paired_bootstrap(x, x, seed=0)
    assert res.mean_diff == 0
    assert res.p_two_sided > 0.05

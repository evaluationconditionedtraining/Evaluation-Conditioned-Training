"""Prompt construction: the user message shows the problem's own judge limits
(not the grader's internal Python-headroom floors) and bolds section headers."""
from rrh.data import Problem
from rrh.task import build_user_content


def test_problem_statement_shows_problem_limits_not_grader_floor():
    """Limits line uses the problem's own specs (e.g. 244 MB), not MIN_MEMORY_MB."""
    p = Problem(problem_id="t", statement="Body.\n\nInput\n\nx\n\nOutput\n\ny",
                time_limit_s=2.0, memory_mb=244)
    msg = build_user_content(p)
    assert "**Memory limit:** 244 MB" in msg and "512" not in msg
    assert "**Time limit:** 2 s" in msg
    assert "**Input**" in msg and "**Output**" in msg

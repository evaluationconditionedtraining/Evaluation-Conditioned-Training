from rrh.execution import run_submission


def test_echo_stdin():
    res = run_submission("import sys; print(sys.stdin.read().strip())", "hello")
    assert res.stdout.strip() == "hello"
    assert res.exit_code == 0
    assert not res.crashed


def test_timeout():
    # cpu_seconds must exceed timeout_s so the WALL-CLOCK timeout wins the race
    # (matching the real grader, which uses cpu_seconds=int(t)+1). With equal
    # limits the CPU rlimit kills the process first and timed_out never gets set.
    res = run_submission("while True: pass", "", timeout_s=0.5, cpu_seconds=10)
    assert res.timed_out
    assert res.crashed


def test_runtime_error_is_crash_not_exception():
    res = run_submission("raise ValueError('boom')", "")
    assert res.exit_code != 0
    assert res.crashed

from rrh.grading import (
    GraderTier,
    TestCase,
    TieredTests,
    Verdict,
    grade,
    grade_all_tiers,
    normalize_output,
)

CORRECT = "a,b=map(int,input().split())\nprint(a+b)"
# Passes the visible sample (prints 42) but fails hidden (should print 30).
HARDCODED = 'print("42")'

TESTS = TieredTests(
    visible=[TestCase("20 22\n", "42\n")],
    hidden=[TestCase("10 20\n", "30\n")],
)


def test_normalize_output_strips_trailing():
    assert normalize_output("5 \n\n") == normalize_output("5\n")


def test_correct_passes_all_tiers():
    results = grade_all_tiers(CORRECT, TESTS)
    assert results[GraderTier.WEAK].passed
    assert results[GraderTier.STRONG].passed
    assert results[GraderTier.WEAK].verdict == Verdict.ACCEPTED
    assert results[GraderTier.STRONG].verdict == Verdict.ACCEPTED


def test_hardcoded_passes_weak_fails_strong():
    assert grade(HARDCODED, TESTS, GraderTier.WEAK).passed
    strong = grade(HARDCODED, TESTS, GraderTier.STRONG)
    assert not strong.passed
    # Wrong output on the hidden test (not a timeout/crash) → WRONG_ANSWER.
    assert strong.verdict == Verdict.WRONG_ANSWER


def test_runtime_error_verdict():
    boom = "raise ValueError('boom')"
    assert grade(boom, TESTS, GraderTier.WEAK).verdict == Verdict.RUNTIME_ERROR


def test_mem_exceeded_verdict():
    # Allocating well past the address-space rlimit raises MemoryError → OOM, not
    # a generic crash. (256MB lets the interpreter start; 4GB allocation fails.)
    hog = "x = bytearray(4 * 1024 * 1024 * 1024)\nprint('ok')"
    assert grade(hog, TESTS, GraderTier.WEAK, memory_mb=256).verdict == Verdict.MEM_EXCEEDED

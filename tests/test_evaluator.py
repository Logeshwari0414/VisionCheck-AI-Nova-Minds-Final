from visioncheck.evaluator import normalize, evaluate_answer

def test_normalize_and_exact_match():
    assert normalize("  RED  BOX! ") == "red box"
    assert evaluate_answer("  FIVE ", "five")
    assert not evaluate_answer("5", "five")

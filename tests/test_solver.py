"""Tests for Linear_equation_solver.py. Run with:  python -m pytest"""
import importlib.util
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("solver", os.path.join(ROOT, "Linear_equation_solver.py"))
solver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solver)


def classify(rows, n):
    R = solver.rref(np.array(rows, dtype=float))
    return R, solver.classify_system(R, n)


def test_unique_solution_matches_readme_example():
    rows = [[1, 1, 1, 1, 1, 5], [2, 1, 1, 1, 1, 6], [1, 2, 1, 1, 1, 7],
            [1, 1, 2, 1, 1, 8], [1, 1, 1, 2, 1, 9]]
    R, kind = classify(rows, 5)
    assert kind == "unique"
    assert np.allclose(solver.extract_unique_solution(R, 5), [1, 2, 3, 4, -5])


def test_inconsistent_system():
    _, kind = classify([[1, 1, 2], [1, 1, 3]], 2)
    assert kind == "none"


def test_general_solution_text():
    R, kind = classify([[1, 2, 0, -1, 3], [0, 0, 1, 2, 4]], 4)
    assert kind == "infinite"
    assert solver.general_solution(R, 4) == [
        "x1 = 3 - 2*t1 + t2",
        "x2 = t1   (free)",
        "x3 = 4 - 2*t2",
        "x4 = t2   (free)",
    ]


@pytest.mark.parametrize("seed", range(50))
def test_general_solution_satisfies_random_systems(seed):
    rng = np.random.default_rng(seed)
    n, k = rng.integers(2, 6), rng.integers(1, 5)
    r = rng.integers(1, min(n, k) + 1)
    A = (rng.integers(-3, 4, (k, r)) @ rng.integers(-3, 4, (r, n))).astype(float)
    b = A @ rng.integers(-5, 6, n)
    R, kind = classify(np.column_stack([A, b]), n)
    if kind != "infinite":
        pytest.skip("full rank for this seed")
    params = {f"t{i}": rng.normal() for i in range(1, n + 1)}
    x = np.array([eval(line.split("=")[1].split("(")[0], {}, params)
                  for line in solver.general_solution(R, n)])
    assert np.allclose(A @ x, b, atol=1e-3 * max(1, np.abs(A).max()))


def test_fmt():
    assert solver.fmt(2.0) == "2"
    assert solver.fmt(-0.0) == "0"
    assert solver.fmt(1e-15) == "0"
    assert solver.fmt(0.5) == "0.5"

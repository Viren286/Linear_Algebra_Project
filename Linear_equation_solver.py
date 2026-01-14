import numpy as np
import sys
import math

EPS = 1e-12


def read_int(prompt):
    while True:
        try:
            return int(input(prompt))
        except:
            print("Enter a valid integer.")


def read_float_list(prompt, n):
    while True:
        try:
            parts = list(map(float, input(prompt).split()))
            if len(parts) != n:
                raise ValueError
            return parts
        except:
            print(f"Enter exactly {n} numbers.")


def copy_matrix(A):
    return np.array(A, dtype=float)


def is_zero(x):
    return abs(x) < EPS


def clean_matrix(A):
    B = A.copy()
    B[abs(B) < EPS] = 0.0
    return B


def swap_rows(A, i, j):
    if i != j:
        A[[i, j]] = A[[j, i]]


def scale_row(A, i, factor):
    A[i] = A[i] * factor


def add_rows(A, target, source, factor):
    A[target] = A[target] + factor * A[source]


def find_pivot(A, start_row, col):
    rows = A.shape[0]
    max_row = start_row
    max_val = abs(A[start_row, col])
    for i in range(start_row + 1, rows):
        if abs(A[i, col]) > max_val:
            max_val = abs(A[i, col])
            max_row = i
    if is_zero(max_val):
        return -1
    return max_row


def forward_elimination(A):
    rows, cols = A.shape
    r = 0
    for c in range(cols - 1):
        if r >= rows:
            break
        pivot_row = find_pivot(A, r, c)
        if pivot_row == -1:
            continue
        swap_rows(A, r, pivot_row)
        pivot = A[r, c]
        if not is_zero(pivot):
            scale_row(A, r, 1.0 / pivot)
        for i in range(r + 1, rows):
            if not is_zero(A[i, c]):
                factor = -A[i, c]
                add_rows(A, i, r, factor)
        r += 1
    return A


def backward_elimination(A):
    rows, cols = A.shape
    for r in range(rows - 1, -1, -1):
        lead = -1
        for c in range(cols - 1):
            if not is_zero(A[r, c]):
                lead = c
                break
        if lead == -1:
            continue
        for i in range(r):
            if not is_zero(A[i, lead]):
                factor = -A[i, lead]
                add_rows(A, i, r, factor)
    return A


def rref(A):
    B = copy_matrix(A)
    forward_elimination(B)
    backward_elimination(B)
    return clean_matrix(B)


def is_inconsistent(R):
    rows, cols = R.shape
    for i in range(rows):
        if np.all(R[i, :-1] == 0) and not is_zero(R[i, -1]):
            return True
    return False


def find_pivots(R):
    rows, cols = R.shape
    pivots = []
    for i in range(rows):
        for j in range(cols - 1):
            if is_zero(R[i, j] - 1):
                ok = True
                for k in range(rows):
                    if k != i and not is_zero(R[k, j]):
                        ok = False
                        break
                if ok:
                    pivots.append(j)
                    break
    return pivots


def classify_system(R, n_vars):
    if is_inconsistent(R):
        return "none"
    pivots = find_pivots(R)
    if len(pivots) == n_vars:
        return "unique"
    return "infinite"


def extract_unique_solution(R, n):
    sol = [0.0] * n
    rows = R.shape[0]
    for i in range(rows):
        for j in range(n):
            if is_zero(R[i, j] - 1):
                sol[j] = R[i, -1]
                break
    return sol


def print_matrix(A):
    for row in A:
        print(" ".join(f"{x:10.6f}" for x in row))


def main_banner():
    print()
    print("============================================")
    print("        RREF LINEAR SYSTEM SOLVER            ")
    print("============================================")
    print()


def input_system():
    n = read_int("Number of variables: ")
    m = read_int("Number of equations: ")
    print("\nEnter each equation as:")
    print("a1 a2 ... an constant")
    print("\nIf your equation is: a1x + a2y + ... + anz = c")
    print("Then your input should be: a1 a2 ... an c\n")
    mat = []
    for i in range(m):
        row = read_float_list(f"Equation {i+1}: ", n + 1)
        mat.append(row)
    return np.array(mat, dtype=float), n, m


def show_result(R, n):
    print("\nRREF Form:\n")
    print_matrix(R)
    kind = classify_system(R, n)
    if kind == "none":
        print("\nSystem is NOT solvable.")
    elif kind == "unique":
        sol = extract_unique_solution(R, n)
        print("\nUnique solution:\n")
        for i in range(n):
            print(f"x{i+1} = {sol[i]}")
    else:
        print("\nInfinitely many solutions.")
        print("Free variables exist.")


def run():
    main_banner()
    A, n, m = input_system()
    print("\nAugmented Matrix:\n")
    print_matrix(A)
    R = rref(A)
    show_result(R, n)


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print("Error:", e)

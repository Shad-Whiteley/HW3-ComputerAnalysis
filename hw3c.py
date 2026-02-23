import math


# -----------------------------
# Basic matrix utilities
# -----------------------------
def zeros(n, m):
    return [[0.0 for _ in range(m)] for _ in range(n)]


def transpose(A):
    n = len(A)
    m = len(A[0])
    AT = zeros(m, n)
    for i in range(n):
        for j in range(m):
            AT[j][i] = A[i][j]
    return AT


def is_square(A):
    return len(A) > 0 and all(len(row) == len(A) for row in A)


def is_symmetric(A, tol=1e-10):
    n = len(A)
    for i in range(n):
        for j in range(n):
            if abs(A[i][j] - A[j][i]) > tol:
                return False
    return True


# -----------------------------
# Forward / Back substitution
# -----------------------------
def forward_substitution(L, b):
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(i):
            s += L[i][j] * y[j]
        if abs(L[i][i]) < 1e-14:
            raise ValueError("Zero diagonal encountered in forward substitution.")
        y[i] = (b[i] - s) / L[i][i]
    return y


def back_substitution(U, y):
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = 0.0
        for j in range(i + 1, n):
            s += U[i][j] * x[j]
        if abs(U[i][i]) < 1e-14:
            raise ValueError("Zero diagonal encountered in back substitution.")
        x[i] = (y[i] - s) / U[i][i]
    return x


# -----------------------------
# Cholesky factorization A = L L^T
# (for symmetric positive definite matrices)
# -----------------------------
def cholesky_factor(A, tol=1e-12):
    n = len(A)
    L = zeros(n, n)

    for j in range(n):
        # diagonal term
        s = 0.0
        for k in range(j):
            s += L[j][k] ** 2

        val = A[j][j] - s
        if val <= tol:
            raise ValueError("Matrix is not positive definite (failed diagonal test).")
        L[j][j] = math.sqrt(val)

        # below-diagonal terms
        for i in range(j + 1, n):
            s = 0.0
            for k in range(j):
                s += L[i][k] * L[j][k]
            L[i][j] = (A[i][j] - s) / L[j][j]

    return L


def solve_cholesky(A, b):
    L = cholesky_factor(A)
    y = forward_substitution(L, b)
    LT = transpose(L)
    x = back_substitution(LT, y)
    return x, L


# -----------------------------
# Doolittle LU factorization A = L U
# (no pivoting; assumes nonzero pivots)
# -----------------------------
def doolittle_lu(A):
    n = len(A)
    L = zeros(n, n)
    U = zeros(n, n)

    for i in range(n):
        L[i][i] = 1.0

    for k in range(n):
        # Compute U[k][j]
        for j in range(k, n):
            s = 0.0
            for p in range(k):
                s += L[k][p] * U[p][j]
            U[k][j] = A[k][j] - s

        if abs(U[k][k]) < 1e-14:
            raise ValueError("Zero pivot encountered in Doolittle LU (no pivoting).")

        # Compute L[i][k]
        for i in range(k + 1, n):
            s = 0.0
            for p in range(k):
                s += L[i][p] * U[p][k]
            L[i][k] = (A[i][k] - s) / U[k][k]

    return L, U


def solve_doolittle(A, b):
    L, U = doolittle_lu(A)
    y = forward_substitution(L, b)
    x = back_substitution(U, y)
    return x, L, U


# -----------------------------
# SPD check
# -----------------------------
def is_positive_definite(A):
    """
    Practical check: if Cholesky factorization succeeds, A is positive definite.
    """
    try:
        _ = cholesky_factor(A)
        return True
    except ValueError:
        return False


# -----------------------------
# Pretty printing
# -----------------------------
def print_matrix(M, name, decimals=4):
    print(f"{name} =")
    for row in M:
        print("  [" + "  ".join(f"{v: .{decimals}f}" for v in row) + "]")
    print()


def print_vector(v, name="x", decimals=6):
    print(f"{name} =")
    for i, val in enumerate(v, start=1):
        print(f"  x{i} = {val:.{decimals}f}")
    print()


# -----------------------------
# Solve-and-report wrapper
# -----------------------------
def solve_system(A, b, label):
    print("=" * 78)
    print(label)
    print("=" * 78)

    if not is_square(A):
        print("A is not square. Cannot solve with these methods.\n")
        return

    sym = is_symmetric(A)
    print(f"Symmetric? {'Yes' if sym else 'No'}")

    if sym and is_positive_definite(A):
        print("Positive definite? Yes")
        print("Method used: Cholesky (A = L L^T)\n")
        x, L = solve_cholesky(A, b)
        print_matrix(L, "L (Cholesky factor)", decimals=4)
        print_vector(x, "Solution vector")
    else:
        if sym:
            print("Positive definite? No")
        else:
            print("Positive definite? Not checked (matrix not symmetric)")
        print("Method used: Doolittle LU\n")
        x, L, U = solve_doolittle(A, b)
        print_matrix(L, "L (Doolittle)", decimals=4)
        print_matrix(U, "U (Doolittle)", decimals=4)
        print_vector(x, "Solution vector")


# -----------------------------
# Main: the two assigned problems
# -----------------------------
def main():
    # Problem 1
    # x1 - x2 + 3x3 + 2x4 = 15
    # -x1 + 5x2 - 5x3 - 2x4 = -35
    # 3x1 - 5x2 + 19x3 + 3x4 = 94
    # 2x1 - 2x2 + 3x3 + 21x4 = 1
    A1 = [
        [1.0, -1.0, 3.0, 2.0],
        [-1.0, 5.0, -5.0, -2.0],
        [3.0, -5.0, 19.0, 3.0],
        [2.0, -2.0, 3.0, 21.0],
    ]
    b1 = [15.0, -35.0, 94.0, 1.0]

    # Problem 2
    # 4x1 + 2x2 + 4x3        = 20
    # 2x1 + 2x2 + 3x3 + 2x4 = 36
    # 4x1 + 3x2 + 6x3 + 3x4 = 60
    #       2x2 + 3x3 + 9x4 = 122
    A2 = [
        [4.0, 2.0, 4.0, 0.0],
        [2.0, 2.0, 3.0, 2.0],
        [4.0, 3.0, 6.0, 3.0],
        [0.0, 2.0, 3.0, 9.0],
    ]
    b2 = [20.0, 36.0, 60.0, 122.0]

    solve_system(A1, b1, "Problem 1")
    solve_system(A2, b2, "Problem 2")


if __name__ == "__main__":
    main()
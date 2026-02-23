import math


# -----------------------------
# Composite Simpson's 1/3 Rule
# -----------------------------
def simpson_integral(func, a, b, n, *args):
    """
    Composite Simpson's 1/3 rule.
    n must be even.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if n % 2 != 0:
        n += 1  # force even

    if a == b:
        return 0.0

    sign = 1.0
    if b < a:
        a, b = b, a
        sign = -1.0

    h = (b - a) / n
    s = func(a, *args) + func(b, *args)

    for i in range(1, n):
        x = a + i * h
        if i % 2 == 0:
            s += 2.0 * func(x, *args)
        else:
            s += 4.0 * func(x, *args)

    return sign * (h / 3.0) * s


# -----------------------------
# t-distribution constants / PDF
# -----------------------------
def K_m(m):
    """
    K_m = Gamma((m+1)/2) / (sqrt(m*pi) * Gamma(m/2))
    """
    return math.gamma((m + 1.0) / 2.0) / (math.sqrt(m * math.pi) * math.gamma(m / 2.0))


def t_pdf(u, m):
    """
    t-distribution PDF with m degrees of freedom:
    f(u) = K_m * (1 + u^2/m)^(-(m+1)/2)
    """
    return K_m(m) * (1.0 + (u * u) / m) ** (-(m + 1.0) / 2.0)


# -----------------------------
# t-distribution CDF F(z)
# -----------------------------
def t_cdf_simpson(z, m, n=2000):
    """
    Compute F(z) for t-distribution using symmetry and Simpson integration.

    Since the t-distribution is symmetric:
      F(z) = 0.5 + integral_0^z f(u) du   (for z >= 0)
      F(z) = 0.5 - integral_0^|z| f(u) du (for z < 0)
    """
    if m <= 0:
        raise ValueError("Degrees of freedom m must be > 0")

    if z == 0:
        return 0.5

    if z > 0:
        area = simpson_integral(t_pdf, 0.0, z, n, m)
        return 0.5 + area
    else:
        area = simpson_integral(t_pdf, 0.0, abs(z), n, m)
        return 0.5 - area


# -----------------------------
# Input helpers
# -----------------------------
def get_int(prompt, min_val=None):
    while True:
        try:
            val = int(input(prompt))
            if min_val is not None and val < min_val:
                print(f"Please enter an integer >= {min_val}.")
                continue
            return val
        except ValueError:
            print("Invalid input. Please enter an integer.")


def get_float(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Invalid input. Please enter a number.")


# -----------------------------
# Main program
# -----------------------------
def main():
    print("=" * 68)
    print("HW3B - t-Distribution CDF using Simpson's 1/3 Rule")
    print("Computes F(z) for a given degrees of freedom m")
    print("=" * 68)

    # You can run this repeatedly for m = 7, 11, 15 and different z values
    while True:
        m = get_int("\nEnter degrees of freedom m (positive integer): ", min_val=1)
        z = get_float("Enter z value: ")

        n = get_int("Enter number of Simpson subintervals (even integer, e.g. 2000): ", min_val=2)
        if n % 2 != 0:
            print("Simpson's method requires even n. Incrementing by 1.")
            n += 1

        Fz = t_cdf_simpson(z, m, n)

        print("\n--- Result ---")
        print(f"Degrees of freedom (m): {m}")
        print(f"z value              : {z:.6f}")
        print(f"F(z)                 : {Fz:.8f}")

        # Optional comparison hint
        print("\n(Table A9 comparison note: pick m = 7, 11, 15 and z values from the table.)")

        again = input("\nDo another case? (y/n): ").strip().lower()
        if again != 'y':
            break

    print("\nDone.")


if __name__ == "__main__":
    main()
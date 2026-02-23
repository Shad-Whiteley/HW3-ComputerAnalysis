import math


# -----------------------------
# Normal PDF
# -----------------------------
def normal_pdf(x, mu, sigma):
    coeff = 1.0 / (sigma * math.sqrt(2.0 * math.pi))
    exponent = -0.5 * ((x - mu) / sigma) ** 2
    return coeff * math.exp(exponent)


# -----------------------------
# Simpson's 1/3 Rule
# -----------------------------
def simpson_integral(func, a, b, n, *args):
    """
    Composite Simpson's 1/3 rule.
    n must be even.
    """
    if n % 2 != 0:
        n += 1  # force even

    if a == b:
        return 0.0

    # If bounds reversed, flip sign
    sign = 1.0
    if b < a:
        a, b = b, a
        sign = -1.0

    h = (b - a) / n
    s = func(a, *args) + func(b, *args)

    for i in range(1, n):
        x_i = a + i * h
        if i % 2 == 0:
            s += 2.0 * func(x_i, *args)
        else:
            s += 4.0 * func(x_i, *args)

    return sign * (h / 3.0) * s


# -----------------------------
# Approximate CDF using Simpson integration
# -----------------------------
def normal_cdf_simpson(x, mu, sigma, n=1000):
    """
    Approximate CDF F(x) = P(X < x) by integrating from mu - 5*sigma to x.
    Tails beyond +/-5 sigma are effectively negligible for this assignment.
    """
    lower = mu - 5.0 * sigma
    upper = mu + 5.0 * sigma

    if x <= lower:
        return 0.0
    if x >= upper:
        return 1.0

    return simpson_integral(normal_pdf, lower, x, n, mu, sigma)


# -----------------------------
# Probability calculators
# -----------------------------
def prob_center_symmetric(c, mu, sigma, n=1000):
    """
    P(mu-(c-mu) < X < mu+(c-mu))
    Since mu + (c-mu) = c, lower bound is 2*mu - c, upper bound is c.
    """
    lower = 2.0 * mu - c
    upper = c
    return normal_cdf_simpson(upper, mu, sigma, n) - normal_cdf_simpson(lower, mu, sigma, n)


def prob_outside_symmetric(c, mu, sigma, n=1000):
    """
    P(X < mu-(c-mu) or X > mu+(c-mu))
    = 1 - center probability
    """
    return 1.0 - prob_center_symmetric(c, mu, sigma, n)


def prob_left_tail(c, mu, sigma, n=1000):
    """P(X < c)"""
    return normal_cdf_simpson(c, mu, sigma, n)


def prob_right_tail(c, mu, sigma, n=1000):
    """P(X > c)"""
    return 1.0 - normal_cdf_simpson(c, mu, sigma, n)


# -----------------------------
# Secant Method
# -----------------------------
def secant_method(f, x0, x1, tol=1e-6, max_iter=100):
    """
    Solve f(x)=0 using the secant method.
    Returns (root, iterations, converged)
    """
    f0 = f(x0)
    f1 = f(x1)

    for it in range(1, max_iter + 1):
        denom = (f1 - f0)
        if abs(denom) < 1e-14:
            return x1, it, False

        x2 = x1 - f1 * (x1 - x0) / denom
        f2 = f(x2)

        if abs(x2 - x1) < tol or abs(f2) < tol:
            return x2, it, True

        x0, x1 = x1, x2
        f0, f1 = f1, f2

    return x1, max_iter, False


# -----------------------------
# Utility / validation
# -----------------------------
def get_float(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Invalid input. Please enter a number.")


def get_int(prompt, valid_options=None):
    while True:
        try:
            val = int(input(prompt))
            if valid_options is not None and val not in valid_options:
                print(f"Please enter one of {valid_options}.")
                continue
            return val
        except ValueError:
            print("Invalid input. Please enter an integer.")


def choose_probability_function(event_type):
    """
    Returns (function, description)
    event_type:
      1 = symmetric center
      2 = symmetric outside
      3 = left-tail
      4 = right-tail
    """
    if event_type == 1:
        return prob_center_symmetric, "P(mu-(c-mu) < X < mu+(c-mu))"
    elif event_type == 2:
        return prob_outside_symmetric, "P(X < mu-(c-mu) or X > mu+(c-mu))"
    elif event_type == 3:
        return prob_left_tail, "P(X < c)"
    elif event_type == 4:
        return prob_right_tail, "P(X > c)"
    else:
        raise ValueError("Invalid event_type")


def initial_secant_guesses(event_type, mu, sigma, target_p):
    """
    Reasonable default guesses for c based on event type.
    """
    # Broad defaults
    if event_type == 1:  # center probability
        # As c increases above mu, center probability increases from 0 toward 1.
        return mu + 0.5 * sigma, mu + 2.0 * sigma
    elif event_type == 2:  # outside probability
        # Outside probability decreases as c increases above mu.
        return mu + 0.5 * sigma, mu + 2.0 * sigma
    elif event_type == 3:  # left-tail
        # P(X < c) increases with c
        if target_p < 0.5:
            return mu - 2.0 * sigma, mu - 0.5 * sigma
        else:
            return mu + 0.5 * sigma, mu + 2.0 * sigma
    elif event_type == 4:  # right-tail
        # P(X > c) decreases with c
        if target_p < 0.5:
            return mu + 0.5 * sigma, mu + 2.0 * sigma
        else:
            return mu - 2.0 * sigma, mu - 0.5 * sigma
    else:
        return mu - sigma, mu + sigma


# -----------------------------
# Main program
# -----------------------------
def main():
    print("=" * 70)
    print("HW3A - Normal Probabilities using Simpson's 1/3 + Secant Method")
    print("=" * 70)

    mu = get_float("Enter mean (mu): ")
    sigma = get_float("Enter standard deviation (sigma > 0): ")
    while sigma <= 0:
        print("Sigma must be > 0.")
        sigma = get_float("Enter standard deviation (sigma > 0): ")

    n = get_int("Enter number of Simpson subintervals (even integer, e.g. 1000): ")
    if n <= 0:
        n = 1000
    if n % 2 != 0:
        print("Simpson's method requires an even n. Incrementing by 1.")
        n += 1

    print("\nChoose event type:")
    print("  1) Symmetric CENTER probability: P(mu-(c-mu) < X < mu+(c-mu))")
    print("  2) Symmetric OUTSIDE probability: P(X < mu-(c-mu) or X > mu+(c-mu))")
    print("  3) Left-tail probability:        P(X < c)")
    print("  4) Right-tail probability:       P(X > c)")
    event_type = get_int("Enter choice (1-4): ", valid_options={1, 2, 3, 4})

    prob_func, description = choose_probability_function(event_type)

    print("\nChoose mode:")
    print("  1) Specify c and compute probability P")
    print("  2) Specify probability P and solve for c using Secant Method")
    mode = get_int("Enter choice (1-2): ", valid_options={1, 2})

    if mode == 1:
        c = get_float("\nEnter c: ")
        p = prob_func(c, mu, sigma, n)

        print("\n--- Result ---")
        print(f"Event: {description}")
        print(f"mu = {mu:.6f}, sigma = {sigma:.6f}, c = {c:.6f}")
        print(f"Probability = {p:.8f}")

    else:
        target_p = get_float("\nEnter target probability P (0 <= P <= 1): ")
        while not (0.0 <= target_p <= 1.0):
            print("Probability must be between 0 and 1.")
            target_p = get_float("Enter target probability P (0 <= P <= 1): ")

        # Quick feasibility notes for symmetric center/outside if c < mu interpretation matters
        # We allow secant to solve generally, but most assignments expect c >= mu for symmetric cases.
        if event_type == 1 and target_p < 0.0:
            print("Invalid target for center probability.")
            return
        if event_type == 2 and target_p < 0.0:
            print("Invalid target for outside probability.")
            return

        def root_function(c):
            return prob_func(c, mu, sigma, n) - target_p

        # Default secant guesses
        x0, x1 = initial_secant_guesses(event_type, mu, sigma, target_p)

        print(f"\nDefault secant initial guesses: x0 = {x0:.6f}, x1 = {x1:.6f}")
        use_defaults = input("Use default guesses? (y/n): ").strip().lower()

        if use_defaults == 'n':
            x0 = get_float("Enter x0: ")
            x1 = get_float("Enter x1: ")

        tol = get_float("Enter tolerance (e.g. 1e-6): ")
        if tol <= 0:
            tol = 1e-6

        max_iter = get_int("Enter max iterations (e.g. 100): ")
        if max_iter <= 0:
            max_iter = 100

        c_root, iterations, converged = secant_method(root_function, x0, x1, tol=tol, max_iter=max_iter)

        p_check = prob_func(c_root, mu, sigma, n)

        print("\n--- Result ---")
        print(f"Event: {description}")
        print(f"Target probability = {target_p:.8f}")
        print(f"Computed c         = {c_root:.8f}")
        print(f"Check probability  = {p_check:.8f}")
        print(f"Absolute error     = {abs(p_check - target_p):.8e}")
        print(f"Iterations         = {iterations}")
        print(f"Converged?         = {converged}")

        if event_type in (1, 2):
            lower = 2.0 * mu - c_root
            upper = c_root
            print(f"Symmetric bounds: lower = {lower:.8f}, upper = {upper:.8f}")

    print("\nDone.")


if __name__ == "__main__":
    main()

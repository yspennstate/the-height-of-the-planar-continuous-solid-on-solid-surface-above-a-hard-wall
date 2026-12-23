"""Rational bounds for the planar height coefficient h_2 = 1/2 + r_*/pi.

Lower bound.  r_* >= 1/(2 p(0)), where p(0) is the density at zero of the
height difference across one bond of the solid-on-solid field (bond energy
|difference|) on a rectangle of free sites whose outer neighbours are held at
height zero.  p(0) = Z(contracted graph) / Z(graph), and the partition
functions are computed exactly:

    cone(S) = integral of exp(-energy) over heights that are positive on S and
              zero elsewhere = (sum_{i in S} cone(S - i)) / cut(S),
    Z       = sum_S cone(S) cone(complement of S).

Here cut(S) is the number of bonds between S and the rest (parallel bonds are
counted separately).  With L a common multiple of the cut values, the numbers
L^|S| cone(S) are integers.

Upper bound.  r_* <= 1/E[1/(Y+2)] - 3/2 for Y chi-squared with one degree of
freedom, and E[1/(Y+2)] = e (sqrt(pi)/2 - integral_0^1 exp(-t^2) dt).

Only the Python standard library is used.  Run: python certify_bounds.py
"""
from fractions import Fraction
from math import factorial, isqrt, lcm


def rectangle(rows, cols):
    """Free sites 0..n-1, ground n; list of bonds (parallel bonds repeated)."""
    n = rows * cols

    def name(a, b):
        return a * cols + b if 0 <= a < rows and 0 <= b < cols else n

    bonds = []
    for a in range(rows):
        for b in range(cols):
            bonds.append((name(a, b), name(a + 1, b)))
            bonds.append((name(a, b), name(a, b + 1)))
            if a == 0:
                bonds.append((name(a, b), n))
            if b == 0:
                bonds.append((name(a, b), n))
    return n, bonds


def identify(n, bonds, u, v):
    """Contract the free sites u < v; bonds joining them become loops and drop."""
    def new(i):
        return u if i == v else (i - 1 if i > v else i)
    return n - 1, [(new(i), new(j)) for i, j in bonds if new(i) != new(j)]


def cut_sizes(n, bonds):
    degree = [0] * n
    weight = [[0] * n for _ in range(n)]
    for i, j in bonds:
        for x, y in ((i, j), (j, i)):
            if x < n:
                degree[x] += 1
                if y < n:
                    weight[x][y] += 1
    neighbours = [[(1 << y, w) for y, w in enumerate(row) if w] for row in weight]
    cut = [0] * (1 << n)
    for s in range(1, 1 << n):
        x = s.bit_length() - 1
        rest = s ^ (1 << x)
        cut[s] = cut[rest] + degree[x] - 2 * sum(w for m, w in neighbours[x] if rest & m)
    return cut


def partition_function(n, bonds):
    cut = cut_sizes(n, bonds)
    common = lcm(*set(cut[1:]))
    factor = {c: common // c for c in set(cut[1:])}
    cone = [0] * (1 << n)
    cone[0] = 1
    for s in range(1, 1 << n):
        total, rest = 0, s
        while rest:
            low = rest & -rest
            rest ^= low
            total += cone[s ^ low]
        cone[s] = total * factor[cut[s]]
    full = (1 << n) - 1
    twice = 2 * sum(cone[s] * cone[full ^ s] for s in range(1 << (n - 1)))
    return Fraction(twice, common ** n)


def zero_density(rows, cols):
    """Density at zero across the central bond joining rows rows/2-1 and rows/2."""
    n, bonds = rectangle(rows, cols)
    u = (rows // 2 - 1) * cols + cols // 2
    v = u + cols
    return partition_function(*identify(n, bonds, u, v)) / partition_function(n, bonds)


def arctan_inverse(q, terms=40):
    partial = sum(Fraction((-1) ** k, (2 * k + 1) * q ** (2 * k + 1)) for k in range(terms))
    following = partial + Fraction((-1) ** terms, (2 * terms + 1) * q ** (2 * terms + 1))
    return min(partial, following), max(partial, following)


def pi_bounds():
    """Machin's formula pi = 16 arctan(1/5) - 4 arctan(1/239)."""
    a, b = arctan_inverse(5)
    c, d = arctan_inverse(239)
    return 16 * a - 4 * d, 16 * b - 4 * c


def sqrt_bounds(x_low, x_high, digits=40):
    scale = 10 ** digits
    low = isqrt(x_low.numerator * scale ** 2 // x_low.denominator)
    high = isqrt(x_high.numerator * scale ** 2 // x_high.denominator) + 1
    return Fraction(low, scale), Fraction(high, scale)


def resistance_upper_bound(pi_low, pi_high):
    root_low, root_high = sqrt_bounds(pi_low, pi_high)
    e_low = sum(Fraction(1, factorial(k)) for k in range(40))
    # integral_0^1 exp(-t^2) dt: alternating series with decreasing terms;
    # the partial sum with an odd number of terms is an upper bound.
    integral_high = sum(Fraction((-1) ** k, factorial(k) * (2 * k + 1)) for k in range(41))
    mean_low = e_low * (root_low / 2 - integral_high)
    assert mean_low > 0
    return 1 / mean_low - Fraction(3, 2)


def round_down(x, digits):
    return (x.numerator * 10 ** digits // x.denominator, digits)


def show(pair):
    value, digits = pair
    text = str(value).rjust(digits + 1, "0")
    return text[:-digits] + "." + text[-digits:]


def main():
    pi_low, pi_high = pi_bounds()
    half = Fraction(1, 2)
    r_high = resistance_upper_bound(pi_low, pi_high)
    value, digits = round_down(r_high, 10)
    print("upper bound for r_*           :", show((value + 1, digits)))
    r_low = Fraction(0)
    for rows, cols in ((2, 2), (2, 3), (3, 3), (4, 4), (4, 5)):
        density = zero_density(rows, cols)
        r_low = max(r_low, 1 / (2 * density))
        print(f"{rows} x {cols} free sites, p(0) = {float(density):.12f}, "
              f"1/(2p(0)) = {float(1 / (2 * density)):.12f}")
    print("last p(0) as a fraction       :", density)
    print("lower bound for r_*           :", show(round_down(r_low, 10)))
    print("lower bound for h_2           :", show(round_down(half + r_low / pi_high, 8)))
    value, digits = round_down(half + r_high / pi_low, 8)
    print("upper bound for h_2           :", show((value + 1, digits)))


if __name__ == "__main__":
    main()

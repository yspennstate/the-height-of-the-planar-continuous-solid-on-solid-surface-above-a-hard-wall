"""Monte Carlo estimate of r_* on periodic squares (not a certified number).

The field on an L x L torus with one site fixed at zero and the bond
resistances r are sampled alternately: given r the heights are Gaussian with
conductances 1/r and are drawn exactly by a linear solve; given the heights the
conductances 1/r are independent inverse Gaussian variables with mean 1/|bond
difference| and shape 1.  For each sampled r the periodic effective conductivity
matrix is computed, and half the trace of its inverse is averaged.

Run: python estimate_stiffness.py   (needs numpy)
"""
import numpy as np


def run(side, sweeps, burn, rng):
    n = side * side
    x, y = np.divmod(np.arange(n), side)
    tail = np.concatenate([np.arange(n), np.arange(n)])
    head = np.concatenate([((x + 1) % side) * side + y, x * side + (y + 1) % side])
    first = np.concatenate([np.ones(n), np.zeros(n)])
    drift = np.stack([first, 1 - first], axis=1)
    heights = np.zeros(n)
    values = []
    for step in range(sweeps):
        gap = np.maximum(np.abs(heights[head] - heights[tail]), 1e-12)
        a = rng.wald(1 / gap, 1.0) if step else 1 / rng.exponential(2.0, 2 * n)
        lap = np.zeros((n, n))
        np.add.at(lap, (tail, tail), a)
        np.add.at(lap, (head, head), a)
        np.add.at(lap, (tail, head), -a)
        np.add.at(lap, (head, tail), -a)
        noise = np.sqrt(a) * rng.standard_normal(2 * n)
        rhs = np.zeros((n, 3))
        flux = np.column_stack([noise, -a[:, None] * drift])
        np.add.at(rhs, head, flux)
        np.add.at(rhs, tail, -flux)
        solution = np.zeros((n, 3))
        solution[1:] = np.linalg.solve(lap[1:, 1:], rhs[1:])
        heights = solution[:, 0]
        if step >= burn:
            field = drift + solution[head, 1:] - solution[tail, 1:]
            conductivity = (field * a[:, None]).T @ field / n
            values.append(np.trace(np.linalg.inv(conductivity)) / 2)
    values = np.array(values)
    blocks = values[: len(values) // 20 * 20].reshape(20, -1).mean(axis=1)
    return values.mean(), blocks.std(ddof=1) / np.sqrt(20)


def main():
    rng = np.random.default_rng(20261222)
    for side, sweeps in ((8, 4100), (16, 2100), (24, 900)):
        mean, error = run(side, sweeps, 100, rng)
        print(f"side {side:3d}: r = {mean:.4f} +- {error:.4f},  "
              f"1/2 + r/pi = {0.5 + mean / np.pi:.4f} +- {error / np.pi:.4f}", flush=True)


if __name__ == "__main__":
    main()

# The height of the planar continuous solid-on-solid surface above a hard wall

Zenodo: [doi:10.5281/zenodo.25569181](https://doi.org/10.5281/zenodo.25569181) (all versions).

Yitzchak Shmalo

The continuous solid-on-solid model on Z^2 has real heights and bond energy beta |phi_x - phi_y|. Take zero
boundary values outside a box, and condition the surface to be nonnegative on a square of side of order N that
stays at a distance of order N from the boundary of the box.

The paper shows that at every site of this wall beta phi_x / log N converges in L^1 to

    h_2 = 1/2 + 1/(pi a_*),

where a_* is the homogenized conductivity of the random conductances in the Gaussian mixture representation of the
model. This proves a formula conjectured in an earlier paper of the author
(https://doi.org/10.5281/zenodo.25024760).

- Beta times the maximum of the free surface over a square of side n, divided by log n, has the same limit.
- 0.68791 <= h_2 <= 0.86255.
- The variance, the exponential moments and the tail of the height at one site are found to leading order.

The second order of the height and of the maximum is open.

## Contents

- `paper.tex`, `paper.pdf`: the paper.
- `code/certify_bounds.py`: the numerical bounds of Theorem 2 in rational arithmetic (Table 1 and equation (30)).
  It uses only the Python standard library. Its output is in
  `code/certify_bounds_output.txt`.
- `code/estimate_stiffness.py`: the simulation of Remark 20, which is not used in any proof. It needs numpy. Its
  output is in `code/estimate_stiffness_output.txt`.

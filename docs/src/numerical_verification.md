# Numerical Verification

This page documents the *order-of-accuracy contract* of the DG discretisation: which
convergence rates the test suite measures, how they are measured, and which lower bounds
are enforced as hard assertions. Nothing here is a one-off snapshot — every number is
re-measured by `test/test_convergence.jl` and `test/test_basis_degree.jl` on each run, so a
regression that costs an order of accuracy fails CI.

## 1. Error norm

All errors are discrete $L^2$ norms over the element:

$$
\|e\|^2 = \sum_{K} \sum_{i,j,k} w_i w_j w_k \, J_K \, \left|u_h(\xi_{ijk}) - u(\xi_{ijk})\right|^2 ,
$$

with the GLL quadrature weights $w$ and the element Jacobian $J_K = \Delta x / 2$ (per
dimension). Errors are only compared across grids of the same polynomial degree.

## 2. Measurement protocol

1. Three refinement levels per case, $h \to h/2$.
2. Least-squares fit of $\log \|e\|$ against $\log h$; the slope is the *observed* order.
3. The assertion is on the observed order, not on a single error tolerance, so a scheme
   that is "accurate but low order" cannot pass.
4. Convergence runs use `Float64` only — round-off at `Float32` would pollute the slopes at
   the finest level.

## 3. Enforced rates

With $P$ nodes the polynomial degree is $p = P - 1$, and $P \in \{3,4,5\}$ is exercised.

| Case | Operator | Enforced observed order | File |
| :--- | :--- | :--- | :--- |
| 1D DG first derivative | `D` / `D_weak` | $\ge p - 0.2$ | `test_convergence.jl` |
| 2D DG x-derivative | tensor-product `D` | $\ge p - 0.2$ | `test_convergence.jl` |
| 1D Poisson | SBP-SAT with nodal antiderivative | $\ge p + 1.5$ | `test_convergence.jl` |
| 2D Poisson | tensor-product SBP-SAT | $\ge p - 0.2$ | `test_convergence.jl` |
| 3D DG x-derivative | `spatial_derivative_gll_3d_x!` | $\ge p - 0.2$ | `test_convergence.jl` |
| 3D3V Vlasov RHS | manufactured free streaming, full operator | $\ge p - 0.2$ | `test_convergence.jl` |

The 1D Poisson solver superconverges to $p + 2$ because the nodal antiderivative integrates
the GLL polynomial exactly; the $p + 1.5$ bound leaves a margin for the boundary-closure
terms while still rejecting an implementation that loses the superconvergence.

## 4. Why the bounds are $p - 0.2$ and not $p$

On three levels the fitted slope inherits a small bias from the pre-asymptotic range and
from the O(1) constant in the error expansion. Empirically the measured slopes sit within
$0.05$ of the nominal order once $p \ge 2$; the $0.2$ margin absorbs that bias without
weakening the test — a scheme that drops one full order still fails by a wide margin.

## 5. Degree-parameterised basis checks

`test/test_basis_degree.jl` verifies, for $P = 2,\dots,6$ and both `Float32`/`Float64`:

- the summation-by-parts identity $D^\top W + W D = b b^\top$,
- exact differentiation of monomials up to degree $P-1$,
- `GLLBasis4` is a zero-cost alias of `GLLBasis{4}` (identical fields, identical results),
- the Poisson operator's eigenvalue residuals against the analytic spectrum,
- `gll_basis(P)` / `gll_basis(Val(P))` agree with `FastGaussQuadrature.gausslobatto`.

## 6. What is *not* yet under an order gate

- The cross-species Coulomb operator is verified by conservation and $H$-theorem tests
  rather than by a convergence rate (its stiffness makes the three-level protocol
  expensive); see `docs/src/mathematical_formulation.md` §7.
- 3D3V Vlasov/moment kernels are still four-node, so $p$-refinement is only asserted in
  1D/2D. The kernel families for $P \ne 4$ exist for 1D/2D; see the implementation status
  table in `plans/PHASE11_PLAN.md`.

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
- IMEX and CFL-alleviation steppers are degree-parameterised but have no spatial
  order-of-accuracy gate; they are checked by smoke tests and $P=4$ fingerprints
  (`test_imex_degree.jl`, `test_cfl_degree.jl`). Their temporal order is gated (§9, and the
  pure LTS step in `test_stepper_integrity.jl`).
- Every hybrid step is gated at temporal order $\ge 1.8$ (§9), including the CGL electron
  pressures.
- Multi-species moment and step entry points (`compute_multispecies_moments_*!`,
  `step_multispecies_*!` in `src/physics/MultiSpecies.jl`) are parametric in `P` and verified at
  `P = 2, 3, 4, 5`, though they have no separate $p$-refinement gate.
- The current degree ceiling is $P \le 5$; see [Support Matrix](support_matrix.md) §1.

## 7. Reference fingerprints

Gates that measure an order of accuracy are slow and statistical; a refactor that changes a sum by
$10^{-14}$ would not fail them. `test/reference_fingerprints.jl` covers that gap.

It pins a small set of summed quantities — `P = 4`, 1D/2D/3D, two steps each — and asserts them at
`rtol = 1e-14`:

| Dimension | Quantities pinned |
| :--- | :--- |
| 1D3V | `sum(f)`, `sum(n)`, `sum(ux)`, `sum(Ey)` |
| 2D3V | `sum(f)`, `sum(n)`, `sum(Bz)` |
| 3D3V | `sum(f)`, `sum(n)`, `sum(uz)` |

This is the check that caught every conversion trap in Phase 11 — a `1:4` that became `1:P` in the
wrong place, a `0.25` that had to become `1/P`, a VTK stride that silently changed. A bitwise change
here means a numerical result changed, and it must be justified in the commit, not adjusted in the
file.

**Updating the fingerprints is a deliberate act.** If a change legitimately alters a result:

1. reproduce the change on a physical test (Alfvén wave, gyration, GEM) and show the new result is
   the correct one;
2. update the constant in `test/reference_fingerprints.jl` with the old and new value in a comment;
3. note the change in the phase plan's implementation status.

Never regenerate the file to "make CI green".

## 8. Reproducing every number

Every measured quantity in this documentation is produced by one of the scripts below. If you cannot
find a number's source in this table, treat it as unverified.

| Measurement | Where it is published | Source |
| :--- | :--- | :--- |
| Observed convergence orders | this page §3 | `test/test_convergence.jl` |
| Basis SBP identity, monomial exactness, Poisson spectrum | this page §5 | `test/test_basis_degree.jl` |
| Refactor fingerprints (`P = 4`) | this page §7 | `test/reference_fingerprints.jl` |
| Bytes per `step!`, grid independence | `performance.md` §5, §5.1 | `test/test_alloc_scaling.jl` |
| 3D3V throughput, allocation by group | `performance.md` §5 | `benchmark/benchmarks.jl` |
| Rank timing, halo share, overlap gain | `performance.md` §5.2 | `benchmark/mpi_scaling.jl` |
| Exchange latency vs overlap window | `performance.md` §5.2 | `benchmark/mpi_halo_latency.jl` |
| Pack/unpack/MPI split of the exchange | `performance.md` §5.2 | `benchmark/mpi_pack_split.jl` |
| Mirror-force error under refinement | `electron_and_collisions.md` §1 | `examples/demo_electron_cgl.jl`, `test/test_electron_closure.jl` |
| Coulomb conservation, $H$-theorem, equipartition | `electron_and_collisions.md` §2 | `test/test_coulomb_collisions.jl` |
| Temperature relaxation trace | `electron_and_collisions.md` §2 | `examples/demo_coulomb_relaxation.jl` |
| Degree cost and conservation sweep | `degree_and_basis.md` §6 | `examples/demo_degree.jl` |
| GCL residual at `P = 3,4,5` | `curvilinear_imex.md` §1.4 | `test/test_curvilinear_degree.jl` |
| IMEX super-CFL stability | `curvilinear_imex.md` §2.3 | `test/test_imex.jl`, `verify_imex_super_cfl_stability_1d` |
| Wall shielding, inflow normalisation | `space_physics_obstacles.md` §3 | `test/test_3d_boundaries.jl` |
| Mass-weighted vs charge-weighted velocity | `multispecies.md` §3 | `examples/demo_multispecies_3d.jl`, `test/test_multispecies_3d.jl` |
| 2-/4-rank agreement and cross-rank conservation | `distributed_mpi.md` §7 | `test/test_mpi_ghost.jl` |
| Temporal order of the hybrid steppers | this page §9 | `test/test_temporal_convergence.jl` |
| RK2 vs RK3 stability limit, cost per step, time to solution | `performance.md` §2 | `benchmark/stepper_cost.jl` |
| Native CPU vs KernelAbstractions kernel timings | `performance.md` §6 | `benchmark/cpu_kernels.jl`, `test/test_cpu_kernels.jl` |
| CUDA device vs CPU agreement and stage timings | `performance.md` §7 | `benchmark/gpu_kernels.jl` |
| LTS shell consistency, mixed-shell order, mass difference | `cfl_alleviation.md` §1 | `test/test_stepper_integrity.jl` |
| Fixed-neutral BGK ETD2RK, quasineutral MMS & FB dispersion | `electron_and_collisions.md` §1–§2 | `test/test_farley_buneman.jl` |

`docs/check_tables.jl` enforces that every path in the `Source` column exists and that every script
under `benchmark/` is listed here, so a new measurement cannot be published without a source.

### 8.1 Figures are committed, and their provenance is checked

The PNGs under `docs/src/assets/figures/` are **committed to git** and are **not** regenerated by a
documentation build or by a pull-request job: re-running eleven demos plus five capability figures to
build a page is minutes of simulation for a page that only displays the result.

Instead, `docs/figures.toml` records for every figure

| Field | Meaning |
| :--- | :--- |
| `sources` | the files that determine the picture (the demo script, `docs/plotting.jl`, the generator) |
| `source_shas` | SHA-256 of each of those files at generation time |
| `sources_hash` | combined hash, so one comparison catches any change |
| `png_sha` | SHA-256 of the committed PNG itself |
| `params` | the literal call that produced it, e.g. `run_bow_shock(n_steps = 10, vtk_interval = 10)` |

`docs/check_figures.jl` (part of `test/test_docs.jl` and of the docs CI job) verifies four things in
milliseconds:

1. every PNG in the directory has a manifest entry (no orphan pictures);
2. every declared PNG exists and its hash matches (no hand-edited or truncated image);
3. every declared source file still has the hash it had when the figure was drawn — otherwise the
   figure is **stale** and the check names the file that changed;
4. `test/reference_fingerprints.jl` is unchanged. That file is the package's own declaration that
   the numerical results at `P = 4` did not move, so it is the right trigger for "the pictures may
   now be wrong".

Regenerate deliberately, from the repository root:

```bash
julia --project=docs docs/generate_figures.jl             # the 11 demo/benchmark figures
julia --project=docs docs/generate_capability_figures.jl  # the 5 capability figures
```

Both scripts update `docs/figures.toml` in place, so commit the PNGs **and** the manifest together.
The two scripts take about 3.5 minutes and about 25 seconds respectively on a laptop; the demo suite
also runs weekly in CI (`examples-smoke` job) so that a rename cannot silently break a script that
only CI exercises.

This is the compromise the phase settles on: **the demos are not run per pull request, but no figure
can drift from the code without failing a hash check.**

## 9. Temporal order of the coupled hybrid steppers

`test/test_temporal_convergence.jl` refines `dt` at fixed spatial resolution. The levels are
`dt = 0.02, 0.01, 0.005` against a reference at `0.00125`, on a smooth drifting Maxwellian with a
transverse field perturbation in a periodic box of length $2\pi$, limiter off. It gates the observed
order at $\ge 1.8$ for both `f` and `By`.

| Stepper | order `f` | order `By` |
| :--- | :---: | :---: |
| 1D `:ssprk3` | 2.06, 2.09 | 2.08, 2.10 |
| 1D `:lowstorage_rk2` | 2.03, 2.08 | 2.09, 2.10 |
| 2D `:ssprk3` | 2.01, 2.07 | 2.01, 2.07 |
| 2D `:lowstorage_rk2` | 2.00, 2.07 | 2.02, 2.07 |
| 3D `:ssprk3` | 2.02, 2.07 | 2.01, 2.07 |
| 3D `:lowstorage_rk2` | 2.06, 2.09 | 2.03, 2.08 |

| 1D multi-species (H⁺ + He²⁺) | 2.03, 2.08 (H⁺); 2.03, 2.07 (He²⁺) | 2.09, 2.11 |
| 2D multi-species (H⁺ + He²⁺) | 1.98, 2.06 (H⁺); 2.03, 2.08 (He²⁺) | 2.00, 2.06 |
| 3D multi-species (H⁺ + He²⁺) | 2.05, 2.09 (H⁺); 2.04, 2.08 (He²⁺) | 2.02, 2.07 |
| 1D IMEX ARS(2,2,2) hybrid | 2.02, 2.07 | 2.09, 2.10 |
| 2D IMEX ARS(2,2,2) hybrid | 2.03, 2.07 | 2.02, 2.07 |
| 1D LTS hybrid (core + tail) | 2.07, 2.10 | 2.08, 2.10 |
| 2D LTS hybrid (core + tail) | 2.06, 2.09 | 2.01, 2.07 |
| 1D `:ssprk3`, CGL closure | 2.06, 2.09 | 2.04, 2.08 (`Pe_par`, `Pe_perp`: 2.01, 2.07) |
| 2D `:ssprk3`, CGL closure | 2.02, 2.07 | 2.02, 2.07 (`Pe_par`, `Pe_perp`: 2.02, 2.07) |
| 2D `:lowstorage_rk2`, CGL closure | 2.01, 2.06 | 2.02, 2.07 (`Pe_par`, `Pe_perp`: 2.01–2.02, 2.07) |
| 3D `:ssprk3`, CGL closure | 2.05, 2.00 | 2.02, 2.07 (`Pe_par`, `Pe_perp`: 2.02, 2.07) |
| 1D `:quasineutral`, BGK ETD2RK | 2.09 | 2.13 (`Ex`; `test/test_farley_buneman.jl`, `dt ∈ {0.01,0.005,0.0025}`) |
| 2D `:quasineutral`, BGK ETD2RK | 2.10 | 2.12 (`Ex`; `test/test_farley_buneman.jl`) |
| 3D `:quasineutral`, BGK ETD2RK | 2.09 | 2.12 (`Ex`; `test/test_farley_buneman.jl`) |
| 1D `:ssprk3`, BGK ETD2RK + `nu_en` | 2.07 | 2.07 (`Ex`; `test/test_farley_buneman.jl`) |
| 2D `:ssprk3`, BGK ETD2RK + `nu_en` | 2.07 | 2.07 (`Ex`; `test/test_farley_buneman.jl`) |
| 3D `:ssprk3`, BGK ETD2RK + `nu_en` | 2.07 | 2.07 (`Ex`; `test/test_farley_buneman.jl`) |

The multi-species and IMEX rows run with `use_limiter = false`, like the single-species ones (the LTS steps have no limiter). The IMEX and LTS rows use `Nv = 3`, so that `r_core = 1.5` gives both shells. On this
deliberately coarse velocity grid, the Zhang–Shu limiter clips slightly negative tail values,
which lowers the measured order to about 1.

The Vlasov stages are SSP-RK3 or SSP-RK2, but the coupled step is **second order** for both, because
of the Strang composition ([Mathematical Formulation](mathematical_formulation.md) §5.1). The
interleaved coupling used before Phase 14 measured 1.0–1.25 on the same test.

`test/test_stepper_integrity.jl` also requires the workspace and allocating paths of every hybrid
stepper to agree **bitwise** on a non-uniform state, and the fused stage update to equal the unfused
`rhs` path. The reference fingerprints of §7 use a uniform state, on which neither property can fail.


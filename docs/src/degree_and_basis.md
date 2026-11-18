# Degree and Basis

`LingXiaoDG.jl` discretises every element with nodal Gauss-Lobatto-Legendre (GLL) tensor-product
elements. The number of nodes per dimension, `P`, is a **compile-time parameter** — not a runtime
option — so changing it changes what the compiler emits, not what a loop does.

This page covers the contract, how to select `P`, where it reaches, and what it costs. The
mathematical definition of the basis is in
[Mathematical Formulation](mathematical_formulation.md) §1; the verification gates are in
[Numerical Verification](numerical_verification.md) §5.

## 1. The contract

| Quantity | Value |
| :--- | :--- |
| Nodes per dimension | `P` |
| Polynomial degree | `p = P - 1` |
| Supported range | `P ∈ {2, 3, 4, 5}` |
| Default | `P = 4` (`p = 3`) |
| Precompiled | `P ∈ {3, 4}`; `P = 5` is instantiated on first use |
| `P = 6` | **Not supported** — deliberately out of scope |

`P = 5` is instantiated on demand, which costs a one-off compile (~seconds, not minutes); `P ∈ {3,4}`
are in the precompile workload so they have no first-call penalty. The single source of truth for
this table, including which *layer* supports which degree, is the
[Support Matrix](support_matrix.md) §1.

## 2. Constructing a basis

Two constructors, one in each direction:

```julia
using LingXiaoDG

b_p   = gll_basis(3)              # degree in  -> p = 3, so P = 4 nodes
b_P   = gll_basis(Val(5))         # nodes in   -> P = 5 nodes, p = 4
b_f32 = gll_basis(Val(4), Float32)

length(b_p.ξ)                     # 4
length(b_P.ξ)                     # 5
b_p.ξ                             # SVector{4}: (-1.0, -0.577…, 0.577…, 1.0)
b_p.w                             # quadrature weights, sum ≈ 2
```

The struct carries everything the discretisation needs — nodes, weights, the strong and weak
differentiation operators, and the nodal antiderivative used by the 1D Poisson solver:

```julia
b_p.D          # strong first-derivative matrix, D[i, j] = ℓ'_j(ξ_i)
b_p.D_weak     # -M⁻¹ Dᵀ M
b_p.M_int      # M_int[α, β] = ∫_{-1}^{ξ_α} ℓ_β ds   (exact 1D Poisson)
```

`GLLBasis4{FT}` is a zero-cost alias for `GLLBasis{4, FT}`, kept so that pre-parameterisation call
sites keep working:

```julia
GLLBasis4{Float64} === GLLBasis{4, Float64}   # true, same type
```

> [!WARNING]
> `gll_basis4()` predates the parameterisation and defaults to `Float32`, unlike
> `gll_basis(Val(P))`, which defaults to `Float64`. Prefer `gll_basis(Val(4))` in new code and pass
> `FT` explicitly when it matters.

## 3. Running at a different degree

`P` is accepted by the grid constructors and by `Simulation`; everything downstream reads it from
the basis.

```julia
# Low-level: build the grid yourself
grid = create_dense_grid_2d3v(
    CPU();
    Nx = 8, Ny = 8, Nv = (4, 4, 4),
    x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
    P = 5
)

# High-level: one keyword on the simulation
sim = Simulation(
    CPU();
    dim = 1, Nx = 16, Nv = 4,
    x_bounds = (0.0, 1.0),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
    P = 3
)
size(sim.pool.f, 1) == 3        # first axis is the spatial node axis
length(sim.basis.ξ) == 3
```

The CFL estimate follows the basis automatically: `compute_vlasov_dt` derives the degree from
`length(basis.ξ)` and scales the admissible step as `1/(2p+1)`. There is no separate `p` keyword to
keep in sync.

A complete, runnable sweep is in `examples/demo_degree.jl`, which is executed by CI in smoke mode:

```bash
julia --project examples/demo_degree.jl
```

## 4. Where `P` reaches

Nothing downstream is allowed to assume four nodes. The parameter propagates through:

| Layer | Consequence |
| :--- | :--- |
| Kernels (Vlasov, moments, limiter) | Emitted once per `P` by parse-time macros; `@localmem` sizes and launch geometry are literals |
| Grids and phase-space pools | `f`, moments and field arrays are `P`-shaped on every axis |
| Field solvers (Ohm, Faraday–GLM, Poisson) | Generic in `P`; derivative workspaces come from `StepWorkspace` |
| Boundary ghost planes | `f_bc_*` follow the node axis; inflow normalisation is a discrete quadrature over `P` nodes |
| Obstacle masking and field pinning | Iterates `1:length(basis.ξ)` |
| Diagnostics | Spatial averages use `1/P` (was a hard-coded `0.25`) |
| VTK writers | Structured-grid stride is `P + (P-1)(k-2)` (was `4 + 3(k-2)`) |
| Collisions, IMEX, CFL alleviation, curvilinear | Degree-parametric since Phases 11–12 |

At `P = 4` every one of these reproduces the pre-parameterisation result bitwise; that is what
`test/reference_fingerprints.jl` guards.

## 5. Degree-parametric coverage caveats

One honest caveat, visible in the [Support Matrix](support_matrix.md) §1:

- **IMEX and curvilinear** are parametric in `P` (`GLLBasis{P}`), and are exercised at `P = 3, 4, 5`
  only — there is no `P = 2` coverage, and no order-of-accuracy gate for either.

Everything else in §4 is exercised across supported degrees by `test/test_degree_simulation.jl`, and
multi-species entry points (`src/physics/MultiSpecies.jl`) are parametric in `P` and tested at `P = 2, 3, 4, 5`
in `test/test_multispecies_3d.jl`.

## 6. Choosing a degree

![Degree sweep at a fixed grid: spectral accuracy gain, P^4 phase-space cost scaling, and grid-independent host allocation](assets/figures/fig_degree_sweep.png)

*Figure 1: `examples/demo_degree.jl` at `P = 3, 4, 5` on one fixed grid. (a) Spectral derivative accuracy on a fixed 4-element mesh improves by nearly two orders of magnitude from $P = 3$ to $P = 5$, shown alongside the reference-element GLL quadrature nodes $\xi_i \in [-1, 1]$. (b) Wall-clock time per step tracks the $P^4$ 1D3V phase-space DOF count. (c) Host launch allocation per `step!` is grid-independent while mass is conserved to round-off at every degree.*

The cost model is simple and worth internalising:

- The number of nodes per element is `P^d` in a `d`-dimensional phase-space element. For 1D3V that
  is `P^4`, for 2D3V `P^5`, for 3D3V `P^6`. The velocity directions dominate.
- Work per element therefore grows as `P^3` in the velocity block, and the admissible time step
  shrinks as `1/(2p+1)`. Going from `P = 4` to `P = 5` is *not* a 25 % cost increase.
- Accuracy gains are per-degree-of-freedom, not per-element: at fixed element count, higher `P`
  buys a larger `h`-independent error drop (observed order `≈ p` for advection, `≈ p + 2` for the 1D
  Poisson solver — see [Numerical Verification](numerical_verification.md) §3).

Practical guidance:

| Situation | Suggestion |
| :--- | :--- |
| Production runs, first attempt | `P = 4` — the default, precompiled, and the configuration every published number uses |
| Memory-bound 2D3V/3D3V | `P = 3`; the node count drops by `(3/4)^5 ≈ 0.24` in 2D3V |
| Accuracy-bound, smooth solution, few elements | `P = 5`; measure before committing, the velocity work grows as `P^3` |
| Convergence study | Sweep `P` at fixed DOFs; `test/test_convergence.jl` is the reference protocol |

Do not reach for `P = 5` to fix a resolution problem in velocity space — the velocity extents and
element counts are almost always the cheaper lever.

### 6.1 Decoupled 3D3V velocity degree (`Pv`)

In 3D3V, the spatial node count `P` (`Px`) and velocity node count `Pv` can be chosen independently via the `Pv` keyword on `Simulation`, `create_dense_grid_3d3v`, and `create_sparse_grid_3d3v`:

```julia
sim = Simulation(
    CPU();
    dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (6, 6, 6),
    x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0), z_bounds = (-1.0, 1.0),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
    P = 4, Pv = 3, sparse = true, max_blocks = 4096,
    FT = Float32, FTF = Float64, stepper = :lowstorage_rk2
)
size(sim.pool.f) == (3, 3, 3, 4, 4, 4, 4096)   # (Pv, Pv, Pv, Px, Px, Px, max_blocks)
```

- **Why decouple `(Px, Pv)`:** Keeping $P_x = 4$ preserves 4th-order spatial SBP-SAT field derivatives, Ohm's law, and immersed obstacle resolution, while lowering $P_v \in \{2, 3\}$ reduces phase-space memory and velocity work per block by $(4/P_v)^3$ ($2.37\times$ at $P_v = 3$, $8.0\times$ at $P_v = 2$).
- **Quadrature & dissipation trade-off:** $P_v$-node GLL quadrature is exact up to polynomial degree $2 P_v - 3$ (degree 5 at $P_v = 4$, degree 3 at $P_v = 3$, degree 1 at $P_v = 2$). Use $P_v = 4$ for linear Landau/cyclotron resonance benchmarks, $P_v = 3$ for balanced 3D magnetospheric/wake production runs, and $P_v = 2$ for memory-constrained exploratory runs where the thermal spread spans $\ge 2$ velocity blocks ($\Delta v \le v_{\text{th}}$). See [Computational Performance & Benchmarking](performance.md) §3 for the full trade-off and memory scaling tables.

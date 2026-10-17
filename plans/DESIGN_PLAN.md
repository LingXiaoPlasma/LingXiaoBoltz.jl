# Architectural & Implementation Blueprint: GPU-Native Hybrid-Vlasov DG Solver (`VlasovDG.jl`)

## 1. Executive Summary & Design Philosophy

`VlasovDG.jl` is a next-generation continuum hybrid-Vlasov plasma solver (kinetic ions, massless fluid electrons). It targets space plasma physics: bow shocks, foreshock transients, magnetosheath turbulence, and reconnection.

First-generation semi-Lagrangian codes such as Vlasiator suffer from excessive numerical diffusivity, memory-bandwidth bottlenecks, and the complexity of a dual-grid architecture. `VlasovDG.jl` addresses these with four foundational pillars:
1. **Unsplit Nodal Tensor-Product Discontinuous Galerkin (DG-GLL):** Replaces dimensional operator splitting and multi-layer ghost halos with a compact, high-order spectral-element representation ($p=3$, $4^4 = 256$ nodes per 4D phase-space element). Phase space evolves through register- and shared-memory-resident matrix contractions and face-only numerical fluxes.
2. **Positivity-Preserving & Conservative by Construction:** Uses Gauss-Legendre-Lobatto (GLL) quadrature with the local, branchless Zhang-Shu limiter. Under a stated CFL restriction (§4.1), this guarantees $f(\mathbf{x}, \mathbf{v}, t) \ge 0$ at all nodes and exact (to round-off) mass conservation without artificial floor clipping.
3. **Flat Device-Resident Block-Sparse Memory Pool:** Decouples spatial grid topology from velocity-space storage. All active 4D elements (one spatial cell × one $4 \times 4 \times 4$ velocity block) across the whole domain sit in a single contiguous GPU array (`f_pool[4, 4, 4, 4, MaxBlocks]`). This removes nested dynamic allocations and irregular pointer chasing.
4. **Mixed-Precision Hardware Portability:** Implemented in Julia with `KernelAbstractions.jl` and `StaticArrays.jl`. The phase-space distribution evolves in `Float32`, which maximizes GPU memory bandwidth and FP32 throughput. Moments ($n, \mathbf{u}, \mathbb{P}$) are accumulated and the electromagnetic fields ($\mathbf{E}, \mathbf{B}$) are advanced in `Float64` where the backend supports it (see §5.1 for the Metal caveat).

---

## 2. Governing Equations (1D3V Hybrid-Vlasov System)

In Stage 1 the solver uses one spatial dimension $x$ and three velocity dimensions $\mathbf{v} = (v_x, v_y, v_z)$. It evolves the ion distribution function $f(x, v_x, v_y, v_z, t)$ together with all three components of the electromagnetic fields $\mathbf{B}(x, t) = (B_{x0}, B_y(x,t), B_z(x,t))$ and $\mathbf{E}(x, t) = (E_x, E_y, E_z)$.

**Normalization.** All kernels work in standard hybrid units: $B_0$, $n_0$, $\Omega_{ci}^{-1}$, $d_i = v_A/\Omega_{ci}$, and $v_A$. With these, $q_i/m_i = 1$, $\mu_0 = 1$, and $e = 1$. Physical units appear only at the input/output boundary (see `Unitful.jl` / `PhysicalConstants.jl` in §5.1).

### 2.1 Ion Vlasov Equation (Conservative Flux Form)
$$\frac{\partial f}{\partial t} + \frac{\partial}{\partial x}(v_x f) + \nabla_{\mathbf{v}} \cdot \left( \mathbf{a}(x, \mathbf{v}, t) f \right) = 0$$

The Lorentz acceleration for ions of charge $q_i$ and mass $m_i$ is:

$$\mathbf{a}(x, \mathbf{v}, t) = \frac{q_i}{m_i} \left( \mathbf{E}(x, t) + \mathbf{v} \times \mathbf{B}(x, t) \right)$$

Because $\nabla_{\mathbf{v}} \cdot (\mathbf{v} \times \mathbf{B}) = 0$, velocity-space advection is strictly divergence-free ($\nabla_{\mathbf{v}} \cdot \mathbf{a} = 0$).

### 2.2 Macroscopic Moments
Quasineutrality is assumed ($n_e = n_i = n$ for singly charged ions):

$$n(x, t) = \int_{\mathbb{R}^3} f(x, \mathbf{v}, t) \, d^3v, \qquad \mathbf{u}_i(x, t) = \frac{1}{n(x, t)} \int_{\mathbb{R}^3} \mathbf{v} f(x, \mathbf{v}, t) \, d^3v$$

With GLL collocation of degree $p=3$, quadrature is exact up to polynomial degree $2p-1 = 5$ per dimension. The integrands of $n$, $n\mathbf{u}$ and $\mathbb{P}$ have per-dimension degree $\le 3 + 2 = 5$, so all three moments are computed **exactly** for the discrete $f$.

### 2.3 Generalized Ohm's Law & Faraday's Law
The electrons are massless and isothermal ($P_e = n k_B T_e$) or polytropic ($P_e \propto n^{\gamma_e}$). The current density is $\mathbf{J} = \frac{1}{\mu_0} \nabla \times \mathbf{B} = \frac{1}{\mu_0} \left(0, -\frac{\partial B_z}{\partial x}, \frac{\partial B_y}{\partial x}\right)^T$. Then:

$$\mathbf{E} = -\mathbf{u}_i \times \mathbf{B} + \frac{\mathbf{J} \times \mathbf{B}}{e n} - \frac{\nabla P_e}{e n} + \eta \mathbf{J} - \eta_H \nabla^2 \mathbf{J}$$

$$\frac{\partial B_y}{\partial t} = \frac{\partial E_z}{\partial x}, \qquad \frac{\partial B_z}{\partial t} = -\frac{\partial E_y}{\partial x}, \qquad B_x = \text{const}$$

* **Density floor:** Every $1/n$ in Ohm's law is evaluated as $1/\max(n, n_{\text{floor}})$, with $n_{\text{floor}} \sim 10^{-4} n_0$. This keeps $\mathbf{E}$ finite in rarefied or vacuum regions. The floor affects only the field solve, never $f$.
* **Hyper-resistivity** ($\eta_H$, optional) damps grid-scale whistlers. It is the standard alternative to an implicit Hall solve.
* $E_x$ is diagnostic (algebraic) in 1D. It enters the Vlasov acceleration $a_x$ but is not evolved.

---

## 3. Nodal GLL Tensor-Product Discretization (Strong-Weak Form)

### 3.1 Reference Element & GLL Basis
The 4D phase space is partitioned into Cartesian elements $\Omega_{i, \mathbf{k}} = I_i^x \times I_{k_x}^{v_x} \times I_{k_y}^{v_y} \times I_{k_z}^{v_z}$. Each 1D interval maps to the reference interval $\xi \in [-1, 1]$ with Jacobian $\frac{\Delta x}{2}$ or $\frac{\Delta v}{2}$.

With polynomial degree $p = 3$ there are $N_p = p + 1 = 4$ Gauss-Legendre-Lobatto nodes per dimension:
* **Nodes:** $\xi_0 = -1, \, \xi_1 = -\frac{1}{\sqrt{5}}, \, \xi_2 = \frac{1}{\sqrt{5}}, \, \xi_3 = 1$.
* **Quadrature Weights:** $w_0 = \frac{1}{6}, \, w_1 = \frac{5}{6}, \, w_2 = \frac{5}{6}, \, w_3 = \frac{1}{6}$.
* **1D Lagrange Basis:** $\ell_m(\xi)$ satisfying $\ell_m(\xi_n) = \delta_{mn}$.
* **1D Differentiation Matrix:** $D_{nm} = \ell'_m(\xi_n) \in \mathbb{R}^{4 \times 4}$. The weak differentiation matrix is $\tilde{D}_{nm} = -\frac{w_m}{w_n} D_{mn}$, i.e. $\tilde D = -M^{-1} D^T M$ with $M = \mathrm{diag}(w)$.

The GLL nodes include the element boundaries ($\xi_0 = -1, \xi_3 = +1$). Boundary fluxes therefore need **no interpolation**, only direct indexing of face nodes `1` and `4`.

> **Generation & cross-check:** Nodes and weights come from `FastGaussQuadrature.gausslobatto(4)`. `D` comes from `PolynomialBases.LobattoLegendre(3).D`. Both are converted to `SVector{4,FT}` / `SMatrix{4,4,FT}` once. A unit test checks the summation-by-parts identity $M D + D^T M = B = \mathrm{diag}(-1, 0, 0, 1)$ to round-off, and compares against `SummationByPartsOperators.legendre_derivative_operator`.

### 3.2 Semi-Discrete Update per GLL Node
Consider element $(i, \mathbf{k})$ and its 4D tensor-product node $(\alpha, \beta, \gamma, \delta) \in \{1..4\}^4$, with coordinates $(x_\alpha, v_{x,\beta}, v_{y,\gamma}, v_{z,\delta})$. The nodal time derivative is a sum of four 1D operations:

$$\frac{d f_{\alpha\beta\gamma\delta}}{dt} = -\frac{2}{\Delta x} \mathcal{L}_x(f)_{\alpha\beta\gamma\delta} - \frac{2}{\Delta v_x} \mathcal{L}_{v_x}(f)_{\alpha\beta\gamma\delta} - \frac{2}{\Delta v_y} \mathcal{L}_{v_y}(f)_{\alpha\beta\gamma\delta} - \frac{2}{\Delta v_z} \mathcal{L}_{v_z}(f)_{\alpha\beta\gamma\delta}$$

For each direction (for example $v_x$, index $\beta$), the nodal DG operator combines an internal matrix-vector contraction with a boundary penalty at $\beta \in \{1, 4\}$:

$$\mathcal{L}_{v_x}(f)_{\alpha\beta\gamma\delta} = \sum_{m=1}^4 \tilde{D}_{\beta m} \left( a_{x,\alpha m\gamma\delta} f_{\alpha m\gamma\delta} \right) + \frac{\delta_{\beta, 4} (a_x f)^*_{R} - \delta_{\beta, 1} (a_x f)^*_{L}}{w_\beta}$$

Here $(a_x f)^*_{L/R}$ is the **upwind numerical flux** across the velocity element interface:

$$(a_x f)^* = \frac{1}{2} a_x (f^- + f^+) - \frac{1}{2} \vert{}a_x\vert{} (f^+ - f^-) \;=\; \texttt{ifelse}(a_x > 0,\; a_x f^-,\; a_x f^+)$$

*Consistency check:* for constant $a f$, $\tilde D (a f)_\beta = -a f(\delta_{\beta 4} - \delta_{\beta 1})/w_\beta$. This exactly cancels the surface term, so free-stream preservation holds.

> **Why this is so fast on GPUs:** $a_x = \frac{q_i}{m_i}(E_x(x_\alpha) + v_{y,\gamma} B_z(x_\alpha) - v_{z,\delta} B_y(x_\alpha))$ is **independent of $v_{x,\beta}$**. In the same way, $a_y$ does not depend on $v_y$, $a_z$ does not depend on $v_z$, and $v_x$ does not depend on $x$. So the advection speed along each of the 4 dimensions is constant along the contraction index, and $a_x$ can be pulled outside the $\sum_{m=1}^4 \tilde{D}_{\beta m}$ sum.
>
> **Corollary:** The face-normal speed is **continuous (single-valued) across every face**. In velocity space, $a_x$ is the same on both sides of a $v_x$-face. In $x$, $v_x$ is the same on both sides of an $x$-face. So the upwind flux is exact characteristic upwinding, there is no Riemann-solver ambiguity, and $\vert a\vert$ needs no Lax-Friedrichs-type maximum.

---

## 4. Positivity Preservation & Conservation Strategy

### 4.1 Branchless Zhang-Shu Positivity Limiter (4D element)
The limiter acts on a **whole 4D element** $K$ (one spatial cell × one velocity block, 256 nodes). The positive-average guarantee of Zhang & Shu (2010, 2011) applies to the full cell average, not to sub-slices at fixed $x_\alpha$. At the end of every Runge-Kutta stage:

$$\bar{f}_K = \frac{1}{16} \sum_{\alpha,\beta,\gamma,\delta=1}^4 w_\alpha w_\beta w_\gamma w_\delta \, f_{\alpha\beta\gamma\delta}, \qquad f_{\min} = \min_{\alpha\beta\gamma\delta} f_{\alpha\beta\gamma\delta}$$

$$\theta = \min\left(1, \, \frac{\bar{f}_K}{\bar{f}_K - f_{\min} + \epsilon_{\text{tiny}}}\right), \qquad f_{\alpha\beta\gamma\delta}^{\text{lim}} = \theta (f_{\alpha\beta\gamma\delta} - \bar{f}_K) + \bar{f}_K$$

* **Positivity CFL (required for the guarantee):** With SSP-RK3 and forward-Euler stages, $\bar f_K^{n+1} \ge 0$ holds if
  $$\Delta t \left( \frac{\max|v_x|}{\Delta x} + \sum_{d} \frac{\max|a_d|}{\Delta v_d} \right) \le \hat w_1 = \frac{1}{p(p+1)} = \frac{1}{12} \quad (p=3).$$
  The accuracy CFL of §7.1 ($C/(2p+1) \approx 0.043 < 1/12$) is stricter, so this condition holds automatically.
* **Fallback:** If $\bar f_K < 0$ anyway (CFL violated, or FP32 round-off near $f \approx 0$), set the element to zero. Increment a device-side counter that the driver reports. The counter should stay at 0 in correct runs.
* **Properties:**
  * no neighbor communication;
  * preserves the GLL-quadrature integral of $f$ over the element, and so preserves mass;
  * $\theta = 1$ whenever $f_{\min} \ge 0$, so the limiter does nothing on smooth positive data;
  * guarantees nodal $f \ge 0$.
* **GPU implementation:** Use the same 256-thread workgroup as the RHS kernel. Do a weighted sum and a min with a tree reduction in `@localmem`, then apply $\theta$ in registers. Optionally fuse the limiter into the SSP-RK stage-update kernel so `f` is read and written only once per stage.
* **Reference implementation:** `Trixi.PositivityPreservingLimiterZhangShu`. It uses the same GLL nodal form and is useful for cross-checking in 1D/2D.

### 4.2 Conservation Properties (precise statement)
* **Mass:** Surface fluxes telescope across interior faces, and the limiter preserves $\bar f_K$. Total mass changes only through:
  * fluxes through the velocity-domain boundary (`neighbors == 0`, vacuum),
  * fluxes through the physical $x$ boundaries,
  * FP32 round-off in `f += Δt*rhs`.

  Diagnostics accumulate mass in Float64 and report the boundary-flux budget separately. Round-off drift is expected at the $\sim 10^{-7}$ relative level per step and grows like a random walk.
* **Energy (semi-discrete):** Juno et al. (JCP 2018) showed that for DG Vlasov schemes, kinetic plus field energy is conserved when $|v|^2$ lies in the test space and the volume integrals are exact. With $p=3$ the per-dimension integrand degree is $\le 1 + 1 + 3 = 5 \le 2p-1$, so GLL integrates it exactly. The velocity-space numerical flux can be **any single-valued flux, upwind included**, because $|v|^2$ is continuous across velocity faces and the surface contributions cancel. Energy is broken by:
  1. the Zhang–Shu limiter, which preserves only the 0th moment;
  2. velocity-domain truncation;
  3. upwind fluxes in $x$ and dissipative terms ($\eta$, $\eta_H$) in the field solver;
  4. the time integrator.

  Energy is therefore a monitored diagnostic, not an invariant.
* **Momentum:** Not exactly conserved. The limiter rescales the 1st moment, and the hybrid momentum exchange through $\mathbf{E}$ is not discretely balanced. Monitor it too.

---

## 5. Software Architecture & Data Structures in Julia

### 5.1 Package Dependencies (vetted against the Julia General registry)

Packages were selected for:
1. organizational backing (JuliaGPU, JuliaArrays, SciML, trixi-framework, MakieOrg, JuliaIO);
2. sustained release cadence;
3. GPU compatibility through KernelAbstractions;
4. no heavy transitive dependencies in the core.

Versions are the latest non-yanked releases in the General registry snapshot of **2026-10-12**. Set `[compat]` bounds when adding the packages, and let `Pkg` resolve.

#### Tier 1 — Core runtime dependencies (`[deps]`)
| Package | Latest | Maintainer | Role in `VlasovDG.jl` |
|---|---|---|---|
| `KernelAbstractions.jl` | 0.9.45 | JuliaGPU | Single-source kernels for CPU, CUDA, ROCm, oneAPI and Metal. Provides `@kernel`, `@localmem`, `@synchronize`, `@Const`, `get_backend`, and `KernelAbstractions.zeros/allocate`. |
| `Adapt.jl` | 4.7.4 | JuliaGPU | `Adapt.@adapt_structure` on the state structs (§5.3), so whole structs move to and from the device with `adapt(backend_array_type, x)`. |
| `GPUArraysCore.jl` | 0.2.1 | JuliaGPU | `@allowscalar` guard and `AbstractGPUArray` dispatch, without pulling in a full GPU stack. Use it in tests to make scalar indexing an error. |
| `StaticArrays.jl` | 1.9.23 | JuliaArrays | `SVector{4,FT}` / `SMatrix{4,4,FT}` basis data. These are isbits, so they pass to kernels by value and live in registers or constant cache. |
| `Atomix.jl` | 1.6.0 | JuliaConcurrent (used by KA) | Portable `@atomic` adds inside KA kernels, for moment accumulation into per-spatial-node buffers (§8, Milestone 2). |
| `AcceleratedKernels.jl` | 0.5.4 | JuliaGPU | Cross-backend `reduce`, `mapreduce`, `accumulate!` (prefix scan), `sortperm` and `foreachindex`. Use it for global diagnostics (`maximum(abs, a)` for CFL), stream compaction of the free list, and block re-sorting by `ix` (Milestone 4). |
| `FastGaussQuadrature.jl` | 1.3.0 | JuliaApproximation | `gausslobatto(N)` nodes and weights. Called only at initialization. |
| `PolynomialBases.jl` | 0.4.28 | Ranocha (Trixi core developer) | `LobattoLegendre(p)` gives nodes, weights, differentiation matrix `D` and interpolation matrices. Also useful for the Stage 2 $p$-convergence study. |

> [!NOTE]
> GPU backends (`CUDA.jl` 6.4.2, `AMDGPU.jl` 2.8.0, `Metal.jl` 1.11.1, `oneAPI.jl` 2.9.2) are **not** dependencies of the package. The user loads one and passes an array type or a `backend` to the constructor, for example `VlasovDG.Simulation(...; backend = CUDABackend())`. Backend-specific code, such as NVTX ranges or CUDA-only occupancy tuning, goes in **package extensions** (`ext/VlasovDGCUDAExt.jl`) listed under `[weakdeps]` / `[extensions]`. This keeps load time and CI cheap.

> [!WARNING]
> **Metal.jl does not support Float64.** On Apple GPUs, the "FP64 moments and fields" design must fall back to Float32 with compensated (Kahan/Neumaier) summation in the moment kernels. The field and moment element type is therefore a type parameter (`FTF`), not hard-coded `Float64`. FP64 atomics work on CUDA (sm_60+) and ROCm, but are slow on consumer NVIDIA parts. Prefer a workgroup-local tree reduction followed by **one** atomic per workgroup.

#### Tier 2 — Time integration, analysis and I/O (`[deps]` or `[weakdeps]` + extension)
| Package | Latest | Maintainer | Role |
|---|---|---|---|
| `OrdinaryDiffEqSSPRK.jl` | 2.3.2 | SciML | `SSPRK33(stage_limiter! = …)`, `SSPRK43`, `SSPRK54`. These accept GPU arrays and a `stage_limiter!` hook, which is exactly the Zhang–Shu interface. **Use them as a reference integrator** in tests, not in the production loop, because of the multirate field coupling (§7.2). |
| `OrdinaryDiffEqLowStorageRK.jl` | 3.4.0 | SciML | Low-storage 2N SSP schemes (e.g. `CarpenterKennedy2N54`, `SSPRK43`-type) for future memory-reduced stepping (§9). |
| `RecursiveArrayTools.jl` | 4.5.3 | SciML | `ArrayPartition(f, By, Bz)` as the combined state when the SciML integrator path is used. Works with device arrays. |
| `FFTW.jl` | 1.10.0 | JuliaMath | $\omega$–$k$ spectra and dispersion-relation diagnostics (Tests 2–3). Host side only. |
| `SpecialFunctions.jl` | 2.9.0 | JuliaMath | Complex `erfcx`, giving the plasma dispersion function $Z(\zeta) = i\sqrt{\pi}\,\mathrm{erfcx}(-i\zeta)$ for the linear kinetic dispersion solvers used to verify Tests 2–3. |
| `Roots.jl` / `NonlinearSolve.jl` | 3.0.11 / 4.32.0 | JuliaMath / SciML | Root-finding of the hybrid-kinetic dispersion relation $D(\omega, k) = 0$, giving reference growth rates. |
| `JLD2.jl` | 0.6.7 | JuliaIO | Pure-Julia checkpoint and restart files (HDF5-compatible format, no binary dependency). |
| `HDF5.jl` | 0.17.4 | JuliaIO | Optional interoperable output for Python/ParaView post-processing and Vlasiator comparisons. |
| `WriteVTK.jl` | 1.22.0 | JuliaVTK | VTK output of field profiles and 3D VDF slices for ParaView. |
| `CairoMakie.jl` / `GLMakie.jl` (`Makie.jl`) | 0.15.15 / 0.13.15 (0.24.15) | MakieOrg | Headless publication plots (CI) / interactive phase-space exploration. Keep them in `examples/` and `docs/` environments, **not** in the package `[deps]`. |
| `Unitful.jl` / `PhysicalConstants.jl` | 1.29.0 / 0.2.5 | PainterQubits / JuliaPhysics | Convert SI or solar-wind input parameters to normalized units at setup. Never used inside kernels. |
| `MPI.jl` | 0.20.27 | JuliaParallel | Future multi-GPU domain decomposition in $x$ (Stage 2+). CUDA-aware MPI is supported. |

#### Tier 3 — Developer tooling (`test/`, `benchmark/`, `docs/` environments only)
| Package | Latest | Use |
|---|---|---|
| `Test` (stdlib), `TestItemRunner.jl` | 1.3.2 | Unit tests (basis identities, free-stream preservation, CPU vs GPU agreement). |
| `Aqua.jl`, `ExplicitImports.jl` | 0.8.18 / 1.15.0 | Package hygiene: ambiguities, stale dependencies, implicit imports. |
| `JET.jl` | 0.12.3 | Static type-stability and dispatch analysis of host code and kernels on the CPU backend. |
| `BenchmarkTools.jl` / `Chairmarks.jl` | 1.8.0 / 1.3.1 | Kernel micro-benchmarks (GB/s, DOF-updates/s). |
| `TimerOutputs.jl` | 1.2.2 | Per-phase timing of the time step (RHS, limiter, moments, field subcycle). |
| `NVTX.jl` | 1.0.3 | Named ranges for Nsight Systems profiling (CUDA extension only). |
| `Documenter.jl` | 1.19.0 | Documentation and literate examples. |
| `PrecompileTools.jl` | 1.3.4 | Precompile workloads that use the CPU backend to cut time-to-first-step. |
| `Trixi.jl` | 0.17.14 | **Reference only** (test environment). Cross-check of DG-SEM operators and the Zhang–Shu limiter in 1D/2D. Trixi stops at 3D and has no hybrid-Vlasov physics, so it is not a runtime dependency. |
| `SummationByPartsOperators.jl` | 0.5.102 | Reference GLL differentiation operators for basis unit tests. |

#### Packages evaluated and **not** recommended
| Package | Reason |
|---|---|
| `VlasovSolvers.jl` (JuliaVlasov) | **Not registered** in General. Use it only as a source of reference algorithms and test cases (splitting, Landau damping). |
| `SemiLagrangian.jl` 0.1.2 | Low release activity and pre-1.0. For the Milestone 1 diffusion comparison, a ~100-line in-repo semi-Lagrangian rotation script (using `Interpolations.jl` 0.16.3) is more controllable. |
| `LoopVectorization.jl` | Effectively deprecated upstream for recent Julia versions, and CPU-only. The KA CPU backend plus `StaticArrays` unrolling covers our needs. |
| `Tullio.jl`, `Polyester.jl` | Overlap with KA. Tullio's GPU path is not KA-native, and Polyester is CPU-only. Both would add a second parallel programming model. |
| `Reactant.jl`, `Enzyme.jl` | Powerful, but not needed for an explicit forward solver. Reconsider Enzyme later for adjoint or sensitivity studies. |
| `TrixiCUDA.jl` | Not registered. |

**Julia version:** `julia = "1.10"` in `[compat]` (the current LTS). Develop and run CI on 1.10 and the latest release (1.13.x is installed locally).

### 5.2 Proposed Repository Layout
```text
VlasovDG.jl/
├── Project.toml                 # [deps] Tier 1 (+ selected Tier 2); [weakdeps]/[extensions] for GPU backends
├── src/
│   ├── VlasovDG.jl              # Module, exports, top-level `Simulation` driver
│   ├── Normalization.jl         # Hybrid units, SI <-> normalized conversion helpers
│   ├── BasisGLL.jl              # GLLBasis4{FT}: nodes, weights, D, D_weak (SVector/SMatrix)
│   ├── Grids.jl                 # PhaseGrid1D3V, PhaseSpacePool1D3V, dense block-pool builder
│   ├── BlockManager.jl          # Free list, block_coords/neighbors maintenance (Stage 2 activation/pruning)
│   ├── KernelsVlasov.jl         # Fused 4D DG volume + surface kernel (256-thread workgroups)
│   ├── KernelsLimiter.jl        # Zhang–Shu limiter (optionally fused into stage update)
│   ├── KernelsMoments.jl        # FP32 -> FTF velocity reductions (n, nu, P) per spatial node
│   ├── FieldSolver.jl           # 1D DG/LDG Faraday + generalized Ohm, subcycling
│   ├── Boundaries.jl            # x-boundary face buffers: periodic, inflow Maxwellian, outflow, reflecting
│   ├── TimeIntegration.jl       # Shu–Osher SSP-RK3 with multirate field coupling, CFL control
│   ├── Diagnostics.jl           # Conservation budgets, VDF slices, energy partition
│   └── IO.jl                    # JLD2 checkpoints, optional HDF5/VTK writers
├── ext/
│   └── VlasovDGCUDAExt.jl       # NVTX ranges, CUDA-specific tuning (weakdep: CUDA, NVTX)
├── test/
│   ├── runtests.jl
│   ├── test_basis.jl            # SBP identity, quadrature exactness, vs SummationByPartsOperators
│   ├── test_freestream.jl       # constant f stays constant; convergence order ≈ p+1 for smooth advection
│   ├── test_gyration.jl         # analytic solid-body rotation of a Maxwellian
│   ├── test_limiter.jl          # mass preservation, positivity, θ = 1 on smooth data
│   └── test_backend_parity.jl   # CPU vs GPU bitwise/ULP agreement (runs if a GPU is functional)
├── benchmark/
│   └── benchmarks.jl            # RHS kernel GB/s, DOF-updates/s, limiter/moment overheads
├── docs/                        # Documenter.jl (separate environment with CairoMakie)
└── examples/                    # Separate environment with CairoMakie/GLMakie
    ├── 01_ion_acoustic_landau_and_cpa_wave.jl
    ├── 02_alfven_whistler_dispersion.jl
    └── 03_hybrid_shock_tube_1d3v.jl
```

### 5.3 Core Data Structures (Stage 1 Dense & Stage 2 Sparse-Ready)
All state lives in flat, type-parameterized structs rather than nested objects. The array types are parameters, so the same structs hold `Array`, `CuArray`, `ROCArray`, or `MtlArray`, and `Adapt.@adapt_structure` moves them between host and device:
```julia
using StaticArrays, KernelAbstractions, Adapt

# Basis: isbits -> passed to kernels by value
struct GLLBasis4{FT}
    ξ::SVector{4, FT}          # GLL nodes in [-1, 1]
    w::SVector{4, FT}          # GLL quadrature weights
    w_inv::SVector{4, FT}      # 1 ./ w for boundary penalty
    D::SMatrix{4, 4, FT, 16}   # Strong differentiation matrix D[n,m] = ℓ'_m(ξ_n)
    D_weak::SMatrix{4, 4, FT, 16}  # -M⁻¹ Dᵀ M
end

# Grid metadata: isbits -> passed to kernels by value
struct PhaseGrid1D3V{FT}
    xmin::FT
    dx_inv::FT                 # 1/Δx
    vmin::SVector{3, FT}
    dv::SVector{3, FT}
    dv_inv::SVector{3, FT}
    qm::FT                     # q_i/m_i (= 1 in normalized units)
    Bx::FT                     # constant guide component
end

# Fields & moments: element type FTF = Float64 (CUDA/ROCm/CPU) or Float32 (Metal)
struct HybridFields1D{FTF, A <: AbstractMatrix{FTF}}
    Bx::FTF
    # Layout: [4 (GLL nodes per spatial cell), N_x] — shares x-nodes with f (no interpolation)
    By::A; Bz::A
    Ex::A; Ey::A; Ez::A
    n::A;  ux::A; uy::A; uz::A
    Pe::A
end
Adapt.@adapt_structure HybridFields1D

struct PhaseSpacePool1D3V{A5 <: AbstractArray{<:AbstractFloat, 5}, AI <: AbstractMatrix{Int32}}
    # Memory layout: [4 (vx), 4 (vy), 4 (vz), 4 (x), MaxBlocks]
    # One contiguous 256-element 4D element per block_id (1 KiB in Float32)
    f::A5        # u^(s)   current stage
    f0::A5       # u^n     needed by Shu–Osher convex combinations
    rhs::A5      # L(u^(s)) (can be eliminated by fusing RHS + stage update, §9)

    # Block coordinates & 8-direction neighbor table:
    # neighbors[1..8, block_id] -> (+x, -x, +vx, -vx, +vy, -vy, +vz, -vz)
    block_coords::AI  # (ix, ivx, ivy, ivz) per block_id, Int32
    neighbors::AI     # Int32 neighbor block ids (0 = velocity-space vacuum / x-boundary)
end
Adapt.@adapt_structure PhaseSpacePool1D3V

# Host-side manager (never sent to the device)
mutable struct BlockManager{AI}
    n_active::Int
    free_list::AI              # device-resident stack of free block ids (Stage 2)
end
```

> **Architectural Highlight (Unified Dense/Sparse Kernel):** Velocity blocks are indexed by a flat `block_id ∈ 1:N_active` with a precomputed `neighbors[1:8, block_id]` table. As a result, the same GPU DG kernel handles both a dense velocity grid (Stage 1) and a dynamically adaptive block-sparse velocity grid (Stage 2). Moving to Stage 2 changes only the block-allocation manager. The physics kernels stay untouched.
>
> **Ordering invariant:** Keep active blocks **sorted by `ix`**, with a host- or device-side `x_offsets[ix]` prefix array built with `AcceleratedKernels.accumulate!`. Moment reduction then becomes a segmented reduction over contiguous ranges. This also improves L2 locality for the shared `E/B` reads. Re-sort (`AcceleratedKernels.sortperm`) only after block activation or pruning events.

---

## 6. Core GPU Kernel Design (`KernelsVlasov.jl`)

**Workgroup mapping:** One workgroup handles one **4D element** `b`. It has $4 \times 4 \times 4 \times 4 = 256$ threads, and each thread owns one GLL node $(\beta, \gamma, \delta, \alpha)$. All four directional contractions, including $\mathcal{L}_x$, read their 4-point stencils from a 1 KiB `@localmem` tile. Neighbor face values are read directly from global memory by the face threads only.

```julia
@inline upwind_flux(a, fm, fp) = ifelse(a > zero(a), a * fm, a * fp)

@kernel unsafe_indices = true function vlasov_dg_rhs_kernel!(
        rhs, @Const(f), @Const(Ex), @Const(Ey), @Const(Ez), @Const(By), @Const(Bz),
        @Const(block_coords), @Const(neighbors), basis, grid)
    β, γ, δ, α = @index(Local, NTuple)        # vx, vy, vz, x node inside the element
    b = @index(Group, NTuple)[4]              # active 4D element id
    FT = eltype(f)

    sh = @localmem FT (4, 4, 4, 4)
    @inbounds sh[β, γ, δ, α] = f[β, γ, δ, α, b]
    @synchronize

    @inbounds begin
        ix = block_coords[1, b]; ivx = block_coords[2, b]
        ivy = block_coords[3, b]; ivz = block_coords[4, b]
        ξ, Dw, winv = basis.ξ, basis.D_weak, basis.w_inv

        # Node velocities (computed, not stored)
        vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + (ξ[β] + 1) / 2)
        vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + (ξ[γ] + 1) / 2)
        vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + (ξ[δ] + 1) / 2)

        # FTF fields -> FT registers (one cached read per thread; shared by all blocks at ix)
        ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
        by = FT(By[α, ix]); bz = FT(Bz[α, ix]); bx = grid.Bx
        ax = grid.qm * (ex + vy * bz - vz * by)   # independent of vx
        ay = grid.qm * (ey + vz * bx - vx * bz)   # independent of vy
        az = grid.qm * (ez + vx * by - vy * bx)   # independent of vz

        # Volume terms: four 4-term contractions from shared memory (unrolled)
        Lx = zero(FT); Lvx = zero(FT); Lvy = zero(FT); Lvz = zero(FT)
        for m in 1:4
            Lx  += Dw[α, m] * sh[β, γ, δ, m]
            Lvx += Dw[β, m] * sh[m, γ, δ, α]
            Lvy += Dw[γ, m] * sh[β, m, δ, α]
            Lvz += Dw[δ, m] * sh[β, γ, m, α]
        end
        Lx *= vx; Lvx *= ax; Lvy *= ay; Lvz *= az

        # Surface terms (face threads only). nb == 0 -> velocity vacuum (f = 0).
        if β == 4
            nb = neighbors[3, b]; fp = nb == 0 ? zero(FT) : f[1, γ, δ, α, nb]
            Lvx += upwind_flux(ax, sh[4, γ, δ, α], fp) * winv[4]
        elseif β == 1
            nb = neighbors[4, b]; fm = nb == 0 ? zero(FT) : f[4, γ, δ, α, nb]
            Lvx -= upwind_flux(ax, fm, sh[1, γ, δ, α]) * winv[1]
        end
        # ... identical pattern for γ (neighbors 5/6, ay), δ (7/8, az)
        # ... and α (neighbors 1/2, vx). At physical x-boundaries (nb == 0), read the
        #     exterior trace from a boundary face buffer f_bc[β, γ, δ, side, ivblock]
        #     filled by Boundaries.jl (inflow Maxwellian / outflow copy / reflection).

        rhs[β, γ, δ, α, b] = -(2 * grid.dx_inv * Lx +
                               2 * grid.dv_inv[1] * Lvx +
                               2 * grid.dv_inv[2] * Lvy +
                               2 * grid.dv_inv[3] * Lvz)
    end
end

# Launch (backend-agnostic)
backend = get_backend(pool.f)
rhs_kernel! = vlasov_dg_rhs_kernel!(backend, (4, 4, 4, 4))   # static workgroup size
rhs_kernel!(pool.rhs, pool.f, F.Ex, F.Ey, F.Ez, F.By, F.Bz,
            pool.block_coords, pool.neighbors, basis, grid;
            ndrange = (4, 4, 4, 4 * mgr.n_active))
```

Implementation notes:
- **Static workgroup size** `(4,4,4,4)` lets KA specialize the indexing and unroll loops. `unsafe_indices = true` is valid because `ndrange` is an exact multiple of the workgroup.
- **`@Const`** applies only to arrays. `basis` and `grid` are isbits structs passed by value, so no `::GLLBasis4{FT}` annotation is placed inside the argument list.
- **Shared memory** is 1 KiB per workgroup (Float32), so occupancy is limited by registers, not shared memory. The $\beta$-contraction reads `sh[m, γ, δ, α]` with stride 1. The others use strides 4, 16 and 64. Bank conflicts are possible on the $\delta$ and $\alpha$ contractions and should be profiled. If needed, pad to `(5, 4, 4, 4)`.
- **Divergence:** Only face threads ($\beta, \gamma, \delta, \alpha \in \{1,4\}$) take the surface branches. That is 8 branches of 64 threads each, a small fraction of 256 × 4 total contractions.
- **Neighbor face reads** for the $v_x$ faces are strided by 4 (not coalesced). This is acceptable for Stage 1. If profiling shows the faces dominate, Stage 2 can stage faces through a per-element face buffer.
- **CPU backend:** The same kernel runs on `CPU()` for debugging, CI and JET analysis. The reference CPU results define the parity tests.

---

## 7. Multi-Rate Time Stepping (Solving Whistler & Velocity CFLs)

### 7.1 Time-Step Constraints
1. **Vlasov step $\Delta t_V$ (unsplit 4D):** The directional rates **add**:
   $$\Delta t_V = \frac{C_{\text{CFL}}}{2p + 1} \left( \frac{v_{\max}}{\Delta x} + \sum_{d \in \{x,y,z\}} \frac{a_{d,\max}}{\Delta v_d} \right)^{-1}, \qquad C_{\text{CFL}} \approx 0.3\text{–}0.9 \;(\text{SSP-RK3})$$
   * $v_{\max} = \max(|v_{\min,x}|, |v_{\max,x}|)$ over active blocks.
   * $a_{d,\max}$ is evaluated on device with `AcceleratedKernels.mapreduce` over spatial nodes, using the box bounds of active velocity blocks.
   * The positivity condition of §4.1 is then satisfied automatically.
2. **Gyration constraint (risk):** For a magnetized plasma, $a_{\perp,\max} \approx \Omega_{ci} v_{\max}$. This gives $\Omega_{ci}\Delta t \lesssim \frac{C}{2p+1}\frac{\Delta v}{v_{\max}}$. Example: 16 velocity elements over $[-v_{\max}, v_{\max}]$ with $C = 0.3$ gives $\Omega_{ci}\Delta t \approx 5 \times 10^{-3}$, or **~1200 steps per gyroperiod**. This must be benchmarked against Vlasiator's semi-Lagrangian rotation cost per unit physical time. Mitigation options are in §10.
3. **Field (whistler) step $\Delta t_B$:** Whistler dispersion $\omega \approx k^2 d_i v_A$ gives $\Delta t_B \lesssim C_B\, h^2/(\pi^2 d_i v_A)$, with effective resolution $h \approx \Delta x/(p+1)$. Choose $N_{\text{sub}} = \lceil \Delta t_V / \Delta t_B \rceil$ dynamically each step instead of a fixed 5–10.

### 7.2 Coupled SSP-RK3 with Field Subcycling (Shu–Osher form)
The full state is $U = (f, B_y, B_z)$. SSP-RK3 is written as convex combinations of forward-Euler stages:
$$U^{(1)} = \mathcal{E}_{\Delta t}(U^n),\quad U^{(2)} = \tfrac34 U^n + \tfrac14 \mathcal{E}_{\Delta t}(U^{(1)}),\quad U^{n+1} = \tfrac13 U^n + \tfrac23 \mathcal{E}_{\Delta t}(U^{(2)})$$
Each "forward-Euler" operator $\mathcal{E}_{\Delta t}(U^{(s)})$ performs these steps:
1. **Moments:** `KernelsMoments` reduces $n, n\mathbf{u}_i$ (and optionally $\mathbb{P}_i$) from $f^{(s)}$, accumulating in `FTF`.
2. **Ohm:** compute $\mathbf{E}^{(s)}$ from $(n, \mathbf{u}_i)^{(s)}$ and $\mathbf{B}^{(s)}$.
3. **Vlasov:** $f^* = f^{(s)} + \Delta t\, L_V(f^{(s)}; \mathbf{E}^{(s)}, \mathbf{B}^{(s)})$, then the Zhang–Shu limiter on $f^*$.
4. **Field subcycle:** $\mathbf{B}^* = \mathbf{B}^{(s)}$ advanced over $\Delta t$ with $N_{\text{sub}}$ substeps of a small SSP-RK3 Faraday–Ohm integrator. Moments stay frozen at $(n, \mathbf{u}_i)^{(s)}$, and $\mathbf{E}$ is recomputed every substep.

The convex combinations are applied to $f$ and $\mathbf{B}$ alike. Each stage of $f$ is a limited forward-Euler step under the positivity CFL, and convex combinations of non-negative states are non-negative. The coupled scheme therefore **keeps the positivity guarantee for $f$**.

The coupling error from frozen moments is first-order in $\Delta t_V$ for the field–particle exchange (formally, it splits the $\mathbf{u}_i \times \mathbf{B}$ coupling). This is acceptable for the prototype. Verify the observed order in Test 2 and, if needed, upgrade to linear-in-time interpolation of moments across the stage.

1D field arrays fit in L1/L2 cache, so $N_{\text{sub}} \sim 10$ substeps should cost ≪ 1 % of a 4D Vlasov stage. Confirm this with `TimerOutputs`. Launch overhead (≈ 5–10 µs per kernel) can dominate small field kernels. Fuse each field substep into **one** kernel, or run the field solve on the CPU and copy the $(4 \times N_x)$ `E` arrays to the device once per stage.

**Field discretization:** Use the same GLL basis in $x$, so field nodes coincide with the $x_\alpha$ nodes of $f$. The Hall term is second-order dispersive, so compute $\mathbf{J} = \partial_x \mathbf{B}$ with an LDG/BR1 auxiliary variable, plus central or Rusanov fluxes for Faraday. As a fallback, use a central flux with explicit hyper-resistivity $\eta_H \partial_x^4 \mathbf{B}$.

---

## 8. Phased Implementation & Verification Roadmap
- **Milestone 0: Project Scaffolding**
  - `Pkg.generate`, Tier 1 dependencies, `[compat]`, `[weakdeps]`/`[extensions]` for CUDA. GitHub Actions CI on CPU (Julia 1.10 + latest) with `Aqua`, `ExplicitImports` and `JET` checks. Optional self-hosted GPU runner.
  - Normalization module and `Simulation` constructor with `backend` keyword. A CPU reference path works first.
- **Milestone 1: Core Infrastructure & Pure Advection**
  - Implement `BasisGLL.jl`. Verify GLL quadrature exactness up to degree 5, the SBP identity, and `D` against `PolynomialBases`/`SummationByPartsOperators`.
  - Implement `PhaseSpacePool1D3V` (dense builder) and the 256-thread `@localmem` RHS kernel.
  - **Verification Test 0 (Free-stream & convergence):** Constant $f$ must stay constant to round-off. Smooth 1D advection in $x$ and in each $v_d$ separately must show $L_2$ convergence order $\approx p+1 = 4$ (run in Float64 for this test).
  - **Verification Test 1 (Solid-Body Gyration):** Set $\mathbf{E} = 0, \mathbf{B} = B_0 \hat{\mathbf{z}}$ and initialize an off-center drifting Maxwellian beam in 3D velocity space. Evolve for 20 gyroperiods ($40\pi \Omega_{ci}^{-1}$). The exact solution is a rigid rotation, so measure the $L_2$ error and convergence order against the **analytic** rotated Maxwellian. Also compare peak amplitude decay and thermal broadening against a 1st/3rd-order semi-Lagrangian script, to quantify the reduction in numerical diffusion. Record the steps per gyroperiod (§7.1 risk).
  - **Backend parity:** CPU vs GPU results agree to a few ULP per step (Float32), checked in `test_backend_parity.jl`.
- **Milestone 2: Self-Consistent 1D3V Hybrid Coupling**
  - Implement `KernelsMoments.jl`:
    * workgroup-local tree reduction in `@localmem` (FP32 integrand → `FTF` partial sums);
    * one `Atomix.@atomic` add per workgroup into per-node buffers, or a segmented reduction over `ix`-sorted blocks (§5.3);
    * outputs $n, n\mathbf{u}_i, \mathbb{P}_i$.
  - Implement `FieldSolver.jl` (LDG Hall term, density floor, optional $\eta_H$) and the coupled SSP-RK3 of §7.2.
  - **Verification Test 2 (Circularly Polarized Alfvén & Ion-Cyclotron Waves):** Initialize a finite-amplitude R/L-hand polarized Alfvén-whistler wave. Measure the numerical dispersion relation $\omega(k)$ with `FFTW` and compare against the hybrid-kinetic linear dispersion solved with `SpecialFunctions` + `Roots`. Check the energy budget closure $|\Delta E_{\text{tot}} - \text{(boundary + limiter + dissipation terms)}| / E_{\text{tot}} < 10^{-5}$ (all diagnostics in Float64).
  - **Verification Test 3 (Electromagnetic Ion Beam Instability):** Initialize a core proton population plus a 2% tenuous field-aligned foreshock ion beam ($v_b = 5 v_A$). Verify the linear growth rate of right-hand resonant ULF waves against the linear dispersion solver, then the nonlinear pitch-angle scattering into a diffuse shell.
- **Milestone 3: 1D3V Quasi-Parallel & Quasi-Perpendicular Shock Tube**
  - Enable the Zhang-Shu positivity limiter at every RK stage, and the fallback counter.
  - Implement `Boundaries.jl` face buffers: inflow (supersonic solar-wind Maxwellian), outflow (zero-gradient copy), and reflecting in $x$.
  - Write JLD2 checkpoint/restart and VTK/HDF5 output.
  - **Verification Test 4 (Fast Magnetosonic Shock):** Run an $M_A = 6$ shock at $\theta_{Bn} = 30^\circ$ and $75^\circ$. Check for specularly reflected gyrating ion rings at the shock ramp, upstream foreshock ULF wave excitation, and downstream non-gyrotropic ion heating. Check the Rankine–Hugoniot jump conditions far from the ramp.
- **Milestone 4: Dynamic Block-Sparse Velocity Activation**
  - Add a lightweight GPU scan kernel (`activate_halo_blocks!`) that inspects the boundary GLL face values of all active velocity blocks. If any face node has $f > f_{\text{spawn}}$ (e.g. $10^{-7} f_{\max}$) and `neighbors[dir, b] == 0`, mark a request. Then:
    * deduplicate requests (several blocks can request the same new block) with `AcceleratedKernels.sortperm` plus a unique pass;
    * pop block ids from the free list with an `AcceleratedKernels.accumulate!` prefix sum (no per-thread atomics on the stack pointer);
    * rebuild the affected `neighbors` entries, including the reverse links.
  - Add a matching pruning kernel (`prune_empty_blocks!`) for blocks where $\bar{f}_K < f_{\text{prune}}$ and all 6 velocity neighbors are below threshold. Track the pruned mass in the conservation budget.
  - Re-sort blocks by `ix` after each activation/pruning pass (§5.3 ordering invariant).
  - Benchmark memory savings (typically an $8\times\text{--}20\times$ reduction in active velocity blocks) and kernel throughput (GB/s, DOF-updates/s) on GPU.

---

## 9. Resource Budget (Stage 1, dense, Float32 $f$)

DOFs $= 4N_x \cdot (4N_{v,\text{el}})^3$. Memory figures count 3 copies of $f$ (`f`, `f0`, `rhs`).

| Configuration | $N_x$ | Velocity elements / dim | DOF | Memory (3 copies) | Fits |
|---|---|---|---|---|---|
| Dev / CI (CPU OK) | 64 | 8 | 8.4 M | ~0.1 GB | laptop CPU/GPU |
| Science-lite | 256 | 16 | 268 M | ~3.2 GB | any 8 GB+ GPU |
| Shock production | 1024 | 24 | 3.6 G | ~43 GB | needs Milestone 4 sparsity or an 80 GB GPU / multi-GPU (`MPI.jl`) |

Memory reductions available after Stage 1:
* Fuse the RHS with the stage update and limiter, which removes `rhs` (−33 %).
* Use a low-storage SSP scheme (2 registers).
* Block sparsity (Milestone 4).

---

## 10. Risks & Open Questions

| Risk | Impact | Mitigation |
|---|---|---|
| Gyration CFL (§7.1) makes explicit DG slower per unit physical time than semi-Lagrangian rotation | Wall-clock competitiveness vs Vlasiator | Benchmark early (Milestone 1, Test 1). Options: (a) a rotating-frame or exponential integrator for the $\mathbf{v}\times\mathbf{B}$ term; (b) local time stepping per velocity shell; (c) a larger $\Delta v$ at high $\lvert v\rvert$ in Stage 2 via non-uniform velocity blocks. |
| FP32 round-off near $f \approx 0$ in cold beams | Spurious limiter activations, mass drift | Fallback counter (§4.1), Float64 diagnostics, and an optional Float64 build (`FT` is a type parameter) for verification runs. |
| No Float64 on Metal | Mixed-precision design invalid on Apple GPUs | `FTF` type parameter plus compensated summation (§5.1). |
| Frozen-moment field subcycling is first-order in coupling | Reduced temporal order for strongly coupled waves | Measure in Test 2. Upgrade to time-interpolated moments if needed. |
| Velocity-domain truncation (`neighbors == 0` vacuum) | Mass and energy loss for heated populations | Size the velocity box from the expected heating ($\sim 6$–$8\, v_{th}$ downstream). Report the boundary-flux budget. Milestone 4 removes the issue. |
| Kernel launch overhead in small field kernels | Field subcycle not ≪ 1 % | Fuse substeps into a single kernel, or solve the fields on the host. |

---

### Appendix A: Interactive Exploration — Nodal GLL Tensor-Product Discretization

> This appendix is a specification for an optional explanatory visualization (documentation and outreach). It is not part of the solver implementation. Note that the solver's limiter and workgroup unit is the **4D element** (256 nodes). The 64-node velocity block below illustrates one $x_\alpha$ slice of that element.

To visualize how the nodal Gauss-Legendre-Lobatto (GLL) basis and tensor-product structure operate inside each velocity block of your solver, use the interactive diagram below to step through the reference element mapping, quadrature node clustering, and surface flux coupling across polynomial orders:

**Idea:** Step-by-step interactive architectural and mathematical diagram showing how a physical 1D3V phase-space velocity block maps to a reference Gauss-Legendre-Lobatto (GLL) tensor-product element, performs register-resident matrix contractions, and enforces Zhang-Shu positivity and upwind surface fluxes.
**Visual type:** Multi-stage interactive algorithmic and mathematical mechanism diagram with polynomial order selector and step-through flow.
**Data specification:**
- **Data structure:** 4-stage pipeline with node coordinates, weights, matrix contraction schematic, and boundary flux formulas for GLL orders p=2 (3 nodes), p=3 (4 nodes, baseline 64-DOF block), and p=4 (5 nodes, 125-DOF block).
- **Initial values:**
  * Stage 1 (GLL Reference Block & Tensor Product): For p=3 (N_p=4), 1D GLL nodes at xi = [-1.0, -0.4472, +0.4472, +1.0] with weights w = [1/6, 5/6, 5/6, 1/6]. Shows how 4x4x4 = 64 nodes include exact boundary faces (xi = -1 and +1), eliminating ghost-cell interpolation halos.
  * Stage 2 (Sum-Factorized Register Contraction): Shows how a 3D velocity derivative reduces from a 64x64 dense matrix multiply (4096 ops) to three 4x4 SMatrix contractions along vx, vy, vz (3 * 4 * 64 = 768 ops) inside GPU shared memory.
  * Stage 3 (Face-Only Upwind Numerical Flux): Shows two adjacent velocity blocks exchanging only their 4x4 boundary face nodes (index 1 and index 4) via f* = 0.5*a*(fL + fR) - 0.5*|a|*(fR - fL) using the neighbors[1:8, block_id] lookup table.
  * Stage 4 (Branchless Zhang-Shu Positivity Limiter): Shows local nodal rescaling toward the positive cell average f_bar when Gibbs oscillations dip below zero at the tail of a cold supersonic solar wind beam, preserving exact mass conservation.
- **Mapping:** Pipeline stages map to interactive step cards; polynomial degree toggle dynamically updates DOF count (N_p^3), CFL scaling factor 1/(2p+1), and FLOP count per velocity block.
**User controls:** Prev/Next step buttons for the 4 algorithmic stages, plus a toggle for polynomial order (p=2, p=3, p=4).
**Interactivity:** Clicking stages or toggling polynomial order updates the schematic diagram, GLL node distribution visualization, and memory/FLOP metrics per velocity block.
**Animation:** Smooth highlight transitions showing data flow from global GPU pool to 64-thread shared memory block and back.

### Appendix B: Key References
- X. Zhang & C.-W. Shu, *On positivity-preserving high order discontinuous Galerkin schemes for compressible Euler equations on rectangular meshes*, J. Comput. Phys. 229 (2010).
- J. Juno, A. Hakim, J. TenBarge, E. Shi, W. Dorland, *Discontinuous Galerkin algorithms for fully kinetic plasmas*, J. Comput. Phys. 353 (2018).
- G. Gassner, *A skew-symmetric DG spectral element discretization and its relation to SBP-SAT finite difference methods*, SIAM J. Sci. Comput. 35 (2013).
- Y. Kempf et al. / M. Palmroth et al., *Vlasiator* method papers (semi-Lagrangian baseline), Living Rev. Comput. Astrophys. 4 (2018).
- M. Schlottke-Lakemper et al., *Trixi.jl* (reference Julia DG-SEM implementation).

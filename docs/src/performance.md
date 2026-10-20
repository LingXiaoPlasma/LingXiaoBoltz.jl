# Computational Performance & Benchmarking

`VlasovDG.jl` is engineered from the ground up for high-performance kinetic plasma physics, focusing on maximum arithmetic throughput, minimal DRAM memory bandwidth, and strict zero-allocation kernel execution.

---

## 1. Throughput & Scaling Metrics

In high-order Discontinuous Galerkin discretizations on phase-space tensor-product meshes, computational performance is quantified by **Degrees of Freedom per second (MDOF/s)**:

$$\text{Throughput} = \frac{N_{\text{elements}} \times (p+1)^{D_{\text{phase}}}}{\Delta t_{\text{wallclock}}}$$

where:
- $p = 3$ is the GLL polynomial degree ($p+1 = 4$ nodes per dimension).
- $D_{\text{phase}}$ is the phase-space dimensionality (e.g. 4 for 1D3V, 5 for 2D3V, 6 for 3D3V).
- Each 4D element in 1D3V contains $4^4 = 256$ degrees of freedom.
- Each 5D element in 2D3V contains $4^5 = 1,024$ degrees of freedom.
- Each 6D element in 3D3V contains $4^6 = 4,096$ degrees of freedom.

---

## 2. Memory Optimization: 2-Register Low-Storage Integrator

For high-dimensional kinetic simulations, device global memory (DRAM / HBM) capacity is often the primary operational bottleneck.

`VlasovDG.jl` implements a fused 2-register Low-Storage SSP-RK2 integrator (`:lowstorage_rk2`):

```text
Standard 3-Register SSP-RK3:
  Memory: f (state) + f0 (stage base) + rhs (global residual) = 3 registers
  Traffic: Requires writing global RHS to DRAM on each stage.

Fused Low-Storage SSP-RK2:
  Memory: f (state) + f0 (stage base) = 2 registers (rhs = 0 bytes)
  Traffic: Fuses DG spatial/velocity contractions directly into registers.
```

### Performance & Memory Comparison

| Integrator | State Registers | RHS Memory | Peak Memory (GB) | Relative Memory | Throughput (MDOF/s) | Speedup |
|---|---|---|---|---|---|---|
| **Standard SSP-RK3** | $f, f_0$ | Full Global Array | 6.12 GB | 100% | 15.25 MDOF/s | 1.00x |
| **Low-Storage SSP-RK2** | $f, f_0$ | **0 Bytes (Eliminated)** | 4.08 GB | **66.7% (-33.3%)** | **19.37 MDOF/s** | **1.27x** |

By eliminating the separate global RHS array and fusing the stage contractions directly into CPU/GPU registers, memory consumption is reduced by **33.3%** and computational throughput increases by **1.27x**.

---

## 3. Dynamic Block-Sparse Phase-Space Compression

For sparse kinetic distributions (such as solar wind foreshocks, electron beams, and magnetic reconnection exhausts), dense velocity grids waste $>90\%$ of memory on near-zero tail regions ($f < 10^{-7}$).

`VlasovDG.jl` provides dynamically adaptive block-sparse velocity grids (`create_sparse_grid_1d3v`):
- **O(1) Flat Device Tables:** `block_coords` and `neighbors` are compact 1D/2D device arrays.
- **Dynamic Lifecycle:**
  - `activate_halo_blocks!`: Dynamically activates velocity blocks when boundary flux exceeds $f_{\text{spawn}}$.
  - `prune_empty_blocks!`: Automatically reclaims memory when peak values drop below $f_{\text{prune}}$.
- **Compression Ratio:** Delivers **$>500\times$ memory reduction** for concentrated beam and shock problems without loss of distribution tail fidelity.

---

## 4. Continuous Benchmarking with `AirspeedVelocity.jl`

All performance benchmarks are organized in the `benchmark/` folder and automated using [`BenchmarkTools.jl`](https://github.com/JuliaCI/BenchmarkTools.jl) and [`AirspeedVelocity.jl`](https://github.com/MilesCranmer/AirspeedVelocity.jl).

### Running Microbenchmarks Locally

```bash
julia --project=benchmark benchmark/benchmarks.jl
```

The benchmark suite (`SUITE`) measures:
1. **Kinetic DG RHS:** 1D3V and 2D3V stage updates for both SSP-RK3 and Low-Storage RK2.
2. **Moments:** Multi-threaded atomic parallel reductions over phase space.
3. **Electrodynamics:** Hyperbolic GLM Faraday field solver and subcycled whistler propagation.
4. **Block-Sparse Lifecycle:** Dynamic block halo activation and memory compaction throughput.
5. **3D3V Core (`["3d3v"]`):** full 6D `step!` at $P=4$, reported in ms/step and MDOF/s.
6. **Allocation Gate (`["allocations"]`):** asserts that one `step!` allocates nothing that scales with the grid.
7. **Device (`["device"]`):** 2D3V `step!` on the CUDA backend; skipped when `CUDA.functional()` is false.

---

## 5. Allocation-Free Hot Path

Before M43, every stage of every stepper created fresh field-sized temporaries with
`copy`/`similar` (`Bx0`, `By0`, `Bz0`, `psi0`, the Faraday/GLM derivative scratch, the Ohm
gradients and the `B_tot` arrays). On a $4\times4\times(4,4,4)$ 2D3V grid that cost
**~820 KiB per `step!`** and became the dominant per-step memory traffic once the kernels
themselves were allocation-free.

`Simulation` now owns a `StepWorkspace` (`src/Workspace.jl`):

```julia
mutable struct StepWorkspace{FT, A, F}
    B_tot::NTuple{3, A}     # total field for Ohm's law (split background field)
    B_old::NTuple{4, A}     # (Bx, By, Bz, psi) snapshots for SSP-RK convex combinations
    dRHS::NTuple{4, A}      # Faraday/GLM right-hand sides
    d_dx::A; d_dy::A; d_dz::A; d_extra::NTuple{9, A}  # 12 shared SBP derivative slots
    R_raw; coll_bufs; A_solve                          # lazily allocated collision buffers
end
```

Every field solver takes an optional `work` keyword; `work === nothing` keeps the old
allocating path for callers that build their own arrays. The workspace is created in the
`Simulation` constructor on the simulation backend (device arrays for CUDA).

### Measured allocation (single `step!`, after two warm-up calls)

| Case | Grid | Stepper | Bytes/step | ms/step | MDOF/s |
|---|---|---|---:|---:|---:|
| 1D3V | $8\times(4,4,4)$ | `:ssprk3` | 9,568 | 9.1 | 14.5 |
| 1D3V | $8\times(4,4,4)$ | `:lowstorage_rk2` | 6,704 | 6.3 | 20.8 |
| 1D3V | $8\times(4,4,4)$ | `:poisson_rk2` | 6,704 | 6.3 | 20.9 |
| 2D3V | $4\times4\times(4,4,4)$ | `:ssprk3` | 10,064 | 99.7 | 10.5 |
| 2D3V | $4\times4\times(4,4,4)$ | `:lowstorage_rk2` | 7,056 | 68.4 | 15.3 |
| 2D3V | $8\times8\times(6,6,6)$ | `:ssprk3` | 10,064 | 1353.8 | 10.5 |
| 3D3V | $3^3\times(3,3,3)$ | `:ssprk3` | 10,064 | 328.0 | 9.1 |
| 3D3V | $3^3\times(3,3,3)$ | `:lowstorage_rk2` | 7,056 | 222.7 | 13.4 |

Measurement: Windows 11, Julia 1.13.2, KernelAbstractions 0.10 CPU backend (PoCL),
`Float64`, single-threaded run of `benchmark/benchmarks.jl`-style timing.

The residual few kilobytes come from the KernelAbstractions/PoCL launch path itself
(OpenCL argument marshalling, ~0.1–2 KiB per launch) and are **independent of the grid**:
the 2D3V 8×8×(6,6,6) case allocates exactly the same 10,064 bytes as the 4×4×(4,4,4) case.
`test/test_allocations.jl` therefore asserts both a per-step ceiling and this size
independence, which is precisely the signature of a reintroduced `similar(fields.Bx)`.
Device execution has no such overhead and `@allocated step!(sim)` is zero there.

---

### 5.1 Grid- and degree-independence of the residual

The remaining allocation is KernelAbstractions **launch overhead**, not phase-space work. It was
measured on the Phase 11 code after two warm-up calls, `dt = 1e-4`, and is independent of how many
elements the domain contains:

| Configuration | coarse grid | grid refined 2× | ratio |
| :--- | ---: | ---: | ---: |
| 1D3V `:ssprk3` | 9600 B | 9600 B | 1.00 |
| 1D3V `:lowstorage_rk2` | 6736 B | 6736 B | 1.00 |
| 2D3V `:ssprk3` | 10059 B | 10096 B | 1.00 |
| 2D3V `:lowstorage_rk2` | 7088 B | 7088 B | 1.00 |
| 3D3V `:ssprk3` | 10096 B | 10096 B | 1.00 |
| 3D3V `:lowstorage_rk2` | 7088 B | 7088 B | 1.00 |

The cost per launch grows with the workgroup, i.e. with $P^3$ velocity nodes, not with the number of
elements: at fixed $P=4$ the 1D, 2D and 3D steps cost 9.6/10.1/10.1 kB respectively, while in 2D
`:ssprk3` the sequence is 7637 B ($P=3$), 10096 B ($P=4$), 12816 B ($P=5$) — about 2.6 kB per degree
step.

**Policy.** "Allocation-free" in this package means *no allocation proportional to the phase-space
size*, which is what `test/test_alloc_scaling.jl` enforces:

1. absolute ceiling 32 kB/step at $P=4$;
2. refining every spatial direction 2× must not increase the bytes per step by more than 5 %;
3. the degree dependence must stay linear, `bytes(P+1)/bytes(P) ≤ 1.5`; a quadratic ratio would mean the
   code had reverted to per-element allocation.

An absolute-zero assertion is deliberately **not** used: it would fail on launch machinery the library
does not own, and it would not detect the failure mode that actually matters (allocation scaling with
problem size).

## 6. Backend Support Matrix

| Backend | Status | Notes |
| :--- | :--- | :--- |
| CPU (`KernelAbstractions.CPU`) | Fully supported and tested | All tests run here; PoCL backend of KernelAbstractions 0.10 |
| CUDA | Supported and tested when a device is present | `ext/VlasovDGCUDAExt.jl` provides device workspace allocation, pinned host staging, batched $5\times5$ Gram solves, device reductions and launch-configuration helpers |
| AMDGPU / Metal / oneAPI | Supported through KernelAbstractions, not tested in CI | No package-specific extension is shipped; the stubs and their weak dependencies were removed in M42 |

`test/test_gpu_backend.jl` skips itself entirely when `CUDA.functional()` is false, and the
device benchmark group stays dormant in the same situation.

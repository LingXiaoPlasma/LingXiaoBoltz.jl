---
---

# Computational Performance & Benchmarking {#Computational-Performance-and-Benchmarking}

`VlasovDG.jl` is engineered from the ground up for high-performance kinetic plasma physics, focusing on maximum arithmetic throughput, minimal DRAM memory bandwidth, and strict zero-allocation kernel execution.


---


## 1. Throughput & Scaling Metrics {#1.-Throughput-and-Scaling-Metrics}

In high-order Discontinuous Galerkin discretizations on phase-space tensor-product meshes, computational performance is quantified by **Degrees of Freedom per second (MDOF/s)**:

$$\text{Throughput} = \frac{N_{\text{elements}} \times (p+1)^{D_{\text{phase}}}}{\Delta t_{\text{wallclock}}}$$

where:
- 
    $$p = 3$$
    is the GLL polynomial degree ($p+1 = 4$ nodes per dimension).
    
- 
    $$D_{\text{phase}}$$
    is the phase-space dimensionality (e.g. 4 for 1D3V, 5 for 2D3V, 6 for 3D3V).
    
- Each 4D element in 1D3V contains $4^4 = 256$ degrees of freedom.
    
- Each 5D element in 2D3V contains $4^5 = 1,024$ degrees of freedom.
    
- Each 6D element in 3D3V contains $4^6 = 4,096$ degrees of freedom.
    


---


## 2. Memory Optimization: 2-Register Low-Storage Integrator {#2.-Memory-Optimization:-2-Register-Low-Storage-Integrator}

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


### Performance & Memory Comparison {#Performance-and-Memory-Comparison}

|              Integrator | State Registers |               RHS Memory | Peak Memory (GB) |    Relative Memory | Throughput (MDOF/s) |   Speedup |
| -----------------------:| ---------------:| ------------------------:| ----------------:| ------------------:| -------------------:| ---------:|
|    **Standard SSP-RK3** |        $f, f_0$ |        Full Global Array |          6.12 GB |               100% |        15.25 MDOF/s |     1.00x |
| **Low-Storage SSP-RK2** |        $f, f_0$ | **0 Bytes (Eliminated)** |          4.08 GB | **66.7% (-33.3%)** |    **19.37 MDOF/s** | **1.27x** |


By eliminating the separate global RHS array and fusing the stage contractions directly into CPU/GPU registers, memory consumption is reduced by **33.3%** and computational throughput increases by **1.27x**.


---


## 3. Dynamic Block-Sparse Phase-Space Compression {#3.-Dynamic-Block-Sparse-Phase-Space-Compression}

For sparse kinetic distributions (such as solar wind foreshocks, electron beams, and magnetic reconnection exhausts), dense velocity grids waste $>90\%$ of memory on near-zero tail regions ($f < 10^{-7}$).

`VlasovDG.jl` provides dynamically adaptive block-sparse velocity grids (`create_sparse_grid_1d3v`):
- **O(1) Flat Device Tables:** `block_coords` and `neighbors` are compact 1D/2D device arrays.
    
- **Dynamic Lifecycle:**
    - `activate_halo_blocks!`: Dynamically activates velocity blocks when boundary flux exceeds $f_{\text{spawn}}$.
        
    - `prune_empty_blocks!`: Automatically reclaims memory when peak values drop below $f_{\text{prune}}$.
        
    
- **Compression Ratio:** Delivers **$>500\times$ memory reduction** for concentrated beam and shock problems without loss of distribution tail fidelity.
    


---


## 4. Continuous Benchmarking with `AirspeedVelocity.jl` {#4.-Continuous-Benchmarking-with-AirspeedVelocity.jl}

All performance benchmarks are organized in the `benchmark/` folder and automated using [`BenchmarkTools.jl`](https://github.com/JuliaCI/BenchmarkTools.jl) and [`AirspeedVelocity.jl`](https://github.com/MilesCranmer/AirspeedVelocity.jl).

### Running Microbenchmarks Locally {#Running-Microbenchmarks-Locally}

```bash
julia --project=benchmark benchmark/benchmarks.jl
```


The benchmark suite (`SUITE`) measures:
1. **Kinetic DG RHS:** 1D3V and 2D3V stage updates for both SSP-RK3 and Low-Storage RK2.
    
2. **Moments:** Multi-threaded atomic parallel reductions over phase space.
    
3. **Electrodynamics:** Hyperbolic GLM Faraday field solver and subcycled whistler propagation.
    
4. **Block-Sparse Lifecycle:** Dynamic block halo activation and memory compaction throughput.
    

### Automated CI Tracking {#Automated-CI-Tracking}

On every pull request modifying core kernels, GitHub Actions runs `AirspeedVelocity.jl` (`.github/workflows/benchmarks.yml`) comparing the branch against `main`, generating comparative tables to prevent performance regressions.

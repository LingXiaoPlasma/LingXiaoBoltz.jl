---
---

# API Reference {#API-Reference}

This page documents all public and internal types, structs, and functions across `VlasovDG.jl`.
<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Normalization.HybridUnits' href='#VlasovDG.Normalization.HybridUnits'><span class="jlbinding">VlasovDG.Normalization.HybridUnits</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
HybridUnits{T<:AbstractFloat}
```


Holds the characteristic reference scales for dimensionless normalization in the hybrid-Vlasov system.

In normalized units:
- `q_i / m_i = 1`
    
- `μ₀ = 1`
    
- `e = 1`
    
- `B₀ = 1`
    
- `n₀ = 1`
    
- `v_A = 1`
    
- `Ω_ci = 1`
    
- `d_i = 1`
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Normalization.HybridUnits-Tuple{}' href='#VlasovDG.Normalization.HybridUnits-Tuple{}'><span class="jlbinding">VlasovDG.Normalization.HybridUnits</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
HybridUnits(; B0=1e-9, n0=5e6, m_i=1.67262192369e-27, q_i=1.602176634e-19, mu0=4π*1e-7, T=Float64)
```


Construct a `HybridUnits` struct with default typical solar wind parameters (B₀ = 1 nT, n₀ = 5 cm⁻³).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.BasisGLL.GLLBasis4' href='#VlasovDG.BasisGLL.GLLBasis4'><span class="jlbinding">VlasovDG.BasisGLL.GLLBasis4</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
GLLBasis4{FT}
```


Nodal Gauss-Legendre-Lobatto (GLL) basis for polynomial degree `p = 3` (4 nodes per 1D dimension). Stores coordinates `ξ`, quadrature weights `w`, inverse weights `w_inv`, the strong differentiation matrix `D`, and the weak differentiation matrix `D_weak = -M⁻¹ Dᵀ M`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.BasisGLL.gll_basis4-Union{Tuple{}, Tuple{Type{FT}}, Tuple{FT}} where FT<:AbstractFloat' href='#VlasovDG.BasisGLL.gll_basis4-Union{Tuple{}, Tuple{Type{FT}}, Tuple{FT}} where FT<:AbstractFloat'><span class="jlbinding">VlasovDG.BasisGLL.gll_basis4</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
gll_basis4(::Type{FT}=Float32) where {FT<:AbstractFloat}
```


Construct a 4-node (`p=3`) GLL basis in type `FT`. Calculations are carried out in Float64 for high accuracy before converting to `FT`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids.BlockManager' href='#VlasovDG.Grids.BlockManager'><span class="jlbinding">VlasovDG.Grids.BlockManager</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
BlockManager{AI}
```


Host-side manager for block allocation and free-list tracking.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids.HybridFields1D' href='#VlasovDG.Grids.HybridFields1D'><span class="jlbinding">VlasovDG.Grids.HybridFields1D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
HybridFields1D{FTF, A <: AbstractMatrix{FTF}}
```


Electromagnetic fields and macroscopic moments on the 1D spatial grid. Dimension of each matrix is `(4, Nx)`, matching the 4 GLL nodes per spatial element.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids.PhaseGrid1D3V' href='#VlasovDG.Grids.PhaseGrid1D3V'><span class="jlbinding">VlasovDG.Grids.PhaseGrid1D3V</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
PhaseGrid1D3V{FT}
```


Spatial and velocity grid metric constants for 1D3V phase space. Passed by value (isbits) into GPU kernels.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids.PhaseSpacePool1D3V' href='#VlasovDG.Grids.PhaseSpacePool1D3V'><span class="jlbinding">VlasovDG.Grids.PhaseSpacePool1D3V</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
PhaseSpacePool1D3V{A5 <: AbstractArray{<:AbstractFloat, 5}, AI <: AbstractMatrix{Int32}}
```


Contiguous memory pool for 4D phase-space spectral elements. Memory layout for `f`: `(4, 4, 4, 4, MaxBlocks)`, where the first 4 indices are `(vx, vy, vz, x)` GLL nodes inside the block, and the 5th index is the active block ID.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids.allocate_fields_1d-Tuple{Any, Int64}' href='#VlasovDG.Grids.allocate_fields_1d-Tuple{Any, Int64}'><span class="jlbinding">VlasovDG.Grids.allocate_fields_1d</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
allocate_fields_1d(backend, Nx::Int; FTF=Float64, Bx=1.0)
```


Allocate electromagnetic fields and moment arrays for `Nx` spatial elements on `backend`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids.create_dense_grid_1d3v-Tuple{Any}' href='#VlasovDG.Grids.create_dense_grid_1d3v-Tuple{Any}'><span class="jlbinding">VlasovDG.Grids.create_dense_grid_1d3v</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
create_dense_grid_1d3v(backend; Nx, Nv, x_bounds, v_bounds, FT=Float32, FTF=Float64, Bx=1.0, periodic_x=true)
```


Create a uniform dense 1D3V phase-space grid and initialize the block pool and neighbor table. `Nv` can be an `Int` (same for all 3 velocity dimensions) or a 3-tuple `(Nvx, Nvy, Nvz)`. `v_bounds` can be a 2-tuple `(vmin, vmax)` or a 3-tuple of 2-tuples.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids2D.HybridFields2D' href='#VlasovDG.Grids2D.HybridFields2D'><span class="jlbinding">VlasovDG.Grids2D.HybridFields2D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
HybridFields2D{FTF, A <: AbstractArray{FTF, 4}}
```


Electromagnetic fields, divergence cleaning scalar potential, and macroscopic ion moments defined on the 2D spatial grid. Array dimensions: `(4, 4, Nx, Ny)` matching the (4 × 4) 2D GLL nodes per spatial quadrilateral element.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids2D.PhaseGrid2D3V' href='#VlasovDG.Grids2D.PhaseGrid2D3V'><span class="jlbinding">VlasovDG.Grids2D.PhaseGrid2D3V</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
PhaseGrid2D3V{FT}
```


Metric and coordinate parameters for 2D3V phase-space grid (x, y, vx, vy, vz). Passed by value (isbits) into GPU kernels.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids2D.PhaseSpacePool2D3V' href='#VlasovDG.Grids2D.PhaseSpacePool2D3V'><span class="jlbinding">VlasovDG.Grids2D.PhaseSpacePool2D3V</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
PhaseSpacePool2D3V
```


Contiguous memory pool for 5D phase-space spectral elements (x, y, vx, vy, vz). Memory layout for `f`: `(4, 4, 4, 4, 4, max_blocks)`: `(vx, vy, vz, x, y)` GLL nodes inside the block, and the 6th index is the active block ID.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids2D.allocate_fields_2d-Tuple{Any, Integer, Integer}' href='#VlasovDG.Grids2D.allocate_fields_2d-Tuple{Any, Integer, Integer}'><span class="jlbinding">VlasovDG.Grids2D.allocate_fields_2d</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
allocate_fields_2d(backend, Nx, Ny; FTF=Float64, ch=1.0, cp=0.1)
```


Allocate all macroscopic electromagnetic fields and moments on target backend.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids2D.create_dense_grid_2d3v-Tuple{Any}' href='#VlasovDG.Grids2D.create_dense_grid_2d3v-Tuple{Any}'><span class="jlbinding">VlasovDG.Grids2D.create_dense_grid_2d3v</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
create_dense_grid_2d3v(backend; Nx, Ny, Nv, x_bounds, y_bounds, v_bounds, FT=Float64, FTF=Float64, qm=1.0, ch=1.0, cp=0.1, low_storage=false)
```


Create a dense 2D3V phase-space grid and allocate contiguous device memory.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids3D.HybridFields3D' href='#VlasovDG.Grids3D.HybridFields3D'><span class="jlbinding">VlasovDG.Grids3D.HybridFields3D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
HybridFields3D{FTF, A <: AbstractArray{FTF, 6}}
```


Electromagnetic fields, divergence cleaning scalar potential, and macroscopic ion moments defined on the 3D spatial grid. Array dimensions: `(4, 4, 4, Nx, Ny, Nz)` matching the (4 × 4 × 4 = 64) 3D GLL nodes per spatial hexahedral element.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids3D.PhaseGrid3D3V' href='#VlasovDG.Grids3D.PhaseGrid3D3V'><span class="jlbinding">VlasovDG.Grids3D.PhaseGrid3D3V</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
PhaseGrid3D3V{FT}
```


Metric and coordinate parameters for full 3D3V phase-space grid: spatial $(x, y, z)$ and velocity $(v_x, v_y, v_z)$. Passed by value (isbits) into GPU kernels.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids3D.PhaseSpacePool3D3V' href='#VlasovDG.Grids3D.PhaseSpacePool3D3V'><span class="jlbinding">VlasovDG.Grids3D.PhaseSpacePool3D3V</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
PhaseSpacePool3D3V
```


Contiguous memory pool for 6D phase-space spectral elements (x, y, z, vx, vy, vz). Memory layout for `f`: `(4, 4, 4, 4, 4, 4, max_blocks)`: `(vx, vy, vz, x, y, z)` GLL nodes inside the block, and the 7th index is the active block ID.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids3D.allocate_fields_3d-Tuple{Any, Integer, Integer, Integer}' href='#VlasovDG.Grids3D.allocate_fields_3d-Tuple{Any, Integer, Integer, Integer}'><span class="jlbinding">VlasovDG.Grids3D.allocate_fields_3d</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
allocate_fields_3d(backend, Nx, Ny, Nz; FTF=Float64)
```


Allocate all macroscopic 3D electromagnetic fields and moments on target backend.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Grids3D.create_dense_grid_3d3v-Tuple{Any}' href='#VlasovDG.Grids3D.create_dense_grid_3d3v-Tuple{Any}'><span class="jlbinding">VlasovDG.Grids3D.create_dense_grid_3d3v</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
create_dense_grid_3d3v(backend; Nx, Ny, Nz, Nv, x_bounds, y_bounds, z_bounds, v_bounds, FT=Float64, FTF=Float64, qm=1.0, ch=1.0, cp=0.1, low_storage=false)
```


Create a dense 3D3V phase-space grid and allocate contiguous device memory.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov.vlasov_dg_rhs!-Tuple{PhaseSpacePool1D3V, HybridFields1D, GLLBasis4, PhaseGrid1D3V, Int64}' href='#VlasovDG.KernelsVlasov.vlasov_dg_rhs!-Tuple{PhaseSpacePool1D3V, HybridFields1D, GLLBasis4, PhaseGrid1D3V, Int64}'><span class="jlbinding">VlasovDG.KernelsVlasov.vlasov_dg_rhs!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
```


Launch the 4D DG-GLL Vlasov RHS kernel across all `n_active` blocks.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov.vlasov_dg_stage_update!-Union{Tuple{FT}, Tuple{Any, Any, Any, Real, Real, Real, PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, Int64}} where FT' href='#VlasovDG.KernelsVlasov.vlasov_dg_stage_update!-Union{Tuple{FT}, Tuple{Any, Any, Any, Real, Real, Real, PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, Int64}} where FT'><span class="jlbinding">VlasovDG.KernelsVlasov.vlasov_dg_stage_update!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_stage_update!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active)
```


Execute the fused 4D DG-GLL stage update directly into `dest`: dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov.vlasov_dg_stage_update_kernel!-Tuple{Any}' href='#VlasovDG.KernelsVlasov.vlasov_dg_stage_update_kernel!-Tuple{Any}'><span class="jlbinding">VlasovDG.KernelsVlasov.vlasov_dg_stage_update_kernel!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_stage_update_kernel!
```


Fused 4D DG-GLL Vlasov kernel that computes the RHS and updates the destination array in a single pass:     dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src) Eliminates DRAM round-trip memory traffic and allows 2-register low-storage time integration.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov2D.vlasov_dg_rhs_2d!-Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4, PhaseGrid2D3V, Int64}' href='#VlasovDG.KernelsVlasov2D.vlasov_dg_rhs_2d!-Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4, PhaseGrid2D3V, Int64}'><span class="jlbinding">VlasovDG.KernelsVlasov2D.vlasov_dg_rhs_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_rhs_2d!(pool, fields, basis, grid, n_active)
```


Launch the 2D3V Vlasov RHS kernel across all active 5D blocks.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov2D.vlasov_dg_rhs_2d_kernel!-Tuple{Any}' href='#VlasovDG.KernelsVlasov2D.vlasov_dg_rhs_2d_kernel!-Tuple{Any}'><span class="jlbinding">VlasovDG.KernelsVlasov2D.vlasov_dg_rhs_2d_kernel!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_rhs_2d_kernel!
```


5D DG-GLL Vlasov RHS kernel for 2D3V phase-space elements (vx, vy, vz, x, y). Workgroup size: (4, 4, 4, 4) = 256 threads. Each workgroup processes one 5D element b, looping over the 4 nodes of y.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov2D.vlasov_dg_stage_update_2d!-Union{Tuple{FT}, Tuple{Any, Any, Any, Real, Real, Real, PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, Int64}} where FT' href='#VlasovDG.KernelsVlasov2D.vlasov_dg_stage_update_2d!-Union{Tuple{FT}, Tuple{Any, Any, Any, Real, Real, Real, PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, Int64}} where FT'><span class="jlbinding">VlasovDG.KernelsVlasov2D.vlasov_dg_stage_update_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active)
```



<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov2D.vlasov_dg_stage_update_2d_kernel!-Tuple{Any}' href='#VlasovDG.KernelsVlasov2D.vlasov_dg_stage_update_2d_kernel!-Tuple{Any}'><span class="jlbinding">VlasovDG.KernelsVlasov2D.vlasov_dg_stage_update_2d_kernel!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_stage_update_2d_kernel!
```


Fused 5D DG-GLL Vlasov kernel evaluating dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov3D.vlasov_dg_rhs_3d!-Tuple{PhaseSpacePool3D3V, HybridFields3D, GLLBasis4, PhaseGrid3D3V, Int64}' href='#VlasovDG.KernelsVlasov3D.vlasov_dg_rhs_3d!-Tuple{PhaseSpacePool3D3V, HybridFields3D, GLLBasis4, PhaseGrid3D3V, Int64}'><span class="jlbinding">VlasovDG.KernelsVlasov3D.vlasov_dg_rhs_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_rhs_3d!(pool, fields, basis, grid, n_active)
```


Launch the 6D Vlasov RHS kernel across all active blocks.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov3D.vlasov_dg_rhs_3d_kernel!-Tuple{Any}' href='#VlasovDG.KernelsVlasov3D.vlasov_dg_rhs_3d_kernel!-Tuple{Any}'><span class="jlbinding">VlasovDG.KernelsVlasov3D.vlasov_dg_rhs_3d_kernel!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_rhs_3d_kernel!
```


6D DG-GLL Vlasov RHS kernel for 3D3V phase-space elements (vx, vy, vz, x, y, z). Workgroup size: (4, 4, 4, 4) = 256 threads. Each workgroup processes one 6D element b, looping over the 16 pairs of spatial (ay, az) nodes.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov3D.vlasov_dg_stage_update_3d!-Union{Tuple{FT}, Tuple{Any, Any, Any, Real, Real, Real, PhaseSpacePool3D3V, HybridFields3D, GLLBasis4{FT}, PhaseGrid3D3V{FT}, Int64}} where FT' href='#VlasovDG.KernelsVlasov3D.vlasov_dg_stage_update_3d!-Union{Tuple{FT}, Tuple{Any, Any, Any, Real, Real, Real, PhaseSpacePool3D3V, HybridFields3D, GLLBasis4{FT}, PhaseGrid3D3V{FT}, Int64}} where FT'><span class="jlbinding">VlasovDG.KernelsVlasov3D.vlasov_dg_stage_update_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active)
```



<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsVlasov3D.vlasov_dg_stage_update_3d_kernel!-Tuple{Any}' href='#VlasovDG.KernelsVlasov3D.vlasov_dg_stage_update_3d_kernel!-Tuple{Any}'><span class="jlbinding">VlasovDG.KernelsVlasov3D.vlasov_dg_stage_update_3d_kernel!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
vlasov_dg_stage_update_3d_kernel!
```


Fused 6D DG-GLL Vlasov kernel evaluating dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver.compute_ohm_electric_field!-Union{Tuple{FTF}, Tuple{HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4, Real}} where FTF' href='#VlasovDG.FieldSolver.compute_ohm_electric_field!-Union{Tuple{FTF}, Tuple{HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4, Real}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver.compute_ohm_electric_field!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_ohm_electric_field!(fields, basis, dx_inv; Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)
```


Compute electric field E = (Ex, Ey, Ez) from Generalized Ohm's Law: E = -u_i × B + (J × B) / n - ∇Pe / n + η J


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver.faraday_rhs!-Union{Tuple{FTF}, Tuple{AbstractMatrix{FTF}, AbstractMatrix{FTF}, AbstractMatrix{FTF}, AbstractMatrix{FTF}, GLLBasis4, Real}} where FTF' href='#VlasovDG.FieldSolver.faraday_rhs!-Union{Tuple{FTF}, Tuple{AbstractMatrix{FTF}, AbstractMatrix{FTF}, AbstractMatrix{FTF}, AbstractMatrix{FTF}, GLLBasis4, Real}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver.faraday_rhs!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
faraday_rhs!(dBy, dBz, Ez, Ey, basis, dx_inv; periodic=true)
```


Evaluate Faraday's law RHS: ∂By/∂t = ∂Ez/∂x ∂Bz/∂t = -∂Ey/∂x


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver.solve_fields_subcycled!-Union{Tuple{FTF}, Tuple{HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4, Real, Real}} where FTF' href='#VlasovDG.FieldSolver.solve_fields_subcycled!-Union{Tuple{FTF}, Tuple{HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4, Real, Real}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver.solve_fields_subcycled!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
solve_fields_subcycled!(fields, basis, dx_inv, dt_macro; n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0_arr=nothing)
```


Subcycle Faraday's and Generalized Ohm's laws over macro step `dt_macro` using SSP-RK3 with `n_sub` steps. Ion moments (n, u) remain frozen during the subcycling.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver.solve_poisson_1d!-Union{Tuple{FTF}, Tuple{AbstractMatrix{FTF}, AbstractMatrix{FTF}, Real, GLLBasis4}} where FTF' href='#VlasovDG.FieldSolver.solve_poisson_1d!-Union{Tuple{FTF}, Tuple{AbstractMatrix{FTF}, AbstractMatrix{FTF}, Real, GLLBasis4}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver.solve_poisson_1d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
solve_poisson_1d!(Ex, n, dx, basis; q=-1.0, n0=1.0)
```


Solve the 1D electrostatic Poisson equation on a periodic DG-GLL grid:     ∂Ex/∂x = q * (n - n0) with zero net mean field condition ∫ Ex dx = 0. Uses exact degree-4 polynomial antiderivative integration on GLL nodes, ensuring C⁰ continuity and eliminating numerical grid-scale oscillations.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver.spatial_derivative_gll!-Union{Tuple{FT}, Tuple{AbstractMatrix{FT}, AbstractMatrix{FT}, GLLBasis4, Real}} where FT' href='#VlasovDG.FieldSolver.spatial_derivative_gll!-Union{Tuple{FT}, Tuple{AbstractMatrix{FT}, AbstractMatrix{FT}, GLLBasis4, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSolver.spatial_derivative_gll!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
spatial_derivative_gll!(dU, U, basis, dx_inv; periodic=true)
```


Compute the 1D DG-GLL spatial derivative dU/dx of an array `U` of size `(4, Nx)`. Uses strong DG-GLL form with central interface flux.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver2D.compute_ohm_electric_field_2d!-Union{Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4, Real, Real}} where FTF' href='#VlasovDG.FieldSolver2D.compute_ohm_electric_field_2d!-Union{Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4, Real, Real}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver2D.compute_ohm_electric_field_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_ohm_electric_field_2d!(fields, basis, dx_inv, dy_inv; Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)
```


Compute 2D Generalized Ohm's Law: E = - u_i × B + (J × B) / n - ∇P_e / n + η J with 2D curl: J = ∇ × B = (∂Bz/∂y, -∂Bz/∂x, ∂By/∂x - ∂Bx/∂y).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver2D.faraday_glm_rhs_2d!-Union{Tuple{FTF}, Tuple{AbstractArray{FTF, 4}, AbstractArray{FTF, 4}, AbstractArray{FTF, 4}, AbstractArray{FTF, 4}, HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4, PhaseGrid2D3V}} where FTF' href='#VlasovDG.FieldSolver2D.faraday_glm_rhs_2d!-Union{Tuple{FTF}, Tuple{AbstractArray{FTF, 4}, AbstractArray{FTF, 4}, AbstractArray{FTF, 4}, AbstractArray{FTF, 4}, HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4, PhaseGrid2D3V}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver2D.faraday_glm_rhs_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
faraday_glm_rhs_2d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic=true)
```


Evaluate 2D Faraday's Law with Hyperbolic Divergence Cleaning (Dedner et al. GLM): ∂Bx/∂t = -∂Ez/∂y - ∂ψ/∂x ∂By/∂t =  ∂Ez/∂x - ∂ψ/∂y ∂Bz/∂t =  ∂Ex/∂y - ∂Ey/∂x ∂ψ/∂t  = -c_h² (∂Bx/∂x + ∂By/∂y) - (c_h² / c_p²) ψ


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver2D.solve_fields_subcycled_2d!-Union{Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4, PhaseGrid2D3V, Real}} where FTF' href='#VlasovDG.FieldSolver2D.solve_fields_subcycled_2d!-Union{Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4, PhaseGrid2D3V, Real}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver2D.solve_fields_subcycled_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
solve_fields_subcycled_2d!(fields, basis, grid, dt_macro; n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)
```


Subcycle 2D Faraday's law + GLM and Generalized Ohm's law over macro time step `dt_macro` using SSP-RK3.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver2D.spatial_derivative_gll_2d_x!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 4}, AbstractArray{FT, 4}, GLLBasis4, Real}} where FT' href='#VlasovDG.FieldSolver2D.spatial_derivative_gll_2d_x!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 4}, AbstractArray{FT, 4}, GLLBasis4, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSolver2D.spatial_derivative_gll_2d_x!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
spatial_derivative_gll_2d_x!(du_dx, u, basis, dx_inv; periodic=true)
```


Compute ∂u/∂x on 2D GLL quadrilateral elements using DG weak formulation with central numerical flux: du_dx = (2 / Δx) [ Dw_x u + surface_flux_x ]


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver2D.spatial_derivative_gll_2d_y!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 4}, AbstractArray{FT, 4}, GLLBasis4, Real}} where FT' href='#VlasovDG.FieldSolver2D.spatial_derivative_gll_2d_y!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 4}, AbstractArray{FT, 4}, GLLBasis4, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSolver2D.spatial_derivative_gll_2d_y!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
spatial_derivative_gll_2d_y!(du_dy, u, basis, dy_inv; periodic=true)
```


Compute ∂u/∂y on 2D GLL quadrilateral elements using DG weak formulation with central numerical flux: du_dy = (2 / Δy) [ D_y u + surface_sat_y ]


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver3D.compute_ohm_electric_field_3d!-Union{Tuple{FTF}, Tuple{HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4, Real, Real, Real}} where FTF' href='#VlasovDG.FieldSolver3D.compute_ohm_electric_field_3d!-Union{Tuple{FTF}, Tuple{HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4, Real, Real, Real}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver3D.compute_ohm_electric_field_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_ohm_electric_field_3d!(fields, basis, dx_inv, dy_inv, dz_inv; Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing)
```


Compute 3D Generalized Ohm's Law: E = - u_i × B_tot + (J × B_tot) / n - ∇P_e / n + η J with 3D curl: J = ∇ × B1 = (∂Bz/∂y - ∂By/∂z, ∂Bx/∂z - ∂Bz/∂x, ∂By/∂x - ∂Bx/∂y).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver3D.faraday_glm_rhs_3d!-Union{Tuple{FTF}, Tuple{AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4, PhaseGrid3D3V}} where FTF' href='#VlasovDG.FieldSolver3D.faraday_glm_rhs_3d!-Union{Tuple{FTF}, Tuple{AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4, PhaseGrid3D3V}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver3D.faraday_glm_rhs_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
faraday_glm_rhs_3d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic=true)
```


Evaluate 3D Faraday's Law with Hyperbolic Divergence Cleaning (Dedner et al. GLM): ∂Bx/∂t = -(∂Ez/∂y - ∂Ey/∂z) - ∂ψ/∂x ∂By/∂t = -(∂Ex/∂z - ∂Ez/∂x) - ∂ψ/∂y ∂Bz/∂t = -(∂Ey/∂x - ∂Ex/∂y) - ∂ψ/∂z ∂ψ/∂t  = -c_h² (∂Bx/∂x + ∂By/∂y + ∂Bz/∂z) - (c_h² / c_p²) ψ


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver3D.solve_fields_subcycled_3d!-Union{Tuple{FTF}, Tuple{HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4, PhaseGrid3D3V, Real}} where FTF' href='#VlasovDG.FieldSolver3D.solve_fields_subcycled_3d!-Union{Tuple{FTF}, Tuple{HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4, PhaseGrid3D3V, Real}} where FTF'><span class="jlbinding">VlasovDG.FieldSolver3D.solve_fields_subcycled_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
solve_fields_subcycled_3d!(fields, basis, grid, dt_macro; n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing)
```


Subcycle 3D Faraday's law + GLM and Generalized Ohm's law over macro time step `dt_macro` using SSP-RK3.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_x!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, AbstractArray{FT, 6}, GLLBasis4, Real}} where FT' href='#VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_x!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, AbstractArray{FT, 6}, GLLBasis4, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_x!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
spatial_derivative_gll_3d_x!(du_dx, u, basis, dx_inv; periodic=true)
```


Compute ∂u/∂x on 3D GLL hexahedral elements using DG weak formulation with central numerical flux: du_dx = (2 / Δx) [ D_x u + surface_sat_x ]


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_y!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, AbstractArray{FT, 6}, GLLBasis4, Real}} where FT' href='#VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_y!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, AbstractArray{FT, 6}, GLLBasis4, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_y!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
spatial_derivative_gll_3d_y!(du_dy, u, basis, dy_inv; periodic=true)
```


Compute ∂u/∂y on 3D GLL hexahedral elements.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_z!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, AbstractArray{FT, 6}, GLLBasis4, Real}} where FT' href='#VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_z!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, AbstractArray{FT, 6}, GLLBasis4, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSolver3D.spatial_derivative_gll_3d_z!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
spatial_derivative_gll_3d_z!(du_dz, u, basis, dz_inv; periodic=true)
```


Compute ∂u/∂z on 3D GLL hexahedral elements.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsLimiter.zhang_shu_limiter!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 5}, GLLBasis4{FT}, Int64}} where FT' href='#VlasovDG.KernelsLimiter.zhang_shu_limiter!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 5}, GLLBasis4{FT}, Int64}} where FT'><span class="jlbinding">VlasovDG.KernelsLimiter.zhang_shu_limiter!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
zhang_shu_limiter!(f_array, basis, n_active; eps_tiny=1e-10)
zhang_shu_limiter!(pool, basis, n_active; eps_tiny=1e-10)
```


Apply the branchless Zhang-Shu positivity limiter to all active 4D elements in 1D3V.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsLimiter.zhang_shu_limiter_2d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, GLLBasis4{FT}, Int64}} where FT' href='#VlasovDG.KernelsLimiter.zhang_shu_limiter_2d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, GLLBasis4{FT}, Int64}} where FT'><span class="jlbinding">VlasovDG.KernelsLimiter.zhang_shu_limiter_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
zhang_shu_limiter_2d!(f_array, basis, n_active; eps_tiny=1e-10)
zhang_shu_limiter_2d!(pool, basis, n_active; eps_tiny=1e-10)
```


Apply the branchless Zhang-Shu positivity limiter to all active 5D elements in 2D3V. Conserves cell-integrated ion mass to machine precision while enforcing f &gt;= 0.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsLimiter.zhang_shu_limiter_3d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 7}, GLLBasis4{FT}, Int64}} where FT' href='#VlasovDG.KernelsLimiter.zhang_shu_limiter_3d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 7}, GLLBasis4{FT}, Int64}} where FT'><span class="jlbinding">VlasovDG.KernelsLimiter.zhang_shu_limiter_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
zhang_shu_limiter_3d!(f_array, basis, n_active; eps_tiny=1e-10)
zhang_shu_limiter_3d!(pool, basis, n_active; eps_tiny=1e-10)
```


Apply the branchless Zhang-Shu positivity limiter to all active 6D elements in 3D3V. Preserves total ion mass while strictly ensuring f &gt;= 0.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsMoments.compute_moments!-Tuple{HybridFields1D, PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, BlockManager}' href='#VlasovDG.KernelsMoments.compute_moments!-Tuple{HybridFields1D, PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, BlockManager}'><span class="jlbinding">VlasovDG.KernelsMoments.compute_moments!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_moments!(fields, pool, basis, grid, mgr; n_floor=1e-4)
compute_moments!(fields, pool, basis, grid; n_floor=1e-4)
```


Convenience overloads taking BlockManager or defaulting to all allocated blocks in pool.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsMoments.compute_moments!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, PhaseSpacePool1D3V, GLLBasis4{FT}, PhaseGrid1D3V{FT}, Int64}} where {FTF, FT}' href='#VlasovDG.KernelsMoments.compute_moments!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, PhaseSpacePool1D3V, GLLBasis4{FT}, PhaseGrid1D3V{FT}, Int64}} where {FTF, FT}'><span class="jlbinding">VlasovDG.KernelsMoments.compute_moments!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_moments!(fields, pool, basis, grid, n_active; n_floor=1e-4)
```


Reduce macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from phase space distribution `f`. Zeroes out moment buffers, accumulates block contributions in type `FTF`, and divides by `max(n, n_floor)`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsMoments2D.compute_moments_2d!-Tuple{HybridFields2D, PhaseSpacePool2D3V, GLLBasis4, PhaseGrid2D3V}' href='#VlasovDG.KernelsMoments2D.compute_moments_2d!-Tuple{HybridFields2D, PhaseSpacePool2D3V, GLLBasis4, PhaseGrid2D3V}'><span class="jlbinding">VlasovDG.KernelsMoments2D.compute_moments_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_moments_2d!(fields, pool, basis, grid; n_floor=1e-4)
```


Convenience overload automatically determining active element count from pool size.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsMoments2D.compute_moments_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, PhaseSpacePool2D3V, GLLBasis4{FT}, PhaseGrid2D3V{FT}, Int64}} where {FTF, FT}' href='#VlasovDG.KernelsMoments2D.compute_moments_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, PhaseSpacePool2D3V, GLLBasis4{FT}, PhaseGrid2D3V{FT}, Int64}} where {FTF, FT}'><span class="jlbinding">VlasovDG.KernelsMoments2D.compute_moments_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor=1e-4)
```


Reduce 2D macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from 5D distribution `f`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsMoments2D.compute_moments_2d_kernel!-Tuple{Any}' href='#VlasovDG.KernelsMoments2D.compute_moments_2d_kernel!-Tuple{Any}'><span class="jlbinding">VlasovDG.KernelsMoments2D.compute_moments_2d_kernel!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_moments_2d_kernel!
```


Compute 2D macroscopic ion moments (n, ux, uy, uz) from 5D phase space distribution f: f layout: (vx, vy, vz, x, y, b).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsMoments3D.compute_moments_3d!-Tuple{HybridFields3D, PhaseSpacePool3D3V, GLLBasis4, PhaseGrid3D3V}' href='#VlasovDG.KernelsMoments3D.compute_moments_3d!-Tuple{HybridFields3D, PhaseSpacePool3D3V, GLLBasis4, PhaseGrid3D3V}'><span class="jlbinding">VlasovDG.KernelsMoments3D.compute_moments_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_moments_3d!(fields, pool, basis, grid; n_floor=1e-4)
```


Convenience overload automatically determining active block count.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsMoments3D.compute_moments_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, PhaseSpacePool3D3V, GLLBasis4{FT}, PhaseGrid3D3V{FT}, Int64}} where {FTF, FT}' href='#VlasovDG.KernelsMoments3D.compute_moments_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, PhaseSpacePool3D3V, GLLBasis4{FT}, PhaseGrid3D3V{FT}, Int64}} where {FTF, FT}'><span class="jlbinding">VlasovDG.KernelsMoments3D.compute_moments_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor=1e-4)
```


Reduce 3D macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from 6D distribution `f`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.KernelsMoments3D.compute_moments_3d_kernel!-Tuple{Any}' href='#VlasovDG.KernelsMoments3D.compute_moments_3d_kernel!-Tuple{Any}'><span class="jlbinding">VlasovDG.KernelsMoments3D.compute_moments_3d_kernel!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_moments_3d_kernel!
```


Compute 3D macroscopic ion moments (n, ux, uy, uz) from 6D phase space distribution f: f layout: (vx, vy, vz, x, y, z, b). Workgroup size: (4, 4, 4, 4) = 256 threads. Each workgroup processes one 6D block b, looping over the 16 spatial (ay, az) node pairs.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.AbstractBoundaryCondition' href='#VlasovDG.Boundaries.AbstractBoundaryCondition'><span class="jlbinding">VlasovDG.Boundaries.AbstractBoundaryCondition</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
AbstractBoundaryCondition
```


Abstract supertype for directional boundary conditions in multi-dimensional domains.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.BoundaryCondition1D' href='#VlasovDG.Boundaries.BoundaryCondition1D'><span class="jlbinding">VlasovDG.Boundaries.BoundaryCondition1D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
BoundaryCondition1D
```


Specification of spatial boundary conditions for the 1D hybrid-Vlasov system. Options for `left` and `right`:
- `:periodic`
    
- `:inflow` (requires `n_sw`, `u_sw`, `vth_sw`, `B_sw`)
    
- `:outflow` (zero-gradient)
    
- `:reflecting` (specular wall: vx -&gt; -vx)
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.ConductingWallBoundary' href='#VlasovDG.Boundaries.ConductingWallBoundary'><span class="jlbinding">VlasovDG.Boundaries.ConductingWallBoundary</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
ConductingWallBoundary <: AbstractBoundaryCondition
```


Conducting wall boundary: normal magnetic field perturbation zeroed, tangential electric field zeroed, and specular reflection of charged particles.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.DomainBoundaries2D' href='#VlasovDG.Boundaries.DomainBoundaries2D'><span class="jlbinding">VlasovDG.Boundaries.DomainBoundaries2D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
DomainBoundaries2D
```


Specification of directional boundary conditions on 2D domain faces:
- `x_min`, `x_max`: Boundary conditions on $x = x_{\min}$ and $x = x_{\max}$
    
- `y_min`, `y_max`: Boundary conditions on $y = y_{\min}$ and $y = y_{\max}$
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.DomainBoundaries3D' href='#VlasovDG.Boundaries.DomainBoundaries3D'><span class="jlbinding">VlasovDG.Boundaries.DomainBoundaries3D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
DomainBoundaries3D
```


Specification of directional boundary conditions on 3D domain faces:
- `x_min`, `x_max`: Faces at $x = x_{\min}$ and $x = x_{\max}$
    
- `y_min`, `y_max`: Faces at $y = y_{\min}$ and $y = y_{\max}$
    
- `z_min`, `z_max`: Faces at $z = z_{\min}$ and $z = z_{\max}$
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.InflowBoundary' href='#VlasovDG.Boundaries.InflowBoundary'><span class="jlbinding">VlasovDG.Boundaries.InflowBoundary</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
InflowBoundary{FT} <: AbstractBoundaryCondition
```


Super-Alfvénic plasma inflow boundary condition injecting shifted Maxwellian distribution and external electromagnetic perturbation.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.OutflowBoundary' href='#VlasovDG.Boundaries.OutflowBoundary'><span class="jlbinding">VlasovDG.Boundaries.OutflowBoundary</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
OutflowBoundary <: AbstractBoundaryCondition
```


Outflow / non-reflecting / zero-gradient boundary condition.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.PeriodicBoundary' href='#VlasovDG.Boundaries.PeriodicBoundary'><span class="jlbinding">VlasovDG.Boundaries.PeriodicBoundary</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
PeriodicBoundary <: AbstractBoundaryCondition
```


Periodic wrapping across opposing domain faces.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.apply_boundary_conditions!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, PhaseSpacePool1D3V, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BoundaryCondition1D{FT}}} where {FTF, FT}' href='#VlasovDG.Boundaries.apply_boundary_conditions!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, PhaseSpacePool1D3V, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BoundaryCondition1D{FT}}} where {FTF, FT}'><span class="jlbinding">VlasovDG.Boundaries.apply_boundary_conditions!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_boundary_conditions!(fields, pool, basis, grid, bc)
```


Apply boundary conditions to fields and boundary elements. Fills `pool.f_bc_left` and `pool.f_bc_right` for boundary faces, and enforces boundary values on `fields.By` and `fields.Bz`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.apply_domain_boundaries_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, PhaseSpacePool2D3V, GLLBasis4{FT}, PhaseGrid2D3V{FT}, DomainBoundaries2D, Integer}} where {FTF, FT}' href='#VlasovDG.Boundaries.apply_domain_boundaries_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, PhaseSpacePool2D3V, GLLBasis4{FT}, PhaseGrid2D3V{FT}, DomainBoundaries2D, Integer}} where {FTF, FT}'><span class="jlbinding">VlasovDG.Boundaries.apply_domain_boundaries_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_domain_boundaries_2d!(fields, pool, basis, grid, bcs, n_active)
```


Apply directional domain boundary conditions to 2D hybrid fields and kinetic distribution function buffers.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.apply_domain_boundaries_2d_fields!-Union{Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, DomainBoundaries2D}} where FTF' href='#VlasovDG.Boundaries.apply_domain_boundaries_2d_fields!-Union{Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, DomainBoundaries2D}} where FTF'><span class="jlbinding">VlasovDG.Boundaries.apply_domain_boundaries_2d_fields!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_domain_boundaries_2d_fields!(fields, bcs)
```


Apply directional domain boundary conditions to 2D electromagnetic fields:
- `x_min`: Inflow pinning to `B1_ext` and `Ez = -u0 × B1`, or Outflow zero-gradient
    
- `x_max`: Outflow zero-gradient or ConductingWall
    
- `y_min`, `y_max`: Inflow pinning or Outflow zero-gradient allowing bent field lines to exit freely
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.apply_domain_boundaries_3d!' href='#VlasovDG.Boundaries.apply_domain_boundaries_3d!'><span class="jlbinding">VlasovDG.Boundaries.apply_domain_boundaries_3d!</span></a> <Badge type="info" class="jlObjectType jlFunction" text="Function" /></summary>



```julia
apply_domain_boundaries_3d!(fields, pool, basis, grid, bcs, n_active)
```


Convenience overload applying directional boundary conditions to 3D fields and pool.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Boundaries.apply_domain_boundaries_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FT, 7}, AbstractMatrix{<:Integer}, GLLBasis4{FT}, DomainBoundaries3D, Integer}} where {FTF, FT}' href='#VlasovDG.Boundaries.apply_domain_boundaries_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FT, 7}, AbstractMatrix{<:Integer}, GLLBasis4{FT}, DomainBoundaries3D, Integer}} where {FTF, FT}'><span class="jlbinding">VlasovDG.Boundaries.apply_domain_boundaries_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_domain_boundaries_3d!(Bx, By, Bz, psi, f, block_coords, basis, bcs, n_active; grid=nothing)
```


Apply directional domain boundary conditions to 3D fields and distribution function.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSplitting.evaluate_background_field-Union{Tuple{FT}, Tuple{DipoleField{FT}, Real, Real}, Tuple{DipoleField{FT}, Real, Real, Real}} where FT' href='#VlasovDG.FieldSplitting.evaluate_background_field-Union{Tuple{FT}, Tuple{DipoleField{FT}, Real, Real}, Tuple{DipoleField{FT}, Real, Real, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSplitting.evaluate_background_field</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
evaluate_background_field(field::DipoleField{FT}, x, y, z=0.0) where FT
```


Evaluate regularized dipole magnetic field at coordinate `(x, y, z)`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSplitting.evaluate_background_field-Union{Tuple{FT}, Tuple{LineDipole2D{FT}, Real, Real}, Tuple{LineDipole2D{FT}, Real, Real, Real}} where FT' href='#VlasovDG.FieldSplitting.evaluate_background_field-Union{Tuple{FT}, Tuple{LineDipole2D{FT}, Real, Real}, Tuple{LineDipole2D{FT}, Real, Real, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSplitting.evaluate_background_field</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
evaluate_background_field(field::LineDipole2D{FT}, x, y, z=0.0) where FT
```


Evaluate 2D line dipole magnetic field at coordinate `(x, y)`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSplitting.evaluate_background_field-Union{Tuple{FT}, Tuple{UniformBackgroundField{FT}, Real, Real}, Tuple{UniformBackgroundField{FT}, Real, Real, Real}} where FT' href='#VlasovDG.FieldSplitting.evaluate_background_field-Union{Tuple{FT}, Tuple{UniformBackgroundField{FT}, Real, Real}, Tuple{UniformBackgroundField{FT}, Real, Real, Real}} where FT'><span class="jlbinding">VlasovDG.FieldSplitting.evaluate_background_field</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
evaluate_background_field(field::UniformBackgroundField{FT}, x, y, z=0.0) where FT
```


Evaluate uniform background field at point `(x, y, z)`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSplitting.fill_background_field_1d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 3}, AbstractBackgroundField, PhaseGrid1D3V, GLLBasis4}} where FT' href='#VlasovDG.FieldSplitting.fill_background_field_1d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 3}, AbstractBackgroundField, PhaseGrid1D3V, GLLBasis4}} where FT'><span class="jlbinding">VlasovDG.FieldSplitting.fill_background_field_1d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
fill_background_field_1d!(B0_arr, field::AbstractBackgroundField, grid::PhaseGrid1D3V{FT}, basis::GLLBasis4{FT})
```


Populate 1D GLL nodal array with background magnetic field $\mathbf{B}_0(x)$.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSplitting.fill_background_field_2d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 4}, AbstractArray{FT, 4}, AbstractArray{FT, 4}, AbstractBackgroundField, PhaseGrid2D3V, GLLBasis4}} where FT' href='#VlasovDG.FieldSplitting.fill_background_field_2d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 4}, AbstractArray{FT, 4}, AbstractArray{FT, 4}, AbstractBackgroundField, PhaseGrid2D3V, GLLBasis4}} where FT'><span class="jlbinding">VlasovDG.FieldSplitting.fill_background_field_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
fill_background_field_2d!(B0x, B0y, B0z, field::AbstractBackgroundField, grid::PhaseGrid2D3V, basis::GLLBasis4)
```


Populate 2D GLL nodal arrays with background magnetic field $\mathbf{B}_0(x, y)$.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.FieldSplitting.fill_background_field_3d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, AbstractArray{FT, 6}, AbstractArray{FT, 6}, AbstractBackgroundField, Real, Real, Integer, Real, Real, Integer, Real, Real, Integer, GLLBasis4}} where FT' href='#VlasovDG.FieldSplitting.fill_background_field_3d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 6}, AbstractArray{FT, 6}, AbstractArray{FT, 6}, AbstractBackgroundField, Real, Real, Integer, Real, Real, Integer, Real, Real, Integer, GLLBasis4}} where FT'><span class="jlbinding">VlasovDG.FieldSplitting.fill_background_field_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
fill_background_field_3d!(B0x, B0y, B0z, field::AbstractBackgroundField, xmin, xmax, Nx, ymin, ymax, Ny, zmin, zmax, Nz, basis::GLLBasis4)
```


Populate 3D GLL nodal arrays of size `(4, 4, 4, Nx, Ny, Nz)` with background magnetic field $\mathbf{B}_0(x, y, z)$.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.SphericalObstacle' href='#VlasovDG.Obstacles.SphericalObstacle'><span class="jlbinding">VlasovDG.Obstacles.SphericalObstacle</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
SphericalObstacle{FT}
```


Immersed spherical body (e.g. planet, moon, spacecraft) placed within the computational domain.

**Fields**
- `center::SVector{3, FT}`: Obstacle center position $(x_B, y_B, z_B)$
    
- `radius::FT`: Physical obstacle radius $R_B$
    
- `particle_bc::Symbol`: Particle surface interaction (`:absorbing`, `:specular`, `:thermal`)
    
- `field_bc::Symbol`: Electromagnetic core boundary condition (`:conducting`, `:dielectric`)
    
- `core_resistivity::FT`: Core plasma resistivity $ta_{	ext{core}}$
    
- `surface_temp::FT`: Surface temperature for thermal emission / neutralization
    
- `penalization_rate::FT`: Volume penalization damping rate for conducting boundary (default 0.05)
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.apply_obstacle_fields_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, SphericalObstacle{FT}, PhaseGrid2D3V{FT}, GLLBasis4{FT}}} where {FTF, FT}' href='#VlasovDG.Obstacles.apply_obstacle_fields_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, SphericalObstacle{FT}, PhaseGrid2D3V{FT}, GLLBasis4{FT}}} where {FTF, FT}'><span class="jlbinding">VlasovDG.Obstacles.apply_obstacle_fields_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_obstacle_fields_2d!(fields, obs, grid, basis)
```


Apply obstacle electrodynamic boundary conditions to 2D hybrid fields:
- `:conducting` (or `:superconducting`): Smooth Brinkman Volume Penalization. Electric fields and potential ψ are smoothly damped to 0 inside the obstacle body using a C¹ interior mollifier χ(r) ∈ [0, 1] over transition width δ = min(R_B, 1.5 max(Δx, Δy)). Perturbation magnetic fields B₁ are exponentially damped in the core with rate `obs.penalization_rate`, ensuring &gt;99.8% magnetic shielding with zero Gibbs ringing and no whistler grid-scale patches.
    
- `:dielectric`: Insulating core. Electric fields and potential ψ are smoothly damped to 0 inside the obstacle body via mollifier χ(r), while magnetic fields B₁ penetrate freely.
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.apply_obstacle_fields_3d!-Tuple{HybridFields3D, SphericalObstacle, PhaseGrid3D3V, GLLBasis4}' href='#VlasovDG.Obstacles.apply_obstacle_fields_3d!-Tuple{HybridFields3D, SphericalObstacle, PhaseGrid3D3V, GLLBasis4}'><span class="jlbinding">VlasovDG.Obstacles.apply_obstacle_fields_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_obstacle_fields_3d!(fields, obs, grid, basis)
```


Apply obstacle electrodynamic boundary conditions to 3D hybrid fields.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.apply_obstacle_fields_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, SphericalObstacle{FT}, Real, Real, Real, Real, Real, Real, GLLBasis4{FT}}} where {FTF, FT}' href='#VlasovDG.Obstacles.apply_obstacle_fields_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, AbstractArray{FTF, 6}, SphericalObstacle{FT}, Real, Real, Real, Real, Real, Real, GLLBasis4{FT}}} where {FTF, FT}'><span class="jlbinding">VlasovDG.Obstacles.apply_obstacle_fields_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_obstacle_fields_3d!(Bx, By, Bz, Ex, Ey, Ez, psi, obs, xmin, ymin, zmin, dx, dy, dz, basis)
```


Apply obstacle electrodynamic boundary conditions to 3D hybrid fields:
- `:conducting` (or `:superconducting`): Smooth Brinkman Volume Penalization with interior mollifier.
    
- `:dielectric`: Smooth damping of electric fields with magnetic field penetration.
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.apply_obstacle_particles_2d!-Union{Tuple{FT}, Tuple{PhaseSpacePool2D3V, SphericalObstacle{FT}, PhaseGrid2D3V{FT}, GLLBasis4{FT}, Integer}} where FT' href='#VlasovDG.Obstacles.apply_obstacle_particles_2d!-Union{Tuple{FT}, Tuple{PhaseSpacePool2D3V, SphericalObstacle{FT}, PhaseGrid2D3V{FT}, GLLBasis4{FT}, Integer}} where FT'><span class="jlbinding">VlasovDG.Obstacles.apply_obstacle_particles_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_obstacle_particles_2d!(pool, obs, grid, basis, n_active)
```


Apply obstacle particle boundary conditions to the 2D3V distribution function. Inside the obstacle body ($r \le R_B$), particles are absorbed (or reflected/neutralized).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.apply_obstacle_particles_3d!' href='#VlasovDG.Obstacles.apply_obstacle_particles_3d!'><span class="jlbinding">VlasovDG.Obstacles.apply_obstacle_particles_3d!</span></a> <Badge type="info" class="jlObjectType jlFunction" text="Function" /></summary>



```julia
apply_obstacle_particles_3d!(pool, obs, grid, basis, n_active)
```


Apply obstacle particle absorption to 3D3V phase-space pool.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.apply_obstacle_particles_3d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 7}, AbstractMatrix{<:Integer}, SphericalObstacle{FT}, Real, Real, Real, Real, Real, Real, GLLBasis4{FT}, Integer}} where FT' href='#VlasovDG.Obstacles.apply_obstacle_particles_3d!-Union{Tuple{FT}, Tuple{AbstractArray{FT, 7}, AbstractMatrix{<:Integer}, SphericalObstacle{FT}, Real, Real, Real, Real, Real, Real, GLLBasis4{FT}, Integer}} where FT'><span class="jlbinding">VlasovDG.Obstacles.apply_obstacle_particles_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
apply_obstacle_particles_3d!(f, block_coords, obs, xmin, ymin, zmin, dx, dy, dz, basis, n_active)
```


Apply obstacle particle absorption to 3D3V distribution function.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.is_inside_obstacle-Union{Tuple{FT}, Tuple{SphericalObstacle{FT}, Real, Real}, Tuple{SphericalObstacle{FT}, Real, Real, Real}} where FT' href='#VlasovDG.Obstacles.is_inside_obstacle-Union{Tuple{FT}, Tuple{SphericalObstacle{FT}, Real, Real}, Tuple{SphericalObstacle{FT}, Real, Real, Real}} where FT'><span class="jlbinding">VlasovDG.Obstacles.is_inside_obstacle</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
is_inside_obstacle(obs::SphericalObstacle{FT}, x, y, z=0.0) -> Bool
```


Return `true` if position $(x, y, z)$ lies strictly on or inside the obstacle body.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.obstacle_distance-Union{Tuple{FT}, Tuple{SphericalObstacle{FT}, Real, Real}, Tuple{SphericalObstacle{FT}, Real, Real, Real}} where FT' href='#VlasovDG.Obstacles.obstacle_distance-Union{Tuple{FT}, Tuple{SphericalObstacle{FT}, Real, Real}, Tuple{SphericalObstacle{FT}, Real, Real, Real}} where FT'><span class="jlbinding">VlasovDG.Obstacles.obstacle_distance</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
obstacle_distance(obs::SphericalObstacle{FT}, x, y, z=0.0) -> FT
```


Signed distance function $\phi(\mathbf{x}) = \|\mathbf{x} - \mathbf{x}_B\| - R_B$. Negative inside the body, positive in the plasma domain.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Obstacles.obstacle_normal-Union{Tuple{FT}, Tuple{SphericalObstacle{FT}, Real, Real}, Tuple{SphericalObstacle{FT}, Real, Real, Real}} where FT' href='#VlasovDG.Obstacles.obstacle_normal-Union{Tuple{FT}, Tuple{SphericalObstacle{FT}, Real, Real}, Tuple{SphericalObstacle{FT}, Real, Real, Real}} where FT'><span class="jlbinding">VlasovDG.Obstacles.obstacle_normal</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
obstacle_normal(obs::SphericalObstacle{FT}, x, y, z=0.0) -> SVector{3, FT}
```


Compute outward unit normal vector pointing away from the obstacle center.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.compute_vlasov_dt-Union{Tuple{FT}, Tuple{PhaseGrid1D3V{FT}, HybridFields1D, GLLBasis4{FT}}} where FT' href='#VlasovDG.TimeIntegration.compute_vlasov_dt-Union{Tuple{FT}, Tuple{PhaseGrid1D3V{FT}, HybridFields1D, GLLBasis4{FT}}} where FT'><span class="jlbinding">VlasovDG.TimeIntegration.compute_vlasov_dt</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_vlasov_dt(grid, fields, basis; c_cfl=0.3, p=3)
```


Compute the stable explicit time step for the 4D unsplit Vlasov solver. Δt_V = [C_cfl / (2p + 1)] * [ v_max / Δx + ∑ (a_max,d / Δv_d) ]⁻¹


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.compute_vlasov_dt-Union{Tuple{FT}, Tuple{PhaseGrid2D3V{FT}, HybridFields2D, GLLBasis4{FT}}} where FT' href='#VlasovDG.TimeIntegration.compute_vlasov_dt-Union{Tuple{FT}, Tuple{PhaseGrid2D3V{FT}, HybridFields2D, GLLBasis4{FT}}} where FT'><span class="jlbinding">VlasovDG.TimeIntegration.compute_vlasov_dt</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_vlasov_dt(grid::PhaseGrid2D3V, fields::HybridFields2D, basis::GLLBasis4; c_cfl=0.3, p=3, B0x=nothing, B0y=nothing, B0z=nothing)
```


Compute the stable explicit time step for the 5D (2D3V) unsplit Vlasov solver: Δt_V = [C_cfl / (2p + 1)] * [ v_max (1/Δx + 1/Δy) + ∑ (a_max,d / Δv_d) ]⁻¹


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.compute_vlasov_dt-Union{Tuple{FT}, Tuple{PhaseGrid3D3V{FT}, HybridFields3D, GLLBasis4{FT}}} where FT' href='#VlasovDG.TimeIntegration.compute_vlasov_dt-Union{Tuple{FT}, Tuple{PhaseGrid3D3V{FT}, HybridFields3D, GLLBasis4{FT}}} where FT'><span class="jlbinding">VlasovDG.TimeIntegration.compute_vlasov_dt</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_vlasov_dt(grid::PhaseGrid3D3V, fields::HybridFields3D, basis::GLLBasis4; c_cfl=0.3, p=3, B0x=nothing, B0y=nothing, B0z=nothing)
```


Compute the stable explicit time step for the 6D (3D3V) unsplit Vlasov solver: Δt_V = [C_cfl / (2p + 1)] * [ v_max (1/Δx + 1/Δy + 1/Δz) + ∑ (a_max,d / Δv_d) ]⁻¹


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool1D3V, HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {FTF, FT}' href='#VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool1D3V, HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {FTF, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk2_lowstorage_hybrid_step!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, use_limiter=true, periodic=true, bc=nothing, timer=nothing)
```


Low-storage 2-register SSP-RK2 time step coupling kinetic ions and fluid electromagnetic fields. Operates with strictly 2 memory registers (pool.f and pool.f0), reducing global device memory by 33%.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_2d!-Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4, PhaseGrid2D3V, Real}' href='#VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_2d!-Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4, PhaseGrid2D3V, Real}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, dt; kwargs...)
```


Convenience overload automatically wrapping active elements into a BlockManager.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool2D3V, HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}, BlockManager}} where {FTF, FT}' href='#VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool2D3V, HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}, BlockManager}} where {FTF, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)
```


Low-storage 2-register SSP-RK2 hybrid kinetic-fluid step in 2D3V phase space.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_3d!-Tuple{PhaseSpacePool3D3V, HybridFields3D, GLLBasis4, PhaseGrid3D3V, Real}' href='#VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_3d!-Tuple{PhaseSpacePool3D3V, HybridFields3D, GLLBasis4, PhaseGrid3D3V, Real}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk2_lowstorage_hybrid_step_3d!(pool, fields, basis, grid, dt; kwargs...)
```


Convenience overload automatically wrapping active elements into a BlockManager.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool3D3V, HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4{FT}, PhaseGrid3D3V{FT}, BlockManager}} where {FTF, FT}' href='#VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool3D3V, HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4{FT}, PhaseGrid3D3V{FT}, BlockManager}} where {FTF, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk2_lowstorage_hybrid_step_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk2_lowstorage_hybrid_step_3d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true, timer=nothing)
```


Low-storage 2-register SSP-RK2 hybrid kinetic-fluid step in 3D3V phase space. Operates with strictly 2 memory registers (`pool.f` and `pool.f0`), saving 33% phase-space device memory.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk2_lowstorage_poisson_step!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool1D3V, HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {FTF, FT}' href='#VlasovDG.TimeIntegration.ssp_rk2_lowstorage_poisson_step!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool1D3V, HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {FTF, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk2_lowstorage_poisson_step!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk2_lowstorage_poisson_step!(pool, fields, basis, grid, mgr; dt, q=grid.qm, n0=1.0, use_limiter=true, timer=nothing, kwargs...)
```


Low-storage 2-register SSP-RK2 time step coupling kinetic particles and electrostatic Poisson electric field. Operates with strictly 2 memory registers (`pool.f` and `pool.f0`).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk2_lowstorage_vlasov_step!-Union{Tuple{FT}, Tuple{A5}, Tuple{PhaseSpacePool1D3V{A5}, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {A5, FT}' href='#VlasovDG.TimeIntegration.ssp_rk2_lowstorage_vlasov_step!-Union{Tuple{FT}, Tuple{A5}, Tuple{PhaseSpacePool1D3V{A5}, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {A5, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk2_lowstorage_vlasov_step!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk2_lowstorage_vlasov_step!(pool, fields, basis, grid, mgr; dt, use_limiter=true, bc=nothing)
```


Low-storage 2-register SSP-RK2 time step for pure Vlasov advection (zero memory allocation for RHS). Stage 1: f = f0 + dt * L(f0) Stage 2: f0 = 0.5 * f0 + 0.5 * f + 0.5 * dt * L(f); copyto!(f, f0)


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk3_hybrid_step!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool1D3V, HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {FTF, FT}' href='#VlasovDG.TimeIntegration.ssp_rk3_hybrid_step!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool1D3V, HybridFields1D{FTF, A} where A<:AbstractMatrix{FTF}, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {FTF, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk3_hybrid_step!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk3_hybrid_step!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, use_limiter=true, periodic=true, bc=nothing, timer=nothing)
```


Fully self-consistent hybrid-Vlasov time step coupling kinetic ions and fluid electromagnetic fields. Uses SSP-RK3 with subcycled Faraday/Ohm solver.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_2d!-Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4, PhaseGrid2D3V, Real}' href='#VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_2d!-Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4, PhaseGrid2D3V, Real}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, dt; kwargs...)
```


Convenience overload automatically wrapping active elements into a BlockManager.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool2D3V, HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}, BlockManager}} where {FTF, FT}' href='#VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_2d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool2D3V, HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}, BlockManager}} where {FTF, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true, timer=nothing)
```


3-stage Shu-Osher SSP-RK3 hybrid kinetic-fluid step in 2D3V phase space with support for background magnetic field splitting, outer domain boundary conditions, and immersed obstacle electrodynamics.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_3d!-Tuple{PhaseSpacePool3D3V, HybridFields3D, GLLBasis4, PhaseGrid3D3V, Real}' href='#VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_3d!-Tuple{PhaseSpacePool3D3V, HybridFields3D, GLLBasis4, PhaseGrid3D3V, Real}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk3_hybrid_step_3d!(pool, fields, basis, grid, dt; kwargs...)
```


Convenience overload automatically wrapping active elements into a BlockManager.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool3D3V, HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4{FT}, PhaseGrid3D3V{FT}, BlockManager}} where {FTF, FT}' href='#VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_3d!-Union{Tuple{FT}, Tuple{FTF}, Tuple{PhaseSpacePool3D3V, HybridFields3D{FTF, A} where A<:AbstractArray{FTF, 6}, GLLBasis4{FT}, PhaseGrid3D3V{FT}, BlockManager}} where {FTF, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk3_hybrid_step_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk3_hybrid_step_3d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true)
```


3-stage Shu-Osher SSP-RK3 hybrid kinetic-fluid step in 3D3V phase space. Couples 6D kinetic ions, 3D SBP-SAT Dedner GLM Maxwell-Faraday field solver, generalized Ohm's law, background magnetic field splitting, outer domain boundary conditions, and immersed obstacle electrodynamics.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.TimeIntegration.ssp_rk3_vlasov_step!-Union{Tuple{FT}, Tuple{A5}, Tuple{PhaseSpacePool1D3V{A5}, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {A5, FT}' href='#VlasovDG.TimeIntegration.ssp_rk3_vlasov_step!-Union{Tuple{FT}, Tuple{A5}, Tuple{PhaseSpacePool1D3V{A5}, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where {A5, FT}'><span class="jlbinding">VlasovDG.TimeIntegration.ssp_rk3_vlasov_step!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
ssp_rk3_vlasov_step!(pool, fields, basis, grid, mgr; dt, use_limiter=true)
```


Pure Vlasov time step with frozen fields.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.VelocityShells' href='#VlasovDG.CFLAlleviation.VelocityShells'><span class="jlbinding">VlasovDG.CFLAlleviation.VelocityShells</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
VelocityShells{AI <: AbstractVector{Int32}}
```


Data structure partitioning phase-space blocks into velocity shells:
- `core_blocks`: Low-velocity thermal core blocks evolved with macro step Δt
    
- `tail_blocks`: High-velocity tail blocks evolved with subcycled local steps Δt / 2
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.boris_rotation_step_1d!-Union{Tuple{FT}, Tuple{Any, Any, PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager, Real}} where FT' href='#VlasovDG.CFLAlleviation.boris_rotation_step_1d!-Union{Tuple{FT}, Tuple{Any, Any, PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager, Real}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.boris_rotation_step_1d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
boris_rotation_step_1d!(dest, src, pool, fields, basis, grid, mgr, dt)
```


Execute exact rigid-body analytical rotation of the 3D velocity coordinates under magnetic field B in 1D3V.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.boris_rotation_step_2d!-Union{Tuple{FT}, Tuple{Any, Any, PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, Real}} where FT' href='#VlasovDG.CFLAlleviation.boris_rotation_step_2d!-Union{Tuple{FT}, Tuple{Any, Any, PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, Real}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.boris_rotation_step_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
boris_rotation_step_2d!(dest, src, pool, fields, basis, grid, dt; n_active)
```


Execute exact rigid-body analytical rotation of 3D velocity coordinates under magnetic field B in 2D3V.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.boris_rotation_step_3d!-Union{Tuple{FT}, Tuple{Any, Any, PhaseSpacePool3D3V, HybridFields3D, GLLBasis4{FT}, PhaseGrid3D3V{FT}, Real}} where FT' href='#VlasovDG.CFLAlleviation.boris_rotation_step_3d!-Union{Tuple{FT}, Tuple{Any, Any, PhaseSpacePool3D3V, HybridFields3D, GLLBasis4{FT}, PhaseGrid3D3V{FT}, Real}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.boris_rotation_step_3d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
boris_rotation_step_3d!(dest, src, pool, fields, basis, grid, dt; n_active)
```


Execute exact rigid-body analytical rotation of 3D velocity coordinates under magnetic field B in 3D3V.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.boris_strang_step_1d!-Union{Tuple{FT}, Tuple{PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where FT' href='#VlasovDG.CFLAlleviation.boris_strang_step_1d!-Union{Tuple{FT}, Tuple{PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.boris_strang_step_1d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
boris_strang_step_1d!(pool, fields, basis, grid, mgr; dt)
```


Strang operator-split Boris step in 1D3V:
1. Advection + Electrostatic acceleration: dt / 2
    
2. Exact Boris magnetic rotation: dt
    
3. Advection + Electrostatic acceleration: dt / 2
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.boris_strang_step_2d!-Union{Tuple{FT}, Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where FT' href='#VlasovDG.CFLAlleviation.boris_strang_step_2d!-Union{Tuple{FT}, Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.boris_strang_step_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
boris_strang_step_2d!(pool, fields, basis, grid; dt, N_sub_fields=4, gamma_e=5/3, T_e=0.5, eta=0.0)
```


Second-order Strang-split Boris operator in 2D3V:
1. Exact Boris velocity rotation: dt / 2
    
2. Spatial advection + electrostatic acceleration: dt
    
3. Subcycled Faraday-GLM field solve
    
4. Exact Boris velocity rotation: dt / 2
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.classify_velocity_shells-Union{Tuple{FT}, Tuple{PhaseGrid1D3V{FT}, PhaseSpacePool1D3V, BlockManager}} where FT' href='#VlasovDG.CFLAlleviation.classify_velocity_shells-Union{Tuple{FT}, Tuple{PhaseGrid1D3V{FT}, PhaseSpacePool1D3V, BlockManager}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.classify_velocity_shells</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
classify_velocity_shells(grid::PhaseGrid1D3V, pool::PhaseSpacePool1D3V, mgr::BlockManager; r_core=1.5)
```


Classify active velocity blocks in 1D3V phase space into core (|v| &lt;= r_core) and tail (|v| &gt; r_core).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.classify_velocity_shells-Union{Tuple{FT}, Tuple{PhaseGrid2D3V{FT}, PhaseSpacePool2D3V, BlockManager}} where FT' href='#VlasovDG.CFLAlleviation.classify_velocity_shells-Union{Tuple{FT}, Tuple{PhaseGrid2D3V{FT}, PhaseSpacePool2D3V, BlockManager}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.classify_velocity_shells</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
classify_velocity_shells(grid::PhaseGrid2D3V, pool::PhaseSpacePool2D3V, mgr::BlockManager; r_core=1.5)
```


Classify active velocity blocks in 2D3V phase space into core (|v| &lt;= r_core) and tail (|v| &gt; r_core).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.lagrange4-Union{Tuple{FT}, Tuple{StaticArraysCore.SVector{4, FT}, FT}} where FT' href='#VlasovDG.CFLAlleviation.lagrange4-Union{Tuple{FT}, Tuple{StaticArraysCore.SVector{4, FT}, FT}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.lagrange4</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
lagrange4(nodes::SVector{4, FT}, x::FT)
```


Evaluate the 4 degree-3 Lagrange cardinal polynomials at `x` in reference element [-1, 1].


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.lts_hybrid_step_1d!-Union{Tuple{FT}, Tuple{PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager, VelocityShells}} where FT' href='#VlasovDG.CFLAlleviation.lts_hybrid_step_1d!-Union{Tuple{FT}, Tuple{PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, BlockManager, VelocityShells}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.lts_hybrid_step_1d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
lts_hybrid_step_1d!(pool, fields, basis, grid, mgr, shells; dt, n_sub=5, Te=0.0, eta=0.0)
```


Coupled 1D3V Hybrid step with Multi-Rate LTS in velocity space.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.lts_hybrid_step_2d!-Union{Tuple{FT}, Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, BlockManager, VelocityShells}} where FT' href='#VlasovDG.CFLAlleviation.lts_hybrid_step_2d!-Union{Tuple{FT}, Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, BlockManager, VelocityShells}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.lts_hybrid_step_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
lts_hybrid_step_2d!(pool, fields, basis, grid, mgr, shells; dt, n_sub=5, Te=0.0, eta=0.0, periodic=true)
```


Coupled 2D3V Hybrid step with Multi-Rate LTS in velocity space.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.lts_vlasov_step_1d!-Union{Tuple{FT}, Tuple{PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, VelocityShells}} where FT' href='#VlasovDG.CFLAlleviation.lts_vlasov_step_1d!-Union{Tuple{FT}, Tuple{PhaseSpacePool1D3V, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, VelocityShells}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.lts_vlasov_step_1d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
lts_vlasov_step_1d!(pool, fields, basis, grid, shells; dt)
```


Advance 1D3V Vlasov distribution function using Velocity Multi-Rate LTS.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.lts_vlasov_step_2d!-Union{Tuple{FT}, Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, VelocityShells}} where FT' href='#VlasovDG.CFLAlleviation.lts_vlasov_step_2d!-Union{Tuple{FT}, Tuple{PhaseSpacePool2D3V, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, VelocityShells}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.lts_vlasov_step_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
lts_vlasov_step_2d!(pool, fields, basis, grid, shells; dt)
```


Advance 2D3V Vlasov distribution function using Velocity Multi-Rate LTS.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.CFLAlleviation.rodrigues_rotate-Union{Tuple{FT}, Tuple{StaticArraysCore.SVector{3, FT}, StaticArraysCore.SVector{3, FT}, FT}} where FT' href='#VlasovDG.CFLAlleviation.rodrigues_rotate-Union{Tuple{FT}, Tuple{StaticArraysCore.SVector{3, FT}, StaticArraysCore.SVector{3, FT}, FT}} where FT'><span class="jlbinding">VlasovDG.CFLAlleviation.rodrigues_rotate</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
rodrigues_rotate(v::SVector{3, FT}, b_hat::SVector{3, FT}, θ::FT)
```


Rotate 3D velocity vector `v` around unit axis `b_hat` by angle `θ` using Rodrigues' formula.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.CasimirCallback' href='#VlasovDG.Diagnostics.CasimirCallback'><span class="jlbinding">VlasovDG.Diagnostics.CasimirCallback</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
CasimirCallback <: AbstractCallback
```


Periodically records kinetic Casimir invariants (C2 norm and kinetic entropy S) to audit phase-space mixing, filamentation, and numerical dissipation.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.ConservationCallback' href='#VlasovDG.Diagnostics.ConservationCallback'><span class="jlbinding">VlasovDG.Diagnostics.ConservationCallback</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
ConservationCallback <: AbstractCallback
```


Periodically audits global conservation of mass, momentum, and energy during a simulation. Computes relative drift metrics:
- mass_drift = (mass(t) - mass(0)) / mass(0)
    
- energy_drift = (E_tot(t) - E_tot(0)) / E_tot(0)
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_casimir_invariants-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, Union{Integer, BlockManager}}' href='#VlasovDG.Diagnostics.compute_casimir_invariants-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, Union{Integer, BlockManager}}'><span class="jlbinding">VlasovDG.Diagnostics.compute_casimir_invariants</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_casimir_invariants(pool, basis, grid, mgr; epsilon=1e-12)
compute_casimir_invariants(sim::Simulation; epsilon=1e-12)
```


Compute kinetic Casimir invariants and entropy across the phase-space volume:
- L2 Casimir norm: C2 = ½ ∫∫ f² d³v d^d x
    
- Kinetic Entropy: S_kin = -∫∫ f ln(f + epsilon) d³v d^d x
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_energy_partition-Union{Tuple{FT}, Tuple{HybridFields1D, PhaseSpacePool1D3V, GLLBasis4{FT}, PhaseGrid1D3V{FT}, Union{Integer, BlockManager}}} where FT' href='#VlasovDG.Diagnostics.compute_energy_partition-Union{Tuple{FT}, Tuple{HybridFields1D, PhaseSpacePool1D3V, GLLBasis4{FT}, PhaseGrid1D3V{FT}, Union{Integer, BlockManager}}} where FT'><span class="jlbinding">VlasovDG.Diagnostics.compute_energy_partition</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_energy_partition(fields, pool, basis, grid, mgr; Te=0.0, gamma_e=5/3)
compute_energy_partition(sim::Simulation; Te=nothing, gamma_e=5/3)
```


Compute the exact global Hamiltonian energy partition:
- Kinetic ion energy: E_kin = ½ ∫∫ v² f d³v d^d x
    
- Magnetic field energy: E_mag = ½ ∫ |B|² d^d x
    
- Electric field energy: E_elec = ½ ∫ |E|² d^d x
    
- Electron fluid thermal energy: E_fluid = ∫ Pe / (gamma_e - 1) d^d x = (Te / (gamma_e - 1)) ∫ n d^d x
    
- Total energy: E_tot = E_kin + E_mag + E_elec + E_fluid
    

Returns NamedTuple: `(E_tot, E_kin, E_mag, E_elec, E_fluid)`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_hall_quadrupole-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where {FTF, FT}' href='#VlasovDG.Diagnostics.compute_hall_quadrupole-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where {FTF, FT}'><span class="jlbinding">VlasovDG.Diagnostics.compute_hall_quadrupole</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_hall_quadrupole(fields::HybridFields2D, basis::GLLBasis4, grid::PhaseGrid2D3V)
```


Measure peak out-of-plane Hall magnetic field $B_z$ amplitude and quadrupole symmetry.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_magnetosphere_standoff-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where {FTF, FT}' href='#VlasovDG.Diagnostics.compute_magnetosphere_standoff-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where {FTF, FT}'><span class="jlbinding">VlasovDG.Diagnostics.compute_magnetosphere_standoff</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_magnetosphere_standoff(fields::HybridFields2D, basis::GLLBasis4, grid::PhaseGrid2D3V; B0y=nothing, x_planet=0.0)
```


Calculate subsolar bow shock position, magnetopause standoff distance, and shock density jump ratio along the equatorial cut $y \approx 0$.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_reconnection_rate-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where {FTF, FT}' href='#VlasovDG.Diagnostics.compute_reconnection_rate-Union{Tuple{FT}, Tuple{FTF}, Tuple{HybridFields2D{FTF, A} where A<:AbstractArray{FTF, 4}, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where {FTF, FT}'><span class="jlbinding">VlasovDG.Diagnostics.compute_reconnection_rate</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_reconnection_rate(fields::HybridFields2D, basis::GLLBasis4, grid::PhaseGrid2D3V; B0x=nothing, B0y=nothing)
```


Compute normalized reconnection rate $\mathcal{R} = E_z^* / (v_{A,\text{in}} B_{\text{in}})$ at the subsolar X-line.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_total_mass-Tuple{HybridFields1D, GLLBasis4, PhaseGrid1D3V}' href='#VlasovDG.Diagnostics.compute_total_mass-Tuple{HybridFields1D, GLLBasis4, PhaseGrid1D3V}'><span class="jlbinding">VlasovDG.Diagnostics.compute_total_mass</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_total_mass(fields, basis, grid)
```


Compute total mass by integrating macroscopic plasma density n across the spatial domain. Supports 1D, 2D, and 3D spatial grids with high-order GLL quadrature.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_total_mass-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, Union{Integer, BlockManager}}' href='#VlasovDG.Diagnostics.compute_total_mass-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, Union{Integer, BlockManager}}'><span class="jlbinding">VlasovDG.Diagnostics.compute_total_mass</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_total_mass(pool, basis, grid, mgr)
```


Compute total mass by directly integrating the kinetic distribution function f in phase space: ∫∫ f d³v d^d x using high-order GLL tensor-product quadrature.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_total_momentum-Tuple{HybridFields1D, GLLBasis4, PhaseGrid1D3V}' href='#VlasovDG.Diagnostics.compute_total_momentum-Tuple{HybridFields1D, GLLBasis4, PhaseGrid1D3V}'><span class="jlbinding">VlasovDG.Diagnostics.compute_total_momentum</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_total_momentum(fields, basis, grid)
compute_total_momentum(sim::Simulation)
```


Compute total plasma momentum vector P = [Px, Py, Pz] across the spatial domain.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.compute_total_momentum-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, Union{Integer, BlockManager}}' href='#VlasovDG.Diagnostics.compute_total_momentum-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, Union{Integer, BlockManager}}'><span class="jlbinding">VlasovDG.Diagnostics.compute_total_momentum</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_total_momentum(pool, basis, grid, mgr)
```


Compute total plasma momentum directly by integrating v * f across phase space: P = ∫∫ v f d³v d^d x.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.extract_vdf_slice_vx_vy-Union{Tuple{A5}, Tuple{PhaseSpacePool1D3V{A5}, GLLBasis4, PhaseGrid1D3V, Int64}} where A5' href='#VlasovDG.Diagnostics.extract_vdf_slice_vx_vy-Union{Tuple{A5}, Tuple{PhaseSpacePool1D3V{A5}, GLLBasis4, PhaseGrid1D3V, Int64}} where A5'><span class="jlbinding">VlasovDG.Diagnostics.extract_vdf_slice_vx_vy</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
extract_vdf_slice_vx_vy(pool, basis, grid, ix; nvx=nothing, nvy=nothing, ivz_probe=nothing, integrate_vz=true)
```


Extract a 2D velocity distribution slice f(vx, vy) at spatial element `ix`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.extract_vdf_slice_x_vx-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V}' href='#VlasovDG.Diagnostics.extract_vdf_slice_x_vx-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V}'><span class="jlbinding">VlasovDG.Diagnostics.extract_vdf_slice_x_vx</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
extract_vdf_slice_x_vx(pool, basis, grid; ivy_probe=nothing, ivz_probe=nothing)
```


Extract a 2D phase-space slice f(x, vx) near vy ≈ 0, vz ≈ 0.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.Diagnostics.print_conservation_summary-Tuple{IO, ConservationCallback}' href='#VlasovDG.Diagnostics.print_conservation_summary-Tuple{IO, ConservationCallback}'><span class="jlbinding">VlasovDG.Diagnostics.print_conservation_summary</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
print_conservation_summary(io::IO, cb::ConservationCallback)
print_conservation_summary(cb::ConservationCallback)
```


Format and print a comprehensive conservation audit report.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.BlockSparse.activate_halo_blocks!-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, BlockManager, Tuple{Int64, Int64, Int64}}' href='#VlasovDG.BlockSparse.activate_halo_blocks!-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, BlockManager, Tuple{Int64, Int64, Int64}}'><span class="jlbinding">VlasovDG.BlockSparse.activate_halo_blocks!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
activate_halo_blocks!(pool, basis, grid, mgr, Nv; f_spawn=1e-7, periodic_x=true)
```


Inspect boundary GLL faces of active velocity blocks. If any boundary face node exceeds `f_spawn` and the neighbor is inactive (0), dynamically activate the adjacent block from the pool and stitch neighbor connections.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.BlockSparse.create_sparse_grid_1d3v-Tuple{Any}' href='#VlasovDG.BlockSparse.create_sparse_grid_1d3v-Tuple{Any}'><span class="jlbinding">VlasovDG.BlockSparse.create_sparse_grid_1d3v</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
create_sparse_grid_1d3v(backend; Nx, Nv, x_bounds, v_bounds, max_blocks, initial_blocks, FT=Float32, FTF=Float64, Bx=1.0, qm=1.0, periodic_x=true)
```


Create a dynamically adaptive block-sparse 1D3V phase-space grid. Allocates a memory pool with capacity `max_blocks`, and initializes only `initial_blocks`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.BlockSparse.get_active_block_ratio-Tuple{BlockManager, Int64, Tuple{Int64, Int64, Int64}}' href='#VlasovDG.BlockSparse.get_active_block_ratio-Tuple{BlockManager, Int64, Tuple{Int64, Int64, Int64}}'><span class="jlbinding">VlasovDG.BlockSparse.get_active_block_ratio</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
get_active_block_ratio(mgr, Nx, Nv)
```


Return the ratio of active velocity blocks to a full dense grid.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.BlockSparse.prune_empty_blocks!-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, BlockManager, Tuple{Int64, Int64, Int64}}' href='#VlasovDG.BlockSparse.prune_empty_blocks!-Tuple{PhaseSpacePool1D3V, GLLBasis4, PhaseGrid1D3V, BlockManager, Tuple{Int64, Int64, Int64}}'><span class="jlbinding">VlasovDG.BlockSparse.prune_empty_blocks!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
prune_empty_blocks!(pool, basis, grid, mgr, Nv; f_prune=1e-8, periodic_x=true)
```


Prune blocks whose content is below `f_prune` and whose neighbors are also below `f_prune`. Returns `(n_pruned, pruned_mass)`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.BlockSparse.reorder_and_compact_blocks!-Tuple{PhaseSpacePool1D3V, BlockManager, Tuple{Int64, Int64, Int64}}' href='#VlasovDG.BlockSparse.reorder_and_compact_blocks!-Tuple{PhaseSpacePool1D3V, BlockManager, Tuple{Int64, Int64, Int64}}'><span class="jlbinding">VlasovDG.BlockSparse.reorder_and_compact_blocks!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
reorder_and_compact_blocks!(pool, mgr, Nv; periodic_x=true, keep_indices=nothing)
```


Compact active blocks to contiguous range `1:mgr.n_active`, sort by spatial cell `ix` to satisfy the memory ordering invariant (§5.3), and rebuild the 8-direction neighbor table.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.VTKFieldData' href='#VlasovDG.IO.VTKFieldData'><span class="jlbinding">VlasovDG.IO.VTKFieldData</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
VTKFieldData
```


Container holding ingested VTK rectilinear grid coordinates and simulation fields. Supports both property access (`data.coords.x`, `data.fields["n"]`, `data.x`, `data.n`) and dictionary-style indexing (`data[:x]`, `data["n"]`).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.VTKVDFData' href='#VlasovDG.IO.VTKVDFData'><span class="jlbinding">VlasovDG.IO.VTKVDFData</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
VTKVDFData
```


Container holding ingested 3D velocity distribution function volume and velocity coordinates. Supports both property access (`vdf.vcoords.vx`, `vdf.vx`, `vdf.f`) and indexing (`vdf[:vx]`, `vdf["f"]`).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.load_checkpoint-Tuple{AbstractString}' href='#VlasovDG.IO.load_checkpoint-Tuple{AbstractString}'><span class="jlbinding">VlasovDG.IO.load_checkpoint</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
load_checkpoint(filepath::AbstractString; backend=CPU(), MaxBlocks=nothing)
```


Load a simulation state from a JLD2 checkpoint file onto the target `backend`. Returns a NamedTuple: `(grid, basis, fields, pool, mgr, t, step, dt, cfl, n_subcycles, metadata)`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.load_vtk_fields-Tuple{AbstractString}' href='#VlasovDG.IO.load_vtk_fields-Tuple{AbstractString}'><span class="jlbinding">VlasovDG.IO.load_vtk_fields</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
load_vtk_fields(filepath::AbstractString)
```


Load macroscopic simulation fields and spatial grid coordinates from a VTK XML Rectilinear Grid (`.vtr`) file. Returns a `VTKFieldData` container supporting property access (`data.x`, `data.n`, `data.coords`, `data.fields`) and indexing (`data[:x]`, `data["n"]`).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.load_vtk_vdf-Tuple{AbstractString}' href='#VlasovDG.IO.load_vtk_vdf-Tuple{AbstractString}'><span class="jlbinding">VlasovDG.IO.load_vtk_vdf</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
load_vtk_vdf(filepath::AbstractString)
```


Load 3D velocity distribution function volume and velocity coordinates from a `.vtr` file. Returns a `VTKVDFData` container supporting property access (`vdf.vx`, `vdf.f`, `vdf.vcoords`) and indexing (`vdf[:vx]`, `vdf["f"]`).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.save_checkpoint-Tuple{AbstractString, PhaseGrid1D3V, GLLBasis4, HybridFields1D, PhaseSpacePool1D3V, BlockManager}' href='#VlasovDG.IO.save_checkpoint-Tuple{AbstractString, PhaseGrid1D3V, GLLBasis4, HybridFields1D, PhaseSpacePool1D3V, BlockManager}'><span class="jlbinding">VlasovDG.IO.save_checkpoint</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
save_checkpoint(filepath::AbstractString, grid, basis, fields, pool, mgr;
                t=0.0, step=0, dt=0.0, cfl=0.0, n_subcycles=0, metadata=Dict{String,Any}())
```


Save full simulation state into a portable, device-independent JLD2 checkpoint file. Arrays on GPU/device are automatically staged to host before writing.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractDict{<:AbstractString, <:AbstractArray}}' href='#VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractDict{<:AbstractString, <:AbstractArray}}'><span class="jlbinding">VlasovDG.IO.write_vtk_fields</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
write_vtk_fields(filepath::AbstractString, x::AbstractVector, y::AbstractVector,
                 fields::AbstractDict{<:AbstractString, <:AbstractArray})
```


Export arbitrary 2D gridded fields to a `.vtr` rectilinear VTK file.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractDict{<:AbstractString, <:AbstractArray}}' href='#VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractDict{<:AbstractString, <:AbstractArray}}'><span class="jlbinding">VlasovDG.IO.write_vtk_fields</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
write_vtk_fields(filepath::AbstractString, x::AbstractVector, y::AbstractVector, z::AbstractVector,
                 fields::AbstractDict{<:AbstractString, <:AbstractArray})
```


Export arbitrary 3D gridded fields to a `.vtr` rectilinear VTK file.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, PhaseGrid1D3V, GLLBasis4, HybridFields1D}' href='#VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, PhaseGrid1D3V, GLLBasis4, HybridFields1D}'><span class="jlbinding">VlasovDG.IO.write_vtk_fields</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
write_vtk_fields(filepath::AbstractString, grid::PhaseGrid1D3V, basis::GLLBasis4, fields::HybridFields1D)
```


Export 1D macroscopic fields along physical coordinate x at unique GLL nodes to a `.vtr` rectilinear VTK file.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, PhaseGrid2D3V, GLLBasis4, HybridFields2D}' href='#VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, PhaseGrid2D3V, GLLBasis4, HybridFields2D}'><span class="jlbinding">VlasovDG.IO.write_vtk_fields</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
write_vtk_fields(filepath::AbstractString, grid::PhaseGrid2D3V, basis::GLLBasis4, fields::HybridFields2D)
```


Export 2D macroscopic fields along physical coordinates (x, y) at unique GLL nodes to a 2D `.vtr` rectilinear VTK file.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, PhaseGrid3D3V, GLLBasis4, HybridFields3D}' href='#VlasovDG.IO.write_vtk_fields-Tuple{AbstractString, PhaseGrid3D3V, GLLBasis4, HybridFields3D}'><span class="jlbinding">VlasovDG.IO.write_vtk_fields</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
write_vtk_fields(filepath::AbstractString, grid::PhaseGrid3D3V, basis::GLLBasis4, fields::HybridFields3D)
```


Export 3D macroscopic fields along physical coordinates (x, y, z) at unique GLL nodes to a 3D `.vtr` rectilinear VTK file.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.write_vtk_vdf-Tuple{AbstractString, PhaseGrid1D3V, GLLBasis4, PhaseSpacePool1D3V, BlockManager, Int64}' href='#VlasovDG.IO.write_vtk_vdf-Tuple{AbstractString, PhaseGrid1D3V, GLLBasis4, PhaseSpacePool1D3V, BlockManager, Int64}'><span class="jlbinding">VlasovDG.IO.write_vtk_vdf</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
write_vtk_vdf(filepath::AbstractString, grid::PhaseGrid1D3V, basis::GLLBasis4,
              pool::PhaseSpacePool1D3V, mgr::BlockManager, ix::Int; α_spatial::Int=0)
```


Export 3D velocity distribution function f(vx, vy, vz) at spatial element `ix` to a `.vtr` rectilinear VTK file. If `α_spatial == 0`, average over all 4 GLL spatial nodes; otherwise use the specific spatial node `α_spatial`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.write_vtk_vdf-Tuple{AbstractString, PhaseGrid2D3V, GLLBasis4, PhaseSpacePool2D3V, BlockManager, Int64, Int64}' href='#VlasovDG.IO.write_vtk_vdf-Tuple{AbstractString, PhaseGrid2D3V, GLLBasis4, PhaseSpacePool2D3V, BlockManager, Int64, Int64}'><span class="jlbinding">VlasovDG.IO.write_vtk_vdf</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
write_vtk_vdf(filepath::AbstractString, grid::PhaseGrid2D3V, basis::GLLBasis4,
              pool::PhaseSpacePool2D3V, mgr::BlockManager, ix::Int, iy::Int)
```


Export 3D velocity distribution function f(vx, vy, vz) at 2D spatial element (ix, iy) to a `.vtr` file.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.IO.write_vtk_vdf-Tuple{AbstractString, PhaseGrid3D3V, GLLBasis4, PhaseSpacePool3D3V, BlockManager, Int64, Int64, Int64}' href='#VlasovDG.IO.write_vtk_vdf-Tuple{AbstractString, PhaseGrid3D3V, GLLBasis4, PhaseSpacePool3D3V, BlockManager, Int64, Int64, Int64}'><span class="jlbinding">VlasovDG.IO.write_vtk_vdf</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
write_vtk_vdf(filepath::AbstractString, grid::PhaseGrid3D3V, basis::GLLBasis4,
              pool::PhaseSpacePool3D3V, mgr::BlockManager, ix::Int, iy::Int, iz::Int)
```


Export 3D velocity distribution function f(vx, vy, vz) at 3D spatial element (ix, iy, iz) to a `.vtr` file.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SimulationModule.AbstractCallback' href='#VlasovDG.SimulationModule.AbstractCallback'><span class="jlbinding">VlasovDG.SimulationModule.AbstractCallback</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
AbstractCallback
```


Abstract supertype for simulation event callbacks.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SimulationModule.Simulation' href='#VlasovDG.SimulationModule.Simulation'><span class="jlbinding">VlasovDG.SimulationModule.Simulation</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
Simulation
```


High-level simulation state container bundling mathematical grid, basis, macroscopic fields, phase-space block pool, active block manager, and hierarchical performance timer.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SimulationModule.Simulation-Tuple{Any}' href='#VlasovDG.SimulationModule.Simulation-Tuple{Any}'><span class="jlbinding">VlasovDG.SimulationModule.Simulation</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
Simulation(backend; dim=1, Nx, Ny=nothing, Nv, x_bounds, y_bounds=nothing, v_bounds, FT=Float64, FTF=Float64,
           sparse=false, stepper=:ssprk3, low_storage=false, max_blocks_factor=4,
           Bx=1.0, qm=1.0, ch=1.0, cp=0.1, cfl=0.4, kwargs...)
```


Construct a high-level `Simulation` object for either 1D3V or 2D3V dense or dynamically block-sparse grids. `stepper` can be `:ssprk3` (3-register Shu-Osher SSP-RK3) or `:lowstorage_rk2` (2-register SSP-RK2, saving 33% memory).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SimulationModule.SummaryCallback' href='#VlasovDG.SimulationModule.SummaryCallback'><span class="jlbinding">VlasovDG.SimulationModule.SummaryCallback</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
SummaryCallback <: AbstractCallback
```


Periodically print time step status to standard output.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SimulationModule.VTKCallback' href='#VlasovDG.SimulationModule.VTKCallback'><span class="jlbinding">VlasovDG.SimulationModule.VTKCallback</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
VTKCallback <: AbstractCallback
```


Periodically export hybrid macroscopic fields and optionally ion velocity distribution functions (VDFs) to VTK format.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SimulationModule.run_simulation!-Tuple{Simulation}' href='#VlasovDG.SimulationModule.run_simulation!-Tuple{Simulation}'><span class="jlbinding">VlasovDG.SimulationModule.run_simulation!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
run_simulation!(sim::Simulation; tspan=(0.0, 1.0), dt=nothing, callbacks=nothing, show_timer=true, verbose=true, kwargs...)
```


Trixi-style simulation driver advancing `sim` from `tspan[1]` to `tspan[2]`. Profiles all sub-stages with `sim.timer`, invokes callbacks, and prints a formatted `TimerOutputs` table.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SimulationModule.step!-Tuple{Simulation}' href='#VlasovDG.SimulationModule.step!-Tuple{Simulation}'><span class="jlbinding">VlasovDG.SimulationModule.step!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
step!(sim::Simulation; dt=nothing, cfl=sim.cfl, apply_limiter=true, boundary_cond=nothing, kwargs...)
```


Advance the simulation by one coupled hybrid time step.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.AMRFields2D' href='#VlasovDG.SpatialAMR.AMRFields2D'><span class="jlbinding">VlasovDG.SpatialAMR.AMRFields2D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
AMRFields2D{FT}
```


2D electromagnetic fields and hydrodynamic moments distributed over active leaves of a `QuadtreeGrid2D`:
- Stored as dictionaries mapping element `id` -&gt; `SMatrix{4, 4, FT, 16}` for Bx, By, Bz, Ex, Ey, Ez, rho, Jx, Jy, Jz.
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.MortarProjection4' href='#VlasovDG.SpatialAMR.MortarProjection4'><span class="jlbinding">VlasovDG.SpatialAMR.MortarProjection4</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
MortarProjection4{FT}
```


Precomputed 2:1 non-conforming mortar interface projection and restriction matrices for degree-3 (4-node) GLL elements:
- `P1`: Prolongation matrix from coarse face [-1, 1] to left/bottom fine child face [-1, 0]
    
- `P2`: Prolongation matrix from coarse face [-1, 1] to right/top fine child face [0, 1]
    
- `R1`: Conservative restriction matrix from left child back to coarse element
    
- `R2`: Conservative restriction matrix from right child back to coarse element
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.QuadtreeElement' href='#VlasovDG.SpatialAMR.QuadtreeElement'><span class="jlbinding">VlasovDG.SpatialAMR.QuadtreeElement</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
QuadtreeElement
```


Hierarchical quadtree node representing a 2D spatial element:
- `id`: Unique element index
    
- `level`: Refinement level (0 = root)
    
- `bounds`: (xmin, xmax, ymin, ymax)
    
- `parent`: Parent element index (0 if root)
    
- `children`: SVector of 4 child indices (0 if leaf)
    
- `is_leaf`: Boolean flag indicating active computational cell
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.QuadtreeGrid2D' href='#VlasovDG.SpatialAMR.QuadtreeGrid2D'><span class="jlbinding">VlasovDG.SpatialAMR.QuadtreeGrid2D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
QuadtreeGrid2D
```


Spatial 2D quadtree mesh supporting dynamic AMR and 2:1 balancing.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.adapt_grid!-Union{Tuple{FT}, Tuple{QuadtreeGrid2D, AMRFields2D{FT}}} where FT' href='#VlasovDG.SpatialAMR.adapt_grid!-Union{Tuple{FT}, Tuple{QuadtreeGrid2D, AMRFields2D{FT}}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.adapt_grid!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
adapt_grid!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT};
            J_crit::Real = 1.0, gradB_crit::Real = 0.5) where FT
```


Dynamically adapt the quadtree mesh based on physical thresholds:
- Refines elements exceeding `J_crit` or `gradB_crit` (e.g. current sheets or shock fronts)
    
- Coarsens elements with low activity
    
- Balances the mesh to maintain 2:1 refinement ratios across element faces.
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.allocate_amr_fields_2d' href='#VlasovDG.SpatialAMR.allocate_amr_fields_2d'><span class="jlbinding">VlasovDG.SpatialAMR.allocate_amr_fields_2d</span></a> <Badge type="info" class="jlObjectType jlFunction" text="Function" /></summary>



```julia
allocate_amr_fields_2d(tree::QuadtreeGrid2D, FT::Type = Float64)
```


Allocate zeroed electromagnetic fields and moment structures for all leaf elements of `tree`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.balance_quadtree!-Tuple{QuadtreeGrid2D}' href='#VlasovDG.SpatialAMR.balance_quadtree!-Tuple{QuadtreeGrid2D}'><span class="jlbinding">VlasovDG.SpatialAMR.balance_quadtree!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
balance_quadtree!(tree::QuadtreeGrid2D)
```


Enforce 2:1 balancing so no adjacent leaf elements differ by more than 1 refinement level.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.coarsen_amr_element!-Union{Tuple{FT}, Tuple{QuadtreeGrid2D, AMRFields2D{FT}, Integer}} where FT' href='#VlasovDG.SpatialAMR.coarsen_amr_element!-Union{Tuple{FT}, Tuple{QuadtreeGrid2D, AMRFields2D{FT}, Integer}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.coarsen_amr_element!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
coarsen_amr_element!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT}, parent_id::Integer) where FT
```


Coarsen the 4 sibling children of `parent_id` back into the parent element, restricting all fields conservatively.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.coarsen_element!-Tuple{QuadtreeGrid2D, Integer}' href='#VlasovDG.SpatialAMR.coarsen_element!-Tuple{QuadtreeGrid2D, Integer}'><span class="jlbinding">VlasovDG.SpatialAMR.coarsen_element!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
coarsen_element!(tree::QuadtreeGrid2D, parent_id::Integer)
```


Coarsen the 4 sibling children of `parent_id` back into a single leaf element.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.compute_mortar_face_flux-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, StaticArraysCore.SVector{4, FT}, StaticArraysCore.SVector{4, FT}, StaticArraysCore.SVector{4, FT}, FT}} where FT' href='#VlasovDG.SpatialAMR.compute_mortar_face_flux-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, StaticArraysCore.SVector{4, FT}, StaticArraysCore.SVector{4, FT}, StaticArraysCore.SVector{4, FT}, FT}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.compute_mortar_face_flux</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_mortar_face_flux(mortar::MortarProjection4{FT}, u_coarse, u_fine1, u_fine2, wavespeed::FT) where FT
```


Compute conservative 2:1 non-conforming interface numerical fluxes:
- Prolongs coarse face state to the two fine child faces using `P1` and `P2`.
    
- Evaluates Rusanov / Lax-Friedrichs numerical fluxes on the two fine sub-faces.
    
- Restricts the fine fluxes back to the coarse face using `R1` and `R2`.
    

Returns `(F_coarse, F_fine1, F_fine2)` satisfying `∫ F_coarse dξ = 0.5 ∫ F_fine1 dξ + 0.5 ∫ F_fine2 dξ` to machine precision (&lt; 10⁻¹⁴).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.compute_mortar_projection-Union{Tuple{GLLBasis4{FT}}, Tuple{FT}} where FT' href='#VlasovDG.SpatialAMR.compute_mortar_projection-Union{Tuple{GLLBasis4{FT}}, Tuple{FT}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.compute_mortar_projection</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_mortar_projection(basis::GLLBasis4{FT}) where FT
```


Construct exact 2:1 mortar prolongation and restriction operators satisfying machine-precision flux conservation.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.create_quadtree_2d-Tuple{Int64, Int64}' href='#VlasovDG.SpatialAMR.create_quadtree_2d-Tuple{Int64, Int64}'><span class="jlbinding">VlasovDG.SpatialAMR.create_quadtree_2d</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
create_quadtree_2d(Nx, Ny; x_bounds=(0.0, 1.0), y_bounds=(0.0, 1.0), max_level=4)
```


Initialize a uniform base 2D quadtree grid of Nx × Ny root elements.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.evaluate_refinement_criteria-Tuple{Real, Real}' href='#VlasovDG.SpatialAMR.evaluate_refinement_criteria-Tuple{Real, Real}'><span class="jlbinding">VlasovDG.SpatialAMR.evaluate_refinement_criteria</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
evaluate_refinement_criteria(Jx, Jy, Jz, gradB_x, gradB_y; J_crit=1.0, gradB_crit=0.5)
```


Physical criteria evaluation for quadtree AMR: Returns `+1` (refine), `-1` (coarsen), or `0` (keep).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.project_2d_coarse_to_fine-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, AbstractMatrix{FT}}} where FT' href='#VlasovDG.SpatialAMR.project_2d_coarse_to_fine-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, AbstractMatrix{FT}}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.project_2d_coarse_to_fine</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
project_2d_coarse_to_fine(mortar::MortarProjection4{FT}, u_coarse::AbstractMatrix{FT}) where FT
```


Prolong a 4×4 coarse element polynomial to its 4 child quadrants (SW, SE, NW, NE). Returns `(u1, u2, u3, u4)` where each child is an `SMatrix{4, 4, FT, 16}`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.project_coarse_to_fine-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, StaticArraysCore.SVector{4, FT}}} where FT' href='#VlasovDG.SpatialAMR.project_coarse_to_fine-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, StaticArraysCore.SVector{4, FT}}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.project_coarse_to_fine</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
project_coarse_to_fine(mortar::MortarProjection4, u_coarse)
```


Prolong coarse face nodal values to the two 2:1 fine child faces. Returns `(u_fine1, u_fine2)`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.refine_amr_element!-Union{Tuple{FT}, Tuple{QuadtreeGrid2D, AMRFields2D{FT}, Integer}} where FT' href='#VlasovDG.SpatialAMR.refine_amr_element!-Union{Tuple{FT}, Tuple{QuadtreeGrid2D, AMRFields2D{FT}, Integer}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.refine_amr_element!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
refine_amr_element!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT}, elem_id::Integer) where FT
```


Refine quadtree element `elem_id` into 4 children and prolong all electromagnetic and moment fields.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.refine_element!-Tuple{QuadtreeGrid2D, Integer}' href='#VlasovDG.SpatialAMR.refine_element!-Tuple{QuadtreeGrid2D, Integer}'><span class="jlbinding">VlasovDG.SpatialAMR.refine_element!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
refine_element!(tree::QuadtreeGrid2D, elem_id::Integer)
```


Refine leaf element `elem_id` into 4 equal quadrants (children).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.restrict_2d_fine_to_coarse-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, Vararg{AbstractMatrix{FT}, 4}}} where FT' href='#VlasovDG.SpatialAMR.restrict_2d_fine_to_coarse-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, Vararg{AbstractMatrix{FT}, 4}}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.restrict_2d_fine_to_coarse</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
restrict_2d_fine_to_coarse(mortar::MortarProjection4{FT}, u1, u2, u3, u4) where FT
```


Conservatively restrict 4 child quadrant states (SW, SE, NW, NE) to the parent 4×4 coarse element. Satisfies machine-precision 2D integral conservation.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.restrict_fine_to_coarse-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, StaticArraysCore.SVector{4, FT}, StaticArraysCore.SVector{4, FT}}} where FT' href='#VlasovDG.SpatialAMR.restrict_fine_to_coarse-Union{Tuple{FT}, Tuple{MortarProjection4{FT}, StaticArraysCore.SVector{4, FT}, StaticArraysCore.SVector{4, FT}}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.restrict_fine_to_coarse</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
restrict_fine_to_coarse(mortar::MortarProjection4, u_fine1, u_fine2)
```


Conservatively restrict child fluxes back onto the coarse parent face.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.SpatialAMR.step_amr_fields!-Union{Tuple{FT}, Tuple{QuadtreeGrid2D, AMRFields2D{FT}, Real}} where FT' href='#VlasovDG.SpatialAMR.step_amr_fields!-Union{Tuple{FT}, Tuple{QuadtreeGrid2D, AMRFields2D{FT}, Real}} where FT'><span class="jlbinding">VlasovDG.SpatialAMR.step_amr_fields!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
step_amr_fields!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT}, dt::Real; c_speed::Real = 1.0) where FT
```


Advance AMR electromagnetic fields across quadtree elements over time step `dt`, evaluating non-conforming 2:1 mortar face fluxes.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.DomainPartition2D' href='#VlasovDG.DistributedDomain.DomainPartition2D'><span class="jlbinding">VlasovDG.DistributedDomain.DomainPartition2D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
DomainPartition2D
```


Distributed spatial domain decomposition for 2D3V hybrid Vlasov-Maxwell systems:
- `rank`: Current partition rank (0-indexed)
    
- `n_ranks`: Total number of partitions (Px × Py)
    
- `Px, Py`: Process topology grid dimensions
    
- `ix_range, iy_range`: Global spatial index ranges owned by this rank
    
- `neighbors`: (left, right, bottom, top) neighbor rank IDs (-1 if non-periodic boundary)
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.HaloBuffer2D' href='#VlasovDG.DistributedDomain.HaloBuffer2D'><span class="jlbinding">VlasovDG.DistributedDomain.HaloBuffer2D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
HaloBuffer2D{A <: AbstractArray}
```


Contiguous halo exchange buffers for non-blocking inter-rank transfers and GPU-Direct RDMA:
- Stores 4-node GLL face values for electromagnetic fields and moments
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.SimulatedMPIComm' href='#VlasovDG.DistributedDomain.SimulatedMPIComm'><span class="jlbinding">VlasovDG.DistributedDomain.SimulatedMPIComm</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
SimulatedMPIComm
```


In-memory communication channel simulating non-blocking MPI point-to-point exchanges across ranks:
- `rank`: Current rank ID (0-indexed)
    
- `size`: Total number of ranks
    
- `mailbox`: Shared dictionary mapping `(dest, tag)` -&gt; message data
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.SimulatedMPIRequest' href='#VlasovDG.DistributedDomain.SimulatedMPIRequest'><span class="jlbinding">VlasovDG.DistributedDomain.SimulatedMPIRequest</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
SimulatedMPIRequest
```


Asynchronous request handle tracking in-flight simulated non-blocking sends and receives.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.allocate_halo_buffer_2d-Tuple{Any, DomainPartition2D}' href='#VlasovDG.DistributedDomain.allocate_halo_buffer_2d-Tuple{Any, DomainPartition2D}'><span class="jlbinding">VlasovDG.DistributedDomain.allocate_halo_buffer_2d</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
allocate_halo_buffer_2d(backend, partition::DomainPartition2D; n_fields=6)
```


Allocate contiguous device memory for spatial halo communication.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.create_domain_partition_2d-NTuple{5, Int64}' href='#VlasovDG.DistributedDomain.create_domain_partition_2d-NTuple{5, Int64}'><span class="jlbinding">VlasovDG.DistributedDomain.create_domain_partition_2d</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
create_domain_partition_2d(rank, Px, Py, Nx, Ny; periodic_x=true, periodic_y=true)
```


Create a 2D Cartesian spatial partition for rank `rank` (0 to Px*Py - 1).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.exchange_halos!-Tuple{HaloBuffer2D, HaloBuffer2D}' href='#VlasovDG.DistributedDomain.exchange_halos!-Tuple{HaloBuffer2D, HaloBuffer2D}'><span class="jlbinding">VlasovDG.DistributedDomain.exchange_halos!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
exchange_halos!(halo_p1::HaloBuffer2D, halo_p2::HaloBuffer2D)
```


Direct memory peer-to-peer halo exchange between two adjacent subdomains (simulating GPU-Direct RDMA / MPI).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.measure_phase_space_throughput-Tuple{Integer, Integer, Real}' href='#VlasovDG.DistributedDomain.measure_phase_space_throughput-Tuple{Integer, Integer, Real}'><span class="jlbinding">VlasovDG.DistributedDomain.measure_phase_space_throughput</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
measure_phase_space_throughput(n_dofs::Integer, n_steps::Integer, elapsed_seconds::Real)
```


Compute sustained phase-space simulation throughput in Million Degrees of Freedom per second (MDOF/s).


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.mpi_exchange_halos!' href='#VlasovDG.DistributedDomain.mpi_exchange_halos!'><span class="jlbinding">VlasovDG.DistributedDomain.mpi_exchange_halos!</span></a> <Badge type="info" class="jlObjectType jlFunction" text="Function" /></summary>



```julia
mpi_exchange_halos!(halo::HaloBuffer2D, partition::DomainPartition2D, comm; tag_base=100)
```


Interface function overloaded when `MPI.jl` is loaded to launch non-blocking `MPI_Isend` and `MPI_Irecv!`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.mpi_waitall!' href='#VlasovDG.DistributedDomain.mpi_waitall!'><span class="jlbinding">VlasovDG.DistributedDomain.mpi_waitall!</span></a> <Badge type="info" class="jlObjectType jlFunction" text="Function" /></summary>



```julia
mpi_waitall!(requests)
```


Interface function overloaded when `MPI.jl` is loaded to call `MPI.Waitall!`.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.nonblocking_exchange_halos!-Tuple{HaloBuffer2D, DomainPartition2D, SimulatedMPIComm}' href='#VlasovDG.DistributedDomain.nonblocking_exchange_halos!-Tuple{HaloBuffer2D, DomainPartition2D, SimulatedMPIComm}'><span class="jlbinding">VlasovDG.DistributedDomain.nonblocking_exchange_halos!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
nonblocking_exchange_halos!(halo::HaloBuffer2D, partition::DomainPartition2D, comm::SimulatedMPIComm; tag_base::Int = 100)
```


Initiate non-blocking halo exchange across subdomain boundaries using `SimulatedMPIComm`. Returns a vector of `SimulatedMPIRequest` handles allowing concurrent overlapping with interior DG volume evaluations.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.overlap_halo_exchange!-Tuple{HaloBuffer2D, DomainPartition2D, SimulatedMPIComm, Function}' href='#VlasovDG.DistributedDomain.overlap_halo_exchange!-Tuple{HaloBuffer2D, DomainPartition2D, SimulatedMPIComm, Function}'><span class="jlbinding">VlasovDG.DistributedDomain.overlap_halo_exchange!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
overlap_halo_exchange!(halo::HaloBuffer2D, partition::DomainPartition2D, comm::SimulatedMPIComm, inner_work_fn::Function)
```


Execute communication-computation overlap:
1. Initiates non-blocking halo exchanges across subdomain boundaries
    
2. Concurrently computes `inner_work_fn()` for inner-domain DG degrees of freedom
    
3. Waits for all boundary transfers to complete (`simulated_waitall!`)
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.pack_halo_buffers!-Tuple{HaloBuffer2D, HybridFields2D, DomainPartition2D}' href='#VlasovDG.DistributedDomain.pack_halo_buffers!-Tuple{HaloBuffer2D, HybridFields2D, DomainPartition2D}'><span class="jlbinding">VlasovDG.DistributedDomain.pack_halo_buffers!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
pack_halo_buffers!(halo::HaloBuffer2D, fields::HybridFields2D, partition::DomainPartition2D)
```


Pack spatial boundary nodal values into contiguous halo send buffers.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.simulated_waitall!-Tuple{Vector{SimulatedMPIRequest}}' href='#VlasovDG.DistributedDomain.simulated_waitall!-Tuple{Vector{SimulatedMPIRequest}}'><span class="jlbinding">VlasovDG.DistributedDomain.simulated_waitall!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
simulated_waitall!(requests::Vector{SimulatedMPIRequest})
```


Wait for all pending simulated non-blocking communication requests to complete.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.DistributedDomain.unpack_halo_buffers!-Tuple{HybridFields2D, HaloBuffer2D, DomainPartition2D}' href='#VlasovDG.DistributedDomain.unpack_halo_buffers!-Tuple{HybridFields2D, HaloBuffer2D, DomainPartition2D}'><span class="jlbinding">VlasovDG.DistributedDomain.unpack_halo_buffers!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
unpack_halo_buffers!(fields::HybridFields2D, halo::HaloBuffer2D, partition::DomainPartition2D)
```


Unpack received halo values from boundary buffers into ghost nodes or boundary state.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.MultiSpecies.IonSpecies' href='#VlasovDG.MultiSpecies.IonSpecies'><span class="jlbinding">VlasovDG.MultiSpecies.IonSpecies</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
IonSpecies{FT}
```


Represents a distinct kinetic ion species in a multi-species hybrid plasma:
- `name`: Human-readable identifier (e.g. `:proton`, `:alpha`, `:oxygen`)
    
- `qm`: Charge-to-mass ratio (q / m) normalized to proton (e / m_p)
    
- `charge`: Charge number Z (in units of elementary charge e)
    
- `mass`: Mass number A (in units of proton mass m_p)
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.MultiSpecies.MultiSpeciesState1D' href='#VlasovDG.MultiSpecies.MultiSpeciesState1D'><span class="jlbinding">VlasovDG.MultiSpecies.MultiSpeciesState1D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
MultiSpeciesState1D{FT, VP, VM, VA}
```


Holds multiple kinetic ion species and their allocated phase-space pools in 1D3V.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.MultiSpecies.MultiSpeciesState2D' href='#VlasovDG.MultiSpecies.MultiSpeciesState2D'><span class="jlbinding">VlasovDG.MultiSpecies.MultiSpeciesState2D</span></a> <Badge type="info" class="jlObjectType jlType" text="Type" /></summary>



```julia
MultiSpeciesState2D{FT, VP, VA}
```


Holds multiple kinetic ion species and their allocated phase-space pools in 2D3V.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.MultiSpecies.compute_multispecies_moments_1d!-Union{Tuple{FT}, Tuple{HybridFields1D, MultiSpeciesState1D{FT}, GLLBasis4{FT}, PhaseGrid1D3V{FT}}} where FT' href='#VlasovDG.MultiSpecies.compute_multispecies_moments_1d!-Union{Tuple{FT}, Tuple{HybridFields1D, MultiSpeciesState1D{FT}, GLLBasis4{FT}, PhaseGrid1D3V{FT}}} where FT'><span class="jlbinding">VlasovDG.MultiSpecies.compute_multispecies_moments_1d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_multispecies_moments_1d!(fields, state, basis, grid)
```


Compute individual species moments (n_s, u_s) and synthesize the composite quasineutral electron density n_e = sum(Z_s * n_s) and total ion current J_i = sum(Z_s * n_s * u_s), storing effective ion velocity u_eff = J_i / (e * n_e) in fields.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.MultiSpecies.compute_multispecies_moments_2d!-Union{Tuple{FT}, Tuple{HybridFields2D, MultiSpeciesState2D{FT}, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where FT' href='#VlasovDG.MultiSpecies.compute_multispecies_moments_2d!-Union{Tuple{FT}, Tuple{HybridFields2D, MultiSpeciesState2D{FT}, GLLBasis4{FT}, PhaseGrid2D3V{FT}}} where FT'><span class="jlbinding">VlasovDG.MultiSpecies.compute_multispecies_moments_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
compute_multispecies_moments_2d!(fields, state, basis, grid)
```


Compute composite electron density n_e and total ion current J_i across multiple species in 2D3V.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.MultiSpecies.step_multispecies_1d!-Union{Tuple{FT}, Tuple{MultiSpeciesState1D{FT}, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, Real}} where FT' href='#VlasovDG.MultiSpecies.step_multispecies_1d!-Union{Tuple{FT}, Tuple{MultiSpeciesState1D{FT}, HybridFields1D, GLLBasis4{FT}, PhaseGrid1D3V{FT}, Real}} where FT'><span class="jlbinding">VlasovDG.MultiSpecies.step_multispecies_1d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
step_multispecies_1d!(state, fields, basis, grid, dt; N_sub_fields=4, gamma_e=5/3, T_e=0.5, eta=0.0)
```


Advance a multi-ion species 1D3V hybrid plasma by time step dt:
1. Subcycled Faraday update of B
    
2. Generalized Ohm's law update of E with multi-species current
    
3. Advance each ion distribution function f_s using species-specific q_s / m_s
    
4. Recompute composite moments
    


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>

<details class='jldocstring custom-block' open>
<summary><a id='VlasovDG.MultiSpecies.step_multispecies_2d!-Union{Tuple{FT}, Tuple{MultiSpeciesState2D{FT}, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, Real}} where FT' href='#VlasovDG.MultiSpecies.step_multispecies_2d!-Union{Tuple{FT}, Tuple{MultiSpeciesState2D{FT}, HybridFields2D, GLLBasis4{FT}, PhaseGrid2D3V{FT}, Real}} where FT'><span class="jlbinding">VlasovDG.MultiSpecies.step_multispecies_2d!</span></a> <Badge type="info" class="jlObjectType jlMethod" text="Method" /></summary>



```julia
step_multispecies_2d!(state, fields, basis, grid, dt; N_sub_fields=4, gamma_e=5/3, T_e=0.5, eta=0.0)
```


Advance a multi-ion species 2D3V hybrid plasma by time step dt.


<Badge type="info" class="source-link" text="source"><a href="https://github.com/henry2004y/VlasovDG.jl" target="_blank" rel="noreferrer">source</a></Badge>

</details>


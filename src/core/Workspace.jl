module Workspace

using KernelAbstractions
using ..Grids: HybridFields1D, HybridFields2D, HybridFields3D

export StepWorkspace, create_step_workspace, create_field_workspace,
    collision_workspace!, collision_rhs_buffer!, collision_stage_buffer!,
    collision_cell_map!, inertia_workspace!, cgl_workspace!,
    validate_electron_model, validate_field_solver, validate_limiter_mode,
    refresh_adiabatic_pressure!

"""
    validate_electron_model(model::Union{Symbol, Val})

Check that `model` names a supported electron-pressure closure.

Supported models are `:isothermal` (default, `Pe = n Te`), `:adiabatic` (`Pe = Te n^gamma_e`),
`:pe` (differentiate the `fields.Pe` array), `:cgl` (double-adiabatic tensor `Pe_par`/`Pe_perp`)
and `:inertial` (isothermal pressure plus the `(m_e/n) ∂_t J` electron-inertia correction).
"""
@inline function validate_electron_model(model::Symbol)
    model in (:isothermal, :adiabatic, :pe, :cgl, :inertial) && return nothing
    throw(ArgumentError("unknown electron_model = :$model (use :isothermal, :adiabatic, :pe, :cgl or :inertial)"))
end
@inline function validate_electron_model(::Val{M}) where {M}
    M in (:isothermal, :adiabatic, :pe, :cgl, :inertial) && return nothing
    throw(ArgumentError("unknown electron_model = :$M (use :isothermal, :adiabatic, :pe, :cgl or :inertial)"))
end

"""
    validate_field_solver(field_solver::Union{Symbol, Val})

Check that `field_solver` is `:explicit_rk3` or `:implicit_midpoint`.
"""
@inline function validate_field_solver(field_solver::Symbol)
    field_solver in (:explicit_rk3, :implicit_midpoint) && return nothing
    throw(ArgumentError("unknown field_solver = $(repr(field_solver)); expected :explicit_rk3 or :implicit_midpoint"))
end
@inline function validate_field_solver(::Val{FS}) where {FS}
    FS in (:explicit_rk3, :implicit_midpoint) && return nothing
    throw(ArgumentError("unknown field_solver = $(repr(FS)); expected :explicit_rk3 or :implicit_midpoint"))
end

"""
    validate_limiter_mode(limiter_mode::Union{Symbol, Val})

Check that `limiter_mode` is `:zhang_shu`, `:subcell`, `:moment_preserving`, or `:none`.
"""
@inline function validate_limiter_mode(limiter_mode::Symbol)
    limiter_mode in (:zhang_shu, :subcell, :moment_preserving, :none) && return nothing
    throw(ArgumentError("unknown limiter_mode = $(repr(limiter_mode)); expected :zhang_shu, :subcell, :moment_preserving, or :none"))
end
@inline function validate_limiter_mode(::Val{LM}) where {LM}
    LM in (:zhang_shu, :subcell, :moment_preserving, :none) && return nothing
    throw(ArgumentError("unknown limiter_mode = $(repr(LM)); expected :zhang_shu, :subcell, :moment_preserving, or :none"))
end

@inline _unwrap_val(x::Symbol) = x
@inline _unwrap_val(::Val{X}) where {X} = X

"""
    refresh_adiabatic_pressure!(fields, Te::Real, gamma_e::Real = 5/3)

Fill `fields.Pe` with the barotropic adiabatic electron closure `P_e = T_e * n^gamma_e`.
Valid on both host and device arrays.
"""
function refresh_adiabatic_pressure!(fields, Te::Real, gamma_e::Real = 5 / 3)
    FTF = eltype(fields.Pe)
    if Te <= 0
        fill!(fields.Pe, zero(FTF))
        return fields
    end
    te = FTF(Te)
    ge = FTF(gamma_e)
    @. fields.Pe = te * max(fields.n, zero(FTF))^ge
    return fields
end

"""
    StepWorkspace{FT, A, F}

Pre-allocated scratch storage owned by a [`Simulation`](@ref) and threaded through the
time steppers and field solvers so that `step!` performs no field-sized heap allocation.

Field-sized buffers (element type `A`) are grouped as

- `B_tot`: total magnetic field used by the Ohm solver when a background field is split off,
- `B_old`: snapshots of `(Bx, By, Bz, psi)` for the time steppers' convex combinations,
- `B_sub`: the same snapshots for the Faraday subcyclers.  They must be separate from
  `B_old`: a stepper keeps the step-start field in `B_old` across a subcycler call,
- `dRHS`: Faraday/GLM right-hand sides `(dBx, dBy, dBz, dpsi)`,
- `d_dx`, `d_dy`, `d_dz` plus `d_extra`: twelve SBP derivative scratch slots.  The Ohm and
  Faraday solvers are evaluated sequentially, so they share this pool.

`R_raw` (the collision projection target, shaped like `pool.f`) is allocated lazily by
[`collision_workspace!`](@ref) because it is as large as the distribution function itself.
"""
mutable struct StepWorkspace{FT, A, F}
    const B_tot::NTuple{3, A}
    const B_old::NTuple{4, A}
    const B_sub::NTuple{4, A}
    const dRHS::NTuple{4, A}
    const d_dx::A
    const d_dy::A
    const d_dz::A
    # 12 shared SBP derivative slots; 1-9 are used by the isothermal Faraday/GLM/Ohm
    # kernels, 10-12 are reserved for the CGL pressure-tensor divergence.
    const d_extra::NTuple{12, A}
    R_raw::Union{Nothing, F}
    coll_bufs::Union{Nothing, NTuple{3, F}}
    coll_k::Union{Nothing, F}
    A_solve::Union{Nothing, Matrix{FT}}
    J_prev::Union{Nothing, NTuple{3, A}}   # current density at the previous sub-step (inertia)
    cgl_pdiv::Union{Nothing, NTuple{3, A}} # CGL pressure-divergence scratch (Ppx, Ppy, Ppz)
    coll_offsets::Union{Nothing, Vector{Int32}}
    coll_blocks::Union{Nothing, Vector{Int32}}
    poisson_solver::Any
    quasineutral_solver::Any
    obstacle_laplace::Any
    obstacle_mask::Any
end

_work_proto(fields::HybridFields1D) = fields.By
_work_proto(fields::HybridFields2D) = fields.Bx
_work_proto(fields::HybridFields3D) = fields.Bx

"""
    create_step_workspace(backend, fields, pool) -> StepWorkspace

Allocate the workspace buffers for the discretisation described by `fields` and `pool`.
Allocates on `backend`, i.e. device arrays when `fields` holds device arrays.
"""
function create_step_workspace(backend, fields, pool)
    FT = eltype(pool.f)
    proto = _work_proto(fields)
    make() = similar(proto)

    return StepWorkspace{FT, typeof(proto), typeof(pool.f)}(
        (make(), make(), make()),
        (make(), make(), make(), make()),
        (make(), make(), make(), make()),
        (make(), make(), make(), make()),
        make(), make(), make(),
        ntuple(_ -> make(), Val(12)),
        nothing, nothing, nothing,
        nothing, nothing, nothing,
        nothing, nothing, nothing, nothing, nothing, nothing
    )
end

"""
    create_field_workspace(fields) -> StepWorkspace

Allocate the field-solver scratch buffers of [`StepWorkspace`](@ref) from `fields` without
requiring a `PhaseSpacePool` (for example in multi-species steppers).
"""
function create_field_workspace(fields::Union{HybridFields1D, HybridFields2D, HybridFields3D})
    proto = _work_proto(fields)
    FT = eltype(proto)
    make() = similar(proto)

    return StepWorkspace{FT, typeof(proto), Array{FT, 5}}(
        (make(), make(), make()),
        (make(), make(), make(), make()),
        (make(), make(), make(), make()),
        (make(), make(), make(), make()),
        make(), make(), make(),
        ntuple(_ -> make(), Val(12)),
        nothing, nothing, nothing,
        nothing, nothing, nothing,
        nothing, nothing, nothing, nothing, nothing, nothing
    )
end

"""
    cgl_workspace!(work::StepWorkspace, fields) -> (Ppx, Ppy, Ppz)

Return the three divergence buffers used by the CGL pressure closure, allocating them
lazily on first use so non-CGL simulations pay zero memory overhead.
"""
function cgl_workspace!(work::StepWorkspace, fields)
    proto = _work_proto(fields)
    pdiv = work.cgl_pdiv
    if pdiv === nothing || size(pdiv[1]) != size(proto)
        pdiv = (similar(proto), similar(proto), similar(proto))
        work.cgl_pdiv = pdiv
    end
    return pdiv
end

"""
    inertia_workspace!(work::StepWorkspace, fields) -> (Jx, Jy, Jz)

Return the three current-density buffers used by the electron-inertia term
`E_inertia = (m_e/n) ∂_t J`, allocating them on first use.
"""
function inertia_workspace!(work::StepWorkspace{FT}, fields) where {FT}
    J = work.J_prev
    if J === nothing || size(J[1]) != size(fields.By)
        J = (similar(fields.By), similar(fields.By), similar(fields.By))
        for j in J
            fill!(j, zero(FT))
        end
        work.J_prev = J
    end
    return J
end

"""
    collision_workspace!(work::StepWorkspace, pool, n_active) -> (R_raw, k1, k2, f_orig, A_solve)

Return the collision buffers, allocating them on first use (and reallocating when the number
of active blocks changes).  The buffers are host arrays with the same layout as `pool.f`
restricted to `n_active` blocks, matching the host-side collision driver.
"""
function collision_workspace!(work::StepWorkspace{FT}, pool, n_active::Integer) where {FT}
    dims = (size(pool.f)[1:(ndims(pool.f) - 1)]..., Int(n_active))
    R = work.R_raw
    B = work.coll_bufs
    if R === nothing || size(R) != dims
        R = similar(pool.f, dims)
        work.R_raw = R
    end
    if B === nothing || size(B[1]) != size(pool.f)
        B = (similar(pool.f), similar(pool.f), similar(pool.f))
        work.coll_bufs = B
    end
    A = work.A_solve
    if A === nothing
        A = Matrix{FT}(undef, 5, 5)
        work.A_solve = A
    end
    return R, B[1], B[2], B[3], A
end

"""
    collision_rhs_buffer!(work::StepWorkspace, pool, n_active) -> R_raw

Lazily allocate and return the host-side `R_raw` scratch array shaped like `pool.f`
restricted to `n_active` blocks. Used only when `compute_dougherty_collisions!` cannot
write directly into its output `rhs` (e.g. `accumulate = true` or device arrays).
"""
function collision_rhs_buffer!(work::StepWorkspace, pool, n_active::Integer)
    dims = (size(pool.f)[1:(ndims(pool.f) - 1)]..., Int(n_active))
    R = work.R_raw
    if R === nothing || size(R) != dims
        R = similar(pool.f, dims)
        work.R_raw = R
    end
    return R
end

"""
    collision_stage_buffer!(work::StepWorkspace, pool) -> k_buf

Lazily allocate and return a single `pool.f`-shaped stage buffer on `work.coll_k`.
Used by `dougherty_collision_step!` only for `low_storage = true` pools where `pool.rhs`
is empty; 3-register pools reuse `pool.rhs` directly with zero extra memory.
"""
function collision_stage_buffer!(work::StepWorkspace, pool)
    k = work.coll_k
    if k === nothing || size(k) != size(pool.f)
        k = similar(pool.f)
        work.coll_k = k
    end
    return k
end

@inline _linear_spatial_cell(coords::AbstractMatrix{<:Integer}, b::Int, ::NTuple{1, Int}) = Int(coords[1, b])
@inline _linear_spatial_cell(coords::AbstractMatrix{<:Integer}, b::Int, nc::NTuple{2, Int}) =
    Int(coords[1, b]) + nc[1] * (Int(coords[2, b]) - 1)
@inline _linear_spatial_cell(coords::AbstractMatrix{<:Integer}, b::Int, nc::NTuple{3, Int}) =
    Int(coords[1, b]) + nc[1] * ((Int(coords[2, b]) - 1) + nc[2] * (Int(coords[3, b]) - 1))

"""
    collision_cell_map!(offsets, blocks, coords, n_active, ncells) -> (offsets, blocks)

Build a 1-based Compressed Sparse Row (CSR) mapping from linear spatial cell index
`1:prod(ncells)` to active phase-space block IDs in `1:n_active` using an in-place
two-pass counting sort with zero steady-state heap allocations.
"""
function collision_cell_map!(
        offsets::Vector{Int32},
        blocks::Vector{Int32},
        coords::AbstractMatrix{<:Integer},
        n_active::Int,
        ncells::NTuple{ND, Int}
    ) where {ND}
    n_cells = prod(ncells)
    length(offsets) < n_cells + 1 && resize!(offsets, n_cells + 1)
    length(blocks) < n_active && resize!(blocks, n_active)

    @inbounds for c in 1:(n_cells + 1)
        offsets[c] = Int32(0)
    end
    @inbounds for b in 1:n_active
        cell = _linear_spatial_cell(coords, b, ncells)
        offsets[cell + 1] += Int32(1)
    end
    @inbounds begin
        offsets[1] = Int32(1)
        for c in 1:n_cells
            offsets[c + 1] += offsets[c]
        end
        for b in 1:n_active
            cell = _linear_spatial_cell(coords, b, ncells)
            pos = offsets[cell]
            blocks[pos] = Int32(b)
            offsets[cell] = pos + Int32(1)
        end
        for c in (n_cells + 1):-1:2
            offsets[c] = offsets[c - 1]
        end
        offsets[1] = Int32(1)
    end
    return offsets, blocks
end

"""
    collision_cell_map!(work::StepWorkspace, coords, n_active, ncells) -> (offsets, blocks)

Workspace-backed overload of [`collision_cell_map!`](@ref) that caches CSR buffers on
`work.coll_offsets` and `work.coll_blocks`.
"""
function collision_cell_map!(
        work::StepWorkspace,
        coords::AbstractMatrix{<:Integer},
        n_active::Int,
        ncells::NTuple{ND, Int}
    ) where {ND}
    offsets = work.coll_offsets
    if offsets === nothing
        offsets = Vector{Int32}(undef, prod(ncells) + 1)
        work.coll_offsets = offsets
    end
    blocks = work.coll_blocks
    if blocks === nothing
        blocks = Vector{Int32}(undef, max(n_active, 1))
        work.coll_blocks = blocks
    end
    return collision_cell_map!(offsets, blocks, coords, n_active, ncells)
end

end # module Workspace

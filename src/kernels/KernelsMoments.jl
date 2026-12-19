module KernelsMoments

using KernelAbstractions
using ..BasisGLL
using ..Grids
using ..KernelsVlasovCPU: cpu_moments_1d!, cpu_moments_2d!, cpu_moments_3d!, _use_native_cpu, _dispatch_device_or_ka_cpu
using ..BackendServices: _sync_cpu_ka!
using ..FieldKernels: moments_device!
using ..TimerUtils: @_cpu_batch

export compute_moments!, compute_moments_2d!, compute_moments_3d!

@inline _cpu_moments_dispatch(fields, pool, basis, ::Nothing, grid, vol_factor, n_active, ::Val{1}) =
    cpu_moments_1d!(fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords, basis, grid, vol_factor, n_active)
@inline _cpu_moments_dispatch(fields, pool, basis, basis_v::GLLBasis, grid, vol_factor, n_active, ::Val{1}) =
    cpu_moments_1d!(fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords, basis, grid, vol_factor, n_active, basis_v)
@inline _cpu_moments_dispatch(fields, pool, basis, ::Nothing, grid, vol_factor, n_active, ::Val{2}) =
    cpu_moments_2d!(fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords, basis, grid, vol_factor, n_active)
@inline _cpu_moments_dispatch(fields, pool, basis, basis_v::GLLBasis, grid, vol_factor, n_active, ::Val{2}) =
    cpu_moments_2d!(fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords, basis, grid, vol_factor, n_active, basis_v)
@inline _cpu_moments_dispatch(fields, pool, basis, ::Nothing, grid, vol_factor, n_active, ::Val{3}) =
    cpu_moments_3d!(fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords, basis, grid, vol_factor, n_active)
@inline _cpu_moments_dispatch(fields, pool, basis, basis_v::GLLBasis, grid, vol_factor, n_active, ::Val{3}) =
    cpu_moments_3d!(fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords, basis, grid, vol_factor, n_active, basis_v)

@noinline function _compute_moments_device!(
        n_arr, ux_arr, uy_arr, uz_arr, pool, basis, basis_v, grid, vol_factor, n_active::Int, floor_val, vnd::Val{ND}
    ) where {ND}
    backend = get_backend(pool.f)
    if basis_v === nothing
        moments_device!(
            n_arr, ux_arr, uy_arr, uz_arr, pool,
            basis, grid, vol_factor, n_active, floor_val, vnd
        )
    else
        moments_device!(
            n_arr, ux_arr, uy_arr, uz_arr, pool,
            basis, basis_v, grid, vol_factor, n_active, floor_val, vnd
        )
    end
    _sync_cpu_ka!(backend)
    return nothing
end

function _compute_moments!(
        fields::HybridFields{ND, FTF},
        pool::PhaseSpacePool{ND},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid{ND, FT},
        n_active::Int;
        n_floor::Real = 1.0e-4,
        basis_v::Union{Nothing, GLLBasis} = nothing
    ) where {ND, FTF, P, FT}
    n_arr = fields.n
    ux_arr = fields.ux
    uy_arr = fields.uy
    uz_arr = fields.uz

    # Integral factor: (Δvx/2) * (Δvy/2) * (Δvz/2) = Δvx Δvy Δvz / 8
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * FT(0.125)
    floor_val = FTF(n_floor)

    use_host = _use_native_cpu(n_arr, pool.f, pool.block_coords)
    if use_host
        fill!(n_arr, zero(FTF))
        fill!(ux_arr, zero(FTF))
        fill!(uy_arr, zero(FTF))
        fill!(uz_arr, zero(FTF))
        _cpu_moments_dispatch(fields, pool, basis, basis_v, grid, vol_factor, n_active, Val(ND))
    else
        _dispatch_device_or_ka_cpu(
            _compute_moments_device!, (n_arr, pool.f, pool.block_coords),
            n_arr, ux_arr, uy_arr, uz_arr, pool, basis, basis_v, grid, vol_factor, n_active, floor_val, Val(ND)
        )
        return nothing
    end

    if n_arr isa Array
        if length(n_arr) >= 4096
            @_cpu_batch for i in eachindex(n_arr)
                @inbounds begin
                    denom = max(n_arr[i], floor_val)
                    ux_arr[i] = ux_arr[i] / denom
                    uy_arr[i] = uy_arr[i] / denom
                    uz_arr[i] = uz_arr[i] / denom
                end
            end
        else
            @inbounds for i in eachindex(n_arr)
                denom = max(n_arr[i], floor_val)
                ux_arr[i] = ux_arr[i] / denom
                uy_arr[i] = uy_arr[i] / denom
                uz_arr[i] = uz_arr[i] / denom
            end
        end
    else
        @. ux_arr = ux_arr / max(n_arr, floor_val)
        @. uy_arr = uy_arr / max(n_arr, floor_val)
        @. uz_arr = uz_arr / max(n_arr, floor_val)
    end
    return nothing
end

"""
    compute_moments!(fields, pool, basis, grid, n_active; n_floor=1e-4)
    compute_moments!(fields, pool, basis, grid, mgr; n_floor=1e-4)
    compute_moments!(fields, pool, basis, grid; n_floor=1e-4)

Reduce macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from phase-space
distribution `f`. Zeroes out moment buffers, accumulates block contributions in type `FTF`,
and divides by `max(n, n_floor)`. Supports 1D3V, 2D3V, and 3D3V `PhaseGrid`/`PhaseSpacePool`.
"""
compute_moments!(fields::HybridFields{ND}, pool::PhaseSpacePool{ND}, basis::GLLBasis, grid::PhaseGrid{ND}, n_active::Int; n_floor::Real = 1.0e-4, basis_v::Union{Nothing, GLLBasis} = nothing) where {ND} =
    _compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor, basis_v = basis_v)

compute_moments!(fields::HybridFields1D, pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::BlockManager; kwargs...) =
    _compute_moments!(fields, pool, basis, grid, mgr.n_active; kwargs...)

compute_moments!(fields::HybridFields{ND}, pool::PhaseSpacePool{ND}, basis::GLLBasis, grid::PhaseGrid{ND}; kwargs...) where {ND} =
    _compute_moments!(fields, pool, basis, grid, size(pool.f, ndims(pool.f)); kwargs...)

"""
    compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor=1e-4)
    compute_moments_2d!(fields, pool, basis, grid; n_floor=1e-4)

Reduce 2D macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from 5D distribution `f`.
"""
compute_moments_2d!(fields::HybridFields2D, pool::PhaseSpacePool2D3V, basis::GLLBasis, grid::PhaseGrid2D3V, n_active::Int; n_floor::Real = 1.0e-4, basis_v::Union{Nothing, GLLBasis} = nothing) =
    _compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor, basis_v = basis_v)

compute_moments_2d!(fields::HybridFields2D, pool::PhaseSpacePool2D3V, basis::GLLBasis, grid::PhaseGrid2D3V; kwargs...) =
    _compute_moments!(fields, pool, basis, grid, size(pool.f, 6); kwargs...)

"""
    compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor=1e-4)
    compute_moments_3d!(fields, pool, basis, grid; n_floor=1e-4)

Reduce 3D macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from 6D distribution `f`.
"""
compute_moments_3d!(fields::HybridFields3D, pool::PhaseSpacePool3D3V, basis::GLLBasis, grid::PhaseGrid3D3V, n_active::Int; n_floor::Real = 1.0e-4, basis_v::Union{Nothing, GLLBasis} = nothing) =
    _compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor, basis_v = basis_v)

compute_moments_3d!(fields::HybridFields3D, pool::PhaseSpacePool3D3V, basis::GLLBasis, grid::PhaseGrid3D3V; kwargs...) =
    _compute_moments!(fields, pool, basis, grid, size(pool.f, 7); kwargs...)

end # module KernelsMoments

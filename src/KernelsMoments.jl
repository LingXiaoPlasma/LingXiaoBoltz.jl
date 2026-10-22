module KernelsMoments

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids
using ..KernelsVlasovCPU: cpu_moments_1d!, _use_native_cpu
using ..FieldKernels: moments_device!

export compute_moments!

macro _moments_1d_kernels(P)
    P isa Integer || error("@_moments_1d_kernels requires an integer literal")
    return esc(quote
        """
            compute_moments!(fields, pool, basis, grid, n_active; n_floor=1e-4)

        Reduce macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from phase space distribution `f`.
        Zeroes out moment buffers, accumulates block contributions in type `FTF`, and divides by `max(n, n_floor)`.
        """
        function compute_moments!(
                fields::HybridFields1D{FTF},
                pool::PhaseSpacePool1D3V,
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid1D3V{FT},
                n_active::Int;
                n_floor::Real = 1.0e-4
            ) where {FTF, FT}
            backend = get_backend(pool.f)

            # Reset moment arrays
            fill!(fields.n, zero(FTF))
            fill!(fields.ux, zero(FTF))
            fill!(fields.uy, zero(FTF))
            fill!(fields.uz, zero(FTF))

            # Integral factor: (Δvx/2) * (Δvy/2) * (Δvz/2) = Δvx Δvy Δvz / 8
            vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * FT(0.125)

            if _use_native_cpu(fields.n, pool.f, pool.block_coords)
                # Host arrays: deterministic element loop (KernelsVlasovCPU), blocks in
                # index order; agrees with the atomic KA kernel to round-off.
                cpu_moments_1d!(
                    fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords,
                    basis, grid, vol_factor, n_active
                )
            else
                moments_device!(
                    fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords,
                    basis, grid, vol_factor, n_active, Val(1)
                )
                KernelAbstractions.synchronize(backend)
            end

            # Convert momentum n*u into bulk velocity u = (n*u) / max(n, n_floor)
            floor_val = FTF(n_floor)
            fields.ux .= fields.ux ./ max.(fields.n, floor_val)
            fields.uy .= fields.uy ./ max.(fields.n, floor_val)
            fields.uz .= fields.uz ./ max.(fields.n, floor_val)

            return nothing
        end
    end)
end

@_moments_1d_kernels 2
@_moments_1d_kernels 3
@_moments_1d_kernels 4
@_moments_1d_kernels 5


"""
    compute_moments!(fields, pool, basis, grid, mgr; n_floor=1e-4)
    compute_moments!(fields, pool, basis, grid; n_floor=1e-4)

Convenience overloads taking BlockManager or defaulting to all allocated blocks in pool.
"""
compute_moments!(fields::HybridFields1D, pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::BlockManager; kwargs...) =
    compute_moments!(fields, pool, basis, grid, mgr.n_active; kwargs...)

compute_moments!(fields::HybridFields1D, pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V; kwargs...) =
    compute_moments!(fields, pool, basis, grid, size(pool.f, 5); kwargs...)

end # module KernelsMoments

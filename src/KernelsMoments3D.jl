module KernelsMoments3D

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids3D
using ..KernelsVlasovCPU: cpu_moments_3d!, _use_native_cpu
using ..FieldKernels: moments_device!

export compute_moments_3d!

# Moment reduction for 3D3V blocks.  Host arrays use the native element loop
# (`KernelsVlasovCPU.cpu_moments_3d!`), device arrays the barrier-free kernel
# `FieldKernels.moments_device!`.
macro _moment_3d_kernels(P)
    P isa Integer || error("@_moment_3d_kernels requires an integer literal")
    return esc(quote
        """
            compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor=1e-4)

        Reduce 3D macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from
        the 6D distribution `f`.
        """
        function compute_moments_3d!(
                fields::HybridFields3D{FTF},
                pool::PhaseSpacePool3D3V,
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid3D3V{FT},
                n_active::Int;
                n_floor::Real = 1.0e-4
            ) where {FTF, FT}
            backend = get_backend(pool.f)

            fill!(fields.n, zero(FTF))
            fill!(fields.ux, zero(FTF))
            fill!(fields.uy, zero(FTF))
            fill!(fields.uz, zero(FTF))

            vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * FT(0.125)

            if _use_native_cpu(fields.n, pool.f, pool.block_coords)
                # Host arrays: deterministic element loop (KernelsVlasovCPU), blocks in
                # index order.  The KA kernel accumulates with atomics, whose order is
                # backend-dependent, so in general the paths agree to round-off.
                cpu_moments_3d!(
                    fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords,
                    basis, grid, vol_factor, n_active
                )
            else
                moments_device!(
                    fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords,
                    basis, grid, vol_factor, n_active, Val(3)
                )
                KernelAbstractions.synchronize(backend)
            end

            floor_val = FTF(n_floor)
            @. fields.ux = fields.ux / max(fields.n, floor_val)
            @. fields.uy = fields.uy / max(fields.n, floor_val)
            @. fields.uz = fields.uz / max(fields.n, floor_val)

            return nothing
        end
    end)
end

@_moment_3d_kernels 2
@_moment_3d_kernels 3
@_moment_3d_kernels 4
@_moment_3d_kernels 5


"""
    compute_moments_3d!(fields, pool, basis, grid; n_floor=1e-4)

Convenience overload automatically determining the active block count.
"""
compute_moments_3d!(fields::HybridFields3D, pool::PhaseSpacePool3D3V, basis::GLLBasis, grid::PhaseGrid3D3V; kwargs...) =
    compute_moments_3d!(fields, pool, basis, grid, size(pool.f, 7); kwargs...)

end # module KernelsMoments3D

module KernelsMoments2D

using KernelAbstractions
using StaticArrays
using Atomix
using ..BasisGLL
using ..Grids2D
using ..KernelsVlasovCPU: cpu_moments_2d!, _use_native_cpu

export compute_moments_2d!, compute_moments_2d_kernel!

macro _moments_2d_kernels(P)
    P isa Integer || error("@_moments_2d_kernels requires an integer literal")
    kname = Symbol("compute_moments_2d_kernel_", P)
    return esc(quote
        """
            compute_moments_2d_kernel!

        Compute 2D macroscopic ion moments (n, ux, uy, uz) from 5D phase space distribution f:
        f layout: (vx, vy, vz, x, y, b).
        """
        @kernel unsafe_indices = true function $(kname)(
                n, nux, nuy, nuz,
                @Const(f),
                @Const(block_coords),
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid2D3V{FT},
                vol_factor::FT
            ) where {FT}
            # Workgroup (P, P, P, P): one work-item per velocity node and x-node, looping
            # over the P y-nodes, as the 3D kernel loops over (y, z).  An earlier version
            # used (P, P, P, P²), i.e. 3125 work-items at P = 5, above the 1024 limit of
            # CUDA devices.
            β, γ, δ, αx = @index(Local, NTuple)
            b = @index(Group, Linear)

            sh_m0 = @localmem FT ($P, $P, $P, $P)
            sh_m1x = @localmem FT ($P, $P, $P, $P)
            sh_m1y = @localmem FT ($P, $P, $P, $P)
            sh_m1z = @localmem FT ($P, $P, $P, $P)

            for αy in 1:$P
                @inbounds begin
                    # Per-work-item values are recomputed inside each barrier-separated
                    # region: KernelAbstractions 0.9's CPU backend does not carry plain
                    # variables across `@synchronize`.
                    ivx = block_coords[3, b]
                    ivy = block_coords[4, b]
                    ivz = block_coords[5, b]
                    ξ = basis.ξ
                    w = basis.w
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    m0 = f[β, γ, δ, αx, αy, b] * (w[β] * w[γ] * w[δ])
                    sh_m0[β, γ, δ, αx] = m0
                    sh_m1x[β, γ, δ, αx] = vx * m0
                    sh_m1y[β, γ, δ, αx] = vy * m0
                    sh_m1z[β, γ, δ, αx] = vz * m0
                end
                @synchronize

                # Thread (1, 1, 1, αx) reduces the P³ velocity nodes of node (αx, αy).
                if β == 1 && γ == 1 && δ == 1
                    @inbounds begin
                        FTF = eltype(n)
                        ix = block_coords[1, b]
                        iy = block_coords[2, b]
                        sum0 = zero(FT)
                        sum1x = zero(FT)
                        sum1y = zero(FT)
                        sum1z = zero(FT)
                        for k in 1:$P, j in 1:$P, i in 1:$P
                            sum0 += sh_m0[i, j, k, αx]
                            sum1x += sh_m1x[i, j, k, αx]
                            sum1y += sh_m1y[i, j, k, αx]
                            sum1z += sh_m1z[i, j, k, αx]
                        end
                        Atomix.@atomic n[αx, αy, ix, iy] += FTF(sum0 * vol_factor)
                        Atomix.@atomic nux[αx, αy, ix, iy] += FTF(sum1x * vol_factor)
                        Atomix.@atomic nuy[αx, αy, ix, iy] += FTF(sum1y * vol_factor)
                        Atomix.@atomic nuz[αx, αy, ix, iy] += FTF(sum1z * vol_factor)
                    end
                end
                @synchronize
            end
        end

        """
            compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor=1e-4)

        Reduce 2D macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from 5D distribution `f`.
        """
        function compute_moments_2d!(
                fields::HybridFields2D{FTF},
                pool::PhaseSpacePool2D3V,
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid2D3V{FT},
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
                cpu_moments_2d!(
                    fields.n, fields.ux, fields.uy, fields.uz, pool.f, pool.block_coords,
                    basis, grid, vol_factor, n_active
                )
            else
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(
                    fields.n,
                    fields.ux,
                    fields.uy,
                    fields.uz,
                    pool.f,
                    pool.block_coords,
                    basis,
                    grid,
                    vol_factor;
                    ndrange = ($P, $P, $P, $P * n_active)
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

@_moments_2d_kernels 2
@_moments_2d_kernels 3
@_moments_2d_kernels 4
@_moments_2d_kernels 5

const compute_moments_2d_kernel! = compute_moments_2d_kernel_4

"""
    compute_moments_2d!(fields, pool, basis, grid; n_floor=1e-4)

Convenience overload automatically determining active element count from pool size.
"""
compute_moments_2d!(fields::HybridFields2D, pool::PhaseSpacePool2D3V, basis::GLLBasis, grid::PhaseGrid2D3V; kwargs...) =
    compute_moments_2d!(fields, pool, basis, grid, size(pool.f, 6); kwargs...)

end # module KernelsMoments2D

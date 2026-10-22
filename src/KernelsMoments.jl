module KernelsMoments

using KernelAbstractions
using StaticArrays
using Atomix
using ..BasisGLL
using ..Grids
using ..KernelsVlasovCPU: cpu_moments_1d!, _use_native_cpu

export compute_moments!, compute_moments_kernel!

macro _moments_1d_kernels(P)
    P isa Integer || error("@_moments_1d_kernels requires an integer literal")
    kname = Symbol("compute_moments_kernel_", P)
    return esc(quote
        @kernel unsafe_indices = true function $(kname)(
                n, nux, nuy, nuz,
                @Const(f),
                @Const(block_coords),
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid1D3V{FT},
                vol_factor::FT
            ) where {FT}
            β, γ, δ, α = @index(Local, NTuple)
            b = @index(Group, Linear)

            sh_m0 = @localmem FT ($P, $P, $P, $P)
            sh_m1x = @localmem FT ($P, $P, $P, $P)
            sh_m1y = @localmem FT ($P, $P, $P, $P)
            sh_m1z = @localmem FT ($P, $P, $P, $P)

            @inbounds begin
                ivx = block_coords[2, b]
                ivy = block_coords[3, b]
                ivz = block_coords[4, b]

                ξ = basis.ξ
                w = basis.w

                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                val = f[β, γ, δ, α, b]
                weight = w[β] * w[γ] * w[δ]
                m0 = val * weight

                sh_m0[β, γ, δ, α] = m0
                sh_m1x[β, γ, δ, α] = vx * m0
                sh_m1y[β, γ, δ, α] = vy * m0
                sh_m1z[β, γ, δ, α] = vz * m0
            end
            @synchronize

            # Thread (1, 1, 1, α) reduces the P³ velocity nodes and accumulates
            if β == 1 && γ == 1 && δ == 1
                @inbounds begin
                    FTF = eltype(n)
                    ix = block_coords[1, b]
                    sum0 = zero(FT)
                    sum1x = zero(FT)
                    sum1y = zero(FT)
                    sum1z = zero(FT)

                    for k in 1:$P, j in 1:$P, i in 1:$P
                        sum0 += sh_m0[i, j, k, α]
                        sum1x += sh_m1x[i, j, k, α]
                        sum1y += sh_m1y[i, j, k, α]
                        sum1z += sh_m1z[i, j, k, α]
                    end

                    Atomix.@atomic n[α, ix] += FTF(sum0 * vol_factor)
                    Atomix.@atomic nux[α, ix] += FTF(sum1x * vol_factor)
                    Atomix.@atomic nuy[α, ix] += FTF(sum1y * vol_factor)
                    Atomix.@atomic nuz[α, ix] += FTF(sum1z * vol_factor)
                end
            end
        end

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

const compute_moments_kernel! = compute_moments_kernel_4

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

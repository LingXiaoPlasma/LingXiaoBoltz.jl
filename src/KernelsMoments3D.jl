module KernelsMoments3D

using KernelAbstractions
using StaticArrays
using Atomix
using ..BasisGLL
using ..Grids3D

export compute_moments_3d!, compute_moments_3d_kernel!

"""
    compute_moments_3d_kernel!

Compute 3D macroscopic ion moments (n, ux, uy, uz) from 6D phase space distribution f:
f layout: (vx, vy, vz, x, y, z, b).
Workgroup size: (4, 4, 4, 4) = 256 threads.
Each workgroup processes one 6D block b, looping over the 16 spatial (ay, az) node pairs.
"""
@kernel unsafe_indices = true function compute_moments_3d_kernel!(
        n, nux, nuy, nuz,
        @Const(f),
        @Const(block_coords),
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT},
        vol_factor::FT
    ) where {FT}
    β, γ, δ, ax = @index(Local, NTuple)
    b = @index(Group, NTuple)[4]
    FTF = eltype(n)

    sh_m0 = @localmem FT (4, 4, 4, 4)
    sh_m1x = @localmem FT (4, 4, 4, 4)
    sh_m1y = @localmem FT (4, 4, 4, 4)
    sh_m1z = @localmem FT (4, 4, 4, 4)

    @inbounds begin
        ix = block_coords[1, b]
        iy = block_coords[2, b]
        iz = block_coords[3, b]
        ivx = block_coords[4, b]
        ivy = block_coords[5, b]
        ivz = block_coords[6, b]

        ξ = basis.ξ
        w = basis.w

        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

        weight = w[β] * w[γ] * w[δ]
    end

    for az in 1:4, ay in 1:4
        @inbounds begin
            val = f[β, γ, δ, ax, ay, az, b]
            m0 = val * weight

            sh_m0[β, γ, δ, ax] = m0
            sh_m1x[β, γ, δ, ax] = vx * m0
            sh_m1y[β, γ, δ, ax] = vy * m0
            sh_m1z[β, γ, δ, ax] = vz * m0
        end
        @synchronize

        # Thread (1, 1, 1, ax) reduces the 64 velocity nodes for spatial node (ax, ay, az)
        if β == 1 && γ == 1 && δ == 1
            @inbounds begin
                sum0 = zero(FT)
                sum1x = zero(FT)
                sum1y = zero(FT)
                sum1z = zero(FT)

                for k in 1:4, j in 1:4, i in 1:4
                    sum0 += sh_m0[i, j, k, ax]
                    sum1x += sh_m1x[i, j, k, ax]
                    sum1y += sh_m1y[i, j, k, ax]
                    sum1z += sh_m1z[i, j, k, ax]
                end

                Atomix.@atomic n[ax, ay, az, ix, iy, iz] += FTF(sum0 * vol_factor)
                Atomix.@atomic nux[ax, ay, az, ix, iy, iz] += FTF(sum1x * vol_factor)
                Atomix.@atomic nuy[ax, ay, az, ix, iy, iz] += FTF(sum1y * vol_factor)
                Atomix.@atomic nuz[ax, ay, az, ix, iy, iz] += FTF(sum1z * vol_factor)
            end
        end
        @synchronize
    end
end

"""
    compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor=1e-4)

Reduce 3D macroscopic density `n` and bulk flow velocity `u_i = (ux, uy, uz)` from 6D distribution `f`.
"""
function compute_moments_3d!(
        fields::HybridFields3D{FTF},
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis4{FT},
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

    kernel! = compute_moments_3d_kernel!(backend, (4, 4, 4, 4))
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
        ndrange = (4, 4, 4, 4 * n_active)
    )
    KernelAbstractions.synchronize(backend)

    floor_val = FTF(n_floor)
    @. fields.ux = fields.ux / max(fields.n, floor_val)
    @. fields.uy = fields.uy / max(fields.n, floor_val)
    @. fields.uz = fields.uz / max(fields.n, floor_val)

    return nothing
end

"""
    compute_moments_3d!(fields, pool, basis, grid; n_floor=1e-4)

Convenience overload automatically determining active block count.
"""
compute_moments_3d!(fields::HybridFields3D, pool::PhaseSpacePool3D3V, basis::GLLBasis4, grid::PhaseGrid3D3V; kwargs...) =
    compute_moments_3d!(fields, pool, basis, grid, size(pool.f, 7); kwargs...)

end # module KernelsMoments3D

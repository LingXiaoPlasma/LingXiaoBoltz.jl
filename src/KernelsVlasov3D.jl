module KernelsVlasov3D

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids3D

export vlasov_dg_rhs_3d!, vlasov_dg_rhs_3d_kernel!,
    vlasov_dg_stage_update_3d!, vlasov_dg_stage_update_3d_kernel!

@inline function upwind_flux(vel::FT, f_L::FT, f_R::FT) where {FT}
    return vel > zero(FT) ? vel * f_L : vel * f_R
end

"""
    vlasov_dg_rhs_3d_kernel!

6D DG-GLL Vlasov RHS kernel for 3D3V phase-space elements (vx, vy, vz, x, y, z).
Workgroup size: (4, 4, 4, 4) = 256 threads.
Each workgroup processes one 6D element b, looping over the 16 pairs of spatial (ay, az) nodes.
"""
@kernel unsafe_indices = true function vlasov_dg_rhs_3d_kernel!(
        rhs,
        @Const(f),
        @Const(Ex),
        @Const(Ey),
        @Const(Ez),
        @Const(Bx),
        @Const(By),
        @Const(Bz),
        @Const(block_coords),
        @Const(neighbors),
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT}
    ) where {FT}
    β, γ, δ, ax = @index(Local, NTuple)
    b = @index(Group, NTuple)[4]

    ix = block_coords[1, b]
    iy = block_coords[2, b]
    iz = block_coords[3, b]
    ivx = block_coords[4, b]
    ivy = block_coords[5, b]
    ivz = block_coords[6, b]

    ξ = basis.ξ
    Dw = basis.D_weak
    winv = basis.w_inv

    # Velocity coordinates
    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

    sh = @localmem FT (4, 4, 4, 4)

    for az in 1:4, ay in 1:4
        @inbounds sh[β, γ, δ, ax] = f[β, γ, δ, ax, ay, az, b]
        @synchronize

        @inbounds begin
            ex = FT(Ex[ax, ay, az, ix, iy, iz])
            ey = FT(Ey[ax, ay, az, ix, iy, iz])
            ez = FT(Ez[ax, ay, az, ix, iy, iz])
            bx = FT(Bx[ax, ay, az, ix, iy, iz])
            by = FT(By[ax, ay, az, ix, iy, iz])
            bz = FT(Bz[ax, ay, az, ix, iy, iz])

            # Acceleration
            ax_acc = grid.qm * (ex + vy * bz - vz * by)
            ay_acc = grid.qm * (ey + vz * bx - vx * bz)
            az_acc = grid.qm * (ez + vx * by - vy * bx)

            # Volume terms in x and velocity
            Lx = zero(FT)
            Lvx = zero(FT)
            Lvy = zero(FT)
            Lvz = zero(FT)

            for m in 1:4
                Lx += Dw[ax, m] * sh[β, γ, δ, m]
                Lvx += Dw[β, m] * sh[m, γ, δ, ax]
                Lvy += Dw[γ, m] * sh[β, m, δ, ax]
                Lvz += Dw[δ, m] * sh[β, γ, m, ax]
            end

            Lx *= vx
            Lvx *= ax_acc
            Lvy *= ay_acc
            Lvz *= az_acc

            # Volume terms in y and z
            Ly = zero(FT)
            for m in 1:4
                Ly += Dw[ay, m] * f[β, γ, δ, ax, m, az, b]
            end
            Ly *= vy

            Lz = zero(FT)
            for m in 1:4
                Lz += Dw[az, m] * f[β, γ, δ, ax, ay, m, b]
            end
            Lz *= vz

            # 1. Surface fluxes in vx (faces 7 & 8)
            if β == 4
                nb = neighbors[7, b]
                fp = nb == 0 ? zero(FT) : f[1, γ, δ, ax, ay, az, nb]
                Lvx += upwind_flux(ax_acc, sh[4, γ, δ, ax], fp) * winv[4]
            elseif β == 1
                nb = neighbors[8, b]
                fm = nb == 0 ? zero(FT) : f[4, γ, δ, ax, ay, az, nb]
                Lvx -= upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winv[1]
            end

            # 2. Surface fluxes in vy (faces 9 & 10)
            if γ == 4
                nb = neighbors[9, b]
                fp = nb == 0 ? zero(FT) : f[β, 1, δ, ax, ay, az, nb]
                Lvy += upwind_flux(ay_acc, sh[β, 4, δ, ax], fp) * winv[4]
            elseif γ == 1
                nb = neighbors[10, b]
                fm = nb == 0 ? zero(FT) : f[β, 4, δ, ax, ay, az, nb]
                Lvy -= upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winv[1]
            end

            # 3. Surface fluxes in vz (faces 11 & 12)
            if δ == 4
                nb = neighbors[11, b]
                fp = nb == 0 ? zero(FT) : f[β, γ, 1, ax, ay, az, nb]
                Lvz += upwind_flux(az_acc, sh[β, γ, 4, ax], fp) * winv[4]
            elseif δ == 1
                nb = neighbors[12, b]
                fm = nb == 0 ? zero(FT) : f[β, γ, 4, ax, ay, az, nb]
                Lvz -= upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winv[1]
            end

            # 4. Surface fluxes in x (faces 1 & 2)
            if ax == 4
                nb = neighbors[1, b]
                fp = nb == 0 ? zero(FT) : f[β, γ, δ, 1, ay, az, nb]
                Lx += upwind_flux(vx, sh[β, γ, δ, 4], fp) * winv[4]
            elseif ax == 1
                nb = neighbors[2, b]
                fm = nb == 0 ? zero(FT) : f[β, γ, δ, 4, ay, az, nb]
                Lx -= upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
            end

            # 5. Surface fluxes in y (faces 3 & 4)
            if ay == 4
                nb = neighbors[3, b]
                fp = nb == 0 ? zero(FT) : f[β, γ, δ, ax, 1, az, nb]
                Ly += upwind_flux(vy, f[β, γ, δ, ax, 4, az, b], fp) * winv[4]
            elseif ay == 1
                nb = neighbors[4, b]
                fm = nb == 0 ? zero(FT) : f[β, γ, δ, ax, 4, az, nb]
                Ly -= upwind_flux(vy, fm, f[β, γ, δ, ax, 1, az, b]) * winv[1]
            end

            # 6. Surface fluxes in z (faces 5 & 6)
            if az == 4
                nb = neighbors[5, b]
                fp = nb == 0 ? zero(FT) : f[β, γ, δ, ax, ay, 1, nb]
                Lz += upwind_flux(vz, f[β, γ, δ, ax, ay, 4, b], fp) * winv[4]
            elseif az == 1
                nb = neighbors[6, b]
                fm = nb == 0 ? zero(FT) : f[β, γ, δ, ax, ay, 4, nb]
                Lz -= upwind_flux(vz, fm, f[β, γ, δ, ax, ay, 1, b]) * winv[1]
            end

            # Assemble full 6D semi-discrete RHS
            rhs[β, γ, δ, ax, ay, az, b] = -(
                FT(2) * grid.dx_inv * Lx +
                    FT(2) * grid.dy_inv * Ly +
                    FT(2) * grid.dz_inv * Lz +
                    FT(2) * grid.dv_inv[1] * Lvx +
                    FT(2) * grid.dv_inv[2] * Lvy +
                    FT(2) * grid.dv_inv[3] * Lvz
            )
        end
        @synchronize
    end
end

"""
    vlasov_dg_rhs_3d!(pool, fields, basis, grid, n_active)

Launch the 6D Vlasov RHS kernel across all active blocks.
"""
function vlasov_dg_rhs_3d!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D,
        basis::GLLBasis4,
        grid::PhaseGrid3D3V,
        n_active::Int;
        Bx = fields.Bx,
        By = fields.By,
        Bz = fields.Bz
    )
    backend = get_backend(pool.f)
    kernel! = vlasov_dg_rhs_3d_kernel!(backend, (4, 4, 4, 4))
    kernel!(
        pool.rhs,
        pool.f,
        fields.Ex,
        fields.Ey,
        fields.Ez,
        Bx,
        By,
        Bz,
        pool.block_coords,
        pool.neighbors,
        basis,
        grid;
        ndrange = (4, 4, 4, 4 * n_active)
    )
    return nothing
end

"""
    vlasov_dg_stage_update_3d_kernel!

Fused 6D DG-GLL Vlasov kernel evaluating dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src).
"""
@kernel unsafe_indices = true function vlasov_dg_stage_update_3d_kernel!(
        dest,
        @Const(f_src),
        @Const(f_base),
        c_base::FT,
        c_src::FT,
        c_dt::FT,
        @Const(Ex),
        @Const(Ey),
        @Const(Ez),
        @Const(Bx),
        @Const(By),
        @Const(Bz),
        @Const(block_coords),
        @Const(neighbors),
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT}
    ) where {FT}
    β, γ, δ, ax = @index(Local, NTuple)
    b = @index(Group, NTuple)[4]

    ix = block_coords[1, b]
    iy = block_coords[2, b]
    iz = block_coords[3, b]
    ivx = block_coords[4, b]
    ivy = block_coords[5, b]
    ivz = block_coords[6, b]

    ξ = basis.ξ
    Dw = basis.D_weak
    winv = basis.w_inv

    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

    sh = @localmem FT (4, 4, 4, 4)

    for az in 1:4, ay in 1:4
        @inbounds sh[β, γ, δ, ax] = f_src[β, γ, δ, ax, ay, az, b]
        @synchronize

        @inbounds begin
            ex = FT(Ex[ax, ay, az, ix, iy, iz])
            ey = FT(Ey[ax, ay, az, ix, iy, iz])
            ez = FT(Ez[ax, ay, az, ix, iy, iz])
            bx = FT(Bx[ax, ay, az, ix, iy, iz])
            by = FT(By[ax, ay, az, ix, iy, iz])
            bz = FT(Bz[ax, ay, az, ix, iy, iz])

            ax_acc = grid.qm * (ex + vy * bz - vz * by)
            ay_acc = grid.qm * (ey + vz * bx - vx * bz)
            az_acc = grid.qm * (ez + vx * by - vy * bx)

            Lx = zero(FT)
            Lvx = zero(FT)
            Lvy = zero(FT)
            Lvz = zero(FT)

            for m in 1:4
                Lx += Dw[ax, m] * sh[β, γ, δ, m]
                Lvx += Dw[β, m] * sh[m, γ, δ, ax]
                Lvy += Dw[γ, m] * sh[β, m, δ, ax]
                Lvz += Dw[δ, m] * sh[β, γ, m, ax]
            end

            Lx *= vx
            Lvx *= ax_acc
            Lvy *= ay_acc
            Lvz *= az_acc

            Ly = zero(FT)
            for m in 1:4
                Ly += Dw[ay, m] * f_src[β, γ, δ, ax, m, az, b]
            end
            Ly *= vy

            Lz = zero(FT)
            for m in 1:4
                Lz += Dw[az, m] * f_src[β, γ, δ, ax, ay, m, b]
            end
            Lz *= vz

            # Surface fluxes in velocity
            if β == 4
                nb = neighbors[7, b]
                fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, ax, ay, az, nb]
                Lvx += upwind_flux(ax_acc, sh[4, γ, δ, ax], fp) * winv[4]
            elseif β == 1
                nb = neighbors[8, b]
                fm = nb == 0 ? zero(FT) : f_src[4, γ, δ, ax, ay, az, nb]
                Lvx -= upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winv[1]
            end

            if γ == 4
                nb = neighbors[9, b]
                fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, ax, ay, az, nb]
                Lvy += upwind_flux(ay_acc, sh[β, 4, δ, ax], fp) * winv[4]
            elseif γ == 1
                nb = neighbors[10, b]
                fm = nb == 0 ? zero(FT) : f_src[β, 4, δ, ax, ay, az, nb]
                Lvy -= upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winv[1]
            end

            if δ == 4
                nb = neighbors[11, b]
                fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, ax, ay, az, nb]
                Lvz += upwind_flux(az_acc, sh[β, γ, 4, ax], fp) * winv[4]
            elseif δ == 1
                nb = neighbors[12, b]
                fm = nb == 0 ? zero(FT) : f_src[β, γ, 4, ax, ay, az, nb]
                Lvz -= upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winv[1]
            end

            # Surface fluxes in space
            if ax == 4
                nb = neighbors[1, b]
                fp = nb == 0 ? zero(FT) : f_src[β, γ, δ, 1, ay, az, nb]
                Lx += upwind_flux(vx, sh[β, γ, δ, 4], fp) * winv[4]
            elseif ax == 1
                nb = neighbors[2, b]
                fm = nb == 0 ? zero(FT) : f_src[β, γ, δ, 4, ay, az, nb]
                Lx -= upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
            end

            if ay == 4
                nb = neighbors[3, b]
                fp = nb == 0 ? zero(FT) : f_src[β, γ, δ, ax, 1, az, nb]
                Ly += upwind_flux(vy, f_src[β, γ, δ, ax, 4, az, b], fp) * winv[4]
            elseif ay == 1
                nb = neighbors[4, b]
                fm = nb == 0 ? zero(FT) : f_src[β, γ, δ, ax, 4, az, nb]
                Ly -= upwind_flux(vy, fm, f_src[β, γ, δ, ax, 1, az, b]) * winv[1]
            end

            if az == 4
                nb = neighbors[5, b]
                fp = nb == 0 ? zero(FT) : f_src[β, γ, δ, ax, ay, 1, nb]
                Lz += upwind_flux(vz, f_src[β, γ, δ, ax, ay, 4, b], fp) * winv[4]
            elseif az == 1
                nb = neighbors[6, b]
                fm = nb == 0 ? zero(FT) : f_src[β, γ, δ, ax, ay, 4, nb]
                Lz -= upwind_flux(vz, fm, f_src[β, γ, δ, ax, ay, 1, b]) * winv[1]
            end

            val_rhs = -(
                FT(2) * grid.dx_inv * Lx +
                    FT(2) * grid.dy_inv * Ly +
                    FT(2) * grid.dz_inv * Lz +
                    FT(2) * grid.dv_inv[1] * Lvx +
                    FT(2) * grid.dv_inv[2] * Lvy +
                    FT(2) * grid.dv_inv[3] * Lvz
            )

            dest[β, γ, δ, ax, ay, az, b] = c_base * f_base[β, γ, δ, ax, ay, az, b] +
                c_src * f_src[β, γ, δ, ax, ay, az, b] +
                c_dt * val_rhs
        end
        @synchronize
    end
end

"""
    vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active)
"""
function vlasov_dg_stage_update_3d!(
        dest,
        f_src,
        f_base,
        c_base::Real,
        c_src::Real,
        c_dt::Real,
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D,
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT},
        n_active::Int;
        Bx = fields.Bx,
        By = fields.By,
        Bz = fields.Bz
    ) where {FT}
    backend = get_backend(pool.f)
    kernel! = vlasov_dg_stage_update_3d_kernel!(backend, (4, 4, 4, 4))
    kernel!(
        dest,
        f_src,
        f_base,
        FT(c_base),
        FT(c_src),
        FT(c_dt),
        fields.Ex,
        fields.Ey,
        fields.Ez,
        Bx,
        By,
        Bz,
        pool.block_coords,
        pool.neighbors,
        basis,
        grid;
        ndrange = (4, 4, 4, 4 * n_active)
    )
    return nothing
end

end # module KernelsVlasov3D

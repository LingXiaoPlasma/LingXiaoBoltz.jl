module KernelsVlasov3D

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids
using ..TimerUtils: @_fma
# Host arrays use the native element loops of `KernelsVlasovCPU`; see `_use_native_cpu`.
using ..KernelsVlasovCPU: cpu_stage_update_3d!, _use_native_cpu

export vlasov_dg_rhs_3d!, vlasov_dg_rhs_3d_kernel!,
    vlasov_dg_stage_update_3d!, vlasov_dg_stage_update_3d_kernel!

@noinline _throw_unsupported_pv_3d(pv::Int) = throw(ArgumentError("Unsupported velocity polynomial node count Pv = $pv (expected 2..5)"))

@inline function _dispatch_vlasov_rhs_3d!(
        pool, fields, basis::GLLBasis{P, FT}, grid, n_active::Int, Bx, By, Bz, pv::Int
    ) where {P, FT}
    if pv == 2
        return vlasov_dg_rhs_3d!(pool, fields, basis, gll_basis(Val(2), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz)
    elseif pv == 3
        return vlasov_dg_rhs_3d!(pool, fields, basis, gll_basis(Val(3), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz)
    elseif pv == 4
        return vlasov_dg_rhs_3d!(pool, fields, basis, gll_basis(Val(4), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz)
    elseif pv == 5
        return vlasov_dg_rhs_3d!(pool, fields, basis, gll_basis(Val(5), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz)
    end
    return _throw_unsupported_pv_3d(pv)
end

@inline function _dispatch_vlasov_stage_3d!(
        dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis::GLLBasis{P, FT}, grid, n_active::Int, Bx, By, Bz, pv::Int, cell_type = nothing
    ) where {P, FT}
    if pv == 2
        return vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, gll_basis(Val(2), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz, cell_type = cell_type)
    elseif pv == 3
        return vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, gll_basis(Val(3), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz, cell_type = cell_type)
    elseif pv == 4
        return vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, gll_basis(Val(4), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz, cell_type = cell_type)
    elseif pv == 5
        return vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, gll_basis(Val(5), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz, cell_type = cell_type)
    end
    return _throw_unsupported_pv_3d(pv)
end

@inline function upwind_flux(vel::FT, f_L::FT, f_R::FT) where {FT}
    return vel > zero(FT) ? vel * f_L : vel * f_R
end

# Degree-specialized 3D3V kernels: one 6D element per workgroup, with the spatial
# y-node and z-node loops inside the kernel.  `@localmem` sizes and the launch geometry
# are compile-time constants, so the degree has to be substituted at parse time; see
# KernelsVlasov.jl for the full rationale.
macro _vlasov_3d_kernels(P)
    P isa Integer || error("@_vlasov_3d_kernels requires an integer literal")
    rhs_name = Symbol("vlasov_dg_rhs_3d_kernel_", P)
    stage_name = Symbol("vlasov_dg_stage_update_3d_kernel_", P)
    return esc(
        quote
            """
                vlasov_dg_rhs_3d_kernel!

            6D DG-GLL Vlasov RHS kernel for 3D3V phase-space elements (vx, vy, vz, x, y, z).
            Workgroup size: (P, P, P, P), one thread per velocity node and x-node.
            Each workgroup processes one 6D element b, looping over the P² pairs of spatial
            (ay, az) nodes.
            """
            @kernel unsafe_indices = true function $(rhs_name)(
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
                    @Const(f_bc_x_left),
                    @Const(f_bc_x_right),
                    @Const(f_bc_y_left),
                    @Const(f_bc_y_right),
                    @Const(f_bc_z_left),
                    @Const(f_bc_z_right),
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid3D3V{FT}
                ) where {FT}
                β, γ, δ, ax = @index(Local, NTuple)
                b = @index(Group, Linear)
                sh = @localmem FT ($P, $P, $P, $P)

                for az in 1:$P, ay in 1:$P
                    @inbounds sh[β, γ, δ, ax] = f[β, γ, δ, ax, ay, az, b]
                    @synchronize

                    @inbounds @_fma begin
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

                        for m in 1:$P
                            Lx = Lx + Dw[ax, m] * sh[β, γ, δ, m]
                            Lvx = Lvx + Dw[β, m] * sh[m, γ, δ, ax]
                            Lvy = Lvy + Dw[γ, m] * sh[β, m, δ, ax]
                            Lvz = Lvz + Dw[δ, m] * sh[β, γ, m, ax]
                        end

                        Lx *= vx
                        Lvx *= ax_acc
                        Lvy *= ay_acc
                        Lvz *= az_acc

                        # Volume terms in y and z
                        Ly = zero(FT)
                        for m in 1:$P
                            Ly = Ly + Dw[ay, m] * f[β, γ, δ, ax, m, az, b]
                        end
                        Ly *= vy

                        Lz = zero(FT)
                        for m in 1:$P
                            Lz = Lz + Dw[az, m] * f[β, γ, δ, ax, ay, m, b]
                        end
                        Lz *= vz

                        # 1. Surface fluxes in vx (faces 7 & 8)
                        if β == $P
                            nb = neighbors[7, b]
                            fp = nb == 0 ? zero(FT) : f[1, γ, δ, ax, ay, az, nb]
                            Lvx = Lvx + upwind_flux(ax_acc, sh[$P, γ, δ, ax], fp) * winv[$P]
                        elseif β == 1
                            nb = neighbors[8, b]
                            fm = nb == 0 ? zero(FT) : f[$P, γ, δ, ax, ay, az, nb]
                            Lvx = Lvx - upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winv[1]
                        end

                        # 2. Surface fluxes in vy (faces 9 & 10)
                        if γ == $P
                            nb = neighbors[9, b]
                            fp = nb == 0 ? zero(FT) : f[β, 1, δ, ax, ay, az, nb]
                            Lvy = Lvy + upwind_flux(ay_acc, sh[β, $P, δ, ax], fp) * winv[$P]
                        elseif γ == 1
                            nb = neighbors[10, b]
                            fm = nb == 0 ? zero(FT) : f[β, $P, δ, ax, ay, az, nb]
                            Lvy = Lvy - upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winv[1]
                        end

                        # 3. Surface fluxes in vz (faces 11 & 12)
                        if δ == $P
                            nb = neighbors[11, b]
                            fp = nb == 0 ? zero(FT) : f[β, γ, 1, ax, ay, az, nb]
                            Lvz = Lvz + upwind_flux(az_acc, sh[β, γ, $P, ax], fp) * winv[$P]
                        elseif δ == 1
                            nb = neighbors[12, b]
                            fm = nb == 0 ? zero(FT) : f[β, γ, $P, ax, ay, az, nb]
                            Lvz = Lvz - upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winv[1]
                        end

                        # 4. Surface fluxes in x (faces 1 & 2); the domain ghost state comes from
                        #    `f_bc_x_left/right` (slot `-nb` when `nb < 0`), while `nb == 0` is vacuum.
                        if ax == $P
                            nb = neighbors[1, b]
                            fp = nb > 0 ? f[β, γ, δ, 1, ay, az, nb] : (nb < 0 ? f_bc_x_right[β, γ, δ, ay, az, -nb] : zero(FT))
                            Lx = Lx + upwind_flux(vx, sh[β, γ, δ, $P], fp) * winv[$P]
                        elseif ax == 1
                            nb = neighbors[2, b]
                            fm = nb > 0 ? f[β, γ, δ, $P, ay, az, nb] : (nb < 0 ? f_bc_x_left[β, γ, δ, ay, az, -nb] : zero(FT))
                            Lx = Lx - upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
                        end

                        # 5. Surface fluxes in y (faces 3 & 4)
                        if ay == $P
                            nb = neighbors[3, b]
                            fp = nb > 0 ? f[β, γ, δ, ax, 1, az, nb] : (nb < 0 ? f_bc_y_right[β, γ, δ, ax, az, -nb] : zero(FT))
                            Ly = Ly + upwind_flux(vy, f[β, γ, δ, ax, $P, az, b], fp) * winv[$P]
                        elseif ay == 1
                            nb = neighbors[4, b]
                            fm = nb > 0 ? f[β, γ, δ, ax, $P, az, nb] : (nb < 0 ? f_bc_y_left[β, γ, δ, ax, az, -nb] : zero(FT))
                            Ly = Ly - upwind_flux(vy, fm, f[β, γ, δ, ax, 1, az, b]) * winv[1]
                        end

                        # 6. Surface fluxes in z (faces 5 & 6)
                        if az == $P
                            nb = neighbors[5, b]
                            fp = nb > 0 ? f[β, γ, δ, ax, ay, 1, nb] : (nb < 0 ? f_bc_z_right[β, γ, δ, ax, ay, -nb] : zero(FT))
                            Lz = Lz + upwind_flux(vz, f[β, γ, δ, ax, ay, $P, b], fp) * winv[$P]
                        elseif az == 1
                            nb = neighbors[6, b]
                            fm = nb > 0 ? f[β, γ, δ, ax, ay, $P, nb] : (nb < 0 ? f_bc_z_left[β, γ, δ, ax, ay, -nb] : zero(FT))
                            Lz = Lz - upwind_flux(vz, fm, f[β, γ, δ, ax, ay, 1, b]) * winv[1]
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
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid3D3V,
                    n_active::Int;
                    Bx = fields.Bx,
                    By = fields.By,
                    Bz = fields.Bz
                ) where {FT}
                Pv = size(pool.f, 1)
                if Pv != $P
                    return _dispatch_vlasov_rhs_3d!(pool, fields, basis, grid, n_active, Bx, By, Bz, Pv)
                end
                backend = get_backend(pool.f)
                kernel! = $(rhs_name)(backend, ($P, $P, $P, $P))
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
                    pool.f_bc_x_left,
                    pool.f_bc_x_right,
                    pool.f_bc_y_left,
                    pool.f_bc_y_right,
                    pool.f_bc_z_left,
                    pool.f_bc_z_right,
                    basis,
                    grid;
                    ndrange = ($P, $P, $P, $P * n_active)
                )
                return nothing
            end

            """
                vlasov_dg_stage_update_3d_kernel!

            Fused 6D DG-GLL Vlasov kernel evaluating dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src).
            """
            @kernel unsafe_indices = true function $(stage_name)(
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
                    @Const(f_bc_x_left),
                    @Const(f_bc_x_right),
                    @Const(f_bc_y_left),
                    @Const(f_bc_y_right),
                    @Const(f_bc_z_left),
                    @Const(f_bc_z_right),
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid3D3V{FT},
                    @Const(cell_type)
                ) where {FT}
                β, γ, δ, ax = @index(Local, NTuple)
                b = @index(Group, Linear)
                sh = @localmem FT ($P, $P, $P, $P)

                for az in 1:$P, ay in 1:$P
                    @inbounds sh[β, γ, δ, ax] = f_src[β, γ, δ, ax, ay, az, b]
                    @synchronize

                    @inbounds @_fma begin
                        ix = block_coords[1, b]
                        iy = block_coords[2, b]
                        iz = block_coords[3, b]
                        ivx = block_coords[4, b]
                        ivy = block_coords[5, b]
                        ivz = block_coords[6, b]
                        is_cut = cell_type !== nothing && cell_type[ix, iy, iz] == Int8(1)

                        ξ = basis.ξ
                        Dw = basis.D_weak
                        winv = basis.w_inv

                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                        ex = FT(Ex[ax, ay, az, ix, iy, iz])
                        ey = FT(Ey[ax, ay, az, ix, iy, iz])
                        ez = FT(Ez[ax, ay, az, ix, iy, iz])
                        bx = FT(Bx[ax, ay, az, ix, iy, iz])
                        by = FT(By[ax, ay, az, ix, iy, iz])
                        bz = FT(Bz[ax, ay, az, ix, iy, iz])

                        ax_acc = grid.qm * (ex + vy * bz - vz * by)
                        ay_acc = grid.qm * (ey + vz * bx - vx * bz)
                        az_acc = grid.qm * (ez + vx * by - vy * bx)

                        Lvx = zero(FT)
                        Lvy = zero(FT)
                        Lvz = zero(FT)

                        for m in 1:$P
                            Lvx = Lvx + Dw[β, m] * sh[m, γ, δ, ax]
                            Lvy = Lvy + Dw[γ, m] * sh[β, m, δ, ax]
                            Lvz = Lvz + Dw[δ, m] * sh[β, γ, m, ax]
                        end

                        Lvx *= ax_acc
                        Lvy *= ay_acc
                        Lvz *= az_acc

                        # Surface fluxes in velocity
                        if β == $P
                            nb = neighbors[7, b]
                            fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, ax, ay, az, nb]
                            Lvx = Lvx + upwind_flux(ax_acc, sh[$P, γ, δ, ax], fp) * winv[$P]
                        elseif β == 1
                            nb = neighbors[8, b]
                            fm = nb == 0 ? zero(FT) : f_src[$P, γ, δ, ax, ay, az, nb]
                            Lvx = Lvx - upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winv[1]
                        end

                        if γ == $P
                            nb = neighbors[9, b]
                            fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, ax, ay, az, nb]
                            Lvy = Lvy + upwind_flux(ay_acc, sh[β, $P, δ, ax], fp) * winv[$P]
                        elseif γ == 1
                            nb = neighbors[10, b]
                            fm = nb == 0 ? zero(FT) : f_src[β, $P, δ, ax, ay, az, nb]
                            Lvy = Lvy - upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winv[1]
                        end

                        if δ == $P
                            nb = neighbors[11, b]
                            fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, ax, ay, az, nb]
                            Lvz = Lvz + upwind_flux(az_acc, sh[β, γ, $P, ax], fp) * winv[$P]
                        elseif δ == 1
                            nb = neighbors[12, b]
                            fm = nb == 0 ? zero(FT) : f_src[β, γ, $P, ax, ay, az, nb]
                            Lvz = Lvz - upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winv[1]
                        end

                        if is_cut
                            own = sh[β, γ, δ, ax]
                            nb_xm = neighbors[2, b]
                            nb_xp = neighbors[1, b]
                            fl_x = ax == 1 ? (nb_xm > 0 ? f_src[β, γ, δ, $P, ay, az, nb_xm] : (nb_xm < 0 ? f_bc_x_left[β, γ, δ, ay, az, -nb_xm] : zero(FT))) : sh[β, γ, δ, ax - 1]
                            fr_x = ax == $P ? (nb_xp > 0 ? f_src[β, γ, δ, 1, ay, az, nb_xp] : (nb_xp < 0 ? f_bc_x_right[β, γ, δ, ay, az, -nb_xp] : zero(FT))) : sh[β, γ, δ, ax + 1]
                            Lx = (upwind_flux(vx, own, fr_x) - upwind_flux(vx, fl_x, own)) * winv[ax]

                            nb_ym = neighbors[4, b]
                            nb_yp = neighbors[3, b]
                            fl_y = ay == 1 ? (nb_ym > 0 ? f_src[β, γ, δ, ax, $P, az, nb_ym] : (nb_ym < 0 ? f_bc_y_left[β, γ, δ, ax, az, -nb_ym] : zero(FT))) : f_src[β, γ, δ, ax, ay - 1, az, b]
                            fr_y = ay == $P ? (nb_yp > 0 ? f_src[β, γ, δ, ax, 1, az, nb_yp] : (nb_yp < 0 ? f_bc_y_right[β, γ, δ, ax, az, -nb_yp] : zero(FT))) : f_src[β, γ, δ, ax, ay + 1, az, b]
                            Ly = (upwind_flux(vy, own, fr_y) - upwind_flux(vy, fl_y, own)) * winv[ay]

                            nb_zm = neighbors[6, b]
                            nb_zp = neighbors[5, b]
                            fl_z = az == 1 ? (nb_zm > 0 ? f_src[β, γ, δ, ax, ay, $P, nb_zm] : (nb_zm < 0 ? f_bc_z_left[β, γ, δ, ax, ay, -nb_zm] : zero(FT))) : f_src[β, γ, δ, ax, ay, az - 1, b]
                            fr_z = az == $P ? (nb_zp > 0 ? f_src[β, γ, δ, ax, ay, 1, nb_zp] : (nb_zp < 0 ? f_bc_z_right[β, γ, δ, ax, ay, -nb_zp] : zero(FT))) : f_src[β, γ, δ, ax, ay, az + 1, b]
                            Lz = (upwind_flux(vz, own, fr_z) - upwind_flux(vz, fl_z, own)) * winv[az]
                        else
                            Lx = zero(FT)
                            for m in 1:$P
                                Lx = Lx + Dw[ax, m] * sh[β, γ, δ, m]
                            end
                            Lx *= vx

                            Ly = zero(FT)
                            for m in 1:$P
                                Ly = Ly + Dw[ay, m] * f_src[β, γ, δ, ax, m, az, b]
                            end
                            Ly *= vy

                            Lz = zero(FT)
                            for m in 1:$P
                                Lz = Lz + Dw[az, m] * f_src[β, γ, δ, ax, ay, m, b]
                            end
                            Lz *= vz

                            # Surface fluxes in space (domain ghost states from `f_bc_*` at slot `-nb` when `nb < 0`)
                            if ax == $P
                                nb = neighbors[1, b]
                                fp = nb > 0 ? f_src[β, γ, δ, 1, ay, az, nb] : (nb < 0 ? f_bc_x_right[β, γ, δ, ay, az, -nb] : zero(FT))
                                Lx = Lx + upwind_flux(vx, sh[β, γ, δ, $P], fp) * winv[$P]
                            elseif ax == 1
                                nb = neighbors[2, b]
                                fm = nb > 0 ? f_src[β, γ, δ, $P, ay, az, nb] : (nb < 0 ? f_bc_x_left[β, γ, δ, ay, az, -nb] : zero(FT))
                                Lx = Lx - upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
                            end

                            if ay == $P
                                nb = neighbors[3, b]
                                fp = nb > 0 ? f_src[β, γ, δ, ax, 1, az, nb] : (nb < 0 ? f_bc_y_right[β, γ, δ, ax, az, -nb] : zero(FT))
                                Ly = Ly + upwind_flux(vy, f_src[β, γ, δ, ax, $P, az, b], fp) * winv[$P]
                            elseif ay == 1
                                nb = neighbors[4, b]
                                fm = nb > 0 ? f_src[β, γ, δ, ax, $P, az, nb] : (nb < 0 ? f_bc_y_left[β, γ, δ, ax, az, -nb] : zero(FT))
                                Ly = Ly - upwind_flux(vy, fm, f_src[β, γ, δ, ax, 1, az, b]) * winv[1]
                            end

                            if az == $P
                                nb = neighbors[5, b]
                                fp = nb > 0 ? f_src[β, γ, δ, ax, ay, 1, nb] : (nb < 0 ? f_bc_z_right[β, γ, δ, ax, ay, -nb] : zero(FT))
                                Lz = Lz + upwind_flux(vz, f_src[β, γ, δ, ax, ay, $P, b], fp) * winv[$P]
                            elseif az == 1
                                nb = neighbors[6, b]
                                fm = nb > 0 ? f_src[β, γ, δ, ax, ay, $P, nb] : (nb < 0 ? f_bc_z_left[β, γ, δ, ax, ay, -nb] : zero(FT))
                                Lz = Lz - upwind_flux(vz, fm, f_src[β, γ, δ, ax, ay, 1, b]) * winv[1]
                            end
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
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid3D3V{FT},
                    n_active::Int;
                    Bx = fields.Bx,
                    By = fields.By,
                    Bz = fields.Bz,
                    cell_type = nothing
                ) where {FT}
                dest === f_src && throw(ArgumentError("fused stage update cannot run in place: `dest` and `f_src` must be distinct arrays"))
                if _use_native_cpu(dest, f_src, f_base, fields.Ex, Bx, By, Bz, pool.block_coords) &&
                        (cell_type === nothing || cell_type isa Array)
                    cpu_stage_update_3d!(
                        dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt),
                        fields.Ex, fields.Ey, fields.Ez, Bx, By, Bz, pool.block_coords, pool.neighbors,
                        pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right,
                        pool.f_bc_z_left, pool.f_bc_z_right, basis, grid, n_active, cell_type
                    )
                    return nothing
                end
                Pv = size(f_src, 1)
                if Pv != $P
                    return _dispatch_vlasov_stage_3d!(
                        dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active, Bx, By, Bz, Pv, cell_type
                    )
                end
                backend = get_backend(pool.f)
                kernel! = $(stage_name)(backend, ($P, $P, $P, $P))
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
                    pool.f_bc_x_left,
                    pool.f_bc_x_right,
                    pool.f_bc_y_left,
                    pool.f_bc_y_right,
                    pool.f_bc_z_left,
                    pool.f_bc_z_right,
                    basis,
                    grid,
                    cell_type;
                    ndrange = ($P, $P, $P, $P * n_active)
                )
                return nothing
            end

        end
    )
end

macro _vlasov_3d_pair_kernels(P, Pv)
    (P isa Integer && Pv isa Integer) || error("@_vlasov_3d_pair_kernels requires integer literals")
    rhs_name = Symbol("vlasov_dg_rhs_3d_kernel_", P, "_", Pv)
    stage_name = Symbol("vlasov_dg_stage_update_3d_kernel_", P, "_", Pv)
    return esc(
        quote
            @kernel unsafe_indices = true function $(rhs_name)(
                    rhs, @Const(f), @Const(Ex), @Const(Ey), @Const(Ez), @Const(Bx), @Const(By), @Const(Bz),
                    @Const(block_coords), @Const(neighbors),
                    @Const(f_bc_x_left), @Const(f_bc_x_right), @Const(f_bc_y_left), @Const(f_bc_y_right),
                    @Const(f_bc_z_left), @Const(f_bc_z_right),
                    basis::GLLBasis{$P, FT}, basis_v::GLLBasis{$Pv, FT}, grid::PhaseGrid3D3V{FT}
                ) where {FT}
                β, γ, δ, ax = @index(Local, NTuple)
                b = @index(Group, Linear)
                sh = @localmem FT ($Pv, $Pv, $Pv, $P)

                for az in 1:$P, ay in 1:$P
                    @inbounds sh[β, γ, δ, ax] = f[β, γ, δ, ax, ay, az, b]
                    @synchronize

                    @inbounds @_fma begin
                        ix = block_coords[1, b]; iy = block_coords[2, b]; iz = block_coords[3, b]
                        ivx = block_coords[4, b]; ivy = block_coords[5, b]; ivz = block_coords[6, b]
                        Dwx = basis.D_weak; winvx = basis.w_inv
                        ξ = basis_v.ξ; Dwv = basis_v.D_weak; winvv = basis_v.w_inv

                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                        ex = FT(Ex[ax, ay, az, ix, iy, iz]); ey = FT(Ey[ax, ay, az, ix, iy, iz]); ez = FT(Ez[ax, ay, az, ix, iy, iz])
                        bx = FT(Bx[ax, ay, az, ix, iy, iz]); by = FT(By[ax, ay, az, ix, iy, iz]); bz = FT(Bz[ax, ay, az, ix, iy, iz])

                        ax_acc = grid.qm * (ex + vy * bz - vz * by)
                        ay_acc = grid.qm * (ey + vz * bx - vx * bz)
                        az_acc = grid.qm * (ez + vx * by - vy * bx)

                        Lx = zero(FT); Lvx = zero(FT); Lvy = zero(FT); Lvz = zero(FT)
                        for m in 1:$P
                            Lx = Lx + Dwx[ax, m] * sh[β, γ, δ, m]
                        end
                        for m in 1:$Pv
                            Lvx = Lvx + Dwv[β, m] * sh[m, γ, δ, ax]
                            Lvy = Lvy + Dwv[γ, m] * sh[β, m, δ, ax]
                            Lvz = Lvz + Dwv[δ, m] * sh[β, γ, m, ax]
                        end
                        Lx *= vx; Lvx *= ax_acc; Lvy *= ay_acc; Lvz *= az_acc

                        Ly = zero(FT)
                        for m in 1:$P
                            Ly = Ly + Dwx[ay, m] * f[β, γ, δ, ax, m, az, b]
                        end
                        Ly *= vy

                        Lz = zero(FT)
                        for m in 1:$P
                            Lz = Lz + Dwx[az, m] * f[β, γ, δ, ax, ay, m, b]
                        end
                        Lz *= vz

                        if β == $Pv
                            nb = neighbors[7, b]
                            fp = nb == 0 ? zero(FT) : f[1, γ, δ, ax, ay, az, nb]
                            Lvx = Lvx + upwind_flux(ax_acc, sh[$Pv, γ, δ, ax], fp) * winvv[$Pv]
                        elseif β == 1
                            nb = neighbors[8, b]
                            fm = nb == 0 ? zero(FT) : f[$Pv, γ, δ, ax, ay, az, nb]
                            Lvx = Lvx - upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winvv[1]
                        end

                        if γ == $Pv
                            nb = neighbors[9, b]
                            fp = nb == 0 ? zero(FT) : f[β, 1, δ, ax, ay, az, nb]
                            Lvy = Lvy + upwind_flux(ay_acc, sh[β, $Pv, δ, ax], fp) * winvv[$Pv]
                        elseif γ == 1
                            nb = neighbors[10, b]
                            fm = nb == 0 ? zero(FT) : f[β, $Pv, δ, ax, ay, az, nb]
                            Lvy = Lvy - upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winvv[1]
                        end

                        if δ == $Pv
                            nb = neighbors[11, b]
                            fp = nb == 0 ? zero(FT) : f[β, γ, 1, ax, ay, az, nb]
                            Lvz = Lvz + upwind_flux(az_acc, sh[β, γ, $Pv, ax], fp) * winvv[$Pv]
                        elseif δ == 1
                            nb = neighbors[12, b]
                            fm = nb == 0 ? zero(FT) : f[β, γ, $Pv, ax, ay, az, nb]
                            Lvz = Lvz - upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winvv[1]
                        end

                        if ax == $P
                            nb = neighbors[1, b]
                            fp = nb > 0 ? f[β, γ, δ, 1, ay, az, nb] : (nb < 0 ? f_bc_x_right[β, γ, δ, ay, az, -nb] : zero(FT))
                            Lx = Lx + upwind_flux(vx, sh[β, γ, δ, $P], fp) * winvx[$P]
                        elseif ax == 1
                            nb = neighbors[2, b]
                            fm = nb > 0 ? f[β, γ, δ, $P, ay, az, nb] : (nb < 0 ? f_bc_x_left[β, γ, δ, ay, az, -nb] : zero(FT))
                            Lx = Lx - upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winvx[1]
                        end

                        if ay == $P
                            nb = neighbors[3, b]
                            fp = nb > 0 ? f[β, γ, δ, ax, 1, az, nb] : (nb < 0 ? f_bc_y_right[β, γ, δ, ax, az, -nb] : zero(FT))
                            Ly = Ly + upwind_flux(vy, f[β, γ, δ, ax, $P, az, b], fp) * winvx[$P]
                        elseif ay == 1
                            nb = neighbors[4, b]
                            fm = nb > 0 ? f[β, γ, δ, ax, $P, az, nb] : (nb < 0 ? f_bc_y_left[β, γ, δ, ax, az, -nb] : zero(FT))
                            Ly = Ly - upwind_flux(vy, fm, f[β, γ, δ, ax, 1, az, b]) * winvx[1]
                        end

                        if az == $P
                            nb = neighbors[5, b]
                            fp = nb > 0 ? f[β, γ, δ, ax, ay, 1, nb] : (nb < 0 ? f_bc_z_right[β, γ, δ, ax, ay, -nb] : zero(FT))
                            Lz = Lz + upwind_flux(vz, f[β, γ, δ, ax, ay, $P, b], fp) * winvx[$P]
                        elseif az == 1
                            nb = neighbors[6, b]
                            fm = nb > 0 ? f[β, γ, δ, ax, ay, $P, nb] : (nb < 0 ? f_bc_z_left[β, γ, δ, ax, ay, -nb] : zero(FT))
                            Lz = Lz - upwind_flux(vz, fm, f[β, γ, δ, ax, ay, 1, b]) * winvx[1]
                        end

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

            function vlasov_dg_rhs_3d!(
                    pool::PhaseSpacePool3D3V, fields::HybridFields3D,
                    basis::GLLBasis{$P, FT}, basis_v::GLLBasis{$Pv, FT}, grid::PhaseGrid3D3V, n_active::Int;
                    Bx = fields.Bx, By = fields.By, Bz = fields.Bz
                ) where {FT}
                backend = get_backend(pool.f)
                kernel! = $(rhs_name)(backend, ($Pv, $Pv, $Pv, $P))
                kernel!(
                    pool.rhs, pool.f, fields.Ex, fields.Ey, fields.Ez, Bx, By, Bz,
                    pool.block_coords, pool.neighbors,
                    pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right,
                    pool.f_bc_z_left, pool.f_bc_z_right, basis, basis_v, grid;
                    ndrange = ($Pv, $Pv, $Pv, $P * n_active)
                )
                return nothing
            end

            @kernel unsafe_indices = true function $(stage_name)(
                    dest, @Const(f_src), @Const(f_base), c_base::FT, c_src::FT, c_dt::FT,
                    @Const(Ex), @Const(Ey), @Const(Ez), @Const(Bx), @Const(By), @Const(Bz),
                    @Const(block_coords), @Const(neighbors),
                    @Const(f_bc_x_left), @Const(f_bc_x_right), @Const(f_bc_y_left), @Const(f_bc_y_right),
                    @Const(f_bc_z_left), @Const(f_bc_z_right),
                    basis::GLLBasis{$P, FT}, basis_v::GLLBasis{$Pv, FT}, grid::PhaseGrid3D3V{FT},
                    @Const(cell_type)
                ) where {FT}
                β, γ, δ, ax = @index(Local, NTuple)
                b = @index(Group, Linear)
                sh = @localmem FT ($Pv, $Pv, $Pv, $P)

                for az in 1:$P, ay in 1:$P
                    @inbounds sh[β, γ, δ, ax] = f_src[β, γ, δ, ax, ay, az, b]
                    @synchronize

                    @inbounds @_fma begin
                        ix = block_coords[1, b]; iy = block_coords[2, b]; iz = block_coords[3, b]
                        ivx = block_coords[4, b]; ivy = block_coords[5, b]; ivz = block_coords[6, b]
                        is_cut = cell_type !== nothing && cell_type[ix, iy, iz] == Int8(1)
                        Dwx = basis.D_weak; winvx = basis.w_inv
                        ξ = basis_v.ξ; Dwv = basis_v.D_weak; winvv = basis_v.w_inv

                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                        ex = FT(Ex[ax, ay, az, ix, iy, iz]); ey = FT(Ey[ax, ay, az, ix, iy, iz]); ez = FT(Ez[ax, ay, az, ix, iy, iz])
                        bx = FT(Bx[ax, ay, az, ix, iy, iz]); by = FT(By[ax, ay, az, ix, iy, iz]); bz = FT(Bz[ax, ay, az, ix, iy, iz])

                        ax_acc = grid.qm * (ex + vy * bz - vz * by)
                        ay_acc = grid.qm * (ey + vz * bx - vx * bz)
                        az_acc = grid.qm * (ez + vx * by - vy * bx)

                        Lvx = zero(FT); Lvy = zero(FT); Lvz = zero(FT)
                        for m in 1:$Pv
                            Lvx = Lvx + Dwv[β, m] * sh[m, γ, δ, ax]
                            Lvy = Lvy + Dwv[γ, m] * sh[β, m, δ, ax]
                            Lvz = Lvz + Dwv[δ, m] * sh[β, γ, m, ax]
                        end
                        Lvx = Lvx * ax_acc; Lvy = Lvy * ay_acc; Lvz = Lvz * az_acc

                        if β == $Pv
                            nb = neighbors[7, b]
                            fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, ax, ay, az, nb]
                            Lvx = Lvx + upwind_flux(ax_acc, sh[$Pv, γ, δ, ax], fp) * winvv[$Pv]
                        elseif β == 1
                            nb = neighbors[8, b]
                            fm = nb == 0 ? zero(FT) : f_src[$Pv, γ, δ, ax, ay, az, nb]
                            Lvx = Lvx - upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winvv[1]
                        end

                        if γ == $Pv
                            nb = neighbors[9, b]
                            fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, ax, ay, az, nb]
                            Lvy = Lvy + upwind_flux(ay_acc, sh[β, $Pv, δ, ax], fp) * winvv[$Pv]
                        elseif γ == 1
                            nb = neighbors[10, b]
                            fm = nb == 0 ? zero(FT) : f_src[β, $Pv, δ, ax, ay, az, nb]
                            Lvy = Lvy - upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winvv[1]
                        end

                        if δ == $Pv
                            nb = neighbors[11, b]
                            fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, ax, ay, az, nb]
                            Lvz = Lvz + upwind_flux(az_acc, sh[β, γ, $Pv, ax], fp) * winvv[$Pv]
                        elseif δ == 1
                            nb = neighbors[12, b]
                            fm = nb == 0 ? zero(FT) : f_src[β, γ, $Pv, ax, ay, az, nb]
                            Lvz = Lvz - upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winvv[1]
                        end

                        if is_cut
                            own = sh[β, γ, δ, ax]
                            nb_xm = neighbors[2, b]
                            nb_xp = neighbors[1, b]
                            fl_x = ax == 1 ? (nb_xm > 0 ? f_src[β, γ, δ, $P, ay, az, nb_xm] : (nb_xm < 0 ? f_bc_x_left[β, γ, δ, ay, az, -nb_xm] : zero(FT))) : sh[β, γ, δ, ax - 1]
                            fr_x = ax == $P ? (nb_xp > 0 ? f_src[β, γ, δ, 1, ay, az, nb_xp] : (nb_xp < 0 ? f_bc_x_right[β, γ, δ, ay, az, -nb_xp] : zero(FT))) : sh[β, γ, δ, ax + 1]
                            Lx = (upwind_flux(vx, own, fr_x) - upwind_flux(vx, fl_x, own)) * winvx[ax]

                            nb_ym = neighbors[4, b]
                            nb_yp = neighbors[3, b]
                            fl_y = ay == 1 ? (nb_ym > 0 ? f_src[β, γ, δ, ax, $P, az, nb_ym] : (nb_ym < 0 ? f_bc_y_left[β, γ, δ, ax, az, -nb_ym] : zero(FT))) : f_src[β, γ, δ, ax, ay - 1, az, b]
                            fr_y = ay == $P ? (nb_yp > 0 ? f_src[β, γ, δ, ax, 1, az, nb_yp] : (nb_yp < 0 ? f_bc_y_right[β, γ, δ, ax, az, -nb_yp] : zero(FT))) : f_src[β, γ, δ, ax, ay + 1, az, b]
                            Ly = (upwind_flux(vy, own, fr_y) - upwind_flux(vy, fl_y, own)) * winvx[ay]

                            nb_zm = neighbors[6, b]
                            nb_zp = neighbors[5, b]
                            fl_z = az == 1 ? (nb_zm > 0 ? f_src[β, γ, δ, ax, ay, $P, nb_zm] : (nb_zm < 0 ? f_bc_z_left[β, γ, δ, ax, ay, -nb_zm] : zero(FT))) : f_src[β, γ, δ, ax, ay, az - 1, b]
                            fr_z = az == $P ? (nb_zp > 0 ? f_src[β, γ, δ, ax, ay, 1, nb_zp] : (nb_zp < 0 ? f_bc_z_right[β, γ, δ, ax, ay, -nb_zp] : zero(FT))) : f_src[β, γ, δ, ax, ay, az + 1, b]
                            Lz = (upwind_flux(vz, own, fr_z) - upwind_flux(vz, fl_z, own)) * winvx[az]
                        else
                            Lx = zero(FT)
                            for m in 1:$P
                                Lx = Lx + Dwx[ax, m] * sh[β, γ, δ, m]
                            end
                            Lx = Lx * vx

                            Ly = zero(FT)
                            for m in 1:$P
                                Ly = Ly + Dwx[ay, m] * f_src[β, γ, δ, ax, m, az, b]
                            end
                            Ly = Ly * vy

                            Lz = zero(FT)
                            for m in 1:$P
                                Lz = Lz + Dwx[az, m] * f_src[β, γ, δ, ax, ay, m, b]
                            end
                            Lz = Lz * vz

                            if ax == $P
                                nb = neighbors[1, b]
                                fp = nb > 0 ? f_src[β, γ, δ, 1, ay, az, nb] : (nb < 0 ? f_bc_x_right[β, γ, δ, ay, az, -nb] : zero(FT))
                                Lx = Lx + upwind_flux(vx, sh[β, γ, δ, $P], fp) * winvx[$P]
                            elseif ax == 1
                                nb = neighbors[2, b]
                                fm = nb > 0 ? f_src[β, γ, δ, $P, ay, az, nb] : (nb < 0 ? f_bc_x_left[β, γ, δ, ay, az, -nb] : zero(FT))
                                Lx = Lx - upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winvx[1]
                            end

                            if ay == $P
                                nb = neighbors[3, b]
                                fp = nb > 0 ? f_src[β, γ, δ, ax, 1, az, nb] : (nb < 0 ? f_bc_y_right[β, γ, δ, ax, az, -nb] : zero(FT))
                                Ly = Ly + upwind_flux(vy, f_src[β, γ, δ, ax, $P, az, b], fp) * winvx[$P]
                            elseif ay == 1
                                nb = neighbors[4, b]
                                fm = nb > 0 ? f_src[β, γ, δ, ax, $P, az, nb] : (nb < 0 ? f_bc_y_left[β, γ, δ, ax, az, -nb] : zero(FT))
                                Ly = Ly - upwind_flux(vy, fm, f_src[β, γ, δ, ax, 1, az, b]) * winvx[1]
                            end

                            if az == $P
                                nb = neighbors[5, b]
                                fp = nb > 0 ? f_src[β, γ, δ, ax, ay, 1, nb] : (nb < 0 ? f_bc_z_right[β, γ, δ, ax, ay, -nb] : zero(FT))
                                Lz = Lz + upwind_flux(vz, f_src[β, γ, δ, ax, ay, $P, b], fp) * winvx[$P]
                            elseif az == 1
                                nb = neighbors[6, b]
                                fm = nb > 0 ? f_src[β, γ, δ, ax, ay, $P, nb] : (nb < 0 ? f_bc_z_left[β, γ, δ, ax, ay, -nb] : zero(FT))
                                Lz = Lz - upwind_flux(vz, fm, f_src[β, γ, δ, ax, ay, 1, b]) * winvx[1]
                            end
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

            function vlasov_dg_stage_update_3d!(
                    dest, f_src, f_base, c_base::Real, c_src::Real, c_dt::Real,
                    pool::PhaseSpacePool3D3V, fields::HybridFields3D,
                    basis::GLLBasis{$P, FT}, basis_v::GLLBasis{$Pv, FT}, grid::PhaseGrid3D3V{FT}, n_active::Int;
                    Bx = fields.Bx, By = fields.By, Bz = fields.Bz, cell_type = nothing
                ) where {FT}
                dest === f_src && throw(ArgumentError("fused stage update cannot run in place: `dest` and `f_src` must be distinct arrays"))
                if _use_native_cpu(dest, f_src, f_base, fields.Ex, Bx, By, Bz, pool.block_coords) &&
                        (cell_type === nothing || cell_type isa Array)
                    cpu_stage_update_3d!(
                        dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt),
                        fields.Ex, fields.Ey, fields.Ez, Bx, By, Bz, pool.block_coords, pool.neighbors,
                        pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right,
                        pool.f_bc_z_left, pool.f_bc_z_right, basis, grid, n_active, basis_v, cell_type
                    )
                    return nothing
                end
                backend = get_backend(pool.f)
                kernel! = $(stage_name)(backend, ($Pv, $Pv, $Pv, $P))
                kernel!(
                    dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt),
                    fields.Ex, fields.Ey, fields.Ez, Bx, By, Bz,
                    pool.block_coords, pool.neighbors,
                    pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right,
                    pool.f_bc_z_left, pool.f_bc_z_right, basis, basis_v, grid, cell_type;
                    ndrange = ($Pv, $Pv, $Pv, $P * n_active)
                )
                return nothing
            end
        end
    )
end

@_vlasov_3d_kernels 2
@_vlasov_3d_kernels 3
@_vlasov_3d_kernels 4
@_vlasov_3d_kernels 5

@_vlasov_3d_pair_kernels 3 2
@_vlasov_3d_pair_kernels 4 2
@_vlasov_3d_pair_kernels 4 3
@_vlasov_3d_pair_kernels 5 2
@_vlasov_3d_pair_kernels 5 3
@_vlasov_3d_pair_kernels 5 4

const vlasov_dg_rhs_3d_kernel! = vlasov_dg_rhs_3d_kernel_4
const vlasov_dg_stage_update_3d_kernel! = vlasov_dg_stage_update_3d_kernel_4

end # module KernelsVlasov3D

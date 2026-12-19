module KernelsVlasov3D

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..BasisGLL: _sv_get, _sm_get
using ..Grids
using ..TimerUtils: @_fma
# Host arrays use the native element loops of `KernelsVlasovCPU`; see `_use_native_cpu`.
using ..KernelsVlasovCPU: cpu_stage_update_3d!, _use_native_cpu, _dispatch_device_or_ka_cpu

export vlasov_dg_rhs_3d!,
    vlasov_dg_stage_update_3d!, vlasov_dg_stage_update_3d_kernel!

@noinline _throw_unsupported_pv_3d(pv::Int) = throw(ArgumentError("Unsupported velocity polynomial node count Pv = $pv (expected 2..5)"))

@noinline function _dispatch_vlasov_stage_3d!(
        dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis::GLLBasis{P, FT}, grid, n_active::Int, Bx, By, Bz, pv::Int, cell_type = nothing
    ) where {P, FT}
    if pv == 2 && 2 <= P
        return vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, gll_basis(Val(2), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz, cell_type = cell_type)
    elseif pv == 3 && 3 <= P
        return vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, gll_basis(Val(3), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz, cell_type = cell_type)
    elseif pv == 4 && 4 <= P
        return vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, gll_basis(Val(4), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz, cell_type = cell_type)
    elseif pv == 5 && 5 <= P
        return vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, gll_basis(Val(5), FT), grid, n_active; Bx = Bx, By = By, Bz = Bz, cell_type = cell_type)
    end
    return _throw_unsupported_pv_3d(pv)
end

@inline function upwind_flux(vel::FT, f_L::FT, f_R::FT) where {FT}
    return vel > zero(FT) ? vel * f_L : vel * f_R
end

# Unified degree-specialized 3D3V stage-update kernel generator for both equal-degree
# (P == Pv) and decoupled (P != Pv) velocity grids. `vlasov_dg_rhs_3d!` delegates to
# `vlasov_dg_stage_update_3d!` with `(c_base=0, c_src=0, c_dt=1)`.
macro _vlasov_3d_pair_kernels(P, Pv)
    (P isa Integer && Pv isa Integer) || error("@_vlasov_3d_pair_kernels requires integer literals")
    stage_name = P == Pv ?
        Symbol("vlasov_dg_stage_update_3d_kernel_", P) :
        Symbol("vlasov_dg_stage_update_3d_kernel_", P, "_", Pv)
    vol_x_exprs = [:(Lx = Lx + _sm_get(Dwx, ax, Val($m)) * sh[β, γ, δ, $m]) for m in 1:P]
    vol_v_exprs = [
        quote
            Lvx = Lvx + _sm_get(Dwv, β, Val($m)) * sh[$m, γ, δ, ax]
            Lvy = Lvy + _sm_get(Dwv, γ, Val($m)) * sh[β, $m, δ, ax]
            Lvz = Lvz + _sm_get(Dwv, δ, Val($m)) * sh[β, γ, $m, ax]
        end for m in 1:Pv
    ]
    vol_y_stage_exprs = [:(Ly = Ly + _sm_get(Dwx, ay, Val($m)) * f_src[β, γ, δ, ax, $m, az, b]) for m in 1:P]
    vol_z_stage_exprs = [:(Lz = Lz + _sm_get(Dwx, az, Val($m)) * f_src[β, γ, δ, ax, ay, $m, b]) for m in 1:P]
    return esc(
        quote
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
                        f_own = sh[β, γ, δ, ax]

                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (_sv_get(ξ, β) + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (_sv_get(ξ, γ) + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (_sv_get(ξ, δ) + one(FT)) * FT(0.5))

                        ex = FT(Ex[ax, ay, az, ix, iy, iz]); ey = FT(Ey[ax, ay, az, ix, iy, iz]); ez = FT(Ez[ax, ay, az, ix, iy, iz])
                        bx = FT(Bx[ax, ay, az, ix, iy, iz]); by = FT(By[ax, ay, az, ix, iy, iz]); bz = FT(Bz[ax, ay, az, ix, iy, iz])

                        ax_acc = grid.qm * (ex + vy * bz - vz * by)
                        ay_acc = grid.qm * (ey + vz * bx - vx * bz)
                        az_acc = grid.qm * (ez + vx * by - vy * bx)

                        Lvx = zero(FT); Lvy = zero(FT); Lvz = zero(FT)
                        $(vol_v_exprs...)
                        Lvx *= ax_acc; Lvy *= ay_acc; Lvz *= az_acc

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
                            own = f_own
                            nb_xm = neighbors[2, b]
                            nb_xp = neighbors[1, b]
                            fl_x = ax == 1 ? (nb_xm > 0 ? f_src[β, γ, δ, $P, ay, az, nb_xm] : (nb_xm < 0 ? f_bc_x_left[β, γ, δ, ay, az, -nb_xm] : zero(FT))) : sh[β, γ, δ, ax - 1]
                            fr_x = ax == $P ? (nb_xp > 0 ? f_src[β, γ, δ, 1, ay, az, nb_xp] : (nb_xp < 0 ? f_bc_x_right[β, γ, δ, ay, az, -nb_xp] : zero(FT))) : sh[β, γ, δ, ax + 1]
                            Lx = (upwind_flux(vx, own, fr_x) - upwind_flux(vx, fl_x, own)) * _sv_get(winvx, ax)

                            nb_ym = neighbors[4, b]
                            nb_yp = neighbors[3, b]
                            fl_y = ay == 1 ? (nb_ym > 0 ? f_src[β, γ, δ, ax, $P, az, nb_ym] : (nb_ym < 0 ? f_bc_y_left[β, γ, δ, ax, az, -nb_ym] : zero(FT))) : f_src[β, γ, δ, ax, ay - 1, az, b]
                            fr_y = ay == $P ? (nb_yp > 0 ? f_src[β, γ, δ, ax, 1, az, nb_yp] : (nb_yp < 0 ? f_bc_y_right[β, γ, δ, ax, az, -nb_yp] : zero(FT))) : f_src[β, γ, δ, ax, ay + 1, az, b]
                            Ly = (upwind_flux(vy, own, fr_y) - upwind_flux(vy, fl_y, own)) * _sv_get(winvx, ay)

                            nb_zm = neighbors[6, b]
                            nb_zp = neighbors[5, b]
                            fl_z = az == 1 ? (nb_zm > 0 ? f_src[β, γ, δ, ax, ay, $P, nb_zm] : (nb_zm < 0 ? f_bc_z_left[β, γ, δ, ax, ay, -nb_zm] : zero(FT))) : f_src[β, γ, δ, ax, ay, az - 1, b]
                            fr_z = az == $P ? (nb_zp > 0 ? f_src[β, γ, δ, ax, ay, 1, nb_zp] : (nb_zp < 0 ? f_bc_z_right[β, γ, δ, ax, ay, -nb_zp] : zero(FT))) : f_src[β, γ, δ, ax, ay, az + 1, b]
                            Lz = (upwind_flux(vz, own, fr_z) - upwind_flux(vz, fl_z, own)) * _sv_get(winvx, az)
                        else
                            Lx = zero(FT)
                            $(vol_x_exprs...)
                            Lx *= vx

                            Ly = zero(FT)
                            $(vol_y_stage_exprs...)
                            Ly *= vy

                            Lz = zero(FT)
                            $(vol_z_stage_exprs...)
                            Lz *= vz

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
                                Ly = Ly + upwind_flux(vy, f_own, fp) * winvx[$P]
                            elseif ay == 1
                                nb = neighbors[4, b]
                                fm = nb > 0 ? f_src[β, γ, δ, ax, $P, az, nb] : (nb < 0 ? f_bc_y_left[β, γ, δ, ax, az, -nb] : zero(FT))
                                Ly = Ly - upwind_flux(vy, fm, f_own) * winvx[1]
                            end

                            if az == $P
                                nb = neighbors[5, b]
                                fp = nb > 0 ? f_src[β, γ, δ, ax, ay, 1, nb] : (nb < 0 ? f_bc_z_right[β, γ, δ, ax, ay, -nb] : zero(FT))
                                Lz = Lz + upwind_flux(vz, f_own, fp) * winvx[$P]
                            elseif az == 1
                                nb = neighbors[6, b]
                                fm = nb > 0 ? f_src[β, γ, δ, ax, ay, $P, nb] : (nb < 0 ? f_bc_z_left[β, γ, δ, ax, ay, -nb] : zero(FT))
                                Lz = Lz - upwind_flux(vz, fm, f_own) * winvx[1]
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

                        if c_base == zero(FT)
                            if c_src == zero(FT)
                                dest[β, γ, δ, ax, ay, az, b] = c_dt == one(FT) ? val_rhs : c_dt * val_rhs
                            else
                                dest[β, γ, δ, ax, ay, az, b] = c_src * f_own + c_dt * val_rhs
                            end
                        else
                            dest[β, γ, δ, ax, ay, az, b] = c_base * f_base[β, γ, δ, ax, ay, az, b] +
                                c_src * f_own +
                                c_dt * val_rhs
                        end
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
                return _dispatch_device_or_ka_cpu(
                    _launch_vlasov_3d_ka!,
                    (dest, f_src, f_base, fields.Ex, Bx, By, Bz, pool.block_coords),
                    $(stage_name), Val($P), Val($Pv),
                    dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt),
                    fields.Ex, fields.Ey, fields.Ez, Bx, By, Bz,
                    pool.block_coords, pool.neighbors,
                    pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right,
                    pool.f_bc_z_left, pool.f_bc_z_right, basis, basis_v, grid, cell_type, n_active
                )
            end
        end
    )
end

function _launch_vlasov_3d_ka!(
        kfn::F, ::Val{P}, ::Val{Pv}, dest, f_src, f_base, c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        f_bc_z_left, f_bc_z_right, basis, basis_v, grid, cell_type, n_active::Int
    ) where {F, P, Pv, FT}
    backend = get_backend(f_src)
    kernel! = kfn(backend, (Pv, Pv, Pv, P))
    kernel!(
        dest, f_src, f_base, c_base, c_src, c_dt,
        Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        f_bc_z_left, f_bc_z_right, basis, basis_v, grid, cell_type;
        ndrange = (Pv, Pv, Pv, P * n_active)
    )
    return nothing
end

@_vlasov_3d_pair_kernels 2 2
@_vlasov_3d_pair_kernels 3 3
@_vlasov_3d_pair_kernels 4 4
@_vlasov_3d_pair_kernels 5 5

@_vlasov_3d_pair_kernels 3 2
@_vlasov_3d_pair_kernels 4 2
@_vlasov_3d_pair_kernels 4 3
@_vlasov_3d_pair_kernels 5 2
@_vlasov_3d_pair_kernels 5 3
@_vlasov_3d_pair_kernels 5 4

"""
    vlasov_dg_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis[, basis_v], grid, n_active; Bx, By, Bz, cell_type)

Fused 6D DG-GLL Vlasov stage update in 3D3V: `dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src)`.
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
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        n_active::Int;
        Bx = fields.Bx,
        By = fields.By,
        Bz = fields.Bz,
        cell_type = nothing
    ) where {P, FT}
    Pv = size(f_src, 1)
    if Pv == P
        return vlasov_dg_stage_update_3d!(
            dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, basis, grid, n_active;
            Bx = Bx, By = By, Bz = Bz, cell_type = cell_type
        )
    end
    return _dispatch_vlasov_stage_3d!(
        dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active, Bx, By, Bz, Pv, cell_type
    )
end

"""
    vlasov_dg_rhs_3d!(pool, fields, basis[, basis_v], grid, n_active; Bx=fields.Bx, By=fields.By, Bz=fields.Bz)

Evaluate the 6D DG-GLL Vlasov semi-discrete RHS into `pool.rhs` across all active blocks.
Uses native CPU element loops on host arrays and the GPU workgroup kernel on device arrays.
"""
function vlasov_dg_rhs_3d!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D,
        basis::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::PhaseGrid3D3V{FT},
        n_active::Int;
        Bx = fields.Bx,
        By = fields.By,
        Bz = fields.Bz
    ) where {P, Pv, FT}
    return vlasov_dg_stage_update_3d!(
        pool.rhs, pool.f, pool.f, zero(FT), zero(FT), one(FT),
        pool, fields, basis, basis_v, grid, n_active;
        Bx = Bx, By = By, Bz = Bz
    )
end

function vlasov_dg_rhs_3d!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        n_active::Int;
        Bx = fields.Bx,
        By = fields.By,
        Bz = fields.Bz
    ) where {P, FT}
    return vlasov_dg_stage_update_3d!(
        pool.rhs, pool.f, pool.f, zero(FT), zero(FT), one(FT),
        pool, fields, basis, grid, n_active;
        Bx = Bx, By = By, Bz = Bz
    )
end

const vlasov_dg_stage_update_3d_kernel! = vlasov_dg_stage_update_3d_kernel_4

end # module KernelsVlasov3D

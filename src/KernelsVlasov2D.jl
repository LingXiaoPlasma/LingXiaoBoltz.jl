module KernelsVlasov2D

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids2D
using ..KernelsVlasovCPU: cpu_stage_update_2d!

export vlasov_dg_rhs_2d!, vlasov_dg_rhs_2d_kernel!,
    vlasov_dg_stage_update_2d!, vlasov_dg_stage_update_2d_kernel!

@inline function upwind_flux(vel::FT, f_L::FT, f_R::FT) where {FT}
    return vel > zero(FT) ? vel * f_L : vel * f_R
end

# Degree-specialized 2D3V kernels: one 5D element per workgroup, with the
# spatial y-node looped inside the kernel. See KernelsVlasov.jl for the rationale
# behind parse-time specialization.
# Host arrays use the native element loop of `KernelsVlasovCPU` (same arithmetic, bitwise
# identical, several times faster than the KernelAbstractions CPU backend); device arrays
# use the KernelAbstractions kernel.  `VLASOVDG_KA_CPU=1` forces the KA kernel on the host.
const _FORCE_KA_CPU = Ref(false)
function __init__()
    _FORCE_KA_CPU[] = get(ENV, "VLASOVDG_KA_CPU", "0") == "1"
    return nothing
end
@inline _use_native_cpu(arrays...) = !_FORCE_KA_CPU[] && all(a -> a isa Array, arrays)

macro _vlasov_2d_kernels(P)
    P isa Integer || error("@_vlasov_2d_kernels requires an integer literal")
    rhs_name = Symbol("vlasov_dg_rhs_2d_kernel_", P)
    stage_name = Symbol("vlasov_dg_stage_update_2d_kernel_", P)
    return esc(quote
        """
            5D DG-GLL Vlasov RHS kernel for 2D3V phase-space elements (vx, vy, vz, x, y).
        Each workgroup processes one 5D element `b`, looping over the P spatial
        y-nodes inside the kernel.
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
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid2D3V{FT}
            ) where {FT}
            β, γ, δ, ax = @index(Local, NTuple)
            b = @index(Group, NTuple)[4]

            ix = block_coords[1, b]
            iy = block_coords[2, b]
            ivx = block_coords[3, b]
            ivy = block_coords[4, b]
            ivz = block_coords[5, b]

            ξ = basis.ξ
            Dw = basis.D_weak
            winv = basis.w_inv

            # Velocity coordinates
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

            sh = @localmem FT ($P, $P, $P, $P)

            # Process each spatial y-node
            for ay in 1:$P
                @inbounds sh[β, γ, δ, ax] = f[β, γ, δ, ax, ay, b]
                @synchronize

                @inbounds begin
                    ex = FT(Ex[ax, ay, ix, iy])
                    ey = FT(Ey[ax, ay, ix, iy])
                    ez = FT(Ez[ax, ay, ix, iy])
                    bx = FT(Bx[ax, ay, ix, iy])
                    by = FT(By[ax, ay, ix, iy])
                    bz = FT(Bz[ax, ay, ix, iy])

                    # Acceleration
                    ax_acc = grid.qm * (ex + vy * bz - vz * by)
                    ay_acc = grid.qm * (ey + vz * bx - vx * bz)
                    az_acc = grid.qm * (ez + vx * by - vy * bx)

                    # Volume terms
                    Lx = zero(FT)
                    Lvx = zero(FT)
                    Lvy = zero(FT)
                    Lvz = zero(FT)

                    for m in 1:$P
                        Lx += Dw[ax, m] * sh[β, γ, δ, m]
                        Lvx += Dw[β, m] * sh[m, γ, δ, ax]
                        Lvy += Dw[γ, m] * sh[β, m, δ, ax]
                        Lvz += Dw[δ, m] * sh[β, γ, m, ax]
                    end

                    Lx *= vx
                    Lvx *= ax_acc
                    Lvy *= ay_acc
                    Lvz *= az_acc

                    # Volume term in y
                    Ly = zero(FT)
                    for m in 1:$P
                        Ly += Dw[ay, m] * f[β, γ, δ, ax, m, b]
                    end
                    Ly *= vy

                    # 1. Surface fluxes in vx (faces 5 & 6)
                    if β == $P
                        nb = neighbors[5, b]
                        fp = nb == 0 ? zero(FT) : f[1, γ, δ, ax, ay, nb]
                        Lvx += upwind_flux(ax_acc, sh[$P, γ, δ, ax], fp) * winv[$P]
                    elseif β == 1
                        nb = neighbors[6, b]
                        fm = nb == 0 ? zero(FT) : f[$P, γ, δ, ax, ay, nb]
                        Lvx -= upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winv[1]
                    end

                    # 2. Surface fluxes in vy (faces 7 & 8)
                    if γ == $P
                        nb = neighbors[7, b]
                        fp = nb == 0 ? zero(FT) : f[β, 1, δ, ax, ay, nb]
                        Lvy += upwind_flux(ay_acc, sh[β, $P, δ, ax], fp) * winv[$P]
                    elseif γ == 1
                        nb = neighbors[8, b]
                        fm = nb == 0 ? zero(FT) : f[β, $P, δ, ax, ay, nb]
                        Lvy -= upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winv[1]
                    end

                    # 3. Surface fluxes in vz (faces 9 & 10)
                    if δ == $P
                        nb = neighbors[9, b]
                        fp = nb == 0 ? zero(FT) : f[β, γ, 1, ax, ay, nb]
                        Lvz += upwind_flux(az_acc, sh[β, γ, $P, ax], fp) * winv[$P]
                    elseif δ == 1
                        nb = neighbors[10, b]
                        fm = nb == 0 ? zero(FT) : f[β, γ, $P, ax, ay, nb]
                        Lvz -= upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winv[1]
                    end

                    # 4. Surface fluxes in x (faces 1 & 2)
                    if ax == $P
                        nb = neighbors[1, b]
                        fp = nb == 0 ? f_bc_x_right[β, γ, δ, ay, b] : f[β, γ, δ, 1, ay, nb]
                        Lx += upwind_flux(vx, sh[β, γ, δ, $P], fp) * winv[$P]
                    elseif ax == 1
                        nb = neighbors[2, b]
                        fm = nb == 0 ? f_bc_x_left[β, γ, δ, ay, b] : f[β, γ, δ, $P, ay, nb]
                        Lx -= upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
                    end

                    # 5. Surface fluxes in y (faces 3 & 4)
                    if ay == $P
                        nb = neighbors[3, b]
                        fp = nb == 0 ? f_bc_y_right[β, γ, δ, ax, b] : f[β, γ, δ, ax, 1, nb]
                        Ly += upwind_flux(vy, f[β, γ, δ, ax, $P, b], fp) * winv[$P]
                    elseif ay == 1
                        nb = neighbors[4, b]
                        fm = nb == 0 ? f_bc_y_left[β, γ, δ, ax, b] : f[β, γ, δ, ax, $P, nb]
                        Ly -= upwind_flux(vy, fm, f[β, γ, δ, ax, 1, b]) * winv[1]
                    end

                    # Assemble full 5D semi-discrete RHS
                    rhs[β, γ, δ, ax, ay, b] = -(
                        FT(2) * grid.dx_inv * Lx +
                            FT(2) * grid.dy_inv * Ly +
                            FT(2) * grid.dv_inv[1] * Lvx +
                            FT(2) * grid.dv_inv[2] * Lvy +
                            FT(2) * grid.dv_inv[3] * Lvz
                    )
                end
                @synchronize
            end
        end

        """
            Fused 5D DG-GLL Vlasov kernel evaluating
            dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src).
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
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid2D3V{FT}
            ) where {FT}
            β, γ, δ, ax = @index(Local, NTuple)
            b = @index(Group, NTuple)[4]

            ix = block_coords[1, b]
            iy = block_coords[2, b]
            ivx = block_coords[3, b]
            ivy = block_coords[4, b]
            ivz = block_coords[5, b]

            ξ = basis.ξ
            Dw = basis.D_weak
            winv = basis.w_inv

            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

            sh = @localmem FT ($P, $P, $P, $P)

            for ay in 1:$P
                @inbounds sh[β, γ, δ, ax] = f_src[β, γ, δ, ax, ay, b]
                @synchronize

                @inbounds begin
                    ex = FT(Ex[ax, ay, ix, iy])
                    ey = FT(Ey[ax, ay, ix, iy])
                    ez = FT(Ez[ax, ay, ix, iy])
                    bx = FT(Bx[ax, ay, ix, iy])
                    by = FT(By[ax, ay, ix, iy])
                    bz = FT(Bz[ax, ay, ix, iy])

                    ax_acc = grid.qm * (ex + vy * bz - vz * by)
                    ay_acc = grid.qm * (ey + vz * bx - vx * bz)
                    az_acc = grid.qm * (ez + vx * by - vy * bx)

                    Lx = zero(FT)
                    Lvx = zero(FT)
                    Lvy = zero(FT)
                    Lvz = zero(FT)

                    for m in 1:$P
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
                    for m in 1:$P
                        Ly += Dw[ay, m] * f_src[β, γ, δ, ax, m, b]
                    end
                    Ly *= vy

                    # Surface fluxes
                    if β == $P
                        nb = neighbors[5, b]
                        fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, ax, ay, nb]
                        Lvx += upwind_flux(ax_acc, sh[$P, γ, δ, ax], fp) * winv[$P]
                    elseif β == 1
                        nb = neighbors[6, b]
                        fm = nb == 0 ? zero(FT) : f_src[$P, γ, δ, ax, ay, nb]
                        Lvx -= upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winv[1]
                    end

                    if γ == $P
                        nb = neighbors[7, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, ax, ay, nb]
                        Lvy += upwind_flux(ay_acc, sh[β, $P, δ, ax], fp) * winv[$P]
                    elseif γ == 1
                        nb = neighbors[8, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, $P, δ, ax, ay, nb]
                        Lvy -= upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winv[1]
                    end

                    if δ == $P
                        nb = neighbors[9, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, ax, ay, nb]
                        Lvz += upwind_flux(az_acc, sh[β, γ, $P, ax], fp) * winv[$P]
                    elseif δ == 1
                        nb = neighbors[10, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, γ, $P, ax, ay, nb]
                        Lvz -= upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winv[1]
                    end

                    if ax == $P
                        nb = neighbors[1, b]
                        fp = nb == 0 ? f_bc_x_right[β, γ, δ, ay, b] : f_src[β, γ, δ, 1, ay, nb]
                        Lx += upwind_flux(vx, sh[β, γ, δ, $P], fp) * winv[$P]
                    elseif ax == 1
                        nb = neighbors[2, b]
                        fm = nb == 0 ? f_bc_x_left[β, γ, δ, ay, b] : f_src[β, γ, δ, $P, ay, nb]
                        Lx -= upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
                    end

                    if ay == $P
                        nb = neighbors[3, b]
                        fp = nb == 0 ? f_bc_y_right[β, γ, δ, ax, b] : f_src[β, γ, δ, ax, 1, nb]
                        Ly += upwind_flux(vy, f_src[β, γ, δ, ax, $P, b], fp) * winv[$P]
                    elseif ay == 1
                        nb = neighbors[4, b]
                        fm = nb == 0 ? f_bc_y_left[β, γ, δ, ax, b] : f_src[β, γ, δ, ax, $P, nb]
                        Ly -= upwind_flux(vy, fm, f_src[β, γ, δ, ax, 1, b]) * winv[1]
                    end

                    val_rhs = -(
                        FT(2) * grid.dx_inv * Lx +
                            FT(2) * grid.dy_inv * Ly +
                            FT(2) * grid.dv_inv[1] * Lvx +
                            FT(2) * grid.dv_inv[2] * Lvy +
                            FT(2) * grid.dv_inv[3] * Lvz
                    )

                    dest[β, γ, δ, ax, ay, b] = c_base * f_base[β, γ, δ, ax, ay, b] +
                        c_src * f_src[β, γ, δ, ax, ay, b] +
                        c_dt * val_rhs
                end
                @synchronize
            end
        end

        """
            vlasov_dg_rhs_2d!(pool, fields, basis, grid, n_active)

        Launch the 2D3V Vlasov RHS kernel across all active 5D blocks.
        """
        function vlasov_dg_rhs_2d!(
                pool::PhaseSpacePool2D3V,
                fields::HybridFields2D,
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid2D3V{FT},
                n_active::Int;
                Bx = fields.Bx,
                By = fields.By,
                Bz = fields.Bz
            ) where {FT}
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
                basis,
                grid;
                ndrange = ($P, $P, $P, $P * n_active)
            )
            return nothing
        end

        """
            vlasov_dg_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active)
        """
        function vlasov_dg_stage_update_2d!(
                dest,
                f_src,
                f_base,
                c_base::Real,
                c_src::Real,
                c_dt::Real,
                pool::PhaseSpacePool2D3V,
                fields::HybridFields2D,
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid2D3V{FT},
                n_active::Int;
                Bx = fields.Bx,
                By = fields.By,
                Bz = fields.Bz
            ) where {FT}
            dest === f_src && throw(ArgumentError("fused stage update cannot run in place: `dest` and `f_src` must be distinct arrays"))
            if _use_native_cpu(dest, f_src, f_base, fields.Ex, Bx, By, Bz, pool.block_coords)
                cpu_stage_update_2d!(
                    dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt),
                    fields.Ex, fields.Ey, fields.Ez, Bx, By, Bz,
                    pool.block_coords, pool.neighbors,
                    pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right,
                    basis, grid, n_active
                )
                return nothing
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
                basis,
                grid;
                ndrange = ($P, $P, $P, $P * n_active)
            )
            return nothing
        end
    end)
end

@_vlasov_2d_kernels 2
@_vlasov_2d_kernels 3
@_vlasov_2d_kernels 4
@_vlasov_2d_kernels 5

const vlasov_dg_rhs_2d_kernel! = vlasov_dg_rhs_2d_kernel_4
const vlasov_dg_stage_update_2d_kernel! = vlasov_dg_stage_update_2d_kernel_4

end # module KernelsVlasov2D

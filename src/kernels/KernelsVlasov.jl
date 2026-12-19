module KernelsVlasov

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..BasisGLL: _sv_get, _sm_get
using ..Grids
using ..TimerUtils: @_fma
# Host arrays use the native element loops of `KernelsVlasovCPU`; see `_use_native_cpu`.
using ..KernelsVlasovCPU: cpu_stage_update_1d!, _use_native_cpu, _dispatch_device_or_ka_cpu

export vlasov_dg_rhs!,
    vlasov_dg_stage_update!, vlasov_dg_stage_update_kernel!


@inline upwind_flux(a::FT, fm::FT, fp::FT) where {FT} = ifelse(a > zero(FT), a * fm, a * fp)

# ==============================================================================
# Degree-specialized 1D3V kernels.
#
# `@localmem` and the workgroup size must be compile-time constants, so the
# kernel body is emitted once per supported node count `P`. `vlasov_dg_rhs!`
# delegates to `vlasov_dg_stage_update!` with `(c_base=0, c_src=0, c_dt=1)`,
# avoiding duplicate `@kernel` definitions and enabling native CPU execution.
# ==============================================================================
macro _vlasov_1d_kernels(P)
    P isa Integer || error("@_vlasov_1d_kernels requires an integer literal")
    stage_name = Symbol("vlasov_dg_stage_update_kernel_", P)
    vol_1d_exprs = [
        quote
            Lx = Lx + _sm_get(Dw, α, Val($m)) * sh[β, γ, δ, $m]
            Lvx = Lvx + _sm_get(Dw, β, Val($m)) * sh[$m, γ, δ, α]
            Lvy = Lvy + _sm_get(Dw, γ, Val($m)) * sh[β, $m, δ, α]
            Lvz = Lvz + _sm_get(Dw, δ, Val($m)) * sh[β, γ, $m, α]
        end for m in 1:P
    ]
    return esc(
        quote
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
                    @Const(By),
                    @Const(Bz),
                    @Const(block_coords),
                    @Const(neighbors),
                    @Const(f_bc_left),
                    @Const(f_bc_right),
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid1D3V{FT}
                ) where {FT}
                β, γ, δ, α = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh = @localmem FT ($P, $P, $P, $P)
                @inbounds sh[β, γ, δ, α] = f_src[β, γ, δ, α, b]
                @synchronize

                @inbounds @_fma begin
                    ix = block_coords[1, b]
                    ivx = block_coords[2, b]
                    ivy = block_coords[3, b]
                    ivz = block_coords[4, b]

                    ξ = basis.ξ
                    Dw = basis.D_weak
                    winv = basis.w_inv
                    f_own = sh[β, γ, δ, α]

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (_sv_get(ξ, β) + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (_sv_get(ξ, γ) + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (_sv_get(ξ, δ) + one(FT)) * FT(0.5))

                    ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
                    by = FT(By[α, ix]); bz = FT(Bz[α, ix]); bx = grid.Bx

                    ax = grid.qm * (ex + vy * bz - vz * by)
                    ay = grid.qm * (ey + vz * bx - vx * bz)
                    az = grid.qm * (ez + vx * by - vy * bx)

                    Lx = zero(FT)
                    Lvx = zero(FT)
                    Lvy = zero(FT)
                    Lvz = zero(FT)

                    $(vol_1d_exprs...)

                    Lx *= vx
                    Lvx *= ax
                    Lvy *= ay
                    Lvz *= az

                    if β == $P
                        nb = neighbors[3, b]
                        fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, α, nb]
                        Lvx = Lvx + upwind_flux(ax, sh[$P, γ, δ, α], fp) * winv[$P]
                    elseif β == 1
                        nb = neighbors[4, b]
                        fm = nb == 0 ? zero(FT) : f_src[$P, γ, δ, α, nb]
                        Lvx = Lvx - upwind_flux(ax, fm, sh[1, γ, δ, α]) * winv[1]
                    end

                    if γ == $P
                        nb = neighbors[5, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, α, nb]
                        Lvy = Lvy + upwind_flux(ay, sh[β, $P, δ, α], fp) * winv[$P]
                    elseif γ == 1
                        nb = neighbors[6, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, $P, δ, α, nb]
                        Lvy = Lvy - upwind_flux(ay, fm, sh[β, 1, δ, α]) * winv[1]
                    end

                    if δ == $P
                        nb = neighbors[7, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, α, nb]
                        Lvz = Lvz + upwind_flux(az, sh[β, γ, $P, α], fp) * winv[$P]
                    elseif δ == 1
                        nb = neighbors[8, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, γ, $P, α, nb]
                        Lvz = Lvz - upwind_flux(az, fm, sh[β, γ, 1, α]) * winv[1]
                    end

                    if α == $P
                        nb = neighbors[1, b]
                        fp = nb > 0 ? f_src[β, γ, δ, 1, nb] : (nb < 0 ? f_bc_right[β, γ, δ, -nb] : zero(FT))
                        Lx = Lx + upwind_flux(vx, sh[β, γ, δ, $P], fp) * winv[$P]
                    elseif α == 1
                        nb = neighbors[2, b]
                        fm = nb > 0 ? f_src[β, γ, δ, $P, nb] : (nb < 0 ? f_bc_left[β, γ, δ, -nb] : zero(FT))
                        Lx = Lx - upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
                    end

                    val_rhs = -(
                        FT(2) * grid.dx_inv * Lx +
                            FT(2) * grid.dv_inv[1] * Lvx +
                            FT(2) * grid.dv_inv[2] * Lvy +
                            FT(2) * grid.dv_inv[3] * Lvz
                    )

                    if c_base == zero(FT)
                        if c_src == zero(FT)
                            dest[β, γ, δ, α, b] = c_dt == one(FT) ? val_rhs : c_dt * val_rhs
                        else
                            dest[β, γ, δ, α, b] = c_src * f_own + c_dt * val_rhs
                        end
                    else
                        dest[β, γ, δ, α, b] = c_base * f_base[β, γ, δ, α, b] + c_src * f_own + c_dt * val_rhs
                    end
                end
            end

            """
                vlasov_dg_stage_update!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active)

            Execute the fused 4D DG-GLL stage update directly into `dest`:
            `dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src)`.
            """
            function vlasov_dg_stage_update!(
                    dest,
                    f_src,
                    f_base,
                    c_base::Real,
                    c_src::Real,
                    c_dt::Real,
                    pool::PhaseSpacePool1D3V,
                    fields::HybridFields1D,
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid1D3V{FT},
                    n_active::Int
                ) where {FT}
                dest === f_src && throw(ArgumentError("fused stage update cannot run in place: `dest` and `f_src` must be distinct arrays"))
                if _use_native_cpu(dest, f_src, f_base, fields.Ex, fields.By, pool.block_coords)
                    cpu_stage_update_1d!(
                        dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt),
                        fields.Ex, fields.Ey, fields.Ez, fields.By, fields.Bz,
                        pool.block_coords, pool.neighbors, pool.f_bc_left, pool.f_bc_right,
                        basis, grid, n_active
                    )
                    return nothing
                end
                return _dispatch_device_or_ka_cpu(
                    _launch_vlasov_1d_ka!,
                    (dest, f_src, f_base, fields.Ex, fields.By, pool.block_coords),
                    $(stage_name), Val($P),
                    dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt),
                    fields.Ex, fields.Ey, fields.Ez, fields.By, fields.Bz,
                    pool.block_coords, pool.neighbors, pool.f_bc_left, pool.f_bc_right,
                    basis, grid, n_active
                )
            end
        end
    )
end

function _launch_vlasov_1d_ka!(
        kfn::F, ::Val{P}, dest, f_src, f_base, c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, By, Bz, block_coords, neighbors, f_bc_left, f_bc_right,
        basis, grid, n_active::Int
    ) where {F, P, FT}
    backend = get_backend(f_src)
    kernel! = kfn(backend, (P, P, P, P))
    kernel!(
        dest, f_src, f_base, c_base, c_src, c_dt,
        Ex, Ey, Ez, By, Bz, block_coords, neighbors, f_bc_left, f_bc_right,
        basis, grid;
        ndrange = (P, P, P, P * n_active)
    )
    return nothing
end

# Supported node counts. P = 4 is the historical default and remains the
# production path; the others enable degree-parametric verification.
@_vlasov_1d_kernels 2
@_vlasov_1d_kernels 3
@_vlasov_1d_kernels 4
@_vlasov_1d_kernels 5

"""
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)

Evaluate the 4D DG-GLL Vlasov semi-discrete RHS into `pool.rhs` across all `n_active` blocks.
Uses native CPU element loops on host arrays and the GPU workgroup kernel on device arrays.
"""
function vlasov_dg_rhs!(
        pool::PhaseSpacePool1D3V, fields::HybridFields1D, basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT}, n_active::Int
    ) where {P, FT}
    return vlasov_dg_stage_update!(
        pool.rhs, pool.f, pool.f, zero(FT), zero(FT), one(FT),
        pool, fields, basis, grid, n_active
    )
end

# Backward-compatible name for the four-node stage-update kernel
const vlasov_dg_stage_update_kernel! = vlasov_dg_stage_update_kernel_4

end # module KernelsVlasov

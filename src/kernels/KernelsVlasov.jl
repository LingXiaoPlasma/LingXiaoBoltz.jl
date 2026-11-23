module KernelsVlasov

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids
using ..TimerUtils: @_fma
# Host arrays use the native element loops of `KernelsVlasovCPU`; see `_use_native_cpu`.
using ..KernelsVlasovCPU: cpu_stage_update_1d!, _use_native_cpu

export vlasov_dg_rhs!, vlasov_dg_rhs_kernel!,
    vlasov_dg_stage_update!, vlasov_dg_stage_update_kernel!


@inline upwind_flux(a::FT, fm::FT, fp::FT) where {FT} = ifelse(a > zero(FT), a * fm, a * fp)

# ==============================================================================
# Degree-specialized 1D3V kernels.
#
# `@localmem` and the workgroup size must be compile-time constants, so the
# kernel bodies are emitted once per supported node count `P`. The macro keeps
# a single source of truth for the algorithm; `@kernel` cannot itself be
# generated at run time.
# ==============================================================================
macro _vlasov_1d_kernels(P)
    P isa Integer || error("@_vlasov_1d_kernels requires an integer literal")
    rhs_name = Symbol("vlasov_dg_rhs_kernel_", P)
    stage_name = Symbol("vlasov_dg_stage_update_kernel_", P)
    return esc(
        quote
            @kernel unsafe_indices = true function $(rhs_name)(
                    rhs,
                    @Const(f),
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
                # Local coordinates inside the 4D spectral element
                β, γ, δ, α = @index(Local, NTuple)
                b = @index(Group, Linear)

                # Shared memory tile for the 4D element
                sh = @localmem FT ($P, $P, $P, $P)
                @inbounds sh[β, γ, δ, α] = f[β, γ, δ, α, b]
                @synchronize

                @inbounds @_fma begin
                    ix = block_coords[1, b]
                    ivx = block_coords[2, b]
                    ivy = block_coords[3, b]
                    ivz = block_coords[4, b]

                    ξ = basis.ξ
                    Dw = basis.D_weak
                    winv = basis.w_inv

                    # Physical velocity coordinates at GLL nodes (β, γ, δ)
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    # Local electromagnetic fields at spatial node (α, ix)
                    ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
                    by = FT(By[α, ix]); bz = FT(Bz[α, ix]); bx = grid.Bx

                    # Lorentz acceleration components
                    ax = grid.qm * (ex + vy * bz - vz * by)
                    ay = grid.qm * (ey + vz * bx - vx * bz)
                    az = grid.qm * (ez + vx * by - vy * bx)

                    # 1. Volume terms: sum-factorized contractions from shared memory
                    Lx = zero(FT)
                    Lvx = zero(FT)
                    Lvy = zero(FT)
                    Lvz = zero(FT)

                    for m in 1:$P
                        Lx = Lx + Dw[α, m] * sh[β, γ, δ, m]
                        Lvx = Lvx + Dw[β, m] * sh[m, γ, δ, α]
                        Lvy = Lvy + Dw[γ, m] * sh[β, m, δ, α]
                        Lvz = Lvz + Dw[δ, m] * sh[β, γ, m, α]
                    end

                    Lx *= vx
                    Lvx *= ax
                    Lvy *= ay
                    Lvz *= az

                    # 2. Surface terms (evaluated only by boundary face nodes)

                    # Direction vx (index β)
                    if β == $P
                        nb = neighbors[3, b]
                        fp = nb == 0 ? zero(FT) : f[1, γ, δ, α, nb]
                        flux_R = upwind_flux(ax, sh[$P, γ, δ, α], fp)
                        Lvx = Lvx + flux_R * winv[$P]
                    elseif β == 1
                        nb = neighbors[4, b]
                        fm = nb == 0 ? zero(FT) : f[$P, γ, δ, α, nb]
                        flux_L = upwind_flux(ax, fm, sh[1, γ, δ, α])
                        Lvx = Lvx - flux_L * winv[1]
                    end

                    # Direction vy (index γ)
                    if γ == $P
                        nb = neighbors[5, b]
                        fp = nb == 0 ? zero(FT) : f[β, 1, δ, α, nb]
                        flux_R = upwind_flux(ay, sh[β, $P, δ, α], fp)
                        Lvy = Lvy + flux_R * winv[$P]
                    elseif γ == 1
                        nb = neighbors[6, b]
                        fm = nb == 0 ? zero(FT) : f[β, $P, δ, α, nb]
                        flux_L = upwind_flux(ay, fm, sh[β, 1, δ, α])
                        Lvy = Lvy - flux_L * winv[1]
                    end

                    # Direction vz (index δ)
                    if δ == $P
                        nb = neighbors[7, b]
                        fp = nb == 0 ? zero(FT) : f[β, γ, 1, α, nb]
                        flux_R = upwind_flux(az, sh[β, γ, $P, α], fp)
                        Lvz = Lvz + flux_R * winv[$P]
                    elseif δ == 1
                        nb = neighbors[8, b]
                        fm = nb == 0 ? zero(FT) : f[β, γ, $P, α, nb]
                        flux_L = upwind_flux(az, fm, sh[β, γ, 1, α])
                        Lvz = Lvz - flux_L * winv[1]
                    end

                    # Direction x (index α); `nb < 0` indexes compact `f_bc_{left,right}` slot `-nb`, `nb == 0` is vacuum
                    if α == $P
                        nb = neighbors[1, b]
                        fp = nb > 0 ? f[β, γ, δ, 1, nb] : (nb < 0 ? f_bc_right[β, γ, δ, -nb] : zero(FT))
                        flux_R = upwind_flux(vx, sh[β, γ, δ, $P], fp)
                        Lx = Lx + flux_R * winv[$P]
                    elseif α == 1
                        nb = neighbors[2, b]
                        fm = nb > 0 ? f[β, γ, δ, $P, nb] : (nb < 0 ? f_bc_left[β, γ, δ, -nb] : zero(FT))
                        flux_L = upwind_flux(vx, fm, sh[β, γ, δ, 1])
                        Lx = Lx - flux_L * winv[1]
                    end

                    # Assemble full semi-discrete RHS: -2 [ (1/Δx) Lx + ∑ (1/Δvd) Lvd ]
                    rhs[β, γ, δ, α, b] = -(
                        FT(2) * grid.dx_inv * Lx +
                            FT(2) * grid.dv_inv[1] * Lvx +
                            FT(2) * grid.dv_inv[2] * Lvy +
                            FT(2) * grid.dv_inv[3] * Lvz
                    )
                end
            end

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

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
                    by = FT(By[α, ix]); bz = FT(Bz[α, ix]); bx = grid.Bx

                    ax = grid.qm * (ex + vy * bz - vz * by)
                    ay = grid.qm * (ey + vz * bx - vx * bz)
                    az = grid.qm * (ez + vx * by - vy * bx)

                    Lx = zero(FT)
                    Lvx = zero(FT)
                    Lvy = zero(FT)
                    Lvz = zero(FT)

                    for m in 1:$P
                        Lx = Lx + Dw[α, m] * sh[β, γ, δ, m]
                        Lvx = Lvx + Dw[β, m] * sh[m, γ, δ, α]
                        Lvy = Lvy + Dw[γ, m] * sh[β, m, δ, α]
                        Lvz = Lvz + Dw[δ, m] * sh[β, γ, m, α]
                    end

                    Lx *= vx
                    Lvx *= ax
                    Lvy *= ay
                    Lvz *= az

                    if β == $P
                        nb = neighbors[3, b]
                        fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, α, nb]
                        flux_R = upwind_flux(ax, sh[$P, γ, δ, α], fp)
                        Lvx = Lvx + flux_R * winv[$P]
                    elseif β == 1
                        nb = neighbors[4, b]
                        fm = nb == 0 ? zero(FT) : f_src[$P, γ, δ, α, nb]
                        flux_L = upwind_flux(ax, fm, sh[1, γ, δ, α])
                        Lvx = Lvx - flux_L * winv[1]
                    end

                    if γ == $P
                        nb = neighbors[5, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, α, nb]
                        flux_R = upwind_flux(ay, sh[β, $P, δ, α], fp)
                        Lvy = Lvy + flux_R * winv[$P]
                    elseif γ == 1
                        nb = neighbors[6, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, $P, δ, α, nb]
                        flux_L = upwind_flux(ay, fm, sh[β, 1, δ, α])
                        Lvy = Lvy - flux_L * winv[1]
                    end

                    if δ == $P
                        nb = neighbors[7, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, α, nb]
                        flux_R = upwind_flux(az, sh[β, γ, $P, α], fp)
                        Lvz = Lvz + flux_R * winv[$P]
                    elseif δ == 1
                        nb = neighbors[8, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, γ, $P, α, nb]
                        flux_L = upwind_flux(az, fm, sh[β, γ, 1, α])
                        Lvz = Lvz - flux_L * winv[1]
                    end

                    if α == $P
                        nb = neighbors[1, b]
                        fp = nb > 0 ? f_src[β, γ, δ, 1, nb] : (nb < 0 ? f_bc_right[β, γ, δ, -nb] : zero(FT))
                        flux_R = upwind_flux(vx, sh[β, γ, δ, $P], fp)
                        Lx = Lx + flux_R * winv[$P]
                    elseif α == 1
                        nb = neighbors[2, b]
                        fm = nb > 0 ? f_src[β, γ, δ, $P, nb] : (nb < 0 ? f_bc_left[β, γ, δ, -nb] : zero(FT))
                        flux_L = upwind_flux(vx, fm, sh[β, γ, δ, 1])
                        Lx = Lx - flux_L * winv[1]
                    end

                    val_rhs = -(
                        FT(2) * grid.dx_inv * Lx +
                            FT(2) * grid.dv_inv[1] * Lvx +
                            FT(2) * grid.dv_inv[2] * Lvy +
                            FT(2) * grid.dv_inv[3] * Lvz
                    )

                    dest[β, γ, δ, α, b] = c_base * f_base[β, γ, δ, α, b] + c_src * f_src[β, γ, δ, α, b] + c_dt * val_rhs
                end
            end

            """
                vlasov_dg_rhs!(pool, fields, basis, grid, n_active)

            Launch the 4D DG-GLL Vlasov RHS kernel across all `n_active` blocks.
            """
            function vlasov_dg_rhs!(
                    pool::PhaseSpacePool1D3V, fields::HybridFields1D, basis::GLLBasis{$P, FT},
                    grid::PhaseGrid1D3V{FT}, n_active::Int
                ) where {FT}
                backend = get_backend(pool.f)
                kernel! = $(rhs_name)(backend, ($P, $P, $P, $P))
                kernel!(
                    pool.rhs,
                    pool.f,
                    fields.Ex,
                    fields.Ey,
                    fields.Ez,
                    fields.By,
                    fields.Bz,
                    pool.block_coords,
                    pool.neighbors,
                    pool.f_bc_left,
                    pool.f_bc_right,
                    basis,
                    grid;
                    ndrange = ($P, $P, $P, $P * n_active)
                )
                return nothing
            end

            """
                vlasov_dg_stage_update!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active)

            Execute the fused 4D DG-GLL stage update directly into `dest`:
            dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src).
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
                    fields.By,
                    fields.Bz,
                    pool.block_coords,
                    pool.neighbors,
                    pool.f_bc_left,
                    pool.f_bc_right,
                    basis,
                    grid;
                    ndrange = ($P, $P, $P, $P * n_active)
                )
                return nothing
            end
        end
    )
end

# Supported node counts. P = 4 is the historical default and remains the
# production path; the others enable degree-parametric verification.
@_vlasov_1d_kernels 2
@_vlasov_1d_kernels 3
@_vlasov_1d_kernels 4
@_vlasov_1d_kernels 5

# Backward-compatible names for the four-node kernels
const vlasov_dg_rhs_kernel! = vlasov_dg_rhs_kernel_4
const vlasov_dg_stage_update_kernel! = vlasov_dg_stage_update_kernel_4

end # module KernelsVlasov

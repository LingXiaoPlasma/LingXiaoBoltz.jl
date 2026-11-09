module KernelsVlasovCPU

# ==============================================================================
# Native CPU paths for the 1D3V, 2D3V and 3D3V fused Vlasov stage updates, moment
# reductions and (1D3V, 3D3V) positivity limiters (Phase 14, M70 / M70b / M70c).
#
# The KernelAbstractions kernels are written for GPUs: one work-item per node, a
# `@localmem` tile and `@synchronize` barriers.  On the CPU backend that pattern
# costs ~25 ns per degree of freedom.  This file evaluates the same discrete
# operator as an element loop: threads over blocks, a plain loop over the nodes
# of one block, sum factorisation reading `f_src` directly (a block's P⁵ values
# are contiguous and stay in cache).
#
# The arithmetic is the KA kernel's, term for term and in the same order, so the
# result is bitwise identical (checked by test/test_cpu_kernels.jl).  It is used
# when the arrays are plain `Array`s; device arrays keep the KA kernel.
# ==============================================================================

using StaticArrays
using ..BasisGLL: GLLBasis, gll_basis
using ..Grids: PhaseGrid1D3V
using ..Grids2D: PhaseGrid2D3V
using ..Grids3D: PhaseGrid3D3V

export cpu_stage_update_1d!, cpu_moments_1d!, cpu_limiter_1d!,
    cpu_stage_update_2d!, cpu_moments_2d!, cpu_stage_update_3d!, cpu_moments_3d!,
    cpu_limiter_3d!

# Host arrays use these element loops (same arithmetic as the KernelAbstractions kernels,
# several times faster on the CPU); device arrays use the KernelAbstractions kernels.
# `VLASOVDG_KA_CPU=1` at load time, or `_FORCE_KA_CPU[] = true`, forces the KA kernels on
# the host, e.g. to compare.
const _FORCE_KA_CPU = Ref(false)
function __init__()
    _FORCE_KA_CPU[] = get(ENV, "VLASOVDG_KA_CPU", "0") == "1"
    return nothing
end
@inline _use_native_cpu(arrays...) = !_FORCE_KA_CPU[] && all(a -> a isa Array, arrays)


@inline upwind_flux(a::FT, fm::FT, fp::FT) where {FT} = ifelse(a > zero(FT), a * fm, a * fp)

"""
    cpu_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz,
                         block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left,
                         f_bc_y_right, basis, grid, n_active)

`dest = c_base * f_base + c_src * f_src + c_dt * L(f_src)` for the first `n_active` blocks,
threaded over blocks.  Same operator and same rounding as `vlasov_dg_stage_update_2d!`'s
KernelAbstractions kernel.
"""
function cpu_stage_update_2d!(
        dest::Array{FT, 6}, f_src::Array{FT, 6}, f_base::Array{FT, 6},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT}, n_active::Int
    ) where {P, FT}
    Threads.@threads :static for b in 1:n_active
        _stage_block_2d!(
            dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz,
            block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
            basis, grid, b, Val(P)
        )
    end
    return nothing
end

# Rows of the contiguous velocity index β, as `SVector{P}` values.  Each lane sees exactly
# the KA kernel's operations in its order (volume sum from zero in ascending m, scale,
# face term, combine), so the result is bitwise identical, but a row is one vector
# operation.  The row loaders are closures over loop indices only (never over a
# variable that is reassigned), so nothing is boxed.
@inline _row(f, γ, δ, ax, ay, b, ::Val{P}) where {P} = SVector{P}(ntuple(β -> @inbounds(f[β, γ, δ, ax, ay, b]), Val(P)))
@inline _row5(a, γ, δ, k, b, ::Val{P}) where {P} = SVector{P}(ntuple(β -> @inbounds(a[β, γ, δ, k, b]), Val(P)))
@inline _upwind(a::SVector, fm, fp) = ifelse.(a .> 0, a .* fm, a .* fp)

@inline function _stage_block_2d!(
        dest, f, f_base, c_base::FT, c_src::FT, c_dt::FT, Ex, Ey, Ez, Bx, By, Bz,
        block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        basis, grid, b, vp::Val{P}
    ) where {FT, P}
    @inbounds begin
        ix = Int(block_coords[1, b]); iy = Int(block_coords[2, b])
        ivx = block_coords[3, b]; ivy = block_coords[4, b]; ivz = block_coords[5, b]
        n_xp = Int(neighbors[1, b]); n_xm = Int(neighbors[2, b])
        n_yp = Int(neighbors[3, b]); n_ym = Int(neighbors[4, b])
        n_vxp = Int(neighbors[5, b]); n_vxm = Int(neighbors[6, b])
        n_vyp = Int(neighbors[7, b]); n_vym = Int(neighbors[8, b])
        n_vzp = Int(neighbors[9, b]); n_vzm = Int(neighbors[10, b])
        ξ = basis.ξ; Dw = basis.D_weak; winv = basis.w_inv
        two = FT(2); half = FT(0.5); z = zero(SVector{P, FT})
        vmin = grid.vmin; dv = grid.dv; qm = grid.qm
        cx = two * grid.dx_inv; cy = two * grid.dy_inv
        cvx = two * grid.dv_inv[1]; cvy = two * grid.dv_inv[2]; cvz = two * grid.dv_inv[3]
        vx = SVector{P}(ntuple(β -> vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half), vp))
        lane1 = SVector{P}(ntuple(β -> β == 1, vp)); laneP = SVector{P}(ntuple(β -> β == P, vp))

        for ay in 1:P, ax in 1:P
            ex = FT(Ex[ax, ay, ix, iy]); ey = FT(Ey[ax, ay, ix, iy]); ez = FT(Ez[ax, ay, ix, iy])
            bx = FT(Bx[ax, ay, ix, iy]); by = FT(By[ax, ay, ix, iy]); bz = FT(Bz[ax, ay, ix, iy])
            for δ in 1:P, γ in 1:P
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{P, FT})
                a_y = qm .* (ey .+ vz * bx .- vx .* bz)
                a_z = qm .* (ez .+ vx .* by .- vy * bx)

                Lx = z; Lvx = z; Lvy = z; Lvz = z
                for m in 1:P
                    Lx = Lx .+ Dw[ax, m] .* _row(f, γ, δ, m, ay, b, vp)
                    Lvx = Lvx .+ Dw[:, m] .* f[m, γ, δ, ax, ay, b]
                    Lvy = Lvy .+ Dw[γ, m] .* _row(f, m, δ, ax, ay, b, vp)
                    Lvz = Lvz .+ Dw[δ, m] .* _row(f, γ, m, ax, ay, b, vp)
                end
                Lx = Lx .* vx; Lvx = Lvx .* a_x; Lvy = Lvy .* a_y; Lvz = Lvz .* a_z
                Ly = z
                for m in 1:P
                    Ly = Ly .+ Dw[ay, m] .* _row(f, γ, δ, ax, m, b, vp)
                end
                Ly = Ly .* vy

                # β faces touch lanes 1 and P only.
                fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, ax, ay, n_vxp]
                fmx = n_vxm == 0 ? zero(FT) : f[P, γ, δ, ax, ay, n_vxm]
                tP = (a_x[P] > 0 ? a_x[P] * f[P, γ, δ, ax, ay, b] : a_x[P] * fpx) * winv[P]
                t1 = (a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, ax, ay, b]) * winv[1]
                Lvx = ifelse.(laneP, Lvx .+ tP, ifelse.(lane1, Lvx .- t1, Lvx))

                own = _row(f, γ, δ, ax, ay, b, vp)
                if γ == P
                    nbr = n_vyp == 0 ? z : _row(f, 1, δ, ax, ay, n_vyp, vp)
                    Lvy = Lvy .+ _upwind(a_y, own, nbr) .* winv[P]
                elseif γ == 1
                    nbr = n_vym == 0 ? z : _row(f, P, δ, ax, ay, n_vym, vp)
                    Lvy = Lvy .- _upwind(a_y, nbr, own) .* winv[1]
                end
                if δ == P
                    nbr = n_vzp == 0 ? z : _row(f, γ, 1, ax, ay, n_vzp, vp)
                    Lvz = Lvz .+ _upwind(a_z, own, nbr) .* winv[P]
                elseif δ == 1
                    nbr = n_vzm == 0 ? z : _row(f, γ, P, ax, ay, n_vzm, vp)
                    Lvz = Lvz .- _upwind(a_z, nbr, own) .* winv[1]
                end
                if ax == P
                    nbr = n_xp == 0 ? _row5(f_bc_x_right, γ, δ, ay, b, vp) : _row(f, γ, δ, 1, ay, n_xp, vp)
                    Lx = Lx .+ _upwind(vx, own, nbr) .* winv[P]
                elseif ax == 1
                    nbr = n_xm == 0 ? _row5(f_bc_x_left, γ, δ, ay, b, vp) : _row(f, γ, δ, P, ay, n_xm, vp)
                    Lx = Lx .- _upwind(vx, nbr, own) .* winv[1]
                end
                vyv = fill(vy, SVector{P, FT})
                if ay == P
                    nbr = n_yp == 0 ? _row5(f_bc_y_right, γ, δ, ax, b, vp) : _row(f, γ, δ, ax, 1, n_yp, vp)
                    Ly = Ly .+ _upwind(vyv, own, nbr) .* winv[P]
                elseif ay == 1
                    nbr = n_ym == 0 ? _row5(f_bc_y_left, γ, δ, ax, b, vp) : _row(f, γ, δ, ax, P, n_ym, vp)
                    Ly = Ly .- _upwind(vyv, nbr, own) .* winv[1]
                end

                val = .-(cx .* Lx .+ cy .* Ly .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = c_base .* _row(f_base, γ, δ, ax, ay, b, vp) .+ c_src .* own .+ c_dt .* val
                for β in 1:P
                    dest[β, γ, δ, ax, ay, b] = res[β]
                end
            end
        end
    end
    return nothing
end

"""
    cpu_moments_2d!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active)

Accumulate the zeroth and first velocity moments of the first `n_active` blocks into
`n`, `nux`, `nuy`, `nuz` (which the caller zeroes).  Per-block sums are formed in parallel
into a reused scratch buffer, then added to the fields serially in block order, so the
result is deterministic and independent of the thread count.
"""
function cpu_moments_2d!(
        n::Array{FTF, 4}, nux::Array{FTF, 4}, nuy::Array{FTF, 4}, nuz::Array{FTF, 4},
        f::Array{FT, 6}, block_coords, basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT},
        vol_factor::FT, n_active::Int
    ) where {FTF, FT, P}
    part = _moment_scratch(FT, 4 * P * P * n_active)
    Threads.@threads :static for b in 1:n_active
        _block_moments_2d!(part, f, block_coords, basis, grid, b, Val(P))
    end
    @inbounds for b in 1:n_active
        ix = Int(block_coords[1, b]); iy = Int(block_coords[2, b])
        o = 4 * P * P * (b - 1)
        for αy in 1:P, αx in 1:P
            k = o + 4 * ((αy - 1) * P + (αx - 1))
            n[αx, αy, ix, iy] += FTF(part[k + 1] * vol_factor)
            nux[αx, αy, ix, iy] += FTF(part[k + 2] * vol_factor)
            nuy[αx, αy, ix, iy] += FTF(part[k + 3] * vol_factor)
            nuz[αx, αy, ix, iy] += FTF(part[k + 4] * vol_factor)
        end
    end
    return nothing
end

@inline function _block_moments_2d!(part, f, block_coords, basis, grid, b, ::Val{P}) where {P}
    FT = eltype(f)
    ξ = basis.ξ; w = basis.w; half = FT(0.5)
    @inbounds begin
        ivx = block_coords[3, b]; ivy = block_coords[4, b]; ivz = block_coords[5, b]
        o = 4 * P * P * (b - 1)
        for αy in 1:P, αx in 1:P
            s0 = zero(FT); s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                m0 = f[β, γ, δ, αx, αy, b] * (w[β] * w[γ] * w[δ])
                s0 += m0; s1x += vx * m0; s1y += vy * m0; s1z += vz * m0
            end
            k = o + 4 * ((αy - 1) * P + (αx - 1))
            part[k + 1] = s0; part[k + 2] = s1x; part[k + 3] = s1y; part[k + 4] = s1z
        end
    end
    return nothing
end

# Per-block partial sums, grown on demand and reused, so steady-state stepping does not
# allocate in proportion to the grid.  One buffer per element type; the lock makes
# concurrent first use from several tasks safe (stepping itself is not reentrant).
const _SCRATCH = IdDict{Type, Vector}()
const _SCRATCH_LOCK = ReentrantLock()
function _moment_scratch(::Type{FT}, len::Int) where {FT}
    return lock(_SCRATCH_LOCK) do
        buf = get!(() -> FT[], _SCRATCH, FT)::Vector{FT}
        length(buf) < len && resize!(buf, len)
        buf
    end
end

# ------------------------------------------------------------------------------
# 3D3V (M70b).  Same structure as 2D: threads over blocks, rows of the contiguous
# velocity index β as `SVector{P}`, each lane doing the KA kernel's operations in its
# order, so the result is bitwise identical to `vlasov_dg_stage_update_3d!`'s kernel.
# ------------------------------------------------------------------------------

@inline _row(f, γ, δ, ax, ay, az, b, ::Val{P}) where {P} =
    SVector{P}(ntuple(β -> @inbounds(f[β, γ, δ, ax, ay, az, b]), Val(P)))

"""
    cpu_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz,
                         block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left,
                         f_bc_y_right, f_bc_z_left, f_bc_z_right, basis, grid, n_active)

3D3V counterpart of [`cpu_stage_update_2d!`](@ref): bitwise the operator of
`vlasov_dg_stage_update_3d!`'s KernelAbstractions kernel, threaded over blocks.
"""
function cpu_stage_update_3d!(
        dest::Array{FT, 7}, f_src::Array{FT, 7}, f_base::Array{FT, 7},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right,
        basis::GLLBasis{P, FT}, grid::PhaseGrid3D3V{FT}, n_active::Int,
        basis_v::GLLBasis{Pv, FT} = (size(f_src, 1) == P ? basis : gll_basis(Val(size(f_src, 1)), FT))
    ) where {P, Pv, FT}
    Threads.@threads :static for b in 1:n_active
        _stage_block_3d!(
            dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz,
            block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
            f_bc_z_left, f_bc_z_right, basis, basis_v, grid, b, Val(P), Val(Pv)
        )
    end
    return nothing
end

@inline function _stage_block_3d!(
        dest, f, f_base, c_base::FT, c_src::FT, c_dt::FT, Ex, Ey, Ez, Bx, By, Bz,
        block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        f_bc_z_left, f_bc_z_right, basis, basis_v, grid, b, vpx::Val{P}, vp::Val{Pv}
    ) where {FT, P, Pv}
    @inbounds begin
        ix = Int(block_coords[1, b]); iy = Int(block_coords[2, b]); iz = Int(block_coords[3, b])
        ivx = block_coords[4, b]; ivy = block_coords[5, b]; ivz = block_coords[6, b]
        n_xp = Int(neighbors[1, b]); n_xm = Int(neighbors[2, b])
        n_yp = Int(neighbors[3, b]); n_ym = Int(neighbors[4, b])
        n_zp = Int(neighbors[5, b]); n_zm = Int(neighbors[6, b])
        n_vxp = Int(neighbors[7, b]); n_vxm = Int(neighbors[8, b])
        n_vyp = Int(neighbors[9, b]); n_vym = Int(neighbors[10, b])
        n_vzp = Int(neighbors[11, b]); n_vzm = Int(neighbors[12, b])
        Dwx = basis.D_weak; winvx = basis.w_inv
        ξ = basis_v.ξ; Dwv = basis_v.D_weak; winvv = basis_v.w_inv
        two = FT(2); half = FT(0.5); z = zero(SVector{Pv, FT})
        vmin = grid.vmin; dv = grid.dv; qm = grid.qm
        cx = two * grid.dx_inv; cy = two * grid.dy_inv; cz = two * grid.dz_inv
        cvx = two * grid.dv_inv[1]; cvy = two * grid.dv_inv[2]; cvz = two * grid.dv_inv[3]
        vx = SVector{Pv}(ntuple(β -> vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half), vp))
        lane1 = SVector{Pv}(ntuple(β -> β == 1, vp)); laneP = SVector{Pv}(ntuple(β -> β == Pv, vp))

        for az in 1:P, ay in 1:P, ax in 1:P
            ex = FT(Ex[ax, ay, az, ix, iy, iz]); ey = FT(Ey[ax, ay, az, ix, iy, iz]); ez = FT(Ez[ax, ay, az, ix, iy, iz])
            bx = FT(Bx[ax, ay, az, ix, iy, iz]); by = FT(By[ax, ay, az, ix, iy, iz]); bz = FT(Bz[ax, ay, az, ix, iy, iz])
            for δ in 1:Pv, γ in 1:Pv
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{Pv, FT})
                a_y = qm .* (ey .+ vz * bx .- vx .* bz)
                a_z = qm .* (ez .+ vx .* by .- vy * bx)

                Lx = z; Lvx = z; Lvy = z; Lvz = z
                for m in 1:P
                    Lx = Lx .+ Dwx[ax, m] .* _row(f, γ, δ, m, ay, az, b, vp)
                end
                for m in 1:Pv
                    Lvx = Lvx .+ Dwv[:, m] .* f[m, γ, δ, ax, ay, az, b]
                    Lvy = Lvy .+ Dwv[γ, m] .* _row(f, m, δ, ax, ay, az, b, vp)
                    Lvz = Lvz .+ Dwv[δ, m] .* _row(f, γ, m, ax, ay, az, b, vp)
                end
                Lx = Lx .* vx; Lvx = Lvx .* a_x; Lvy = Lvy .* a_y; Lvz = Lvz .* a_z
                Ly = z
                for m in 1:P
                    Ly = Ly .+ Dwx[ay, m] .* _row(f, γ, δ, ax, m, az, b, vp)
                end
                Ly = Ly .* vy
                Lz = z
                for m in 1:P
                    Lz = Lz .+ Dwx[az, m] .* _row(f, γ, δ, ax, ay, m, b, vp)
                end
                Lz = Lz .* vz

                # β faces touch lanes 1 and Pv only.
                fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, ax, ay, az, n_vxp]
                fmx = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, ax, ay, az, n_vxm]
                tP = (a_x[Pv] > 0 ? a_x[Pv] * f[Pv, γ, δ, ax, ay, az, b] : a_x[Pv] * fpx) * winvv[Pv]
                t1 = (a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, ax, ay, az, b]) * winvv[1]
                Lvx = ifelse.(laneP, Lvx .+ tP, ifelse.(lane1, Lvx .- t1, Lvx))

                own = _row(f, γ, δ, ax, ay, az, b, vp)
                if γ == Pv
                    nbr = n_vyp == 0 ? z : _row(f, 1, δ, ax, ay, az, n_vyp, vp)
                    Lvy = Lvy .+ _upwind(a_y, own, nbr) .* winvv[Pv]
                elseif γ == 1
                    nbr = n_vym == 0 ? z : _row(f, Pv, δ, ax, ay, az, n_vym, vp)
                    Lvy = Lvy .- _upwind(a_y, nbr, own) .* winvv[1]
                end
                if δ == Pv
                    nbr = n_vzp == 0 ? z : _row(f, γ, 1, ax, ay, az, n_vzp, vp)
                    Lvz = Lvz .+ _upwind(a_z, own, nbr) .* winvv[Pv]
                elseif δ == 1
                    nbr = n_vzm == 0 ? z : _row(f, γ, Pv, ax, ay, az, n_vzm, vp)
                    Lvz = Lvz .- _upwind(a_z, nbr, own) .* winvv[1]
                end
                if ax == P
                    nbr = n_xp > 0 ? _row(f, γ, δ, 1, ay, az, n_xp, vp) :
                        (n_xp < 0 ? _row(f_bc_x_right, γ, δ, ay, az, -n_xp, vp) : z)
                    Lx = Lx .+ _upwind(vx, own, nbr) .* winvx[P]
                elseif ax == 1
                    nbr = n_xm > 0 ? _row(f, γ, δ, P, ay, az, n_xm, vp) :
                        (n_xm < 0 ? _row(f_bc_x_left, γ, δ, ay, az, -n_xm, vp) : z)
                    Lx = Lx .- _upwind(vx, nbr, own) .* winvx[1]
                end
                vyv = fill(vy, SVector{Pv, FT})
                if ay == P
                    nbr = n_yp > 0 ? _row(f, γ, δ, ax, 1, az, n_yp, vp) :
                        (n_yp < 0 ? _row(f_bc_y_right, γ, δ, ax, az, -n_yp, vp) : z)
                    Ly = Ly .+ _upwind(vyv, own, nbr) .* winvx[P]
                elseif ay == 1
                    nbr = n_ym > 0 ? _row(f, γ, δ, ax, P, az, n_ym, vp) :
                        (n_ym < 0 ? _row(f_bc_y_left, γ, δ, ax, az, -n_ym, vp) : z)
                    Ly = Ly .- _upwind(vyv, nbr, own) .* winvx[1]
                end
                vzv = fill(vz, SVector{Pv, FT})
                if az == P
                    nbr = n_zp > 0 ? _row(f, γ, δ, ax, ay, 1, n_zp, vp) :
                        (n_zp < 0 ? _row(f_bc_z_right, γ, δ, ax, ay, -n_zp, vp) : z)
                    Lz = Lz .+ _upwind(vzv, own, nbr) .* winvx[P]
                elseif az == 1
                    nbr = n_zm > 0 ? _row(f, γ, δ, ax, ay, P, n_zm, vp) :
                        (n_zm < 0 ? _row(f_bc_z_left, γ, δ, ax, ay, -n_zm, vp) : z)
                    Lz = Lz .- _upwind(vzv, nbr, own) .* winvx[1]
                end

                val = .-(cx .* Lx .+ cy .* Ly .+ cz .* Lz .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = c_base .* _row(f_base, γ, δ, ax, ay, az, b, vp) .+ c_src .* own .+ c_dt .* val
                for β in 1:Pv
                    dest[β, γ, δ, ax, ay, az, b] = res[β]
                end
            end
        end
    end
    return nothing
end

"""
    cpu_moments_3d!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active)

3D3V counterpart of [`cpu_moments_2d!`](@ref): per-block sums in parallel, accumulated in
block order, so deterministic and independent of the thread count.
"""
function cpu_moments_3d!(
        n::Array{FTF, 6}, nux::Array{FTF, 6}, nuy::Array{FTF, 6}, nuz::Array{FTF, 6},
        f::Array{FT, 7}, block_coords, basis::GLLBasis{P, FT}, grid::PhaseGrid3D3V{FT},
        vol_factor::FT, n_active::Int,
        basis_v::GLLBasis{Pv, FT} = (size(f, 1) == P ? basis : gll_basis(Val(size(f, 1)), FT))
    ) where {FTF, FT, P, Pv}
    nsp = P * P * P
    part = _moment_scratch(FT, 4 * nsp * n_active)
    Threads.@threads :static for b in 1:n_active
        _block_moments_3d!(part, f, block_coords, basis_v, grid, b, Val(P), Val(Pv))
    end
    @inbounds for b in 1:n_active
        ix = Int(block_coords[1, b]); iy = Int(block_coords[2, b]); iz = Int(block_coords[3, b])
        o = 4 * nsp * (b - 1)
        for az in 1:P, ay in 1:P, ax in 1:P
            k = o + 4 * (((az - 1) * P + (ay - 1)) * P + (ax - 1))
            n[ax, ay, az, ix, iy, iz] += FTF(part[k + 1] * vol_factor)
            nux[ax, ay, az, ix, iy, iz] += FTF(part[k + 2] * vol_factor)
            nuy[ax, ay, az, ix, iy, iz] += FTF(part[k + 3] * vol_factor)
            nuz[ax, ay, az, ix, iy, iz] += FTF(part[k + 4] * vol_factor)
        end
    end
    return nothing
end

@inline function _block_moments_3d!(part, f, block_coords, basis_v, grid, b, ::Val{P}, ::Val{Pv}) where {P, Pv}
    FT = eltype(f)
    ξ = basis_v.ξ; w = basis_v.w; half = FT(0.5)
    @inbounds begin
        ivx = block_coords[4, b]; ivy = block_coords[5, b]; ivz = block_coords[6, b]
        o = 4 * P * P * P * (b - 1)
        for az in 1:P, ay in 1:P, ax in 1:P
            s0 = zero(FT); s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                m0 = f[β, γ, δ, ax, ay, az, b] * (w[β] * w[γ] * w[δ])
                s0 += m0; s1x += vx * m0; s1y += vy * m0; s1z += vz * m0
            end
            k = o + 4 * (((az - 1) * P + (ay - 1)) * P + (ax - 1))
            part[k + 1] = s0; part[k + 2] = s1x; part[k + 3] = s1y; part[k + 4] = s1z
        end
    end
    return nothing
end

"""
    cpu_limiter_3d!(f, basis, n_active, eps_tiny)

Zhang–Shu positivity limiter for 3D3V blocks, threaded over blocks.  Reproduces the
KernelAbstractions kernel exactly: the weighted sum and the minimum are first reduced
over (y, z) per (β, γ, δ, x) node, then over those P⁴ partials in the kernel's order,
so θ, f̄ and the limited values are bitwise identical.
"""
function cpu_limiter_3d!(
        f::Array{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT,
        basis_v::GLLBasis{Pv, FT} = (size(f, 1) == P ? basis : gll_basis(Val(size(f, 1)), FT))
    ) where {FT, P, Pv}
    Threads.@threads :static for b in 1:n_active
        _limit_block_3d!(f, basis, basis_v, b, eps_tiny, Val(P), Val(Pv))
    end
    return nothing
end

@inline function _limit_block_3d!(f, basis, basis_v, b, eps_tiny::FT, ::Val{P}, ::Val{Pv}) where {FT, P, Pv}
    w = basis.w
    wv = basis_v.w
    @inbounds begin
        # Partials per (β, γ, δ, x) node, reduced over (y, z) as the kernel's threads do.
        sum_total = zero(FT)
        f_min = f[1, 1, 1, 1, 1, 1, b]
        for a in 1:P, d in 1:Pv, c in 1:Pv, r in 1:Pv        # same order as the kernel's final loop
            w_vel = wv[r] * wv[c] * wv[d]
            s_yz = zero(FT)
            m_yz = f[r, c, d, a, 1, 1, b]
            for az in 1:P, ay in 1:P
                val = f[r, c, d, a, ay, az, b]
                s_yz += val * (w_vel * w[a] * w[ay] * w[az])
                m_yz = min(m_yz, val)
            end
            sum_total += s_yz
            f_min = min(f_min, m_yz)
        end
        f_bar = sum_total * FT(1 / 2^6)
        theta = one(FT)
        if f_min < zero(FT) && f_bar > zero(FT)
            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
        elseif f_bar <= zero(FT)
            theta = zero(FT)
        end
        # Always rewrite, as the kernel does: with θ = 1, (val - f̄) + f̄ need not equal val.
        for i in CartesianIndices((Pv, Pv, Pv, P, P, P))
            val = f[i, b]
            f[i, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 1D3V (M70c).  Same structure: threads over blocks, rows of β as `SVector{P}`, each
# lane doing the KA kernel's operations in its order (bitwise identical).  In 1D the
# magnetic field has a constant `grid.Bx` and evolved `By`, `Bz`.
# ------------------------------------------------------------------------------

@inline _row(f, γ, δ, α, b, ::Val{P}) where {P} = SVector{P}(ntuple(β -> @inbounds(f[β, γ, δ, α, b]), Val(P)))

"""
    cpu_stage_update_1d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, By, Bz,
                         block_coords, neighbors, f_bc_left, f_bc_right, basis, grid, n_active)

1D3V counterpart of [`cpu_stage_update_2d!`](@ref): bitwise the operator of
`vlasov_dg_stage_update!`'s KernelAbstractions kernel, threaded over blocks.
"""
function cpu_stage_update_1d!(
        dest::Array{FT, 5}, f_src::Array{FT, 5}, f_base::Array{FT, 5},
        c_base::FT, c_src::FT, c_dt::FT, Ex, Ey, Ez, By, Bz, block_coords, neighbors,
        f_bc_left, f_bc_right, basis::GLLBasis{P, FT}, grid::PhaseGrid1D3V{FT}, n_active::Int
    ) where {P, FT}
    Threads.@threads :static for b in 1:n_active
        _stage_block_1d!(
            dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, By, Bz,
            block_coords, neighbors, f_bc_left, f_bc_right, basis, grid, b, Val(P)
        )
    end
    return nothing
end

@inline function _stage_block_1d!(
        dest, f, f_base, c_base::FT, c_src::FT, c_dt::FT, Ex, Ey, Ez, By, Bz,
        block_coords, neighbors, f_bc_left, f_bc_right, basis, grid, b, vp::Val{P}
    ) where {FT, P}
    @inbounds begin
        ix = Int(block_coords[1, b])
        ivx = block_coords[2, b]; ivy = block_coords[3, b]; ivz = block_coords[4, b]
        n_xp = Int(neighbors[1, b]); n_xm = Int(neighbors[2, b])
        n_vxp = Int(neighbors[3, b]); n_vxm = Int(neighbors[4, b])
        n_vyp = Int(neighbors[5, b]); n_vym = Int(neighbors[6, b])
        n_vzp = Int(neighbors[7, b]); n_vzm = Int(neighbors[8, b])
        ξ = basis.ξ; Dw = basis.D_weak; winv = basis.w_inv
        two = FT(2); half = FT(0.5); z = zero(SVector{P, FT})
        vmin = grid.vmin; dv = grid.dv; qm = grid.qm; bx = grid.Bx
        cx = two * grid.dx_inv
        cvx = two * grid.dv_inv[1]; cvy = two * grid.dv_inv[2]; cvz = two * grid.dv_inv[3]
        vx = SVector{P}(ntuple(β -> vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half), vp))
        lane1 = SVector{P}(ntuple(β -> β == 1, vp)); laneP = SVector{P}(ntuple(β -> β == P, vp))

        for α in 1:P
            ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
            by = FT(By[α, ix]); bz = FT(Bz[α, ix])
            for δ in 1:P, γ in 1:P
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{P, FT})
                a_y = qm .* (ey .+ vz * bx .- vx .* bz)
                a_z = qm .* (ez .+ vx .* by .- vy * bx)

                Lx = z; Lvx = z; Lvy = z; Lvz = z
                for m in 1:P
                    Lx = Lx .+ Dw[α, m] .* _row(f, γ, δ, m, b, vp)
                    Lvx = Lvx .+ Dw[:, m] .* f[m, γ, δ, α, b]
                    Lvy = Lvy .+ Dw[γ, m] .* _row(f, m, δ, α, b, vp)
                    Lvz = Lvz .+ Dw[δ, m] .* _row(f, γ, m, α, b, vp)
                end
                Lx = Lx .* vx; Lvx = Lvx .* a_x; Lvy = Lvy .* a_y; Lvz = Lvz .* a_z

                fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, α, n_vxp]
                fmx = n_vxm == 0 ? zero(FT) : f[P, γ, δ, α, n_vxm]
                tP = (a_x[P] > 0 ? a_x[P] * f[P, γ, δ, α, b] : a_x[P] * fpx) * winv[P]
                t1 = (a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, α, b]) * winv[1]
                Lvx = ifelse.(laneP, Lvx .+ tP, ifelse.(lane1, Lvx .- t1, Lvx))

                own = _row(f, γ, δ, α, b, vp)
                if γ == P
                    nbr = n_vyp == 0 ? z : _row(f, 1, δ, α, n_vyp, vp)
                    Lvy = Lvy .+ _upwind(a_y, own, nbr) .* winv[P]
                elseif γ == 1
                    nbr = n_vym == 0 ? z : _row(f, P, δ, α, n_vym, vp)
                    Lvy = Lvy .- _upwind(a_y, nbr, own) .* winv[1]
                end
                if δ == P
                    nbr = n_vzp == 0 ? z : _row(f, γ, 1, α, n_vzp, vp)
                    Lvz = Lvz .+ _upwind(a_z, own, nbr) .* winv[P]
                elseif δ == 1
                    nbr = n_vzm == 0 ? z : _row(f, γ, P, α, n_vzm, vp)
                    Lvz = Lvz .- _upwind(a_z, nbr, own) .* winv[1]
                end
                if α == P
                    nbr = n_xp == 0 ? _row(f_bc_right, γ, δ, b, vp) : _row(f, γ, δ, 1, n_xp, vp)
                    Lx = Lx .+ _upwind(vx, own, nbr) .* winv[P]
                elseif α == 1
                    nbr = n_xm == 0 ? _row(f_bc_left, γ, δ, b, vp) : _row(f, γ, δ, P, n_xm, vp)
                    Lx = Lx .- _upwind(vx, nbr, own) .* winv[1]
                end

                val = .-(cx .* Lx .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = c_base .* _row(f_base, γ, δ, α, b, vp) .+ c_src .* own .+ c_dt .* val
                for β in 1:P
                    dest[β, γ, δ, α, b] = res[β]
                end
            end
        end
    end
    return nothing
end

@inline _row(a, γ, δ, b, ::Val{P}) where {P} = SVector{P}(ntuple(β -> @inbounds(a[β, γ, δ, b]), Val(P)))

"""
    cpu_moments_1d!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active)

1D3V counterpart of [`cpu_moments_2d!`](@ref): deterministic and thread-count independent.
"""
function cpu_moments_1d!(
        n::AbstractArray{FTF, 2}, nux::AbstractArray{FTF, 2}, nuy::AbstractArray{FTF, 2}, nuz::AbstractArray{FTF, 2},
        f::Array{FT, 5}, block_coords, basis::GLLBasis{P, FT}, grid::PhaseGrid1D3V{FT},
        vol_factor::FT, n_active::Int
    ) where {FTF, FT, P}
    part = _moment_scratch(FT, 4 * P * n_active)
    Threads.@threads :static for b in 1:n_active
        _block_moments_1d!(part, f, block_coords, basis, grid, b, Val(P))
    end
    @inbounds for b in 1:n_active
        ix = Int(block_coords[1, b])
        o = 4 * P * (b - 1)
        for α in 1:P
            k = o + 4 * (α - 1)
            n[α, ix] += FTF(part[k + 1] * vol_factor)
            nux[α, ix] += FTF(part[k + 2] * vol_factor)
            nuy[α, ix] += FTF(part[k + 3] * vol_factor)
            nuz[α, ix] += FTF(part[k + 4] * vol_factor)
        end
    end
    return nothing
end

@inline function _block_moments_1d!(part, f, block_coords, basis, grid, b, ::Val{P}) where {P}
    FT = eltype(f)
    ξ = basis.ξ; w = basis.w; half = FT(0.5)
    @inbounds begin
        ivx = block_coords[2, b]; ivy = block_coords[3, b]; ivz = block_coords[4, b]
        o = 4 * P * (b - 1)
        for α in 1:P
            s0 = zero(FT); s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                m0 = f[β, γ, δ, α, b] * (w[β] * w[γ] * w[δ])
                s0 += m0; s1x += vx * m0; s1y += vy * m0; s1z += vz * m0
            end
            k = o + 4 * (α - 1)
            part[k + 1] = s0; part[k + 2] = s1x; part[k + 3] = s1y; part[k + 4] = s1z
        end
    end
    return nothing
end

"""
    cpu_limiter_1d!(f, basis, n_active, eps_tiny)

Zhang–Shu positivity limiter for 1D3V blocks, threaded over blocks.  The KA kernel's
single thread reduces the P⁴ weighted values in `(α, δ, γ, β)` order; this does the same,
so the result is bitwise identical.
"""
function cpu_limiter_1d!(f::Array{FT, 5}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT) where {FT, P}
    Threads.@threads :static for b in 1:n_active
        _limit_block_1d!(f, basis, b, eps_tiny, Val(P))
    end
    return nothing
end

@inline function _limit_block_1d!(f, basis, b, eps_tiny::FT, ::Val{P}) where {FT, P}
    w = basis.w
    @inbounds begin
        sum_w = zero(FT)
        f_min = f[1, 1, 1, 1, b]
        for a in 1:P, d in 1:P, c in 1:P, r in 1:P
            v = f[r, c, d, a, b]
            sum_w += v * (w[r] * w[c] * w[d] * w[a])
            f_min = min(f_min, v)
        end
        f_bar = sum_w * FT(1 / 2^4)
        theta = one(FT)
        if f_min < zero(FT) && f_bar > zero(FT)
            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
        elseif f_bar <= zero(FT)
            theta = zero(FT)
        end
        for i in CartesianIndices(ntuple(_ -> P, Val(4)))
            val = f[i, b]
            f[i, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

end # module KernelsVlasovCPU

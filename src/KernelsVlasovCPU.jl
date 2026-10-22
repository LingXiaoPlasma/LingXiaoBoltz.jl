module KernelsVlasovCPU

# ==============================================================================
# Native CPU path for the 2D3V fused Vlasov stage update (Phase 14, M70).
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
using ..BasisGLL: GLLBasis
using ..Grids2D: PhaseGrid2D3V

export cpu_stage_update_2d!, cpu_moments_2d!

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

end # module KernelsVlasovCPU

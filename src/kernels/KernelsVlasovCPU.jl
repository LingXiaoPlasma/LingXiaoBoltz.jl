module KernelsVlasovCPU

# ==============================================================================
# Native CPU paths for the 1D3V, 2D3V and 3D3V fused Vlasov stage updates, moment
# reductions and (1D3V, 3D3V) positivity limiters.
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
using ..TimerUtils: @_cpu_batch, @_fma
using ..BasisGLL: GLLBasis, gll_basis
using ..Grids: PhaseGrid1D3V
using ..Grids: PhaseGrid2D3V
using ..Grids: PhaseGrid3D3V

export cpu_stage_update_1d!, cpu_moments_1d!, cpu_limiter_1d!,
    cpu_stage_update_2d!, cpu_moments_2d!, cpu_limiter_2d!,
    cpu_stage_update_3d!, cpu_moments_3d!, cpu_limiter_3d!

@noinline _throw_unsupported_pv(pv::Int) = throw(ArgumentError("Unsupported velocity polynomial node count Pv = $pv (expected 2..5)"))

# Host arrays use these element loops (same arithmetic as the KernelAbstractions kernels,
# several times faster on the CPU); device arrays use the KernelAbstractions kernels.
# `LINGXIAODG_KA_CPU=1` at load time, or `_FORCE_KA_CPU[] = true`, forces the KA kernels on
# the host, e.g. to compare.
const _FORCE_KA_CPU = Ref(false)
function __init__()
    _FORCE_KA_CPU[] = get(ENV, "LINGXIAODG_KA_CPU", "0") == "1"
    return nothing
end
@inline _is_host_arrays() = true
@inline _is_host_arrays(a) = a isa Array
@inline _is_host_arrays(a, b) = (a isa Array) & (b isa Array)
@inline _is_host_arrays(a, b, c) = (a isa Array) & (b isa Array) & (c isa Array)
@inline _is_host_arrays(a, b, c, d...) = (a isa Array) & (b isa Array) & (c isa Array) & _is_host_arrays(d...)
@inline _use_native_cpu(arrays...) = _is_host_arrays(arrays...) && !_FORCE_KA_CPU[]

# Dispatch a device/KA helper: statically on real device arrays (zero overhead),
# and via `Base.invokelatest` when `_FORCE_KA_CPU[] = true` on host `Array`s so
# CPU precompilation and JET analysis do not pull KA GPU kernels into the host pkgimage.
@inline function _dispatch_device_or_ka_cpu(f::F, arrays::Tuple, args...) where {F}
    if _is_host_arrays(arrays...)
        return Base.invokelatest(f, args...)
    end
    return f(args...)
end


@inline upwind_flux(a::FT, fm::FT, fp::FT) where {FT} = ifelse(a > zero(FT), a * fm, a * fp)

"""
    cpu_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz,
                         block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left,
                         f_bc_y_right, basis, grid, n_active)

`dest = c_base * f_base + c_src * f_src + c_dt * L(f_src)` for the first `n_active` blocks,
threaded over blocks.  Same operator and same rounding as `vlasov_dg_stage_update_2d!`'s
KernelAbstractions kernel.
"""
@noinline function cpu_stage_update_2d!(
        dest::Array{FT, 6}, f_src::Array{FT, 6}, f_base::Array{FT, 6},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT}, n_active::Int,
        basis_v::GLLBasis{Pv, FT}, cell_type = nothing
    ) where {P, Pv, FT}
    vp = Val(P)
    vpv = Val(Pv)
    @_cpu_batch for b in 1:n_active
        _stage_block_2d!(
            dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz,
            block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
            basis, basis_v, grid, b, vp, vpv, cell_type
        )
    end
    return nothing
end

@noinline function cpu_stage_update_2d!(
        dest::Array{FT, 6}, f_src::Array{FT, 6}, f_base::Array{FT, 6},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT}, n_active::Int,
        cell_type = nothing
    ) where {P, FT}
    pv = size(f_src, 1)
    if pv == P
        return cpu_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, basis, grid, n_active, basis, cell_type)
    elseif pv == 2
        return cpu_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, basis, grid, n_active, gll_basis(Val(2), FT), cell_type)
    elseif pv == 3
        return cpu_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, basis, grid, n_active, gll_basis(Val(3), FT), cell_type)
    elseif pv == 4
        return cpu_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, basis, grid, n_active, gll_basis(Val(4), FT), cell_type)
    elseif pv == 5
        return cpu_stage_update_2d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, basis, grid, n_active, gll_basis(Val(5), FT), cell_type)
    end
    return _throw_unsupported_pv(pv)
end

# Rows of the contiguous velocity index β, as `SVector{Pv}` values.  Each lane sees exactly
# the KA kernel's operations in its order (volume sum from zero in ascending m, scale,
# face term, combine), so the result is bitwise identical, but a row is one vector
# operation.  The row loaders are closures over loop indices only (never over a
# variable that is reassigned), so nothing is boxed.
@inline _row(f, γ, δ, ax, ay, b, ::Val{P}) where {P} = SVector{P}(ntuple(β -> @inbounds(f[β, γ, δ, ax, ay, b]), Val(P)))
@inline _row5(a, γ, δ, k, b, ::Val{P}) where {P} = SVector{P}(ntuple(β -> @inbounds(a[β, γ, δ, k, b]), Val(P)))
@inline _upwind(a::SVector, fm, fp) = ifelse.(a .> 0, a .* fm, a .* fp)

@_fma @inline function _stage_block_2d!(
        dest, f, f_base, c_base::FT, c_src::FT, c_dt::FT, Ex, Ey, Ez, Bx, By, Bz,
        block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        basis, basis_v, grid, b, vpx::Val{P}, vp::Val{Pv}, cell_type = nothing
    ) where {FT, P, Pv}
    @inbounds begin
        ix = Int(block_coords[1, b]); iy = Int(block_coords[2, b])
        ivx = block_coords[3, b]; ivy = block_coords[4, b]; ivz = block_coords[5, b]
        n_xp = Int(neighbors[1, b]); n_xm = Int(neighbors[2, b])
        n_yp = Int(neighbors[3, b]); n_ym = Int(neighbors[4, b])
        n_vxp = Int(neighbors[5, b]); n_vxm = Int(neighbors[6, b])
        n_vyp = Int(neighbors[7, b]); n_vym = Int(neighbors[8, b])
        n_vzp = Int(neighbors[9, b]); n_vzm = Int(neighbors[10, b])
        is_cut = cell_type !== nothing && cell_type[ix, iy] == Int8(1)
        Dwx = basis.D_weak; winvx = basis.w_inv
        ξ = basis_v.ξ; Dwv = basis_v.D_weak; winvv = basis_v.w_inv
        two = FT(2); half = FT(0.5); z = zero(SVector{Pv, FT})
        vmin = grid.vmin; dv = grid.dv; qm = grid.qm
        cx = two * grid.dx_inv; cy = two * grid.dy_inv
        cvx = two * grid.dv_inv[1]; cvy = two * grid.dv_inv[2]; cvz = two * grid.dv_inv[3]
        vx = SVector{Pv}(ntuple(β -> vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half), vp))
        vy_v = SVector{Pv}(ntuple(γ -> vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half), vp))
        vz_v = SVector{Pv}(ntuple(δ -> vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half), vp))
        lane1 = SVector{Pv}(ntuple(β -> β == 1, vp)); laneP = SVector{Pv}(ntuple(β -> β == Pv, vp))

        for ay in 1:P, ax in 1:P
            ex = FT(Ex[ax, ay, ix, iy]); ey = FT(Ey[ax, ay, ix, iy]); ez = FT(Ez[ax, ay, ix, iy])
            bx = FT(Bx[ax, ay, ix, iy]); by = FT(By[ax, ay, ix, iy]); bz = FT(Bz[ax, ay, ix, iy])
            for δ in 1:Pv, γ in 1:Pv
                vy = vy_v[γ]
                vz = vz_v[δ]
                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{Pv, FT})
                ey_vzbx = ey + vz * bx
                a_y = qm .* (ey_vzbx .- vx .* bz)
                vyv = fill(vy, SVector{Pv, FT})
                a_z = qm .* (ez .+ vx .* by .- vyv .* bx)

                Lvx = z; Lvy = z; Lvz = z
                for m in 1:Pv
                    Lvx = Lvx .+ Dwv[:, m] .* f[m, γ, δ, ax, ay, b]
                    Lvy = Lvy .+ Dwv[γ, m] .* _row(f, m, δ, ax, ay, b, vp)
                    Lvz = Lvz .+ Dwv[δ, m] .* _row(f, γ, m, ax, ay, b, vp)
                end
                Lvx = Lvx .* a_x; Lvy = Lvy .* a_y; Lvz = Lvz .* a_z

                # β faces touch lanes 1 and Pv only.
                fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, ax, ay, n_vxp]
                fmx = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, ax, ay, n_vxm]
                tP = a_x[Pv] > 0 ? a_x[Pv] * f[Pv, γ, δ, ax, ay, b] : a_x[Pv] * fpx
                t1 = a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, ax, ay, b]
                Lvx = ifelse.(laneP, Lvx .+ tP .* winvv[Pv], ifelse.(lane1, Lvx .- t1 .* winvv[1], Lvx))

                own = _row(f, γ, δ, ax, ay, b, vp)
                if γ == Pv
                    nbr = n_vyp == 0 ? z : _row(f, 1, δ, ax, ay, n_vyp, vp)
                    Lvy = Lvy .+ _upwind(a_y, own, nbr) .* winvv[Pv]
                elseif γ == 1
                    nbr = n_vym == 0 ? z : _row(f, Pv, δ, ax, ay, n_vym, vp)
                    Lvy = Lvy .- _upwind(a_y, nbr, own) .* winvv[1]
                end
                if δ == Pv
                    nbr = n_vzp == 0 ? z : _row(f, γ, 1, ax, ay, n_vzp, vp)
                    Lvz = Lvz .+ _upwind(a_z, own, nbr) .* winvv[Pv]
                elseif δ == 1
                    nbr = n_vzm == 0 ? z : _row(f, γ, Pv, ax, ay, n_vzm, vp)
                    Lvz = Lvz .- _upwind(a_z, nbr, own) .* winvv[1]
                end

                if is_cut
                    # Conservative GLL sub-cell upwind FV on obstacle cut elements:
                    # telescopes to exact element-boundary fluxes while eliminating
                    # high-order Gibbs ringing across the immersed r = R discontinuity.
                    fl_x = ax == 1 ? (n_xm > 0 ? _row(f, γ, δ, P, ay, n_xm, vp) : (n_xm < 0 ? _row5(f_bc_x_left, γ, δ, ay, -n_xm, vp) : z)) : _row(f, γ, δ, ax - 1, ay, b, vp)
                    fr_x = ax == P ? (n_xp > 0 ? _row(f, γ, δ, 1, ay, n_xp, vp) : (n_xp < 0 ? _row5(f_bc_x_right, γ, δ, ay, -n_xp, vp) : z)) : _row(f, γ, δ, ax + 1, ay, b, vp)
                    Lx = (_upwind(vx, own, fr_x) .- _upwind(vx, fl_x, own)) .* winvx[ax]

                    fl_y = ay == 1 ? (n_ym > 0 ? _row(f, γ, δ, ax, P, n_ym, vp) : (n_ym < 0 ? _row5(f_bc_y_left, γ, δ, ax, -n_ym, vp) : z)) : _row(f, γ, δ, ax, ay - 1, b, vp)
                    fr_y = ay == P ? (n_yp > 0 ? _row(f, γ, δ, ax, 1, n_yp, vp) : (n_yp < 0 ? _row5(f_bc_y_right, γ, δ, ax, -n_yp, vp) : z)) : _row(f, γ, δ, ax, ay + 1, b, vp)
                    Ly = (_upwind(vyv, own, fr_y) .- _upwind(vyv, fl_y, own)) .* winvx[ay]
                else
                    Lx = z
                    for m in 1:P
                        Lx = Lx .+ Dwx[ax, m] .* _row(f, γ, δ, m, ay, b, vp)
                    end
                    Lx = Lx .* vx
                    Ly = z
                    for m in 1:P
                        Ly = Ly .+ Dwx[ay, m] .* _row(f, γ, δ, ax, m, b, vp)
                    end
                    Ly = Ly .* vy
                    if ax == P
                        nbr = n_xp > 0 ? _row(f, γ, δ, 1, ay, n_xp, vp) :
                            (n_xp < 0 ? _row5(f_bc_x_right, γ, δ, ay, -n_xp, vp) : z)
                        Lx = Lx .+ _upwind(vx, own, nbr) .* winvx[P]
                    elseif ax == 1
                        nbr = n_xm > 0 ? _row(f, γ, δ, P, ay, n_xm, vp) :
                            (n_xm < 0 ? _row5(f_bc_x_left, γ, δ, ay, -n_xm, vp) : z)
                        Lx = Lx .- _upwind(vx, nbr, own) .* winvx[1]
                    end
                    if ay == P
                        nbr = n_yp > 0 ? _row(f, γ, δ, ax, 1, n_yp, vp) :
                            (n_yp < 0 ? _row5(f_bc_y_right, γ, δ, ax, -n_yp, vp) : z)
                        Ly = Ly .+ _upwind(vyv, own, nbr) .* winvx[P]
                    elseif ay == 1
                        nbr = n_ym > 0 ? _row(f, γ, δ, ax, P, n_ym, vp) :
                            (n_ym < 0 ? _row5(f_bc_y_left, γ, δ, ax, -n_ym, vp) : z)
                        Ly = Ly .- _upwind(vyv, nbr, own) .* winvx[1]
                    end
                end

                val = .-(cx .* Lx .+ cy .* Ly .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = if c_base == zero(FT)
                    if c_src == zero(FT)
                        c_dt == one(FT) ? val : c_dt .* val
                    else
                        c_src .* own .+ c_dt .* val
                    end
                else
                    c_base .* _row(f_base, γ, δ, ax, ay, b, vp) .+ c_src .* own .+ c_dt .* val
                end
                for β in 1:Pv
                    dest[β, γ, δ, ax, ay, b] = res[β]
                end
            end
        end
    end
    return nothing
end

@inline _se_linear(block_coords, n, b::Int, ::Val{1}) = @inbounds Int(block_coords[1, b]) - 1
@inline _se_linear(block_coords, n, b::Int, ::Val{2}) =
    @inbounds (Int(block_coords[1, b]) - 1) + size(n, 3) * (Int(block_coords[2, b]) - 1)
@inline _se_linear(block_coords, n, b::Int, ::Val{3}) =
    @inbounds (Int(block_coords[1, b]) - 1) + size(n, 4) * ((Int(block_coords[2, b]) - 1) + size(n, 5) * (Int(block_coords[3, b]) - 1))

@_fma @inline function _block_moments_reduce!(
        dst_buf, dst_base::Int, f, block_coords, basis_v, grid, b::Int,
        ::Val{P}, vpv::Val{Pv}, ::Val{ND}, ::Val{ACCUM}
    ) where {P, Pv, ND, ACCUM}
    FT = eltype(f)
    ξ = basis_v.ξ; w = basis_v.w; half = FT(0.5)
    @inbounds begin
        ivx = block_coords[ND + 1, b]
        ivy = block_coords[ND + 2, b]
        ivz = block_coords[ND + 3, b]
        vx_v = SVector{Pv, FT}(ntuple(β -> grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half), vpv))
        vy_v = SVector{Pv, FT}(ntuple(γ -> grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half), vpv))
        vz_v = SVector{Pv, FT}(ntuple(δ -> grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half), vpv))
        wv = SVector{Pv, FT}(ntuple(β -> w[β], vpv))

        nsp = P^ND
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        base_b = (b - 1) * nsp * stride_v

        for idx in 0:(nsp - 1)
            base_sn = base_b + idx * stride_v
            s0 = zero(FT); s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
            for δ in 1:Pv
                wd = w[δ]
                vzd = vz_v[δ]
                off_d = base_sn + (δ - 1) * stride_z
                for γ in 1:Pv
                    wg = w[γ]
                    vyg = vy_v[γ]
                    off_gd = off_d + (γ - 1) * Pv
                    row = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_gd + β]), vpv))
                    m0 = row .* ((wv .* wg) .* wd)
                    for β in 1:Pv
                        m = m0[β]
                        s0 += m
                        s1x = s1x + vx_v[β] * m
                        s1y = s1y + vyg * m
                        s1z = s1z + vzd * m
                    end
                end
            end
            k = dst_base + 4 * idx
            if ACCUM
                dst_buf[k + 1] += s0
                dst_buf[k + 2] += s1x
                dst_buf[k + 3] += s1y
                dst_buf[k + 4] += s1z
            else
                dst_buf[k + 1] = s0
                dst_buf[k + 2] = s1x
                dst_buf[k + 3] = s1y
                dst_buf[k + 4] = s1z
            end
        end
    end
    return nothing
end

function _cpu_moments!(
        n, nux, nuy, nuz, f::Array{FT}, block_coords, basis::GLLBasis{P, FT}, grid,
        vol_factor::FT, n_active::Int, ::Val{ND},
        basis_v::GLLBasis{Pv, FT}
    ) where {FT, P, Pv, ND}
    n_active == 0 && return nothing
    FTF = eltype(n)
    nsp = P^ND
    n_sp_total = length(n)
    vp = Val(P)
    vpv = Val(Pv)
    vnd = Val(ND)

    # Fixed chunk count keeps the reduction deterministic and thread-count independent while
    # keeping per-chunk spatial accumulators cache-resident (no 1+ MiB serial gather).
    n_chunks = min(16, n_active)
    chunk_stride = 4 * n_sp_total
    if chunk_stride * n_chunks <= 65_536 && chunk_stride * n_chunks <= 4 * nsp * n_active
        buf = _moment_scratch(FT, chunk_stride * n_chunks)
        @_cpu_batch for c in 1:n_chunks
            @inbounds begin
                c_base = (c - 1) * chunk_stride
                @simd for i in 1:chunk_stride
                    buf[c_base + i] = zero(FT)
                end
                b_lo = ((c - 1) * n_active) ÷ n_chunks + 1
                b_hi = (c * n_active) ÷ n_chunks
                for b in b_lo:b_hi
                    se_lin = _se_linear(block_coords, n, b, vnd)
                    _block_moments_reduce!(
                        buf, c_base + 4 * se_lin * nsp, f, block_coords, basis_v, grid, b,
                        vp, vpv, vnd, Val(true)
                    )
                end
            end
        end
        @inbounds for i in 0:(n_sp_total - 1)
            s0 = zero(FT); s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
            off_i = 4 * i
            for c in 0:(n_chunks - 1)
                k = c * chunk_stride + off_i
                s0 += buf[k + 1]
                s1x += buf[k + 2]
                s1y += buf[k + 3]
                s1z += buf[k + 4]
            end
            dst = i + 1
            n[dst] += FTF(s0 * vol_factor)
            nux[dst] += FTF(s1x * vol_factor)
            nuy[dst] += FTF(s1y * vol_factor)
            nuz[dst] += FTF(s1z * vol_factor)
        end
        return nothing
    end

    part = _moment_scratch(FT, 4 * nsp * n_active)
    @_cpu_batch for b in 1:n_active
        _block_moments_reduce!(part, 4 * nsp * (b - 1), f, block_coords, basis_v, grid, b, vp, vpv, vnd, Val(false))
    end
    @inbounds for b in 1:n_active
        se_lin = _se_linear(block_coords, n, b, vnd)
        o = 4 * nsp * (b - 1)
        dst_base = se_lin * nsp
        for idx in 0:(nsp - 1)
            k = o + 4 * idx
            dst = dst_base + idx + 1
            n[dst] += FTF(part[k + 1] * vol_factor)
            nux[dst] += FTF(part[k + 2] * vol_factor)
            nuy[dst] += FTF(part[k + 3] * vol_factor)
            nuz[dst] += FTF(part[k + 4] * vol_factor)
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
cpu_moments_2d!(
    n::AbstractArray{FTF, 4}, nux::AbstractArray{FTF, 4}, nuy::AbstractArray{FTF, 4}, nuz::AbstractArray{FTF, 4},
    f::Array{FT, 6}, block_coords, basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT},
    vol_factor::FT, n_active::Int,
    basis_v::GLLBasis{Pv, FT}
) where {FTF, FT, P, Pv} =
    _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(2), basis_v)

@noinline function cpu_moments_2d!(
        n::AbstractArray{FTF, 4}, nux::AbstractArray{FTF, 4}, nuy::AbstractArray{FTF, 4}, nuz::AbstractArray{FTF, 4},
        f::Array{FT, 6}, block_coords, basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT},
        vol_factor::FT, n_active::Int
    ) where {FTF, FT, P}
    pv = size(f, 1)
    if pv == P
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(2), basis)
    elseif pv == 2
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(2), gll_basis(Val(2), FT))
    elseif pv == 3
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(2), gll_basis(Val(3), FT))
    elseif pv == 4
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(2), gll_basis(Val(4), FT))
    elseif pv == 5
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(2), gll_basis(Val(5), FT))
    end
    return _throw_unsupported_pv(pv)
end

"""
    cpu_limiter_2d!(f, basis, n_active, eps_tiny)

Zhang–Shu positivity limiter for 2D3V blocks, threaded over blocks.  Matches the
KernelAbstractions tree-reduction kernel to floating-point round-off (`rtol <= 1e-14`),
with linear reduction over `y` per `(β, γ, δ, x)` node and over those P⁴ partials.
"""
@noinline function cpu_limiter_2d!(
        f::Array{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT,
        basis_v::GLLBasis{Pv, FT}
    ) where {FT, P, Pv}
    vp = Val(P)
    vpv = Val(Pv)
    @_cpu_batch for b in 1:n_active
        _limit_block_2d!(f, basis, basis_v, b, eps_tiny, vp, vpv)
    end
    return nothing
end

@noinline function cpu_limiter_2d!(f::Array{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT) where {FT, P}
    pv = size(f, 1)
    if pv == P
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, basis)
    elseif pv == 2
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, gll_basis(Val(2), FT))
    elseif pv == 3
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, gll_basis(Val(3), FT))
    elseif pv == 4
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, gll_basis(Val(4), FT))
    elseif pv == 5
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, gll_basis(Val(5), FT))
    end
    return _throw_unsupported_pv(pv)
end

@inline function _zero_block_2d!(f::AbstractArray{FT, 6}, b::Int, ::Val{P}, ::Val{Pv}) where {FT, P, Pv}
    @inbounds for i in CartesianIndices((Pv, Pv, Pv, P, P))
        f[i, b] = zero(FT)
    end
    return nothing
end

@noinline function cpu_limiter_2d!(
        f::Array{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT,
        basis_v::GLLBasis{Pv, FT}, ext_mask::Array{Bool, 4}, cell_type::Array{Int8, 2},
        block_coords::AbstractMatrix{<:Integer}
    ) where {FT, P, Pv}
    vp = Val(P)
    vpv = Val(Pv)
    @_cpu_batch for b in 1:n_active
        @inbounds ix = Int(block_coords[1, b])
        @inbounds iy = Int(block_coords[2, b])
        @inbounds ct = cell_type[ix, iy]
        if ct == Int8(2)
            _limit_block_2d!(f, basis, basis_v, b, eps_tiny, vp, vpv)
        elseif ct == Int8(0)
            _zero_block_2d!(f, b, vp, vpv)
        else
            _limit_block_2d_masked!(f, basis, basis_v, b, eps_tiny, vp, vpv, ext_mask, ix, iy)
        end
    end
    return nothing
end

@noinline function cpu_limiter_2d!(
        f::Array{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT,
        ext_mask::Array{Bool, 4}, cell_type::Array{Int8, 2}, block_coords::AbstractMatrix{<:Integer}
    ) where {FT, P}
    pv = size(f, 1)
    if pv == P
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, basis, ext_mask, cell_type, block_coords)
    elseif pv == 2
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, gll_basis(Val(2), FT), ext_mask, cell_type, block_coords)
    elseif pv == 3
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, gll_basis(Val(3), FT), ext_mask, cell_type, block_coords)
    elseif pv == 4
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, gll_basis(Val(4), FT), ext_mask, cell_type, block_coords)
    elseif pv == 5
        return cpu_limiter_2d!(f, basis, n_active, eps_tiny, gll_basis(Val(5), FT), ext_mask, cell_type, block_coords)
    end
    return _throw_unsupported_pv(pv)
end

@_fma @inline function _limit_block_2d_masked!(
        f, basis, basis_v, b, eps_tiny::FT, ::Val{P}, ::Val{Pv},
        ext_mask, ix::Int, iy::Int
    ) where {FT, P, Pv}
    w = basis.w
    wv = basis_v.w
    @inbounds begin
        has_neg = false
        for ay in 1:P, a in 1:P
            if ext_mask[a, ay, ix, iy]
                for d in 1:Pv, c in 1:Pv, r in 1:Pv
                    has_neg |= (f[r, c, d, a, ay, b] < zero(FT))
                end
                has_neg && break
            end
        end
        if !has_neg
            for ay in 1:P, a in 1:P
                if !ext_mask[a, ay, ix, iy]
                    for d in 1:Pv, c in 1:Pv, r in 1:Pv
                        f[r, c, d, a, ay, b] = zero(FT)
                    end
                end
            end
            return nothing
        end
        sum_total = zero(FT)
        sum_w = zero(FT)
        f_min = typemax(FT)
        for a in 1:P, d in 1:Pv, c in 1:Pv, r in 1:Pv
            w_vel = wv[r] * wv[c] * wv[d]
            w_spatial_x = w[a]
            s_y = zero(FT)
            w_y = zero(FT)
            m_y = typemax(FT)
            for ay in 1:P
                if ext_mask[a, ay, ix, iy]
                    wt = w_vel * w_spatial_x * w[ay]
                    val = f[r, c, d, a, ay, b]
                    s_y += val * wt
                    w_y += wt
                    m_y = min(m_y, val)
                end
            end
            sum_total += s_y
            sum_w += w_y
            f_min = min(f_min, m_y)
        end
        f_bar = sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT)
        theta = one(FT)
        if f_min < zero(FT) && f_bar > zero(FT)
            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
        elseif f_bar <= zero(FT)
            theta = zero(FT)
        end
        for ay in 1:P, a in 1:P
            if ext_mask[a, ay, ix, iy]
                for d in 1:Pv, c in 1:Pv, r in 1:Pv
                    val = f[r, c, d, a, ay, b]
                    f[r, c, d, a, ay, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                end
            else
                for d in 1:Pv, c in 1:Pv, r in 1:Pv
                    f[r, c, d, a, ay, b] = zero(FT)
                end
            end
        end
    end
    return nothing
end

@_fma @inline function _limit_block_2d!(f, basis, basis_v, b, eps_tiny::FT, ::Val{P}, ::Val{Pv}) where {FT, P, Pv}
    w = basis.w
    wv = basis_v.w
    @inbounds begin
        has_neg = false
        for ay in 1:P, a in 1:P, d in 1:Pv
            for c in 1:Pv, r in 1:Pv
                has_neg |= (f[r, c, d, a, ay, b] < zero(FT))
            end
            has_neg && break
        end
        has_neg || return nothing
        sum_total = zero(FT)
        f_min = f[1, 1, 1, 1, 1, b]
        for a in 1:P, d in 1:Pv, c in 1:Pv, r in 1:Pv
            w_vel = wv[r] * wv[c] * wv[d]
            w_spatial_x = w[a]
            s_y = zero(FT)
            m_y = f[r, c, d, a, 1, b]
            for ay in 1:P
                val = f[r, c, d, a, ay, b]
                s_y += val * (w_vel * w_spatial_x * w[ay])
                m_y = min(m_y, val)
            end
            sum_total += s_y
            f_min = min(f_min, m_y)
        end
        f_bar = sum_total * FT(1 / 2^5)
        theta = one(FT)
        if f_min < zero(FT) && f_bar > zero(FT)
            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
        elseif f_bar <= zero(FT)
            theta = zero(FT)
        end
        for i in CartesianIndices((Pv, Pv, Pv, P, P))
            val = f[i, b]
            f[i, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

# Per-block partial sums, grown on demand and reused, so steady-state stepping does not
# allocate in proportion to the grid.  Dedicated Float64 / Float32 vectors avoid IdDict
# boxing and closure captures on the hot path.
const _SCRATCH_F64 = Float64[]
const _SCRATCH_F32 = Float32[]
const _SCRATCH = IdDict{Type, Vector}()
const _SCRATCH_LOCK = ReentrantLock()
function _moment_scratch(::Type{FT}, len::Int) where {FT}
    lock(_SCRATCH_LOCK)
    return try
        if FT === Float64
            length(_SCRATCH_F64) < len && resize!(_SCRATCH_F64, len)
            return _SCRATCH_F64
        elseif FT === Float32
            length(_SCRATCH_F32) < len && resize!(_SCRATCH_F32, len)
            return _SCRATCH_F32
        else
            buf = haskey(_SCRATCH, FT) ? (_SCRATCH[FT]::Vector{FT}) : (_SCRATCH[FT] = FT[])::Vector{FT}
            length(buf) < len && resize!(buf, len)
            return buf
        end
    finally
        unlock(_SCRATCH_LOCK)
    end
end

# ------------------------------------------------------------------------------
# 3D3V.  Same structure as 2D: threads over blocks, rows of the contiguous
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
@noinline function cpu_stage_update_3d!(
        dest::Array{FT, 7}, f_src::Array{FT, 7}, f_base::Array{FT, 7},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right,
        basis::GLLBasis{P, FT}, grid::PhaseGrid3D3V{FT}, n_active::Int,
        basis_v::GLLBasis{Pv, FT}, cell_type = nothing
    ) where {P, Pv, FT}
    vp = Val(P)
    vpv = Val(Pv)
    @_cpu_batch for b in 1:n_active
        _stage_block_3d!(
            dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz,
            block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
            f_bc_z_left, f_bc_z_right, basis, basis_v, grid, b, vp, vpv, cell_type
        )
    end
    return nothing
end

@noinline function cpu_stage_update_3d!(
        dest::Array{FT, 7}, f_src::Array{FT, 7}, f_base::Array{FT, 7},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right,
        basis::GLLBasis{P, FT}, grid::PhaseGrid3D3V{FT}, n_active::Int,
        cell_type = nothing
    ) where {P, FT}
    pv = size(f_src, 1)
    if pv == P
        return cpu_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right, basis, grid, n_active, basis, cell_type)
    elseif pv == 2
        return cpu_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right, basis, grid, n_active, gll_basis(Val(2), FT), cell_type)
    elseif pv == 3
        return cpu_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right, basis, grid, n_active, gll_basis(Val(3), FT), cell_type)
    elseif pv == 4
        return cpu_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right, basis, grid, n_active, gll_basis(Val(4), FT), cell_type)
    elseif pv == 5
        return cpu_stage_update_3d!(dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right, basis, grid, n_active, gll_basis(Val(5), FT), cell_type)
    end
    return _throw_unsupported_pv(pv)
end

@_fma @inline function _stage_block_3d!(
        dest, f, f_base, c_base::FT, c_src::FT, c_dt::FT, Ex, Ey, Ez, Bx, By, Bz,
        block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
        f_bc_z_left, f_bc_z_right, basis, basis_v, grid, b, vpx::Val{P}, vp::Val{Pv},
        cell_type = nothing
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
        is_cut = cell_type !== nothing && cell_type[ix, iy, iz] == Int8(1)
        Dwx = basis.D_weak; winvx = basis.w_inv
        ξ = basis_v.ξ; Dwv = basis_v.D_weak; winvv = basis_v.w_inv
        two = FT(2); half = FT(0.5); z = zero(SVector{Pv, FT})
        vmin = grid.vmin; dv = grid.dv; qm = grid.qm
        cx = two * grid.dx_inv; cy = two * grid.dy_inv; cz = two * grid.dz_inv
        cvx = two * grid.dv_inv[1]; cvy = two * grid.dv_inv[2]; cvz = two * grid.dv_inv[3]
        vx = SVector{Pv}(ntuple(β -> vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half), vp))
        vy_v = SVector{Pv}(ntuple(γ -> vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half), vp))
        vz_v = SVector{Pv}(ntuple(δ -> vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half), vp))
        lane1 = SVector{Pv}(ntuple(β -> β == 1, vp)); laneP = SVector{Pv}(ntuple(β -> β == Pv, vp))

        for az in 1:P, ay in 1:P, ax in 1:P
            ex = FT(Ex[ax, ay, az, ix, iy, iz]); ey = FT(Ey[ax, ay, az, ix, iy, iz]); ez = FT(Ez[ax, ay, az, ix, iy, iz])
            bx = FT(Bx[ax, ay, az, ix, iy, iz]); by = FT(By[ax, ay, az, ix, iy, iz]); bz = FT(Bz[ax, ay, az, ix, iy, iz])
            for δ in 1:Pv, γ in 1:Pv
                vy = vy_v[γ]
                vz = vz_v[δ]
                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{Pv, FT})
                ey_vzbx = ey + vz * bx
                a_y = qm .* (ey_vzbx .- vx .* bz)
                vyv = fill(vy, SVector{Pv, FT})
                vzv = fill(vz, SVector{Pv, FT})
                a_z = qm .* (ez .+ vx .* by .- vyv .* bx)

                Lvx = z; Lvy = z; Lvz = z
                for m in 1:Pv
                    Lvx = Lvx .+ Dwv[:, m] .* f[m, γ, δ, ax, ay, az, b]
                    Lvy = Lvy .+ Dwv[γ, m] .* _row(f, m, δ, ax, ay, az, b, vp)
                    Lvz = Lvz .+ Dwv[δ, m] .* _row(f, γ, m, ax, ay, az, b, vp)
                end
                Lvx = Lvx .* a_x; Lvy = Lvy .* a_y; Lvz = Lvz .* a_z

                # β faces touch lanes 1 and Pv only.
                fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, ax, ay, az, n_vxp]
                fmx = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, ax, ay, az, n_vxm]
                tP = a_x[Pv] > 0 ? a_x[Pv] * f[Pv, γ, δ, ax, ay, az, b] : a_x[Pv] * fpx
                t1 = a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, ax, ay, az, b]
                Lvx = ifelse.(laneP, Lvx .+ tP .* winvv[Pv], ifelse.(lane1, Lvx .- t1 .* winvv[1], Lvx))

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

                if is_cut
                    fl_x = ax == 1 ? (n_xm > 0 ? _row(f, γ, δ, P, ay, az, n_xm, vp) : (n_xm < 0 ? _row(f_bc_x_left, γ, δ, ay, az, -n_xm, vp) : z)) : _row(f, γ, δ, ax - 1, ay, az, b, vp)
                    fr_x = ax == P ? (n_xp > 0 ? _row(f, γ, δ, 1, ay, az, n_xp, vp) : (n_xp < 0 ? _row(f_bc_x_right, γ, δ, ay, az, -n_xp, vp) : z)) : _row(f, γ, δ, ax + 1, ay, az, b, vp)
                    Lx = (_upwind(vx, own, fr_x) .- _upwind(vx, fl_x, own)) .* winvx[ax]

                    fl_y = ay == 1 ? (n_ym > 0 ? _row(f, γ, δ, ax, P, az, n_ym, vp) : (n_ym < 0 ? _row(f_bc_y_left, γ, δ, ax, az, -n_ym, vp) : z)) : _row(f, γ, δ, ax, ay - 1, az, b, vp)
                    fr_y = ay == P ? (n_yp > 0 ? _row(f, γ, δ, ax, 1, az, n_yp, vp) : (n_yp < 0 ? _row(f_bc_y_right, γ, δ, ax, az, -n_yp, vp) : z)) : _row(f, γ, δ, ax, ay + 1, az, b, vp)
                    Ly = (_upwind(vyv, own, fr_y) .- _upwind(vyv, fl_y, own)) .* winvx[ay]

                    fl_z = az == 1 ? (n_zm > 0 ? _row(f, γ, δ, ax, ay, P, n_zm, vp) : (n_zm < 0 ? _row(f_bc_z_left, γ, δ, ax, ay, -n_zm, vp) : z)) : _row(f, γ, δ, ax, ay, az - 1, b, vp)
                    fr_z = az == P ? (n_zp > 0 ? _row(f, γ, δ, ax, ay, 1, n_zp, vp) : (n_zp < 0 ? _row(f_bc_z_right, γ, δ, ax, ay, -n_zp, vp) : z)) : _row(f, γ, δ, ax, ay, az + 1, b, vp)
                    Lz = (_upwind(vzv, own, fr_z) .- _upwind(vzv, fl_z, own)) .* winvx[az]
                else
                    Lx = z
                    for m in 1:P
                        Lx = Lx .+ Dwx[ax, m] .* _row(f, γ, δ, m, ay, az, b, vp)
                    end
                    Lx = Lx .* vx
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

                    if ax == P
                        nbr = n_xp > 0 ? _row(f, γ, δ, 1, ay, az, n_xp, vp) :
                            (n_xp < 0 ? _row(f_bc_x_right, γ, δ, ay, az, -n_xp, vp) : z)
                        Lx = Lx .+ _upwind(vx, own, nbr) .* winvx[P]
                    elseif ax == 1
                        nbr = n_xm > 0 ? _row(f, γ, δ, P, ay, az, n_xm, vp) :
                            (n_xm < 0 ? _row(f_bc_x_left, γ, δ, ay, az, -n_xm, vp) : z)
                        Lx = Lx .- _upwind(vx, nbr, own) .* winvx[1]
                    end
                    if ay == P
                        nbr = n_yp > 0 ? _row(f, γ, δ, ax, 1, az, n_yp, vp) :
                            (n_yp < 0 ? _row(f_bc_y_right, γ, δ, ax, az, -n_yp, vp) : z)
                        Ly = Ly .+ _upwind(vyv, own, nbr) .* winvx[P]
                    elseif ay == 1
                        nbr = n_ym > 0 ? _row(f, γ, δ, ax, P, az, n_ym, vp) :
                            (n_ym < 0 ? _row(f_bc_y_left, γ, δ, ax, az, -n_ym, vp) : z)
                        Ly = Ly .- _upwind(vyv, nbr, own) .* winvx[1]
                    end
                    if az == P
                        nbr = n_zp > 0 ? _row(f, γ, δ, ax, ay, 1, n_zp, vp) :
                            (n_zp < 0 ? _row(f_bc_z_right, γ, δ, ax, ay, -n_zp, vp) : z)
                        Lz = Lz .+ _upwind(vzv, own, nbr) .* winvx[P]
                    elseif az == 1
                        nbr = n_zm > 0 ? _row(f, γ, δ, ax, ay, P, n_zm, vp) :
                            (n_zm < 0 ? _row(f_bc_z_left, γ, δ, ax, ay, -n_zm, vp) : z)
                        Lz = Lz .- _upwind(vzv, nbr, own) .* winvx[1]
                    end
                end

                val = .-(cx .* Lx .+ cy .* Ly .+ cz .* Lz .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = if c_base == zero(FT)
                    if c_src == zero(FT)
                        c_dt == one(FT) ? val : c_dt .* val
                    else
                        c_src .* own .+ c_dt .* val
                    end
                else
                    c_base .* _row(f_base, γ, δ, ax, ay, az, b, vp) .+ c_src .* own .+ c_dt .* val
                end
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
cpu_moments_3d!(
    n::AbstractArray{FTF, 6}, nux::AbstractArray{FTF, 6}, nuy::AbstractArray{FTF, 6}, nuz::AbstractArray{FTF, 6},
    f::Array{FT, 7}, block_coords, basis::GLLBasis{P, FT}, grid::PhaseGrid3D3V{FT},
    vol_factor::FT, n_active::Int,
    basis_v::GLLBasis{Pv, FT}
) where {FTF, FT, P, Pv} =
    _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(3), basis_v)

@noinline function cpu_moments_3d!(
        n::AbstractArray{FTF, 6}, nux::AbstractArray{FTF, 6}, nuy::AbstractArray{FTF, 6}, nuz::AbstractArray{FTF, 6},
        f::Array{FT, 7}, block_coords, basis::GLLBasis{P, FT}, grid::PhaseGrid3D3V{FT},
        vol_factor::FT, n_active::Int
    ) where {FTF, FT, P}
    pv = size(f, 1)
    if pv == P
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(3), basis)
    elseif pv == 2
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(3), gll_basis(Val(2), FT))
    elseif pv == 3
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(3), gll_basis(Val(3), FT))
    elseif pv == 4
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(3), gll_basis(Val(4), FT))
    elseif pv == 5
        return _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(3), gll_basis(Val(5), FT))
    end
    return _throw_unsupported_pv(pv)
end

"""
    cpu_limiter_3d!(f, basis, n_active, eps_tiny)

Zhang–Shu positivity limiter for 3D3V blocks, threaded over blocks.  Matches the
KernelAbstractions tree-reduction kernel to floating-point round-off (`rtol <= 1e-14`),
with linear reduction over (y, z) per (β, γ, δ, x) node and over those P⁴ partials.
"""
@noinline function cpu_limiter_3d!(
        f::Array{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT,
        basis_v::GLLBasis{Pv, FT}
    ) where {FT, P, Pv}
    vp = Val(P)
    vpv = Val(Pv)
    @_cpu_batch for b in 1:n_active
        _limit_block_3d!(f, basis, basis_v, b, eps_tiny, vp, vpv)
    end
    return nothing
end

@noinline function cpu_limiter_3d!(f::Array{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT) where {FT, P}
    pv = size(f, 1)
    if pv == P
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, basis)
    elseif pv == 2
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, gll_basis(Val(2), FT))
    elseif pv == 3
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, gll_basis(Val(3), FT))
    elseif pv == 4
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, gll_basis(Val(4), FT))
    elseif pv == 5
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, gll_basis(Val(5), FT))
    end
    return _throw_unsupported_pv(pv)
end

@inline function _zero_block_3d!(f::AbstractArray{FT, 7}, b::Int, ::Val{P}, ::Val{Pv}) where {FT, P, Pv}
    @inbounds for i in CartesianIndices((Pv, Pv, Pv, P, P, P))
        f[i, b] = zero(FT)
    end
    return nothing
end

@noinline function cpu_limiter_3d!(
        f::Array{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT,
        basis_v::GLLBasis{Pv, FT}, ext_mask::Array{Bool, 6}, cell_type::Array{Int8, 3},
        block_coords::AbstractMatrix{<:Integer}
    ) where {FT, P, Pv}
    vp = Val(P)
    vpv = Val(Pv)
    @_cpu_batch for b in 1:n_active
        @inbounds ix = Int(block_coords[1, b])
        @inbounds iy = Int(block_coords[2, b])
        @inbounds iz = Int(block_coords[3, b])
        @inbounds ct = cell_type[ix, iy, iz]
        if ct == Int8(2)
            _limit_block_3d!(f, basis, basis_v, b, eps_tiny, vp, vpv)
        elseif ct == Int8(0)
            _zero_block_3d!(f, b, vp, vpv)
        else
            _limit_block_3d_masked!(f, basis, basis_v, b, eps_tiny, vp, vpv, ext_mask, ix, iy, iz)
        end
    end
    return nothing
end

@noinline function cpu_limiter_3d!(
        f::Array{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT,
        ext_mask::Array{Bool, 6}, cell_type::Array{Int8, 3}, block_coords::AbstractMatrix{<:Integer}
    ) where {FT, P}
    pv = size(f, 1)
    if pv == P
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, basis, ext_mask, cell_type, block_coords)
    elseif pv == 2
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, gll_basis(Val(2), FT), ext_mask, cell_type, block_coords)
    elseif pv == 3
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, gll_basis(Val(3), FT), ext_mask, cell_type, block_coords)
    elseif pv == 4
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, gll_basis(Val(4), FT), ext_mask, cell_type, block_coords)
    elseif pv == 5
        return cpu_limiter_3d!(f, basis, n_active, eps_tiny, gll_basis(Val(5), FT), ext_mask, cell_type, block_coords)
    end
    return _throw_unsupported_pv(pv)
end

@_fma @inline function _limit_block_3d_masked!(
        f, basis, basis_v, b, eps_tiny::FT, ::Val{P}, ::Val{Pv},
        ext_mask, ix::Int, iy::Int, iz::Int
    ) where {FT, P, Pv}
    w = basis.w
    wv = basis_v.w
    @inbounds begin
        has_neg = false
        for az in 1:P, ay in 1:P, a in 1:P
            if ext_mask[a, ay, az, ix, iy, iz]
                for d in 1:Pv, c in 1:Pv, r in 1:Pv
                    has_neg |= (f[r, c, d, a, ay, az, b] < zero(FT))
                end
                has_neg && break
            end
        end
        if !has_neg
            for az in 1:P, ay in 1:P, a in 1:P
                if !ext_mask[a, ay, az, ix, iy, iz]
                    for d in 1:Pv, c in 1:Pv, r in 1:Pv
                        f[r, c, d, a, ay, az, b] = zero(FT)
                    end
                end
            end
            return nothing
        end
        sum_total = zero(FT)
        sum_w = zero(FT)
        f_min = typemax(FT)
        for a in 1:P, d in 1:Pv, c in 1:Pv, r in 1:Pv
            w_vel = wv[r] * wv[c] * wv[d]
            s_yz = zero(FT)
            w_yz = zero(FT)
            m_yz = typemax(FT)
            for az in 1:P, ay in 1:P
                if ext_mask[a, ay, az, ix, iy, iz]
                    wt = w_vel * w[a] * w[ay] * w[az]
                    val = f[r, c, d, a, ay, az, b]
                    s_yz += val * wt
                    w_yz += wt
                    m_yz = min(m_yz, val)
                end
            end
            sum_total += s_yz
            sum_w += w_yz
            f_min = min(f_min, m_yz)
        end
        f_bar = sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT)
        theta = one(FT)
        if f_min < zero(FT) && f_bar > zero(FT)
            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
        elseif f_bar <= zero(FT)
            theta = zero(FT)
        end
        for az in 1:P, ay in 1:P, a in 1:P
            if ext_mask[a, ay, az, ix, iy, iz]
                for d in 1:Pv, c in 1:Pv, r in 1:Pv
                    val = f[r, c, d, a, ay, az, b]
                    f[r, c, d, a, ay, az, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                end
            else
                for d in 1:Pv, c in 1:Pv, r in 1:Pv
                    f[r, c, d, a, ay, az, b] = zero(FT)
                end
            end
        end
    end
    return nothing
end

@_fma @inline function _limit_block_3d!(f, basis, basis_v, b, eps_tiny::FT, ::Val{P}, ::Val{Pv}) where {FT, P, Pv}
    w = basis.w
    wv = basis_v.w
    @inbounds begin
        has_neg = false
        for az in 1:P, ay in 1:P, a in 1:P, d in 1:Pv
            for c in 1:Pv, r in 1:Pv
                has_neg |= (f[r, c, d, a, ay, az, b] < zero(FT))
            end
            has_neg && break
        end
        has_neg || return nothing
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
# 1D3V.  Same structure: threads over blocks, rows of β as `SVector{P}`, each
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
    vp = Val(P)
    @_cpu_batch for b in 1:n_active
        _stage_block_1d!(
            dest, f_src, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, By, Bz,
            block_coords, neighbors, f_bc_left, f_bc_right, basis, grid, b, vp
        )
    end
    return nothing
end

@_fma @inline function _stage_block_1d!(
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
        vy_v = SVector{P}(ntuple(γ -> vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half), vp))
        vz_v = SVector{P}(ntuple(δ -> vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half), vp))
        lane1 = SVector{P}(ntuple(β -> β == 1, vp)); laneP = SVector{P}(ntuple(β -> β == P, vp))

        for α in 1:P
            ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
            by = FT(By[α, ix]); bz = FT(Bz[α, ix])
            for δ in 1:P, γ in 1:P
                vy = vy_v[γ]
                vz = vz_v[δ]
                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{P, FT})
                ey_vzbx = ey + vz * bx
                a_y = qm .* (ey_vzbx .- vx .* bz)
                vyv = fill(vy, SVector{P, FT})
                a_z = qm .* (ez .+ vx .* by .- vyv .* bx)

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
                tP = a_x[P] > 0 ? a_x[P] * f[P, γ, δ, α, b] : a_x[P] * fpx
                t1 = a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, α, b]
                Lvx = ifelse.(laneP, Lvx .+ tP .* winv[P], ifelse.(lane1, Lvx .- t1 .* winv[1], Lvx))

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
                    nbr = n_xp > 0 ? _row(f, γ, δ, 1, n_xp, vp) :
                        (n_xp < 0 ? _row(f_bc_right, γ, δ, -n_xp, vp) : z)
                    Lx = Lx .+ _upwind(vx, own, nbr) .* winv[P]
                elseif α == 1
                    nbr = n_xm > 0 ? _row(f, γ, δ, P, n_xm, vp) :
                        (n_xm < 0 ? _row(f_bc_left, γ, δ, -n_xm, vp) : z)
                    Lx = Lx .- _upwind(vx, nbr, own) .* winv[1]
                end

                val = .-(cx .* Lx .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = if c_base == zero(FT)
                    if c_src == zero(FT)
                        c_dt == one(FT) ? val : c_dt .* val
                    else
                        c_src .* own .+ c_dt .* val
                    end
                else
                    c_base .* _row(f_base, γ, δ, α, b, vp) .+ c_src .* own .+ c_dt .* val
                end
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
cpu_moments_1d!(
    n::AbstractArray{FTF, 2}, nux::AbstractArray{FTF, 2}, nuy::AbstractArray{FTF, 2}, nuz::AbstractArray{FTF, 2},
    f::Array{FT, 5}, block_coords, basis::GLLBasis{P, FT}, grid::PhaseGrid1D3V{FT},
    vol_factor::FT, n_active::Int,
    basis_v::GLLBasis{P, FT} = basis
) where {FTF, FT, P} =
    _cpu_moments!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(1), basis_v)

"""
    cpu_limiter_1d!(f, basis, n_active, eps_tiny)

Zhang–Shu positivity limiter for 1D3V blocks, threaded over blocks.  The KA kernel's
single thread reduces the P⁴ weighted values in `(α, δ, γ, β)` order; this does the same,
so the result is bitwise identical.
"""
function cpu_limiter_1d!(f::Array{FT, 5}, basis::GLLBasis{P, FT}, n_active::Int, eps_tiny::FT) where {FT, P}
    vp = Val(P)
    @_cpu_batch for b in 1:n_active
        _limit_block_1d!(f, basis, b, eps_tiny, vp)
    end
    return nothing
end

@_fma @inline function _limit_block_1d!(f, basis, b, eps_tiny::FT, ::Val{P}) where {FT, P}
    w = basis.w
    @inbounds begin
        has_neg = false
        for a in 1:P, d in 1:P
            for c in 1:P, r in 1:P
                has_neg |= (f[r, c, d, a, b] < zero(FT))
            end
            has_neg && break
        end
        has_neg || return nothing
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

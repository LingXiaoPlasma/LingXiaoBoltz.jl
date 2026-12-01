module KernelsLimiter

using KernelAbstractions
using LinearAlgebra: cholesky, Symmetric, issuccess
using StaticArrays
using ..BasisGLL
using ..BasisGLL: _sv_get
using ..Grids
using ..KernelsVlasovCPU: cpu_limiter_1d!, cpu_limiter_2d!, cpu_limiter_3d!, _use_native_cpu
using ..TimerUtils: @_cpu_batch, @_fma

@noinline _throw_unsupported_pv_lim(pv::Int) = throw(ArgumentError("Unsupported velocity polynomial node count Pv = $pv (expected 2..5)"))

export zhang_shu_limiter!, zhang_shu_limiter_kernel!,
    zhang_shu_limiter_2d!, zhang_shu_limiter_2d_kernel!,
    zhang_shu_limiter_3d!, zhang_shu_limiter_3d_kernel!,
    subcell_limiter!, subcell_limiter_2d!, subcell_limiter_3d!,
    moment_preserving_limiter!, moment_preserving_limiter_2d!, moment_preserving_limiter_3d!

# ------------------------------------------------------------------------------
# Shared-memory tree-reduction builder for Zhang-Shu limiter kernels
# ------------------------------------------------------------------------------
function _zhang_shu_tree_reduce_exprs(Pv::Int, P::Int, has_wt::Bool)
    n_tot = Pv^3 * P
    strides = Int[]
    st = prevpow(2, n_tot - 1)
    while st >= 1
        push!(strides, st)
        st >>= 1
    end
    return [
        quote
            @inbounds begin
                tid_r = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * (α_x - 1)))
                if tid_r <= $s && tid_r + $s <= $n_tot
                    sh_w[tid_r] += sh_w[tid_r + $s]
                    sh_min[tid_r] = min(sh_min[tid_r], sh_min[tid_r + $s])
                    $(has_wt ? :(sh_wt[tid_r] += sh_wt[tid_r + $s]) : :nothing)
                end
            end
            @synchronize
        end for s in strides
    ]
end

# ------------------------------------------------------------------------------
# 1D3V limiter
# ------------------------------------------------------------------------------
macro _limiter_1d_kernels(P)
    P isa Integer || error("@_limiter_1d_kernels requires an integer literal")
    kname = Symbol("zhang_shu_limiter_kernel_", P)
    inv_norm = 1.0 / (2.0^4)
    red_exprs = _zhang_shu_tree_reduce_exprs(P, P, false)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    n_active::Int,
                    eps_tiny::FT
                ) where {FT}
                # One workgroup per 4D element b
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                @inbounds begin
                    w = basis.w
                    val = f[β, γ, δ, α_x, b]
                    weight = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ) * _sv_get(w, α_x)

                    sh_w[β, γ, δ, α_x] = val * weight
                    sh_min[β, γ, δ, α_x] = val
                end
                @synchronize

                $(red_exprs...)

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    @inbounds begin
                        sum_w = sh_w[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        # The integral of weights over [-1, 1]⁴ is 2⁴
                        f_bar = sum_w * FT($inv_norm)

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds if sh_min[1, 1, 1, 1] < zero(FT)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[2, 1, 1, 1]
                    val = f[β, γ, δ, α_x, b]
                    @_fma f[β, γ, δ, α_x, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                end
            end

            """
                zhang_shu_limiter!(f_array, basis, n_active; eps_tiny=1e-10)
                zhang_shu_limiter!(pool, basis, n_active; eps_tiny=1e-10)

            Apply the branchless Zhang-Shu positivity limiter to all active 4D elements in 1D3V.
            """
            function zhang_shu_limiter!(f_array::AbstractArray{FT, 5}, basis::GLLBasis{$P, FT}, n_active::Int; eps_tiny::Real = 1.0e-10) where {FT}
                if _use_native_cpu(f_array)
                    cpu_limiter_1d!(f_array, basis, n_active, FT(eps_tiny))
                    return nothing
                end
                backend = get_backend(f_array)
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange = ($P, $P, $P, $P * n_active))
                return nothing
            end
        end
    )
end

# ------------------------------------------------------------------------------
# 2D3V limiter
# ------------------------------------------------------------------------------
macro _limiter_2d_kernels(P)
    P isa Integer || error("@_limiter_2d_kernels requires an integer literal")
    kname = Symbol("zhang_shu_limiter_2d_kernel_", P)
    kname_m = Symbol("zhang_shu_limiter_2d_masked_kernel_", P)
    inv_norm = 1.0 / (2.0^5)
    red_exprs = _zhang_shu_tree_reduce_exprs(P, P, false)
    red_exprs_m = _zhang_shu_tree_reduce_exprs(P, P, true)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    n_active::Int,
                    eps_tiny::FT
                ) where {FT}
                # One workgroup per 5D element b
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                @inbounds begin
                    w = basis.w
                    w_spatial_x = _sv_get(w, α_x)
                    w_vel = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ)

                    # Each thread reduces along α_y
                    sum_y = zero(FT)
                    min_y = f[β, γ, δ, α_x, 1, b]
                    for α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, b]
                        sum_y += val * (w_vel * w_spatial_x * _sv_get(w, α_y))
                        min_y = min(min_y, val)
                    end

                    sh_w[β, γ, δ, α_x] = sum_y
                    sh_min[β, γ, δ, α_x] = min_y
                end
                @synchronize

                $(red_exprs...)

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    @inbounds begin
                        sum_total = sh_w[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        # The integral of weights over [-1, 1]⁵ is 2⁵
                        f_bar = sum_total * FT($inv_norm)

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds if sh_min[1, 1, 1, 1] < zero(FT)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[2, 1, 1, 1]

                    for α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, b]
                        @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                    end
                end
            end

            @kernel unsafe_indices = true function $(kname_m)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    n_active::Int,
                    eps_tiny::FT,
                    @Const(ext_mask),
                    @Const(cell_type),
                    @Const(block_coords)
                ) where {FT}
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_wt = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    ct = cell_type[ix, iy]

                    if ct == Int8(2)
                        w = basis.w
                        w_spatial_x = _sv_get(w, α_x)
                        w_vel = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ)
                        sum_y = zero(FT)
                        min_y = f[β, γ, δ, α_x, 1, b]
                        for α_y in 1:$P
                            val = f[β, γ, δ, α_x, α_y, b]
                            sum_y += val * (w_vel * w_spatial_x * _sv_get(w, α_y))
                            min_y = min(min_y, val)
                        end
                        sh_w[β, γ, δ, α_x] = sum_y
                        sh_wt[β, γ, δ, α_x] = zero(FT)
                        sh_min[β, γ, δ, α_x] = min_y
                    elseif ct == Int8(1)
                        w = basis.w
                        w_spatial_x = _sv_get(w, α_x)
                        w_vel = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ)
                        sum_y = zero(FT)
                        wt_y = zero(FT)
                        min_y = typemax(FT)
                        for α_y in 1:$P
                            if ext_mask[α_x, α_y, ix, iy]
                                wt = w_vel * w_spatial_x * _sv_get(w, α_y)
                                val = f[β, γ, δ, α_x, α_y, b]
                                sum_y += val * wt
                                wt_y += wt
                                min_y = min(min_y, val)
                            end
                        end
                        sh_w[β, γ, δ, α_x] = sum_y
                        sh_wt[β, γ, δ, α_x] = wt_y
                        sh_min[β, γ, δ, α_x] = min_y
                    end
                end
                @synchronize

                $(red_exprs_m...)

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    ct = cell_type[ix, iy]
                    if ct != Int8(0) && β == 1 && γ == 1 && δ == 1 && α_x == 1
                        sum_total = sh_w[1, 1, 1, 1]
                        sum_w = sh_wt[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        f_bar = ct == Int8(2) ? (sum_total * FT($inv_norm)) : (sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT))

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    ct = cell_type[ix, iy]
                    if ct == Int8(0)
                        for α_y in 1:$P
                            f[β, γ, δ, α_x, α_y, b] = zero(FT)
                        end
                    elseif ct == Int8(2)
                        if sh_min[1, 1, 1, 1] < zero(FT)
                            theta = sh_w[1, 1, 1, 1]
                            f_bar = sh_w[2, 1, 1, 1]
                            for α_y in 1:$P
                                val = f[β, γ, δ, α_x, α_y, b]
                                @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                            end
                        end
                    else
                        if sh_min[1, 1, 1, 1] < zero(FT)
                            theta = sh_w[1, 1, 1, 1]
                            f_bar = sh_w[2, 1, 1, 1]
                            for α_y in 1:$P
                                if ext_mask[α_x, α_y, ix, iy]
                                    val = f[β, γ, δ, α_x, α_y, b]
                                    @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                                else
                                    f[β, γ, δ, α_x, α_y, b] = zero(FT)
                                end
                            end
                        else
                            for α_y in 1:$P
                                if !ext_mask[α_x, α_y, ix, iy]
                                    f[β, γ, δ, α_x, α_y, b] = zero(FT)
                                end
                            end
                        end
                    end
                end
            end

            """
                zhang_shu_limiter_2d!(f_array, basis, n_active; eps_tiny=1e-10)
                zhang_shu_limiter_2d!(pool, basis, n_active; eps_tiny=1e-10)

            Apply the branchless Zhang-Shu positivity limiter to all active 5D elements in 2D3V.
            Conserves cell-integrated ion mass to machine precision while enforcing f >= 0.
            """
            function zhang_shu_limiter_2d!(f_array::AbstractArray{FT, 6}, basis::GLLBasis{$P, FT}, n_active::Int; eps_tiny::Real = 1.0e-10) where {FT}
                if _use_native_cpu(f_array)
                    cpu_limiter_2d!(f_array, basis, n_active, FT(eps_tiny))
                    return nothing
                end
                Pv = size(f_array, 1)
                if Pv != $P
                    if Pv == 2
                        return zhang_shu_limiter_2d!(f_array, basis, gll_basis(Val(2), FT), n_active; eps_tiny = eps_tiny)
                    elseif Pv == 3
                        return zhang_shu_limiter_2d!(f_array, basis, gll_basis(Val(3), FT), n_active; eps_tiny = eps_tiny)
                    elseif Pv == 4
                        return zhang_shu_limiter_2d!(f_array, basis, gll_basis(Val(4), FT), n_active; eps_tiny = eps_tiny)
                    elseif Pv == 5
                        return zhang_shu_limiter_2d!(f_array, basis, gll_basis(Val(5), FT), n_active; eps_tiny = eps_tiny)
                    end
                    return _throw_unsupported_pv_lim(Pv)
                end
                backend = get_backend(f_array)
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange = ($P, $P, $P, $P * n_active))
                return nothing
            end

            function zhang_shu_limiter_2d!(
                    f_array::AbstractArray{FT, 6}, basis::GLLBasis{$P, FT}, n_active::Int,
                    ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
                ) where {FT}
                if ext_mask === nothing
                    return zhang_shu_limiter_2d!(f_array, basis, n_active; eps_tiny = eps_tiny)
                end
                if _use_native_cpu(f_array, ext_mask, cell_type, block_coords)
                    cpu_limiter_2d!(f_array, basis, n_active, FT(eps_tiny), ext_mask, cell_type, block_coords)
                    return nothing
                end
                Pv = size(f_array, 1)
                if Pv != $P
                    if Pv == 2
                        return zhang_shu_limiter_2d!(f_array, basis, gll_basis(Val(2), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
                    elseif Pv == 3
                        return zhang_shu_limiter_2d!(f_array, basis, gll_basis(Val(3), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
                    elseif Pv == 4
                        return zhang_shu_limiter_2d!(f_array, basis, gll_basis(Val(4), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
                    elseif Pv == 5
                        return zhang_shu_limiter_2d!(f_array, basis, gll_basis(Val(5), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
                    end
                    return _throw_unsupported_pv_lim(Pv)
                end
                backend = get_backend(f_array)
                kernel! = $(kname_m)(backend, ($P, $P, $P, $P))
                kernel!(f_array, basis, n_active, FT(eps_tiny), ext_mask, cell_type, block_coords; ndrange = ($P, $P, $P, $P * n_active))
                return nothing
            end
        end
    )
end

macro _limiter_2d_pair_kernels(P, Pv)
    (P isa Integer && Pv isa Integer) || error("@_limiter_2d_pair_kernels requires integer literals")
    kname = Symbol("zhang_shu_limiter_2d_kernel_", P, "_", Pv)
    kname_m = Symbol("zhang_shu_limiter_2d_masked_kernel_", P, "_", Pv)
    inv_norm = 1.0 / (2.0^5)
    red_exprs = _zhang_shu_tree_reduce_exprs(Pv, P, false)
    red_exprs_m = _zhang_shu_tree_reduce_exprs(Pv, P, true)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    @Const(basis_v::GLLBasis{$Pv, FT}),
                    n_active::Int,
                    eps_tiny::FT
                ) where {FT}
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_min = @localmem FT ($Pv, $Pv, $Pv, $P)

                @inbounds begin
                    w = basis.w
                    wv = basis_v.w
                    w_spatial_x = _sv_get(w, α_x)
                    w_vel = _sv_get(wv, β) * _sv_get(wv, γ) * _sv_get(wv, δ)

                    sum_y = zero(FT)
                    min_y = f[β, γ, δ, α_x, 1, b]
                    for α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, b]
                        sum_y += val * (w_vel * w_spatial_x * _sv_get(w, α_y))
                        min_y = min(min_y, val)
                    end

                    sh_w[β, γ, δ, α_x] = sum_y
                    sh_min[β, γ, δ, α_x] = min_y
                end
                @synchronize

                $(red_exprs...)

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    @inbounds begin
                        sum_total = sh_w[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        f_bar = sum_total * FT($inv_norm)

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds if sh_min[1, 1, 1, 1] < zero(FT)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[2, 1, 1, 1]

                    for α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, b]
                        @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                    end
                end
            end

            @kernel unsafe_indices = true function $(kname_m)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    @Const(basis_v::GLLBasis{$Pv, FT}),
                    n_active::Int,
                    eps_tiny::FT,
                    @Const(ext_mask),
                    @Const(cell_type),
                    @Const(block_coords)
                ) where {FT}
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_wt = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_min = @localmem FT ($Pv, $Pv, $Pv, $P)

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    ct = cell_type[ix, iy]

                    if ct == Int8(2)
                        w = basis.w
                        wv = basis_v.w
                        w_spatial_x = _sv_get(w, α_x)
                        w_vel = _sv_get(wv, β) * _sv_get(wv, γ) * _sv_get(wv, δ)
                        sum_y = zero(FT)
                        min_y = f[β, γ, δ, α_x, 1, b]
                        for α_y in 1:$P
                            val = f[β, γ, δ, α_x, α_y, b]
                            sum_y += val * (w_vel * w_spatial_x * _sv_get(w, α_y))
                            min_y = min(min_y, val)
                        end
                        sh_w[β, γ, δ, α_x] = sum_y
                        sh_wt[β, γ, δ, α_x] = zero(FT)
                        sh_min[β, γ, δ, α_x] = min_y
                    elseif ct == Int8(1)
                        w = basis.w
                        wv = basis_v.w
                        w_spatial_x = _sv_get(w, α_x)
                        w_vel = _sv_get(wv, β) * _sv_get(wv, γ) * _sv_get(wv, δ)
                        sum_y = zero(FT)
                        wt_y = zero(FT)
                        min_y = typemax(FT)
                        for α_y in 1:$P
                            if ext_mask[α_x, α_y, ix, iy]
                                wt = w_vel * w_spatial_x * _sv_get(w, α_y)
                                val = f[β, γ, δ, α_x, α_y, b]
                                sum_y += val * wt
                                wt_y += wt
                                min_y = min(min_y, val)
                            end
                        end
                        sh_w[β, γ, δ, α_x] = sum_y
                        sh_wt[β, γ, δ, α_x] = wt_y
                        sh_min[β, γ, δ, α_x] = min_y
                    end
                end
                @synchronize

                $(red_exprs_m...)

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    ct = cell_type[ix, iy]
                    if ct != Int8(0) && β == 1 && γ == 1 && δ == 1 && α_x == 1
                        sum_total = sh_w[1, 1, 1, 1]
                        sum_w = sh_wt[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        f_bar = ct == Int8(2) ? (sum_total * FT($inv_norm)) : (sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT))

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    ct = cell_type[ix, iy]
                    if ct == Int8(0)
                        for α_y in 1:$P
                            f[β, γ, δ, α_x, α_y, b] = zero(FT)
                        end
                    elseif ct == Int8(2)
                        if sh_min[1, 1, 1, 1] < zero(FT)
                            theta = sh_w[1, 1, 1, 1]
                            f_bar = sh_w[2, 1, 1, 1]
                            for α_y in 1:$P
                                val = f[β, γ, δ, α_x, α_y, b]
                                @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                            end
                        end
                    else
                        if sh_min[1, 1, 1, 1] < zero(FT)
                            theta = sh_w[1, 1, 1, 1]
                            f_bar = sh_w[2, 1, 1, 1]
                            for α_y in 1:$P
                                if ext_mask[α_x, α_y, ix, iy]
                                    val = f[β, γ, δ, α_x, α_y, b]
                                    @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                                else
                                    f[β, γ, δ, α_x, α_y, b] = zero(FT)
                                end
                            end
                        else
                            for α_y in 1:$P
                                if !ext_mask[α_x, α_y, ix, iy]
                                    f[β, γ, δ, α_x, α_y, b] = zero(FT)
                                end
                            end
                        end
                    end
                end
            end

            function zhang_shu_limiter_2d!(
                    f_array::AbstractArray{FT, 6}, basis::GLLBasis{$P, FT}, basis_v::GLLBasis{$Pv, FT},
                    n_active::Int; eps_tiny::Real = 1.0e-10
                ) where {FT}
                if _use_native_cpu(f_array)
                    cpu_limiter_2d!(f_array, basis, n_active, FT(eps_tiny), basis_v)
                    return nothing
                end
                backend = get_backend(f_array)
                kernel! = $(kname)(backend, ($Pv, $Pv, $Pv, $P))
                kernel!(f_array, basis, basis_v, n_active, FT(eps_tiny); ndrange = ($Pv, $Pv, $Pv, $P * n_active))
                return nothing
            end

            function zhang_shu_limiter_2d!(
                    f_array::AbstractArray{FT, 6}, basis::GLLBasis{$P, FT}, basis_v::GLLBasis{$Pv, FT},
                    n_active::Int, ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
                ) where {FT}
                if ext_mask === nothing
                    return zhang_shu_limiter_2d!(f_array, basis, basis_v, n_active; eps_tiny = eps_tiny)
                end
                if _use_native_cpu(f_array, ext_mask, cell_type, block_coords)
                    cpu_limiter_2d!(f_array, basis, n_active, FT(eps_tiny), basis_v, ext_mask, cell_type, block_coords)
                    return nothing
                end
                backend = get_backend(f_array)
                kernel! = $(kname_m)(backend, ($Pv, $Pv, $Pv, $P))
                kernel!(f_array, basis, basis_v, n_active, FT(eps_tiny), ext_mask, cell_type, block_coords; ndrange = ($Pv, $Pv, $Pv, $P * n_active))
                return nothing
            end
        end
    )
end

# ------------------------------------------------------------------------------
# 3D3V limiter
# ------------------------------------------------------------------------------
macro _limiter_3d_kernels(P)
    P isa Integer || error("@_limiter_3d_kernels requires an integer literal")
    kname = Symbol("zhang_shu_limiter_3d_kernel_", P)
    kname_m = Symbol("zhang_shu_limiter_3d_masked_kernel_", P)
    inv_norm = 1.0 / (2.0^6)
    red_exprs = _zhang_shu_tree_reduce_exprs(P, P, false)
    red_exprs_m = _zhang_shu_tree_reduce_exprs(P, P, true)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    n_active::Int,
                    eps_tiny::FT
                ) where {FT}
                # One workgroup per 6D element b
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                @inbounds begin
                    w = basis.w
                    w_spatial_x = _sv_get(w, α_x)
                    w_vel = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ)

                    sum_yz = zero(FT)
                    min_yz = f[β, γ, δ, α_x, 1, 1, b]
                    for α_z in 1:$P
                        wz = _sv_get(w, α_z)
                        for α_y in 1:$P
                            val = f[β, γ, δ, α_x, α_y, α_z, b]
                            sum_yz += val * (w_vel * w_spatial_x * _sv_get(w, α_y) * wz)
                            min_yz = min(min_yz, val)
                        end
                    end

                    sh_w[β, γ, δ, α_x] = sum_yz
                    sh_min[β, γ, δ, α_x] = min_yz
                end
                @synchronize

                $(red_exprs...)

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    @inbounds begin
                        sum_total = sh_w[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        # The integral of weights over [-1, 1]⁶ is 2⁶
                        f_bar = sum_total * FT($inv_norm)

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds if sh_min[1, 1, 1, 1] < zero(FT)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[2, 1, 1, 1]

                    for α_z in 1:$P, α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, α_z, b]
                        @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                    end
                end
            end

            @kernel unsafe_indices = true function $(kname_m)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    n_active::Int,
                    eps_tiny::FT,
                    @Const(ext_mask),
                    @Const(cell_type),
                    @Const(block_coords)
                ) where {FT}
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_wt = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    iz = Int(block_coords[3, b])
                    ct = cell_type[ix, iy, iz]

                    if ct == Int8(2)
                        w = basis.w
                        w_spatial_x = _sv_get(w, α_x)
                        w_vel = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ)
                        sum_yz = zero(FT)
                        min_yz = f[β, γ, δ, α_x, 1, 1, b]
                        for α_z in 1:$P
                            wz = _sv_get(w, α_z)
                            for α_y in 1:$P
                                val = f[β, γ, δ, α_x, α_y, α_z, b]
                                sum_yz += val * (w_vel * w_spatial_x * _sv_get(w, α_y) * wz)
                                min_yz = min(min_yz, val)
                            end
                        end
                        sh_w[β, γ, δ, α_x] = sum_yz
                        sh_wt[β, γ, δ, α_x] = zero(FT)
                        sh_min[β, γ, δ, α_x] = min_yz
                    elseif ct == Int8(1)
                        w = basis.w
                        w_spatial_x = _sv_get(w, α_x)
                        w_vel = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ)
                        sum_yz = zero(FT)
                        wt_yz = zero(FT)
                        min_yz = typemax(FT)
                        for α_z in 1:$P
                            wz = _sv_get(w, α_z)
                            for α_y in 1:$P
                                if ext_mask[α_x, α_y, α_z, ix, iy, iz]
                                    wt = w_vel * w_spatial_x * _sv_get(w, α_y) * wz
                                    val = f[β, γ, δ, α_x, α_y, α_z, b]
                                    sum_yz += val * wt
                                    wt_yz += wt
                                    min_yz = min(min_yz, val)
                                end
                            end
                        end
                        sh_w[β, γ, δ, α_x] = sum_yz
                        sh_wt[β, γ, δ, α_x] = wt_yz
                        sh_min[β, γ, δ, α_x] = min_yz
                    end
                end
                @synchronize

                $(red_exprs_m...)

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    iz = Int(block_coords[3, b])
                    ct = cell_type[ix, iy, iz]
                    if ct != Int8(0) && β == 1 && γ == 1 && δ == 1 && α_x == 1
                        sum_total = sh_w[1, 1, 1, 1]
                        sum_w = sh_wt[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        f_bar = ct == Int8(2) ? (sum_total * FT($inv_norm)) : (sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT))

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    iz = Int(block_coords[3, b])
                    ct = cell_type[ix, iy, iz]
                    if ct == Int8(0)
                        for α_z in 1:$P, α_y in 1:$P
                            f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
                        end
                    elseif ct == Int8(2)
                        if sh_min[1, 1, 1, 1] < zero(FT)
                            theta = sh_w[1, 1, 1, 1]
                            f_bar = sh_w[2, 1, 1, 1]
                            for α_z in 1:$P, α_y in 1:$P
                                val = f[β, γ, δ, α_x, α_y, α_z, b]
                                @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                            end
                        end
                    else
                        if sh_min[1, 1, 1, 1] < zero(FT)
                            theta = sh_w[1, 1, 1, 1]
                            f_bar = sh_w[2, 1, 1, 1]
                            for α_z in 1:$P, α_y in 1:$P
                                if ext_mask[α_x, α_y, α_z, ix, iy, iz]
                                    val = f[β, γ, δ, α_x, α_y, α_z, b]
                                    @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                                else
                                    f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
                                end
                            end
                        else
                            for α_z in 1:$P, α_y in 1:$P
                                if !ext_mask[α_x, α_y, α_z, ix, iy, iz]
                                    f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
                                end
                            end
                        end
                    end
                end
            end

            """
                zhang_shu_limiter_3d!(f_array, basis, n_active; eps_tiny=1e-10)
                zhang_shu_limiter_3d!(pool, basis, n_active; eps_tiny=1e-10)

            Apply the branchless Zhang-Shu positivity limiter to all active 6D elements in 3D3V.
            Preserves total ion mass while strictly ensuring f >= 0.
            """
            function zhang_shu_limiter_3d!(f_array::AbstractArray{FT, 7}, basis::GLLBasis{$P, FT}, n_active::Int; eps_tiny::Real = 1.0e-10) where {FT}
                if _use_native_cpu(f_array)
                    cpu_limiter_3d!(f_array, basis, n_active, FT(eps_tiny))
                    return nothing
                end
                Pv = size(f_array, 1)
                if Pv != $P
                    if Pv == 2
                        return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(2), FT), n_active; eps_tiny = eps_tiny)
                    elseif Pv == 3
                        return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(3), FT), n_active; eps_tiny = eps_tiny)
                    elseif Pv == 4
                        return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(4), FT), n_active; eps_tiny = eps_tiny)
                    elseif Pv == 5
                        return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(5), FT), n_active; eps_tiny = eps_tiny)
                    else
                        return _throw_unsupported_pv_lim(Pv)
                    end
                end
                backend = get_backend(f_array)
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange = ($P, $P, $P, $P * n_active))
                return nothing
            end

            function zhang_shu_limiter_3d!(
                    f_array::AbstractArray{FT, 7}, basis::GLLBasis{$P, FT}, n_active::Int,
                    ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
                ) where {FT}
                if ext_mask === nothing
                    return zhang_shu_limiter_3d!(f_array, basis, n_active; eps_tiny = eps_tiny)
                end
                if _use_native_cpu(f_array, ext_mask, cell_type, block_coords)
                    cpu_limiter_3d!(f_array, basis, n_active, FT(eps_tiny), ext_mask, cell_type, block_coords)
                    return nothing
                end
                Pv = size(f_array, 1)
                if Pv != $P
                    if Pv == 2
                        return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(2), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
                    elseif Pv == 3
                        return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(3), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
                    elseif Pv == 4
                        return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(4), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
                    elseif Pv == 5
                        return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(5), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
                    else
                        return _throw_unsupported_pv_lim(Pv)
                    end
                end
                backend = get_backend(f_array)
                kernel! = $(kname_m)(backend, ($P, $P, $P, $P))
                kernel!(f_array, basis, n_active, FT(eps_tiny), ext_mask, cell_type, block_coords; ndrange = ($P, $P, $P, $P * n_active))
                return nothing
            end
        end
    )
end

macro _limiter_3d_pair_kernels(P, Pv)
    (P isa Integer && Pv isa Integer) || error("@_limiter_3d_pair_kernels requires integer literals")
    kname = Symbol("zhang_shu_limiter_3d_kernel_", P, "_", Pv)
    kname_m = Symbol("zhang_shu_limiter_3d_masked_kernel_", P, "_", Pv)
    inv_norm = 1.0 / (2.0^6)
    red_exprs = _zhang_shu_tree_reduce_exprs(Pv, P, false)
    red_exprs_m = _zhang_shu_tree_reduce_exprs(Pv, P, true)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    @Const(basis_v::GLLBasis{$Pv, FT}),
                    n_active::Int,
                    eps_tiny::FT
                ) where {FT}
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_min = @localmem FT ($Pv, $Pv, $Pv, $P)

                @inbounds begin
                    w = basis.w
                    wv = basis_v.w
                    w_spatial_x = _sv_get(w, α_x)
                    w_vel = _sv_get(wv, β) * _sv_get(wv, γ) * _sv_get(wv, δ)

                    sum_yz = zero(FT)
                    min_yz = f[β, γ, δ, α_x, 1, 1, b]
                    for α_z in 1:$P
                        wz = _sv_get(w, α_z)
                        for α_y in 1:$P
                            val = f[β, γ, δ, α_x, α_y, α_z, b]
                            sum_yz += val * (w_vel * w_spatial_x * _sv_get(w, α_y) * wz)
                            min_yz = min(min_yz, val)
                        end
                    end

                    sh_w[β, γ, δ, α_x] = sum_yz
                    sh_min[β, γ, δ, α_x] = min_yz
                end
                @synchronize

                $(red_exprs...)

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    @inbounds begin
                        sum_total = sh_w[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        f_bar = sum_total * FT($inv_norm)

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds if sh_min[1, 1, 1, 1] < zero(FT)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[2, 1, 1, 1]

                    for α_z in 1:$P, α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, α_z, b]
                        @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                    end
                end
            end

            @kernel unsafe_indices = true function $(kname_m)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    @Const(basis_v::GLLBasis{$Pv, FT}),
                    n_active::Int,
                    eps_tiny::FT,
                    @Const(ext_mask),
                    @Const(cell_type),
                    @Const(block_coords)
                ) where {FT}
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh_w = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_wt = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_min = @localmem FT ($Pv, $Pv, $Pv, $P)

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    iz = Int(block_coords[3, b])
                    ct = cell_type[ix, iy, iz]

                    if ct == Int8(2)
                        w = basis.w
                        wv = basis_v.w
                        w_spatial_x = _sv_get(w, α_x)
                        w_vel = _sv_get(wv, β) * _sv_get(wv, γ) * _sv_get(wv, δ)
                        sum_yz = zero(FT)
                        min_yz = f[β, γ, δ, α_x, 1, 1, b]
                        for α_z in 1:$P
                            wz = _sv_get(w, α_z)
                            for α_y in 1:$P
                                val = f[β, γ, δ, α_x, α_y, α_z, b]
                                sum_yz += val * (w_vel * w_spatial_x * _sv_get(w, α_y) * wz)
                                min_yz = min(min_yz, val)
                            end
                        end
                        sh_w[β, γ, δ, α_x] = sum_yz
                        sh_wt[β, γ, δ, α_x] = zero(FT)
                        sh_min[β, γ, δ, α_x] = min_yz
                    elseif ct == Int8(1)
                        w = basis.w
                        wv = basis_v.w
                        w_spatial_x = _sv_get(w, α_x)
                        w_vel = _sv_get(wv, β) * _sv_get(wv, γ) * _sv_get(wv, δ)
                        sum_yz = zero(FT)
                        wt_yz = zero(FT)
                        min_yz = typemax(FT)
                        for α_z in 1:$P
                            wz = _sv_get(w, α_z)
                            for α_y in 1:$P
                                if ext_mask[α_x, α_y, α_z, ix, iy, iz]
                                    wt = w_vel * w_spatial_x * _sv_get(w, α_y) * wz
                                    val = f[β, γ, δ, α_x, α_y, α_z, b]
                                    sum_yz += val * wt
                                    wt_yz += wt
                                    min_yz = min(min_yz, val)
                                end
                            end
                        end
                        sh_w[β, γ, δ, α_x] = sum_yz
                        sh_wt[β, γ, δ, α_x] = wt_yz
                        sh_min[β, γ, δ, α_x] = min_yz
                    end
                end
                @synchronize

                $(red_exprs_m...)

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    iz = Int(block_coords[3, b])
                    ct = cell_type[ix, iy, iz]
                    if ct != Int8(0) && β == 1 && γ == 1 && δ == 1 && α_x == 1
                        sum_total = sh_w[1, 1, 1, 1]
                        sum_w = sh_wt[1, 1, 1, 1]
                        f_min = sh_min[1, 1, 1, 1]
                        f_bar = ct == Int8(2) ? (sum_total * FT($inv_norm)) : (sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT))

                        theta = one(FT)
                        if f_min < zero(FT) && f_bar > zero(FT)
                            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                        elseif f_bar <= zero(FT)
                            theta = zero(FT)
                        end

                        sh_w[1, 1, 1, 1] = theta
                        sh_w[2, 1, 1, 1] = f_bar
                        sh_min[1, 1, 1, 1] = f_min
                    end
                end
                @synchronize

                @inbounds begin
                    ix = Int(block_coords[1, b])
                    iy = Int(block_coords[2, b])
                    iz = Int(block_coords[3, b])
                    ct = cell_type[ix, iy, iz]
                    if ct == Int8(0)
                        for α_z in 1:$P, α_y in 1:$P
                            f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
                        end
                    elseif ct == Int8(2)
                        if sh_min[1, 1, 1, 1] < zero(FT)
                            theta = sh_w[1, 1, 1, 1]
                            f_bar = sh_w[2, 1, 1, 1]
                            for α_z in 1:$P, α_y in 1:$P
                                val = f[β, γ, δ, α_x, α_y, α_z, b]
                                @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                            end
                        end
                    else
                        if sh_min[1, 1, 1, 1] < zero(FT)
                            theta = sh_w[1, 1, 1, 1]
                            f_bar = sh_w[2, 1, 1, 1]
                            for α_z in 1:$P, α_y in 1:$P
                                if ext_mask[α_x, α_y, α_z, ix, iy, iz]
                                    val = f[β, γ, δ, α_x, α_y, α_z, b]
                                    @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                                else
                                    f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
                                end
                            end
                        else
                            for α_z in 1:$P, α_y in 1:$P
                                if !ext_mask[α_x, α_y, α_z, ix, iy, iz]
                                    f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
                                end
                            end
                        end
                    end
                end
            end

            function zhang_shu_limiter_3d!(
                    f_array::AbstractArray{FT, 7}, basis::GLLBasis{$P, FT}, basis_v::GLLBasis{$Pv, FT},
                    n_active::Int; eps_tiny::Real = 1.0e-10
                ) where {FT}
                if _use_native_cpu(f_array)
                    cpu_limiter_3d!(f_array, basis, n_active, FT(eps_tiny), basis_v)
                    return nothing
                end
                backend = get_backend(f_array)
                kernel! = $(kname)(backend, ($Pv, $Pv, $Pv, $P))
                kernel!(f_array, basis, basis_v, n_active, FT(eps_tiny); ndrange = ($Pv, $Pv, $Pv, $P * n_active))
                return nothing
            end

            function zhang_shu_limiter_3d!(
                    f_array::AbstractArray{FT, 7}, basis::GLLBasis{$P, FT}, basis_v::GLLBasis{$Pv, FT},
                    n_active::Int, ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
                ) where {FT}
                if ext_mask === nothing
                    return zhang_shu_limiter_3d!(f_array, basis, basis_v, n_active; eps_tiny = eps_tiny)
                end
                if _use_native_cpu(f_array, ext_mask, cell_type, block_coords)
                    cpu_limiter_3d!(f_array, basis, n_active, FT(eps_tiny), basis_v, ext_mask, cell_type, block_coords)
                    return nothing
                end
                backend = get_backend(f_array)
                kernel! = $(kname_m)(backend, ($Pv, $Pv, $Pv, $P))
                kernel!(f_array, basis, basis_v, n_active, FT(eps_tiny), ext_mask, cell_type, block_coords; ndrange = ($Pv, $Pv, $Pv, $P * n_active))
                return nothing
            end
        end
    )
end

@_limiter_1d_kernels 2
@_limiter_1d_kernels 3
@_limiter_1d_kernels 4
@_limiter_1d_kernels 5

@_limiter_2d_kernels 2
@_limiter_2d_kernels 3
@_limiter_2d_kernels 4
@_limiter_2d_kernels 5

@_limiter_2d_pair_kernels 3 2
@_limiter_2d_pair_kernels 4 2
@_limiter_2d_pair_kernels 4 3
@_limiter_2d_pair_kernels 5 2
@_limiter_2d_pair_kernels 5 3
@_limiter_2d_pair_kernels 5 4

zhang_shu_limiter_2d!(
    f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, ::GLLBasis{P, FT},
    n_active::Int; eps_tiny::Real = 1.0e-10
) where {P, FT} =
    zhang_shu_limiter_2d!(f_array, basis, n_active; eps_tiny = eps_tiny)

zhang_shu_limiter_2d!(
    f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, ::GLLBasis{P, FT},
    n_active::Int, ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
) where {P, FT} =
    zhang_shu_limiter_2d!(f_array, basis, n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)

@_limiter_3d_kernels 2
@_limiter_3d_kernels 3
@_limiter_3d_kernels 4
@_limiter_3d_kernels 5

@_limiter_3d_pair_kernels 3 2
@_limiter_3d_pair_kernels 4 2
@_limiter_3d_pair_kernels 4 3
@_limiter_3d_pair_kernels 5 2
@_limiter_3d_pair_kernels 5 3
@_limiter_3d_pair_kernels 5 4

zhang_shu_limiter_3d!(
    f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, ::GLLBasis{P, FT},
    n_active::Int; eps_tiny::Real = 1.0e-10
) where {P, FT} =
    zhang_shu_limiter_3d!(f_array, basis, n_active; eps_tiny = eps_tiny)

zhang_shu_limiter_3d!(
    f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, ::GLLBasis{P, FT},
    n_active::Int, ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
) where {P, FT} =
    zhang_shu_limiter_3d!(f_array, basis, n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)

const zhang_shu_limiter_kernel! = zhang_shu_limiter_kernel_4
const zhang_shu_limiter_2d_kernel! = zhang_shu_limiter_2d_kernel_4
const zhang_shu_limiter_3d_kernel! = zhang_shu_limiter_3d_kernel_4

zhang_shu_limiter!(pool::PhaseSpacePool1D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    zhang_shu_limiter!(pool.f, basis, n_active; kwargs...)

zhang_shu_limiter_2d!(pool::PhaseSpacePool2D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    zhang_shu_limiter_2d!(pool.f, basis, n_active; kwargs...)

zhang_shu_limiter_3d!(pool::PhaseSpacePool3D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    zhang_shu_limiter_3d!(pool.f, basis, n_active; kwargs...)

# ------------------------------------------------------------------------------
# Subcell GLL Positivity-Preserving Limiter
#
# Resolves the spurious thermal heating (+31% on β_∥ = 1 Maxwellians at P = 3)
# caused by cell-wide 4D/5D/6D Zhang–Shu scaling. Operates in two conservative
# stages per phase-space block:
#   Stage 1: Spatial-fiber limiting at fixed velocity node (β, γ, δ). Since all
#            spatial nodes at fixed (β, γ, δ) share the exact same velocity v,
#            this preserves cell-integrated mass, momentum, AND kinetic energy
#            to machine precision.
#   Stage 2: Local 6-neighbor GLL subcell positive-mass redistribution in 3D
#            velocity space at each spatial node α (conserving the point-wise
#            spatial density n(x_α) and borrowing only from immediate subcell
#            neighbors at distance Δv/P), with slice/block fallback only if an
#            entire velocity neighborhood has negative mean.
# ------------------------------------------------------------------------------

@_fma @inline function _subcell_velocity_slice!(
        f::AbstractArray{FT}, base::Int, wv, eps_tiny::FT, ::Val{Pv}
    ) where {FT, Pv}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        # Fast check on this Pv^3 velocity slice: skip if all >= 0, or fast-fail if all <= 0.
        v0 = f[base + 1]
        s_min = v0
        s_max = v0
        @simd for k in 2:stride_v
            vk = f[base + k]
            s_min = min(s_min, vk)
            s_max = max(s_max, vk)
        end
        s_min >= zero(FT) && return false
        s_max <= zero(FT) && return true

        # Up to two rounds of isotropic 6-neighbor positive-mass subcell redistribution.
        # Exit immediately after round 1 if every negative node was fully repaired.
        for round in 1:2
            still_neg_round = false
            for δ in 1:Pv
                wd = wv[δ]
                off_d = base + (δ - 1) * stride_z
                for γ in 1:Pv
                    wg = wv[γ]
                    wgd = wg * wd
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        i = off_gd + β
                        val = f[i]
                        val >= zero(FT) && continue
                        wb = wv[β]
                        w_i = wb * wgd
                        D = -val * w_i

                        v1 = β > 1 ? f[i - 1] : zero(FT)
                        v2 = β < Pv ? f[i + 1] : zero(FT)
                        v3 = γ > 1 ? f[i - Pv] : zero(FT)
                        v4 = γ < Pv ? f[i + Pv] : zero(FT)
                        v5 = δ > 1 ? f[i - stride_z] : zero(FT)
                        v6 = δ < Pv ? f[i + stride_z] : zero(FT)

                        m_tot = zero(FT)
                        v1 > zero(FT) && (m_tot = m_tot + v1 * (wv[β - 1] * wgd))
                        v2 > zero(FT) && (m_tot = m_tot + v2 * (wv[β + 1] * wgd))
                        v3 > zero(FT) && (m_tot = m_tot + v3 * (wb * wv[γ - 1] * wd))
                        v4 > zero(FT) && (m_tot = m_tot + v4 * (wb * wv[γ + 1] * wd))
                        v5 > zero(FT) && (m_tot = m_tot + v5 * (wb * wg * wv[δ - 1]))
                        v6 > zero(FT) && (m_tot = m_tot + v6 * (wb * wg * wv[δ + 1]))

                        if m_tot > D
                            keep = one(FT) - D / m_tot
                            v1 > zero(FT) && (f[i - 1] = v1 * keep)
                            v2 > zero(FT) && (f[i + 1] = v2 * keep)
                            v3 > zero(FT) && (f[i - Pv] = v3 * keep)
                            v4 > zero(FT) && (f[i + Pv] = v4 * keep)
                            v5 > zero(FT) && (f[i - stride_z] = v5 * keep)
                            v6 > zero(FT) && (f[i + stride_z] = v6 * keep)
                            f[i] = zero(FT)
                        elseif m_tot > zero(FT)
                            v1 > zero(FT) && (f[i - 1] = zero(FT))
                            v2 > zero(FT) && (f[i + 1] = zero(FT))
                            v3 > zero(FT) && (f[i - Pv] = zero(FT))
                            v4 > zero(FT) && (f[i + Pv] = zero(FT))
                            v5 > zero(FT) && (f[i - stride_z] = zero(FT))
                            v6 > zero(FT) && (f[i + stride_z] = zero(FT))
                            new_val = val + m_tot / w_i
                            f[i] = new_val
                            still_neg_round |= (new_val < zero(FT))
                        else
                            still_neg_round = true
                        end
                    end
                end
            end
            !still_neg_round && return false
            round == 2 && break
        end

        # Some node remained negative after 2 rounds: compute slice min & mean.
        s_min2 = f[base + 1]
        @simd for k in 2:stride_v
            s_min2 = min(s_min2, f[base + k])
        end
        s_min2 >= zero(FT) && return false

        sum_w = zero(FT)
        for δ in 1:Pv
            wd = wv[δ]
            off_d = base + (δ - 1) * stride_z
            for γ in 1:Pv
                wgd = wv[γ] * wd
                off_gd = off_d + (γ - 1) * Pv
                for β in 1:Pv
                    sum_w = sum_w + f[off_gd + β] * (wv[β] * wgd)
                end
            end
        end

        f_bar = sum_w * FT(0.125)
        if f_bar > zero(FT)
            denom = f_bar - s_min2
            theta = denom > zero(FT) ? min(one(FT), f_bar / denom) : one(FT)
            @simd for k in 1:stride_v
                val = f[base + k]
                f[base + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
            end
            return false
        end
        return true
    end
end

@inline _sp_weight_flat(w, idx::Int, ::Val{P}, ::Val{1}) where {P} = @inbounds w[idx + 1]
@inline function _sp_weight_flat(w, idx::Int, ::Val{P}, ::Val{2}) where {P}
    ix = idx % P + 1
    iy = idx ÷ P + 1
    return @inbounds w[ix] * w[iy]
end
@inline function _sp_weight_flat(w, idx::Int, ::Val{P}, ::Val{3}) where {P}
    ix = idx % P + 1
    t = idx ÷ P
    iy = t % P + 1
    iz = t ÷ P + 1
    return @inbounds w[ix] * w[iy] * w[iz]
end

@_fma @inline function _subcell_block_nd!(
        f::AbstractArray{FT}, w, wv, b::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND}
    ) where {FT, P, Pv, ND}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        nsp = P^ND
        n_blk = nsp * stride_v
        base_b = (b - 1) * n_blk

        f_min_blk = f[base_b + 1]
        @simd for k in 2:n_blk
            f_min_blk = min(f_min_blk, f[base_b + k])
        end
        f_min_blk >= zero(FT) && return nothing

        inv_sp = FT(1 / 2^ND)
        any_neg_after_sp = false
        for gd in 0:(stride_z - 1)
            off = base_b + gd * Pv
            f_min_v = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off + β]), vpv))
            for s in 1:(nsp - 1)
                off_s = off + s * stride_v
                row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                f_min_v = min.(f_min_v, row_s)
            end
            has_neg = false
            for β in 1:Pv
                has_neg |= (f_min_v[β] < zero(FT))
            end
            !has_neg && continue

            s_w_v = zero(SVector{Pv, FT})
            for s in 0:(nsp - 1)
                ws = _sp_weight_flat(w, s, vp, vnd)
                off_s = off + s * stride_v
                row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                s_w_v = s_w_v .+ row_s .* ws
            end
            f_bar_v = s_w_v .* inv_sp

            for β in 1:Pv
                f_min_sp = f_min_v[β]
                f_min_sp >= zero(FT) && continue
                f_bar_sp = f_bar_v[β]
                if f_bar_sp > zero(FT)
                    denom = f_bar_sp - f_min_sp
                    theta = denom > zero(FT) ? min(one(FT), f_bar_sp / denom) : one(FT)
                    for s in 0:(nsp - 1)
                        i = off + s * stride_v + β
                        val = f[i]
                        f[i] = max(zero(FT), theta * (val - f_bar_sp) + f_bar_sp)
                    end
                else
                    any_neg_after_sp = true
                end
            end
        end
        !any_neg_after_sp && return nothing

        still_neg = false
        for idx in 0:(nsp - 1)
            still_neg |= _subcell_velocity_slice!(f, base_b + idx * stride_v, wv, eps_tiny, vpv)
        end
        !still_neg && return nothing

        sum_w = zero(FT)
        f_min = f[base_b + 1]
        for s in 0:(nsp - 1)
            ws = _sp_weight_flat(w, s, vp, vnd)
            off_s = base_b + s * stride_v
            for δ in 1:Pv
                wd = wv[δ] * ws
                off_d = off_s + (δ - 1) * stride_z
                for γ in 1:Pv
                    wgd = wv[γ] * wd
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        val = f[off_gd + β]
                        sum_w = sum_w + val * (wv[β] * wgd)
                        f_min = min(f_min, val)
                    end
                end
            end
        end
        f_bar = sum_w * FT(1 / 2^(3 + ND))
        theta = (f_min < zero(FT) && f_bar > zero(FT)) ?
            min(one(FT), f_bar / (f_bar - f_min + eps_tiny)) :
            (f_bar <= zero(FT) ? zero(FT) : one(FT))
        @simd for k in 1:n_blk
            val = f[base_b + k]
            f[base_b + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

@inline _ext_mask_at(ext_mask, idx::Int, ix::Int, iy::Int, iz::Int, ::Val{P}, ::Val{1}) where {P} = true
@inline function _ext_mask_at(ext_mask, idx::Int, ix::Int, iy::Int, iz::Int, ::Val{P}, ::Val{2}) where {P}
    ax = idx % P + 1
    ay = idx ÷ P + 1
    return @inbounds ext_mask[ax, ay, ix, iy]
end
@inline function _ext_mask_at(ext_mask, idx::Int, ix::Int, iy::Int, iz::Int, ::Val{P}, ::Val{3}) where {P}
    ax = idx % P + 1
    t = idx ÷ P
    ay = t % P + 1
    az = t ÷ P + 1
    return @inbounds ext_mask[ax, ay, az, ix, iy, iz]
end

@_fma @inline function _subcell_block_nd_masked!(
        f::AbstractArray{FT}, w, wv, block_coords, ext_mask, cell_type,
        b::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND}
    ) where {FT, P, Pv, ND}
    @inbounds begin
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        iz = ND == 3 ? Int(block_coords[3, b]) : 1
        ct = ND == 2 ? cell_type[ix, iy] : cell_type[ix, iy, iz]
        if ct == Int8(2)
            return _subcell_block_nd!(f, w, wv, b, eps_tiny, vp, vpv, vnd)
        end

        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        nsp = P^ND
        n_blk = nsp * stride_v
        base_b = (b - 1) * n_blk

        if ct == Int8(0)
            @simd for k in 1:n_blk
                f[base_b + k] = zero(FT)
            end
            return nothing
        end

        # Cut cell: clamp obstacle-interior nodes to zero and accumulate exterior spatial weights.
        w_sp_ext = zero(FT)
        f_min_ext = typemax(FT)
        for s in 0:(nsp - 1)
            off_s = base_b + s * stride_v
            if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                w_sp_ext = w_sp_ext + _sp_weight_flat(w, s, vp, vnd)
                @simd for k in 1:stride_v
                    f_min_ext = min(f_min_ext, f[off_s + k])
                end
            else
                @simd for k in 1:stride_v
                    f[off_s + k] = zero(FT)
                end
            end
        end
        (f_min_ext >= zero(FT) || w_sp_ext <= zero(FT)) && return nothing

        any_neg_after_sp = false
        for gd in 0:(stride_z - 1)
            off = base_b + gd * Pv
            f_min_v = fill(typemax(FT), SVector{Pv, FT})
            for s in 0:(nsp - 1)
                if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                    off_s = off + s * stride_v
                    row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                    f_min_v = min.(f_min_v, row_s)
                end
            end
            has_neg = false
            for β in 1:Pv
                has_neg |= (f_min_v[β] < zero(FT))
            end
            !has_neg && continue

            s_w_v = zero(SVector{Pv, FT})
            for s in 0:(nsp - 1)
                if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                    ws = _sp_weight_flat(w, s, vp, vnd)
                    off_s = off + s * stride_v
                    row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                    s_w_v = s_w_v .+ row_s .* ws
                end
            end
            f_bar_v = s_w_v ./ w_sp_ext

            for β in 1:Pv
                f_min_sp = f_min_v[β]
                f_min_sp >= zero(FT) && continue
                f_bar_sp = f_bar_v[β]
                if f_bar_sp > zero(FT)
                    denom = f_bar_sp - f_min_sp
                    theta = denom > zero(FT) ? min(one(FT), f_bar_sp / denom) : one(FT)
                    for s in 0:(nsp - 1)
                        if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                            i = off + s * stride_v + β
                            val = f[i]
                            f[i] = max(zero(FT), theta * (val - f_bar_sp) + f_bar_sp)
                        end
                    end
                else
                    any_neg_after_sp = true
                end
            end
        end
        !any_neg_after_sp && return nothing

        still_neg = false
        for idx in 0:(nsp - 1)
            if _ext_mask_at(ext_mask, idx, ix, iy, iz, vp, vnd)
                still_neg |= _subcell_velocity_slice!(f, base_b + idx * stride_v, wv, eps_tiny, vpv)
            end
        end
        !still_neg && return nothing

        sum_f = zero(FT)
        sum_w = zero(FT)
        f_min = typemax(FT)
        for s in 0:(nsp - 1)
            if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                ws = _sp_weight_flat(w, s, vp, vnd)
                off_s = base_b + s * stride_v
                for δ in 1:Pv
                    wd = wv[δ] * ws
                    off_d = off_s + (δ - 1) * stride_z
                    for γ in 1:Pv
                        wgd = wv[γ] * wd
                        off_gd = off_d + (γ - 1) * Pv
                        for β in 1:Pv
                            wt = wv[β] * wgd
                            val = f[off_gd + β]
                            sum_f = sum_f + val * wt
                            sum_w = sum_w + wt
                            f_min = min(f_min, val)
                        end
                    end
                end
            end
        end
        f_bar = sum_w > zero(FT) ? (sum_f / sum_w) : zero(FT)
        theta = (f_min < zero(FT) && f_bar > zero(FT)) ?
            min(one(FT), f_bar / (f_bar - f_min + eps_tiny)) :
            (f_bar <= zero(FT) ? zero(FT) : one(FT))
        for s in 0:(nsp - 1)
            if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                off_s = base_b + s * stride_v
                @simd for k in 1:stride_v
                    val = f[off_s + k]
                    f[off_s + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
                end
            end
        end
    end
    return nothing
end

@kernel unsafe_indices = true function _subcell_limiter_kernel!(
        f, @Const(w), @Const(wv), n_active::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND}
    ) where {FT, P, Pv, ND}
    b = @index(Global, Linear)
    if b <= n_active
        _subcell_block_nd!(f, w, wv, b, eps_tiny, vp, vpv, vnd)
    end
end

@kernel unsafe_indices = true function _subcell_limiter_masked_kernel!(
        f, @Const(w), @Const(wv), @Const(block_coords), @Const(ext_mask), @Const(cell_type),
        n_active::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND}
    ) where {FT, P, Pv, ND}
    b = @index(Global, Linear)
    if b <= n_active
        _subcell_block_nd_masked!(f, w, wv, block_coords, ext_mask, cell_type, b, eps_tiny, vp, vpv, vnd)
    end
end

@noinline function _subcell_limiter!(
        f_array::AbstractArray{FT}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        n_active::Int, eps_tiny::Real, vnd::Val{ND}
    ) where {P, Pv, FT, ND}
    eps_ft = FT(eps_tiny)
    w = basis.w
    wv = basis_v.w
    if _use_native_cpu(f_array)
        vp = Val(P)
        vpv = Val(Pv)
        @_cpu_batch for b in 1:n_active
            _subcell_block_nd!(f_array, w, wv, b, eps_ft, vp, vpv, vnd)
        end
        return nothing
    end
    backend = get_backend(f_array)
    kernel! = _subcell_limiter_kernel!(backend, 64)
    kernel!(f_array, w, wv, n_active, eps_ft, Val(P), Val(Pv), vnd; ndrange = n_active)
    return nothing
end

@noinline function _subcell_limiter!(
        f_array::AbstractArray{FT}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        n_active::Int, eps_tiny::Real, vnd::Val{ND}, ext_mask, cell_type, block_coords
    ) where {P, Pv, FT, ND}
    if ext_mask === nothing
        return _subcell_limiter!(f_array, basis, basis_v, n_active, eps_tiny, vnd)
    end
    eps_ft = FT(eps_tiny)
    w = basis.w
    wv = basis_v.w
    if _use_native_cpu(f_array, ext_mask, cell_type, block_coords)
        vp = Val(P)
        vpv = Val(Pv)
        @_cpu_batch for b in 1:n_active
            _subcell_block_nd_masked!(f_array, w, wv, block_coords, ext_mask, cell_type, b, eps_ft, vp, vpv, vnd)
        end
        return nothing
    end
    backend = get_backend(f_array)
    kernel! = _subcell_limiter_masked_kernel!(backend, 64)
    kernel!(f_array, w, wv, block_coords, ext_mask, cell_type, n_active, eps_ft, Val(P), Val(Pv), vnd; ndrange = n_active)
    return nothing
end

"""
    subcell_limiter!(f_array_or_pool, basis, n_active; eps_tiny=1e-10)

Apply the two-stage GLL subcell positivity-preserving limiter in 1D3V.
Limits spatial fibers at fixed velocity node `(β, γ, δ)` first (preserving kinetic
energy and momentum exactly), followed by 1D velocity-subcell nearest-neighbor
mass redistribution.
"""
subcell_limiter!(f_array::AbstractArray{FT, 5}, basis::GLLBasis{P, FT}, n_active::Int; eps_tiny::Real = 1.0e-10) where {P, FT} =
    _subcell_limiter!(f_array, basis, basis, n_active, eps_tiny, Val(1))

"""
    subcell_limiter_2d!(f_array_or_pool, basis[, basis_v], n_active; eps_tiny=1e-10)

Apply the two-stage GLL subcell positivity-preserving limiter in 2D3V, supporting
both equal-degree and decoupled `(Px, Pv)` velocity grids.
"""
subcell_limiter_2d!(
    f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
    n_active::Int; eps_tiny::Real = 1.0e-10
) where {P, Pv, FT} =
    _subcell_limiter!(f_array, basis, basis_v, n_active, eps_tiny, Val(2))

subcell_limiter_2d!(
    f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
    n_active::Int, ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
) where {P, Pv, FT} =
    _subcell_limiter!(f_array, basis, basis_v, n_active, eps_tiny, Val(2), ext_mask, cell_type, block_coords)

function subcell_limiter_2d!(
        f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int;
        eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    Pv = size(f_array, 1)
    if Pv == P
        return subcell_limiter_2d!(f_array, basis, basis, n_active; eps_tiny = eps_tiny)
    elseif Pv == 2
        return subcell_limiter_2d!(f_array, basis, gll_basis(Val(2), FT), n_active; eps_tiny = eps_tiny)
    elseif Pv == 3
        return subcell_limiter_2d!(f_array, basis, gll_basis(Val(3), FT), n_active; eps_tiny = eps_tiny)
    elseif Pv == 4
        return subcell_limiter_2d!(f_array, basis, gll_basis(Val(4), FT), n_active; eps_tiny = eps_tiny)
    elseif Pv == 5
        return subcell_limiter_2d!(f_array, basis, gll_basis(Val(5), FT), n_active; eps_tiny = eps_tiny)
    end
    return _throw_unsupported_pv_lim(Pv)
end

function subcell_limiter_2d!(
        f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int,
        ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    if ext_mask === nothing
        return subcell_limiter_2d!(f_array, basis, n_active; eps_tiny = eps_tiny)
    end
    Pv = size(f_array, 1)
    if Pv == P
        return subcell_limiter_2d!(f_array, basis, basis, n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    elseif Pv == 2
        return subcell_limiter_2d!(f_array, basis, gll_basis(Val(2), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    elseif Pv == 3
        return subcell_limiter_2d!(f_array, basis, gll_basis(Val(3), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    elseif Pv == 4
        return subcell_limiter_2d!(f_array, basis, gll_basis(Val(4), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    elseif Pv == 5
        return subcell_limiter_2d!(f_array, basis, gll_basis(Val(5), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    end
    return _throw_unsupported_pv_lim(Pv)
end

"""
    subcell_limiter_3d!(f_array_or_pool, basis[, basis_v], n_active; eps_tiny=1e-10)

Apply the two-stage GLL subcell positivity-preserving limiter in 3D3V, supporting
both equal-degree and decoupled `(Px, Pv)` velocity grids.
"""
subcell_limiter_3d!(
    f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
    n_active::Int; eps_tiny::Real = 1.0e-10
) where {P, Pv, FT} =
    _subcell_limiter!(f_array, basis, basis_v, n_active, eps_tiny, Val(3))

subcell_limiter_3d!(
    f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
    n_active::Int, ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
) where {P, Pv, FT} =
    _subcell_limiter!(f_array, basis, basis_v, n_active, eps_tiny, Val(3), ext_mask, cell_type, block_coords)

function subcell_limiter_3d!(
        f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int;
        eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    Pv = size(f_array, 1)
    if Pv == P
        return subcell_limiter_3d!(f_array, basis, basis, n_active; eps_tiny = eps_tiny)
    elseif Pv == 2
        return subcell_limiter_3d!(f_array, basis, gll_basis(Val(2), FT), n_active; eps_tiny = eps_tiny)
    elseif Pv == 3
        return subcell_limiter_3d!(f_array, basis, gll_basis(Val(3), FT), n_active; eps_tiny = eps_tiny)
    elseif Pv == 4
        return subcell_limiter_3d!(f_array, basis, gll_basis(Val(4), FT), n_active; eps_tiny = eps_tiny)
    elseif Pv == 5
        return subcell_limiter_3d!(f_array, basis, gll_basis(Val(5), FT), n_active; eps_tiny = eps_tiny)
    end
    return _throw_unsupported_pv_lim(Pv)
end

function subcell_limiter_3d!(
        f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int,
        ext_mask, cell_type, block_coords; eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    if ext_mask === nothing
        return subcell_limiter_3d!(f_array, basis, n_active; eps_tiny = eps_tiny)
    end
    Pv = size(f_array, 1)
    if Pv == P
        return subcell_limiter_3d!(f_array, basis, basis, n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    elseif Pv == 2
        return subcell_limiter_3d!(f_array, basis, gll_basis(Val(2), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    elseif Pv == 3
        return subcell_limiter_3d!(f_array, basis, gll_basis(Val(3), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    elseif Pv == 4
        return subcell_limiter_3d!(f_array, basis, gll_basis(Val(4), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    elseif Pv == 5
        return subcell_limiter_3d!(f_array, basis, gll_basis(Val(5), FT), n_active, ext_mask, cell_type, block_coords; eps_tiny = eps_tiny)
    end
    return _throw_unsupported_pv_lim(Pv)
end

subcell_limiter!(pool::PhaseSpacePool1D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    subcell_limiter!(pool.f, basis, n_active; kwargs...)

subcell_limiter_2d!(pool::PhaseSpacePool2D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    subcell_limiter_2d!(pool.f, basis, n_active; kwargs...)

subcell_limiter_3d!(pool::PhaseSpacePool3D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    subcell_limiter_3d!(pool.f, basis, n_active; kwargs...)

# ------------------------------------------------------------------------------
# Moment-Preserving Positivity Limiter (`:moment_preserving`)
#
# Preserves nodal non-negativity (`f >= 0`) with provably minimal L²_w diffusion
# while conserving local mass, 3D momentum, AND kinetic energy:
#   Stage 1: Exact spatial-fiber Zhang-Shu limiting at fixed velocity node
#            (β, γ, δ). Since v is constant along a spatial fiber, Stage 1
#            conserves mass, momentum, and kinetic energy identically.
#   Stage 2: On each remaining negative Pv³ velocity slice at spatial node α,
#            solves the strictly convex L²_w-optimal non-negative projection
#              min_{g >= 0} 1/2 ∑ w_k (g_k - f_k)²  s.t.  ∑ w_k ϕ_k g_k = m
#            via semismooth Newton on the 5-variable dual problem
#              g_k(λ) = max(0, f_k + λ ⋅ ϕ_k),
#            where ϕ_k = (1, ξ_x, ξ_y, ξ_z, s_x ξ_x² + s_y ξ_y² + s_z ξ_z² - c0)
#            are centered local reference polynomials (condition number O(1)).
#            By affine invariance of v = v_c + (Δv/2) ⊙ ξ, preserving these 5
#            local moments exactly preserves physical mass, 3D momentum, and
#            kinetic energy. Falls back gracefully to 4-moment (mass+momentum)
#            projection, then to 6-neighbor subcell redistribution if a slice's
#            moments lie outside the non-negative realizability hull.
# ------------------------------------------------------------------------------

@inline function _mp_normalize_dv2(dv, ::Type{FT}) where {FT}
    dx2 = FT(dv[1]) * FT(dv[1])
    dy2 = FT(dv[2]) * FT(dv[2])
    dz2 = FT(dv[3]) * FT(dv[3])
    dmax = max(dx2, max(dy2, dz2))
    inv_d = dmax > zero(FT) ? inv(dmax) : one(FT)
    sx = dx2 * inv_d
    sy = dy2 * inv_d
    sz = dz2 * inv_d
    c0 = (sx + sy + sz) * FT(1 / 3)
    return SVector{3, FT}(sx, sy, sz), c0
end

@_fma @inline function _mp_eval_dual_5(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        lam::SVector{5, FT}, m::SVector{5, FT}, ::Val{Pv}
    ) where {FT, Pv}
    stride_z = Pv * Pv
    sx, sy, sz = s_dv[1], s_dv[2], s_dv[3]
    l1, l2, l3, l4, l5 = lam[1], lam[2], lam[3], lam[4], lam[5]
    r1 = zero(FT); r2 = zero(FT); r3 = zero(FT); r4 = zero(FT); r5 = zero(FT)
    j11 = zero(FT); j12 = zero(FT); j13 = zero(FT); j14 = zero(FT); j15 = zero(FT)
    j22 = zero(FT); j23 = zero(FT); j24 = zero(FT); j25 = zero(FT)
    j33 = zero(FT); j34 = zero(FT); j35 = zero(FT)
    j44 = zero(FT); j45 = zero(FT); j55 = zero(FT)
    psi = zero(FT)
    n_pos = 0
    @inbounds for δ in 1:Pv
        wd = wv[δ]
        xz = ξv[δ]
        qz = sz * xz * xz - c0
        off_d = base + (δ - 1) * stride_z
        for γ in 1:Pv
            wgd = wv[γ] * wd
            xy = ξv[γ]
            qyz = sy * xy * xy + qz
            off_gd = off_d + (γ - 1) * Pv
            for β in 1:Pv
                wt = wv[β] * wgd
                xx = ξv[β]
                p5 = sx * xx * xx + qyz
                val = f[off_gd + β] + (l1 + l2 * xx + l3 * xy + l4 * xz + l5 * p5)
                if val > zero(FT)
                    n_pos += 1
                    wv_val = wt * val
                    psi += FT(0.5) * wv_val * val
                    r1 += wv_val
                    r2 += wv_val * xx
                    r3 += wv_val * xy
                    r4 += wv_val * xz
                    r5 += wv_val * p5
                    j11 += wt
                    j12 += wt * xx
                    j13 += wt * xy
                    j14 += wt * xz
                    j15 += wt * p5
                    j22 += wt * xx * xx
                    j23 += wt * xx * xy
                    j24 += wt * xx * xz
                    j25 += wt * xx * p5
                    j33 += wt * xy * xy
                    j34 += wt * xy * xz
                    j35 += wt * xy * p5
                    j44 += wt * xz * xz
                    j45 += wt * xz * p5
                    j55 += wt * p5 * p5
                end
            end
        end
    end
    R = SVector{5, FT}(r1 - m[1], r2 - m[2], r3 - m[3], r4 - m[4], r5 - m[5])
    psi -= l1 * m[1] + l2 * m[2] + l3 * m[3] + l4 * m[4] + l5 * m[5]
    J = @SMatrix [
        j11 j12 j13 j14 j15;
        j12 j22 j23 j24 j25;
        j13 j23 j33 j34 j35;
        j14 j24 j34 j44 j45;
        j15 j25 j35 j45 j55
    ]
    return psi, R, J, n_pos
end

@_fma @inline function _mp_eval_psi_5(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        lam::SVector{5, FT}, m::SVector{5, FT}, ::Val{Pv}
    ) where {FT, Pv}
    stride_z = Pv * Pv
    sx, sy, sz = s_dv[1], s_dv[2], s_dv[3]
    l1, l2, l3, l4, l5 = lam[1], lam[2], lam[3], lam[4], lam[5]
    psi = zero(FT)
    @inbounds for δ in 1:Pv
        wd = wv[δ]
        xz = ξv[δ]
        qz = sz * xz * xz - c0
        off_d = base + (δ - 1) * stride_z
        for γ in 1:Pv
            wgd = wv[γ] * wd
            xy = ξv[γ]
            qyz = sy * xy * xy + qz
            off_gd = off_d + (γ - 1) * Pv
            for β in 1:Pv
                val = f[off_gd + β] + (l1 + l2 * ξv[β] + l3 * xy + l4 * xz + l5 * (sx * ξv[β] * ξv[β] + qyz))
                if val > zero(FT)
                    psi += FT(0.5) * (wv[β] * wgd) * val * val
                end
            end
        end
    end
    return psi - (l1 * m[1] + l2 * m[2] + l3 * m[3] + l4 * m[4] + l5 * m[5])
end

@_fma @inline function _mp_try_5!(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        m::SVector{5, FT}, vpv::Val{Pv}
    ) where {FT, Pv}
    tol = FT === Float32 ? FT(5.0e-5) : FT(1.0e-13)
    rtol = tol * m[1]
    lam = zero(SVector{5, FT})
    I5 = SMatrix{5, 5, FT}(1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1)
    for _ in 1:12
        psi, R, J, n_pos = _mp_eval_dual_5(f, base, ξv, wv, s_dv, c0, lam, m, vpv)
        res_inf = max(abs(R[1]), max(abs(R[2]), max(abs(R[3]), max(abs(R[4]), abs(R[5])))))
        if res_inf <= rtol
            stride_z = Pv * Pv
            sx, sy, sz = s_dv[1], s_dv[2], s_dv[3]
            l1, l2, l3, l4, l5 = lam[1], lam[2], lam[3], lam[4], lam[5]
            @inbounds for δ in 1:Pv
                xz = ξv[δ]
                qz = sz * xz * xz - c0
                off_d = base + (δ - 1) * stride_z
                for γ in 1:Pv
                    xy = ξv[γ]
                    qyz = sy * xy * xy + qz
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        xx = ξv[β]
                        val = f[off_gd + β] + (l1 + l2 * xx + l3 * xy + l4 * xz + l5 * (sx * xx * xx + qyz))
                        f[off_gd + β] = val > zero(FT) ? val : zero(FT)
                    end
                end
            end
            return true
        end
        n_pos < 5 && return false
        trJ = J[1, 1] + J[2, 2] + J[3, 3] + J[4, 4] + J[5, 5]
        F = cholesky(Symmetric(J + (FT(1.0e-13) * trJ) * I5); check = false)
        if !issuccess(F)
            F = cholesky(Symmetric(J + (FT(1.0e-9) * trJ) * I5); check = false)
            issuccess(F) || return false
        end
        dlam = -(F \ R)
        slope = R[1] * dlam[1] + R[2] * dlam[2] + R[3] * dlam[3] + R[4] * dlam[4] + R[5] * dlam[5]
        slope >= zero(FT) && return false
        alpha = one(FT)
        accepted = false
        for _ in 1:8
            cand = lam + alpha * dlam
            psi_c = _mp_eval_psi_5(f, base, ξv, wv, s_dv, c0, cand, m, vpv)
            if isfinite(psi_c) && psi_c <= psi + FT(1.0e-4) * alpha * slope
                lam = cand
                accepted = true
                break
            end
            alpha *= FT(0.5)
        end
        accepted || return false
    end
    return false
end

@_fma @inline function _mp_eval_dual_4(
        f::AbstractArray{FT}, base::Int, ξv, wv, lam::SVector{4, FT}, m::SVector{4, FT}, ::Val{Pv}
    ) where {FT, Pv}
    stride_z = Pv * Pv
    l1, l2, l3, l4 = lam[1], lam[2], lam[3], lam[4]
    r1 = zero(FT); r2 = zero(FT); r3 = zero(FT); r4 = zero(FT)
    j11 = zero(FT); j12 = zero(FT); j13 = zero(FT); j14 = zero(FT)
    j22 = zero(FT); j23 = zero(FT); j24 = zero(FT)
    j33 = zero(FT); j34 = zero(FT); j44 = zero(FT)
    psi = zero(FT)
    n_pos = 0
    @inbounds for δ in 1:Pv
        wd = wv[δ]
        xz = ξv[δ]
        off_d = base + (δ - 1) * stride_z
        for γ in 1:Pv
            wgd = wv[γ] * wd
            xy = ξv[γ]
            off_gd = off_d + (γ - 1) * Pv
            for β in 1:Pv
                wt = wv[β] * wgd
                xx = ξv[β]
                val = f[off_gd + β] + (l1 + l2 * xx + l3 * xy + l4 * xz)
                if val > zero(FT)
                    n_pos += 1
                    wv_val = wt * val
                    psi += FT(0.5) * wv_val * val
                    r1 += wv_val
                    r2 += wv_val * xx
                    r3 += wv_val * xy
                    r4 += wv_val * xz
                    j11 += wt
                    j12 += wt * xx
                    j13 += wt * xy
                    j14 += wt * xz
                    j22 += wt * xx * xx
                    j23 += wt * xx * xy
                    j24 += wt * xx * xz
                    j33 += wt * xy * xy
                    j34 += wt * xy * xz
                    j44 += wt * xz * xz
                end
            end
        end
    end
    R = SVector{4, FT}(r1 - m[1], r2 - m[2], r3 - m[3], r4 - m[4])
    psi -= l1 * m[1] + l2 * m[2] + l3 * m[3] + l4 * m[4]
    J = @SMatrix [
        j11 j12 j13 j14;
        j12 j22 j23 j24;
        j13 j23 j33 j34;
        j14 j24 j34 j44
    ]
    return psi, R, J, n_pos
end

@_fma @inline function _mp_try_4!(
        f::AbstractArray{FT}, base::Int, ξv, wv, m4::SVector{4, FT}, vpv::Val{Pv}
    ) where {FT, Pv}
    tol = FT === Float32 ? FT(5.0e-5) : FT(1.0e-13)
    rtol = tol * m4[1]
    lam = zero(SVector{4, FT})
    I4 = SMatrix{4, 4, FT}(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    for _ in 1:12
        psi, R, J, n_pos = _mp_eval_dual_4(f, base, ξv, wv, lam, m4, vpv)
        res_inf = max(abs(R[1]), max(abs(R[2]), max(abs(R[3]), abs(R[4]))))
        if res_inf <= rtol
            stride_z = Pv * Pv
            l1, l2, l3, l4 = lam[1], lam[2], lam[3], lam[4]
            @inbounds for δ in 1:Pv
                xz = ξv[δ]
                off_d = base + (δ - 1) * stride_z
                for γ in 1:Pv
                    xy = ξv[γ]
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        val = f[off_gd + β] + (l1 + l2 * ξv[β] + l3 * xy + l4 * xz)
                        f[off_gd + β] = val > zero(FT) ? val : zero(FT)
                    end
                end
            end
            return true
        end
        n_pos < 4 && return false
        trJ = J[1, 1] + J[2, 2] + J[3, 3] + J[4, 4]
        F = cholesky(Symmetric(J + (FT(1.0e-13) * trJ) * I4); check = false)
        if !issuccess(F)
            F = cholesky(Symmetric(J + (FT(1.0e-9) * trJ) * I4); check = false)
            issuccess(F) || return false
        end
        dlam = -(F \ R)
        slope = R[1] * dlam[1] + R[2] * dlam[2] + R[3] * dlam[3] + R[4] * dlam[4]
        slope >= zero(FT) && return false
        alpha = one(FT)
        accepted = false
        for _ in 1:8
            cand = lam + alpha * dlam
            psi_c, _, _, _ = _mp_eval_dual_4(f, base, ξv, wv, cand, m4, vpv)
            if isfinite(psi_c) && psi_c <= psi + FT(1.0e-4) * alpha * slope
                lam = cand
                accepted = true
                break
            end
            alpha *= FT(0.5)
        end
        accepted || return false
    end
    return false
end

@_fma @inline function _moment_preserving_velocity_slice!(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        eps_tiny::FT, vpv::Val{Pv}
    ) where {FT, Pv}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        v0 = f[base + 1]
        s_min = v0
        s_max = v0
        @simd for k in 2:stride_v
            vk = f[base + k]
            s_min = min(s_min, vk)
            s_max = max(s_max, vk)
        end
        s_min >= zero(FT) && return false
        s_max <= zero(FT) && return true

        sx, sy, sz = s_dv[1], s_dv[2], s_dv[3]
        m1 = zero(FT); m2 = zero(FT); m3 = zero(FT); m4 = zero(FT); m5 = zero(FT)
        for δ in 1:Pv
            wd = wv[δ]
            xz = ξv[δ]
            qz = sz * xz * xz - c0
            off_d = base + (δ - 1) * stride_z
            for γ in 1:Pv
                wgd = wv[γ] * wd
                xy = ξv[γ]
                qyz = sy * xy * xy + qz
                off_gd = off_d + (γ - 1) * Pv
                for β in 1:Pv
                    xx = ξv[β]
                    wf = f[off_gd + β] * (wv[β] * wgd)
                    m1 += wf
                    m2 += wf * xx
                    m3 += wf * xy
                    m4 += wf * xz
                    m5 += wf * (sx * xx * xx + qyz)
                end
            end
        end
        m1 <= zero(FT) && return true

        m5v = SVector{5, FT}(m1, m2, m3, m4, m5)
        if _mp_try_5!(f, base, ξv, wv, s_dv, c0, m5v, vpv)
            return false
        end
        m4v = SVector{4, FT}(m1, m2, m3, m4)
        if _mp_try_4!(f, base, ξv, wv, m4v, vpv)
            return false
        end
        return _subcell_velocity_slice!(f, base, wv, eps_tiny, vpv)
    end
end

@_fma @inline function _mp_block_nd!(
        f::AbstractArray{FT}, w, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        b::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND}
    ) where {FT, P, Pv, ND}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        nsp = P^ND
        n_blk = nsp * stride_v
        base_b = (b - 1) * n_blk

        f_min_blk = f[base_b + 1]
        @simd for k in 2:n_blk
            f_min_blk = min(f_min_blk, f[base_b + k])
        end
        f_min_blk >= zero(FT) && return nothing

        # Stage 1: exact spatial-fiber Zhang-Shu limiting at fixed velocity node (β, γ, δ).
        inv_sp = FT(1 / 2^ND)
        any_neg_after_sp = false
        for gd in 0:(stride_z - 1)
            off = base_b + gd * Pv
            f_min_v = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off + β]), vpv))
            for s in 1:(nsp - 1)
                off_s = off + s * stride_v
                row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                f_min_v = min.(f_min_v, row_s)
            end
            has_neg = false
            for β in 1:Pv
                has_neg |= (f_min_v[β] < zero(FT))
            end
            !has_neg && continue

            s_w_v = zero(SVector{Pv, FT})
            for s in 0:(nsp - 1)
                ws = _sp_weight_flat(w, s, vp, vnd)
                off_s = off + s * stride_v
                row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                s_w_v = s_w_v .+ row_s .* ws
            end
            f_bar_v = s_w_v .* inv_sp

            for β in 1:Pv
                f_min_sp = f_min_v[β]
                f_min_sp >= zero(FT) && continue
                f_bar_sp = f_bar_v[β]
                if f_bar_sp > zero(FT)
                    denom = f_bar_sp - f_min_sp
                    theta = denom > zero(FT) ? min(one(FT), f_bar_sp / denom) : one(FT)
                    for s in 0:(nsp - 1)
                        i = off + s * stride_v + β
                        val = f[i]
                        f[i] = max(zero(FT), theta * (val - f_bar_sp) + f_bar_sp)
                    end
                else
                    any_neg_after_sp = true
                end
            end
        end
        !any_neg_after_sp && return nothing

        # Stage 2: L²_w-optimal moment-preserving velocity-slice projection.
        still_neg = false
        for idx in 0:(nsp - 1)
            still_neg |= _moment_preserving_velocity_slice!(f, base_b + idx * stride_v, ξv, wv, s_dv, c0, eps_tiny, vpv)
        end
        !still_neg && return nothing

        # Stage 3: rare block-wide fallback if an entire velocity slice had negative mass.
        sum_w = zero(FT)
        f_min = f[base_b + 1]
        for s in 0:(nsp - 1)
            ws = _sp_weight_flat(w, s, vp, vnd)
            off_s = base_b + s * stride_v
            for δ in 1:Pv
                wd = wv[δ] * ws
                off_d = off_s + (δ - 1) * stride_z
                for γ in 1:Pv
                    wgd = wv[γ] * wd
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        val = f[off_gd + β]
                        sum_w = sum_w + val * (wv[β] * wgd)
                        f_min = min(f_min, val)
                    end
                end
            end
        end
        f_bar = sum_w * FT(1 / 2^(3 + ND))
        theta = (f_min < zero(FT) && f_bar > zero(FT)) ?
            min(one(FT), f_bar / (f_bar - f_min + eps_tiny)) :
            (f_bar <= zero(FT) ? zero(FT) : one(FT))
        @simd for k in 1:n_blk
            val = f[base_b + k]
            f[base_b + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

@_fma @inline function _mp_block_nd_masked!(
        f::AbstractArray{FT}, w, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        block_coords, ext_mask, cell_type,
        b::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND}
    ) where {FT, P, Pv, ND}
    @inbounds begin
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        iz = ND == 3 ? Int(block_coords[3, b]) : 1
        ct = ND == 2 ? cell_type[ix, iy] : cell_type[ix, iy, iz]
        if ct == Int8(2)
            return _mp_block_nd!(f, w, ξv, wv, s_dv, c0, b, eps_tiny, vp, vpv, vnd)
        end

        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        nsp = P^ND
        n_blk = nsp * stride_v
        base_b = (b - 1) * n_blk

        if ct == Int8(0)
            @simd for k in 1:n_blk
                f[base_b + k] = zero(FT)
            end
            return nothing
        end

        w_sp_ext = zero(FT)
        f_min_ext = typemax(FT)
        for s in 0:(nsp - 1)
            off_s = base_b + s * stride_v
            if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                w_sp_ext = w_sp_ext + _sp_weight_flat(w, s, vp, vnd)
                @simd for k in 1:stride_v
                    f_min_ext = min(f_min_ext, f[off_s + k])
                end
            else
                @simd for k in 1:stride_v
                    f[off_s + k] = zero(FT)
                end
            end
        end
        (f_min_ext >= zero(FT) || w_sp_ext <= zero(FT)) && return nothing

        any_neg_after_sp = false
        for gd in 0:(stride_z - 1)
            off = base_b + gd * Pv
            f_min_v = fill(typemax(FT), SVector{Pv, FT})
            for s in 0:(nsp - 1)
                if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                    off_s = off + s * stride_v
                    row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                    f_min_v = min.(f_min_v, row_s)
                end
            end
            has_neg = false
            for β in 1:Pv
                has_neg |= (f_min_v[β] < zero(FT))
            end
            !has_neg && continue

            s_w_v = zero(SVector{Pv, FT})
            for s in 0:(nsp - 1)
                if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                    ws = _sp_weight_flat(w, s, vp, vnd)
                    off_s = off + s * stride_v
                    row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                    s_w_v = s_w_v .+ row_s .* ws
                end
            end
            f_bar_v = s_w_v ./ w_sp_ext

            for β in 1:Pv
                f_min_sp = f_min_v[β]
                f_min_sp >= zero(FT) && continue
                f_bar_sp = f_bar_v[β]
                if f_bar_sp > zero(FT)
                    denom = f_bar_sp - f_min_sp
                    theta = denom > zero(FT) ? min(one(FT), f_bar_sp / denom) : one(FT)
                    for s in 0:(nsp - 1)
                        if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                            i = off + s * stride_v + β
                            val = f[i]
                            f[i] = max(zero(FT), theta * (val - f_bar_sp) + f_bar_sp)
                        end
                    end
                else
                    any_neg_after_sp = true
                end
            end
        end
        !any_neg_after_sp && return nothing

        still_neg = false
        for idx in 0:(nsp - 1)
            if _ext_mask_at(ext_mask, idx, ix, iy, iz, vp, vnd)
                still_neg |= _moment_preserving_velocity_slice!(f, base_b + idx * stride_v, ξv, wv, s_dv, c0, eps_tiny, vpv)
            end
        end
        !still_neg && return nothing

        sum_f = zero(FT)
        sum_w = zero(FT)
        f_min = typemax(FT)
        for s in 0:(nsp - 1)
            if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                ws = _sp_weight_flat(w, s, vp, vnd)
                off_s = base_b + s * stride_v
                for δ in 1:Pv
                    wd = wv[δ] * ws
                    off_d = off_s + (δ - 1) * stride_z
                    for γ in 1:Pv
                        wgd = wv[γ] * wd
                        off_gd = off_d + (γ - 1) * Pv
                        for β in 1:Pv
                            wt = wv[β] * wgd
                            val = f[off_gd + β]
                            sum_f = sum_f + val * wt
                            sum_w = sum_w + wt
                            f_min = min(f_min, val)
                        end
                    end
                end
            end
        end
        f_bar = sum_w > zero(FT) ? (sum_f / sum_w) : zero(FT)
        theta = (f_min < zero(FT) && f_bar > zero(FT)) ?
            min(one(FT), f_bar / (f_bar - f_min + eps_tiny)) :
            (f_bar <= zero(FT) ? zero(FT) : one(FT))
        for s in 0:(nsp - 1)
            if _ext_mask_at(ext_mask, s, ix, iy, iz, vp, vnd)
                off_s = base_b + s * stride_v
                @simd for k in 1:stride_v
                    val = f[off_s + k]
                    f[off_s + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
                end
            end
        end
    end
    return nothing
end

@kernel unsafe_indices = true function _mp_limiter_kernel!(
        f, @Const(w), @Const(ξv), @Const(wv), s_dv::SVector{3, FT}, c0::FT,
        n_active::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND}
    ) where {FT, P, Pv, ND}
    b = @index(Global, Linear)
    if b <= n_active
        _mp_block_nd!(f, w, ξv, wv, s_dv, c0, b, eps_tiny, vp, vpv, vnd)
    end
end

@kernel unsafe_indices = true function _mp_limiter_masked_kernel!(
        f, @Const(w), @Const(ξv), @Const(wv), s_dv::SVector{3, FT}, c0::FT,
        @Const(block_coords), @Const(ext_mask), @Const(cell_type),
        n_active::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND}
    ) where {FT, P, Pv, ND}
    b = @index(Global, Linear)
    if b <= n_active
        _mp_block_nd_masked!(f, w, ξv, wv, s_dv, c0, block_coords, ext_mask, cell_type, b, eps_tiny, vp, vpv, vnd)
    end
end

@noinline function _moment_preserving_limiter!(
        f_array::AbstractArray{FT}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        n_active::Int, dv, eps_tiny::Real, vnd::Val{ND}
    ) where {P, Pv, FT, ND}
    eps_ft = FT(eps_tiny)
    w = basis.w
    ξv = basis_v.ξ
    wv = basis_v.w
    s_dv, c0 = _mp_normalize_dv2(dv, FT)
    if _use_native_cpu(f_array)
        vp = Val(P)
        vpv = Val(Pv)
        @_cpu_batch for b in 1:n_active
            _mp_block_nd!(f_array, w, ξv, wv, s_dv, c0, b, eps_ft, vp, vpv, vnd)
        end
        return nothing
    end
    backend = get_backend(f_array)
    kernel! = _mp_limiter_kernel!(backend, 64)
    kernel!(f_array, w, ξv, wv, s_dv, c0, n_active, eps_ft, Val(P), Val(Pv), vnd; ndrange = n_active)
    return nothing
end

@noinline function _moment_preserving_limiter!(
        f_array::AbstractArray{FT}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        n_active::Int, dv, eps_tiny::Real, vnd::Val{ND}, ext_mask, cell_type, block_coords
    ) where {P, Pv, FT, ND}
    if ext_mask === nothing
        return _moment_preserving_limiter!(f_array, basis, basis_v, n_active, dv, eps_tiny, vnd)
    end
    eps_ft = FT(eps_tiny)
    w = basis.w
    ξv = basis_v.ξ
    wv = basis_v.w
    s_dv, c0 = _mp_normalize_dv2(dv, FT)
    if _use_native_cpu(f_array, ext_mask, cell_type, block_coords)
        vp = Val(P)
        vpv = Val(Pv)
        @_cpu_batch for b in 1:n_active
            _mp_block_nd_masked!(f_array, w, ξv, wv, s_dv, c0, block_coords, ext_mask, cell_type, b, eps_ft, vp, vpv, vnd)
        end
        return nothing
    end
    backend = get_backend(f_array)
    kernel! = _mp_limiter_masked_kernel!(backend, 64)
    kernel!(f_array, w, ξv, wv, s_dv, c0, block_coords, ext_mask, cell_type, n_active, eps_ft, Val(P), Val(Pv), vnd; ndrange = n_active)
    return nothing
end

"""
    moment_preserving_limiter!(f_array_or_pool, basis, n_active; dv=(1,1,1), eps_tiny=1e-10)

Apply the two-stage moment-preserving positivity limiter in 1D3V: spatial-fiber
limiting at fixed velocity node `(β, γ, δ)` followed by L²_w-optimal semismooth-Newton
non-negative velocity-slice projection preserving local mass, 3D momentum, and
kinetic energy (with graceful fallback to 4-moment and subcell redistribution).
"""
moment_preserving_limiter!(
    f_array::AbstractArray{FT, 5}, basis::GLLBasis{P, FT}, n_active::Int;
    dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
) where {P, FT} =
    _moment_preserving_limiter!(f_array, basis, basis, n_active, dv, eps_tiny, Val(1))

"""
    moment_preserving_limiter_2d!(f_array_or_pool, basis[, basis_v], n_active; dv=(1,1,1), eps_tiny=1e-10)

Apply the two-stage moment-preserving positivity limiter in 2D3V, supporting
equal-degree and decoupled `(Px, Pv)` velocity grids as well as immersed obstacle masks.
"""
moment_preserving_limiter_2d!(
    f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
    n_active::Int; dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
) where {P, Pv, FT} =
    _moment_preserving_limiter!(f_array, basis, basis_v, n_active, dv, eps_tiny, Val(2))

moment_preserving_limiter_2d!(
    f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
    n_active::Int, ext_mask, cell_type, block_coords;
    dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
) where {P, Pv, FT} =
    _moment_preserving_limiter!(f_array, basis, basis_v, n_active, dv, eps_tiny, Val(2), ext_mask, cell_type, block_coords)

function moment_preserving_limiter_2d!(
        f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int;
        dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    Pv = size(f_array, 1)
    if Pv == P
        return moment_preserving_limiter_2d!(f_array, basis, basis, n_active; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 2
        return moment_preserving_limiter_2d!(f_array, basis, gll_basis(Val(2), FT), n_active; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 3
        return moment_preserving_limiter_2d!(f_array, basis, gll_basis(Val(3), FT), n_active; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 4
        return moment_preserving_limiter_2d!(f_array, basis, gll_basis(Val(4), FT), n_active; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 5
        return moment_preserving_limiter_2d!(f_array, basis, gll_basis(Val(5), FT), n_active; dv = dv, eps_tiny = eps_tiny)
    end
    return _throw_unsupported_pv_lim(Pv)
end

function moment_preserving_limiter_2d!(
        f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int,
        ext_mask, cell_type, block_coords;
        dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    if ext_mask === nothing
        return moment_preserving_limiter_2d!(f_array, basis, n_active; dv = dv, eps_tiny = eps_tiny)
    end
    Pv = size(f_array, 1)
    if Pv == P
        return moment_preserving_limiter_2d!(f_array, basis, basis, n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 2
        return moment_preserving_limiter_2d!(f_array, basis, gll_basis(Val(2), FT), n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 3
        return moment_preserving_limiter_2d!(f_array, basis, gll_basis(Val(3), FT), n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 4
        return moment_preserving_limiter_2d!(f_array, basis, gll_basis(Val(4), FT), n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 5
        return moment_preserving_limiter_2d!(f_array, basis, gll_basis(Val(5), FT), n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    end
    return _throw_unsupported_pv_lim(Pv)
end

"""
    moment_preserving_limiter_3d!(f_array_or_pool, basis[, basis_v], n_active; dv=(1,1,1), eps_tiny=1e-10)

Apply the two-stage moment-preserving positivity limiter in 3D3V, supporting
equal-degree and decoupled `(Px, Pv)` velocity grids as well as immersed obstacle masks.
"""
moment_preserving_limiter_3d!(
    f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
    n_active::Int; dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
) where {P, Pv, FT} =
    _moment_preserving_limiter!(f_array, basis, basis_v, n_active, dv, eps_tiny, Val(3))

moment_preserving_limiter_3d!(
    f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
    n_active::Int, ext_mask, cell_type, block_coords;
    dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
) where {P, Pv, FT} =
    _moment_preserving_limiter!(f_array, basis, basis_v, n_active, dv, eps_tiny, Val(3), ext_mask, cell_type, block_coords)

function moment_preserving_limiter_3d!(
        f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int;
        dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    Pv = size(f_array, 1)
    if Pv == P
        return moment_preserving_limiter_3d!(f_array, basis, basis, n_active; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 2
        return moment_preserving_limiter_3d!(f_array, basis, gll_basis(Val(2), FT), n_active; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 3
        return moment_preserving_limiter_3d!(f_array, basis, gll_basis(Val(3), FT), n_active; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 4
        return moment_preserving_limiter_3d!(f_array, basis, gll_basis(Val(4), FT), n_active; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 5
        return moment_preserving_limiter_3d!(f_array, basis, gll_basis(Val(5), FT), n_active; dv = dv, eps_tiny = eps_tiny)
    end
    return _throw_unsupported_pv_lim(Pv)
end

function moment_preserving_limiter_3d!(
        f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int,
        ext_mask, cell_type, block_coords;
        dv = (one(FT), one(FT), one(FT)), eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    if ext_mask === nothing
        return moment_preserving_limiter_3d!(f_array, basis, n_active; dv = dv, eps_tiny = eps_tiny)
    end
    Pv = size(f_array, 1)
    if Pv == P
        return moment_preserving_limiter_3d!(f_array, basis, basis, n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 2
        return moment_preserving_limiter_3d!(f_array, basis, gll_basis(Val(2), FT), n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 3
        return moment_preserving_limiter_3d!(f_array, basis, gll_basis(Val(3), FT), n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 4
        return moment_preserving_limiter_3d!(f_array, basis, gll_basis(Val(4), FT), n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    elseif Pv == 5
        return moment_preserving_limiter_3d!(f_array, basis, gll_basis(Val(5), FT), n_active, ext_mask, cell_type, block_coords; dv = dv, eps_tiny = eps_tiny)
    end
    return _throw_unsupported_pv_lim(Pv)
end

moment_preserving_limiter!(pool::PhaseSpacePool1D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    moment_preserving_limiter!(pool.f, basis, n_active; kwargs...)

moment_preserving_limiter_2d!(pool::PhaseSpacePool2D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    moment_preserving_limiter_2d!(pool.f, basis, n_active; kwargs...)

moment_preserving_limiter_3d!(pool::PhaseSpacePool3D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    moment_preserving_limiter_3d!(pool.f, basis, n_active; kwargs...)

end # module KernelsLimiter

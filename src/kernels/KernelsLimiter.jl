module KernelsLimiter

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids
using ..KernelsVlasovCPU: cpu_limiter_1d!, cpu_limiter_2d!, cpu_limiter_3d!, _use_native_cpu
using ..TimerUtils: @_cpu_batch, @_fma

@noinline _throw_unsupported_pv_lim(pv::Int) = throw(ArgumentError("Unsupported velocity polynomial node count Pv = $pv (expected 2..5)"))

export zhang_shu_limiter!, zhang_shu_limiter_kernel!,
    zhang_shu_limiter_2d!, zhang_shu_limiter_2d_kernel!,
    zhang_shu_limiter_3d!, zhang_shu_limiter_3d_kernel!,
    subcell_limiter!, subcell_limiter_2d!, subcell_limiter_3d!

# ------------------------------------------------------------------------------
# 1D3V limiter
# ------------------------------------------------------------------------------
macro _limiter_1d_kernels(P)
    P isa Integer || error("@_limiter_1d_kernels requires an integer literal")
    kname = Symbol("zhang_shu_limiter_kernel_", P)
    inv_norm = 1.0 / (2.0^4)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    f,
                    @Const(basis::GLLBasis{$P, FT}),
                    n_active::Int,
                    eps_tiny::FT
                ) where {FT}
                # One workgroup per 4D element b
                β, γ, δ, α = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh = @localmem FT ($P, $P, $P, $P)
                sh_w = @localmem FT ($P, $P, $P, $P)

                w = basis.w
                val = f[β, γ, δ, α, b]
                weight = w[β] * w[γ] * w[δ] * w[α]

                sh[β, γ, δ, α] = val
                sh_w[β, γ, δ, α] = val * weight
                @synchronize

                # Thread (1, 1, 1, 1) computes element average f_bar and f_min
                if β == 1 && γ == 1 && δ == 1 && α == 1
                    sum_w = zero(FT)
                    f_min = sh[1, 1, 1, 1]
                    for a in 1:$P, d in 1:$P, c in 1:$P, r in 1:$P
                        v = sh[r, c, d, a]
                        sum_w += sh_w[r, c, d, a]
                        f_min = min(f_min, v)
                    end
                    # The integral of weights over [-1, 1]⁴ is 2⁴
                    f_bar = sum_w * FT($inv_norm)

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    # Store theta and f_bar for broadcast
                    sh[1, 1, 1, 1] = theta
                    sh[1, 1, 1, 2] = f_bar
                end
                @synchronize

                theta = sh[1, 1, 1, 1]
                f_bar = sh[1, 1, 1, 2]

                # Rescale nodal values.  `f` is re-read rather than reusing `val`: the
                # KernelAbstractions 0.9 CPU backend does not carry plain variables across
                # `@synchronize`.  No work-item writes `f` before this point, so it is the
                # same value.
                val = f[β, γ, δ, α, b]
                @_fma f[β, γ, δ, α, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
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

                w = basis.w
                w_spatial_x = w[α_x]
                w_vel = w[β] * w[γ] * w[δ]

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                # Each thread reduces along α_y
                sum_y = zero(FT)
                min_y = f[β, γ, δ, α_x, 1, b]
                for α_y in 1:$P
                    val = f[β, γ, δ, α_x, α_y, b]
                    sum_y += val * (w_vel * w_spatial_x * w[α_y])
                    min_y = min(min_y, val)
                end

                sh_w[β, γ, δ, α_x] = sum_y
                sh_min[β, γ, δ, α_x] = min_y
                @synchronize

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    sum_total = zero(FT)
                    f_min = sh_min[1, 1, 1, 1]
                    for a in 1:$P, d in 1:$P, c in 1:$P, r in 1:$P
                        sum_total += sh_w[r, c, d, a]
                        f_min = min(f_min, sh_min[r, c, d, a])
                    end
                    # The integral of weights over [-1, 1]⁵ is 2⁵
                    f_bar = sum_total * FT($inv_norm)

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    sh_w[1, 1, 1, 1] = theta
                    sh_w[1, 1, 1, 2] = f_bar
                end
                @synchronize

                theta = sh_w[1, 1, 1, 1]
                f_bar = sh_w[1, 1, 1, 2]

                for α_y in 1:$P
                    val = f[β, γ, δ, α_x, α_y, b]
                    @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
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

                ix = Int(block_coords[1, b])
                iy = Int(block_coords[2, b])
                ct = cell_type[ix, iy]

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_wt = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                if ct == Int8(2)
                    w = basis.w
                    w_spatial_x = w[α_x]
                    w_vel = w[β] * w[γ] * w[δ]
                    sum_y = zero(FT)
                    min_y = f[β, γ, δ, α_x, 1, b]
                    for α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, b]
                        sum_y += val * (w_vel * w_spatial_x * w[α_y])
                        min_y = min(min_y, val)
                    end
                    sh_w[β, γ, δ, α_x] = sum_y
                    sh_min[β, γ, δ, α_x] = min_y
                elseif ct == Int8(1)
                    w = basis.w
                    w_spatial_x = w[α_x]
                    w_vel = w[β] * w[γ] * w[δ]
                    sum_y = zero(FT)
                    wt_y = zero(FT)
                    min_y = typemax(FT)
                    for α_y in 1:$P
                        if ext_mask[α_x, α_y, ix, iy]
                            wt = w_vel * w_spatial_x * w[α_y]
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
                @synchronize

                if ct != Int8(0) && β == 1 && γ == 1 && δ == 1 && α_x == 1
                    sum_total = zero(FT)
                    sum_w = zero(FT)
                    f_min = ct == Int8(2) ? sh_min[1, 1, 1, 1] : typemax(FT)
                    for a in 1:$P, d in 1:$P, c in 1:$P, r in 1:$P
                        sum_total += sh_w[r, c, d, a]
                        if ct == Int8(1)
                            sum_w += sh_wt[r, c, d, a]
                        end
                        f_min = min(f_min, sh_min[r, c, d, a])
                    end
                    f_bar = ct == Int8(2) ? (sum_total * FT($inv_norm)) : (sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT))

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    sh_w[1, 1, 1, 1] = theta
                    sh_w[1, 1, 1, 2] = f_bar
                end
                @synchronize

                if ct == Int8(0)
                    for α_y in 1:$P
                        f[β, γ, δ, α_x, α_y, b] = zero(FT)
                    end
                elseif ct == Int8(2)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[1, 1, 1, 2]
                    for α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, b]
                        @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                    end
                else
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[1, 1, 1, 2]
                    for α_y in 1:$P
                        if ext_mask[α_x, α_y, ix, iy]
                            val = f[β, γ, δ, α_x, α_y, b]
                            @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                        else
                            f[β, γ, δ, α_x, α_y, b] = zero(FT)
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

                w = basis.w
                wv = basis_v.w
                w_spatial_x = w[α_x]
                w_vel = wv[β] * wv[γ] * wv[δ]

                sh_w = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_min = @localmem FT ($Pv, $Pv, $Pv, $P)

                sum_y = zero(FT)
                min_y = f[β, γ, δ, α_x, 1, b]
                for α_y in 1:$P
                    val = f[β, γ, δ, α_x, α_y, b]
                    sum_y += val * (w_vel * w_spatial_x * w[α_y])
                    min_y = min(min_y, val)
                end

                sh_w[β, γ, δ, α_x] = sum_y
                sh_min[β, γ, δ, α_x] = min_y
                @synchronize

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    sum_total = zero(FT)
                    f_min = sh_min[1, 1, 1, 1]
                    for a in 1:$P, d in 1:$Pv, c in 1:$Pv, r in 1:$Pv
                        sum_total += sh_w[r, c, d, a]
                        f_min = min(f_min, sh_min[r, c, d, a])
                    end
                    f_bar = sum_total * FT($inv_norm)

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    sh_w[1, 1, 1, 1] = theta
                    sh_w[1, 1, 1, 2] = f_bar
                end
                @synchronize

                theta = sh_w[1, 1, 1, 1]
                f_bar = sh_w[1, 1, 1, 2]

                for α_y in 1:$P
                    val = f[β, γ, δ, α_x, α_y, b]
                    @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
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

                ix = Int(block_coords[1, b])
                iy = Int(block_coords[2, b])
                ct = cell_type[ix, iy]

                sh_w = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_wt = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_min = @localmem FT ($Pv, $Pv, $Pv, $P)

                if ct == Int8(2)
                    w = basis.w
                    wv = basis_v.w
                    w_spatial_x = w[α_x]
                    w_vel = wv[β] * wv[γ] * wv[δ]
                    sum_y = zero(FT)
                    min_y = f[β, γ, δ, α_x, 1, b]
                    for α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, b]
                        sum_y += val * (w_vel * w_spatial_x * w[α_y])
                        min_y = min(min_y, val)
                    end
                    sh_w[β, γ, δ, α_x] = sum_y
                    sh_min[β, γ, δ, α_x] = min_y
                elseif ct == Int8(1)
                    w = basis.w
                    wv = basis_v.w
                    w_spatial_x = w[α_x]
                    w_vel = wv[β] * wv[γ] * wv[δ]
                    sum_y = zero(FT)
                    wt_y = zero(FT)
                    min_y = typemax(FT)
                    for α_y in 1:$P
                        if ext_mask[α_x, α_y, ix, iy]
                            wt = w_vel * w_spatial_x * w[α_y]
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
                @synchronize

                if ct != Int8(0) && β == 1 && γ == 1 && δ == 1 && α_x == 1
                    sum_total = zero(FT)
                    sum_w = zero(FT)
                    f_min = ct == Int8(2) ? sh_min[1, 1, 1, 1] : typemax(FT)
                    for a in 1:$P, d in 1:$Pv, c in 1:$Pv, r in 1:$Pv
                        sum_total += sh_w[r, c, d, a]
                        if ct == Int8(1)
                            sum_w += sh_wt[r, c, d, a]
                        end
                        f_min = min(f_min, sh_min[r, c, d, a])
                    end
                    f_bar = ct == Int8(2) ? (sum_total * FT($inv_norm)) : (sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT))

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    sh_w[1, 1, 1, 1] = theta
                    sh_w[1, 1, 1, 2] = f_bar
                end
                @synchronize

                if ct == Int8(0)
                    for α_y in 1:$P
                        f[β, γ, δ, α_x, α_y, b] = zero(FT)
                    end
                elseif ct == Int8(2)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[1, 1, 1, 2]
                    for α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, b]
                        @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                    end
                else
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[1, 1, 1, 2]
                    for α_y in 1:$P
                        if ext_mask[α_x, α_y, ix, iy]
                            val = f[β, γ, δ, α_x, α_y, b]
                            @_fma f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                        else
                            f[β, γ, δ, α_x, α_y, b] = zero(FT)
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

                w = basis.w
                w_spatial_x = w[α_x]
                w_vel = w[β] * w[γ] * w[δ]

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                sum_yz = zero(FT)
                min_yz = f[β, γ, δ, α_x, 1, 1, b]
                for α_z in 1:$P, α_y in 1:$P
                    val = f[β, γ, δ, α_x, α_y, α_z, b]
                    sum_yz += val * (w_vel * w_spatial_x * w[α_y] * w[α_z])
                    min_yz = min(min_yz, val)
                end

                sh_w[β, γ, δ, α_x] = sum_yz
                sh_min[β, γ, δ, α_x] = min_yz
                @synchronize

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    sum_total = zero(FT)
                    f_min = sh_min[1, 1, 1, 1]
                    for a in 1:$P, d in 1:$P, c in 1:$P, r in 1:$P
                        sum_total += sh_w[r, c, d, a]
                        f_min = min(f_min, sh_min[r, c, d, a])
                    end
                    # The integral of weights over [-1, 1]⁶ is 2⁶
                    f_bar = sum_total * FT($inv_norm)

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    sh_w[1, 1, 1, 1] = theta
                    sh_w[1, 1, 1, 2] = f_bar
                end
                @synchronize

                theta = sh_w[1, 1, 1, 1]
                f_bar = sh_w[1, 1, 1, 2]

                for α_z in 1:$P, α_y in 1:$P
                    val = f[β, γ, δ, α_x, α_y, α_z, b]
                    @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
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

                ix = Int(block_coords[1, b])
                iy = Int(block_coords[2, b])
                iz = Int(block_coords[3, b])
                ct = cell_type[ix, iy, iz]

                sh_w = @localmem FT ($P, $P, $P, $P)
                sh_wt = @localmem FT ($P, $P, $P, $P)
                sh_min = @localmem FT ($P, $P, $P, $P)

                if ct == Int8(2)
                    w = basis.w
                    w_spatial_x = w[α_x]
                    w_vel = w[β] * w[γ] * w[δ]
                    sum_yz = zero(FT)
                    min_yz = f[β, γ, δ, α_x, 1, 1, b]
                    for α_z in 1:$P, α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, α_z, b]
                        sum_yz += val * (w_vel * w_spatial_x * w[α_y] * w[α_z])
                        min_yz = min(min_yz, val)
                    end
                    sh_w[β, γ, δ, α_x] = sum_yz
                    sh_min[β, γ, δ, α_x] = min_yz
                elseif ct == Int8(1)
                    w = basis.w
                    w_spatial_x = w[α_x]
                    w_vel = w[β] * w[γ] * w[δ]
                    sum_yz = zero(FT)
                    wt_yz = zero(FT)
                    min_yz = typemax(FT)
                    for α_z in 1:$P, α_y in 1:$P
                        if ext_mask[α_x, α_y, α_z, ix, iy, iz]
                            wt = w_vel * w_spatial_x * w[α_y] * w[α_z]
                            val = f[β, γ, δ, α_x, α_y, α_z, b]
                            sum_yz += val * wt
                            wt_yz += wt
                            min_yz = min(min_yz, val)
                        end
                    end
                    sh_w[β, γ, δ, α_x] = sum_yz
                    sh_wt[β, γ, δ, α_x] = wt_yz
                    sh_min[β, γ, δ, α_x] = min_yz
                end
                @synchronize

                if ct != Int8(0) && β == 1 && γ == 1 && δ == 1 && α_x == 1
                    sum_total = zero(FT)
                    sum_w = zero(FT)
                    f_min = ct == Int8(2) ? sh_min[1, 1, 1, 1] : typemax(FT)
                    for a in 1:$P, d in 1:$P, c in 1:$P, r in 1:$P
                        sum_total += sh_w[r, c, d, a]
                        if ct == Int8(1)
                            sum_w += sh_wt[r, c, d, a]
                        end
                        f_min = min(f_min, sh_min[r, c, d, a])
                    end
                    f_bar = ct == Int8(2) ? (sum_total * FT($inv_norm)) : (sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT))

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    sh_w[1, 1, 1, 1] = theta
                    sh_w[1, 1, 1, 2] = f_bar
                end
                @synchronize

                if ct == Int8(0)
                    for α_z in 1:$P, α_y in 1:$P
                        f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
                    end
                elseif ct == Int8(2)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[1, 1, 1, 2]
                    for α_z in 1:$P, α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, α_z, b]
                        @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                    end
                else
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[1, 1, 1, 2]
                    for α_z in 1:$P, α_y in 1:$P
                        if ext_mask[α_x, α_y, α_z, ix, iy, iz]
                            val = f[β, γ, δ, α_x, α_y, α_z, b]
                            @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                        else
                            f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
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

                w = basis.w
                wv = basis_v.w
                w_spatial_x = w[α_x]
                w_vel = wv[β] * wv[γ] * wv[δ]

                sh_w = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_min = @localmem FT ($Pv, $Pv, $Pv, $P)

                sum_yz = zero(FT)
                min_yz = f[β, γ, δ, α_x, 1, 1, b]
                for α_z in 1:$P, α_y in 1:$P
                    val = f[β, γ, δ, α_x, α_y, α_z, b]
                    sum_yz += val * (w_vel * w_spatial_x * w[α_y] * w[α_z])
                    min_yz = min(min_yz, val)
                end

                sh_w[β, γ, δ, α_x] = sum_yz
                sh_min[β, γ, δ, α_x] = min_yz
                @synchronize

                if β == 1 && γ == 1 && δ == 1 && α_x == 1
                    sum_total = zero(FT)
                    f_min = sh_min[1, 1, 1, 1]
                    for a in 1:$P, d in 1:$Pv, c in 1:$Pv, r in 1:$Pv
                        sum_total += sh_w[r, c, d, a]
                        f_min = min(f_min, sh_min[r, c, d, a])
                    end
                    f_bar = sum_total * FT($inv_norm)

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    sh_w[1, 1, 1, 1] = theta
                    sh_w[1, 1, 1, 2] = f_bar
                end
                @synchronize

                theta = sh_w[1, 1, 1, 1]
                f_bar = sh_w[1, 1, 1, 2]

                for α_z in 1:$P, α_y in 1:$P
                    val = f[β, γ, δ, α_x, α_y, α_z, b]
                    @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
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

                ix = Int(block_coords[1, b])
                iy = Int(block_coords[2, b])
                iz = Int(block_coords[3, b])
                ct = cell_type[ix, iy, iz]

                sh_w = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_wt = @localmem FT ($Pv, $Pv, $Pv, $P)
                sh_min = @localmem FT ($Pv, $Pv, $Pv, $P)

                if ct == Int8(2)
                    w = basis.w
                    wv = basis_v.w
                    w_spatial_x = w[α_x]
                    w_vel = wv[β] * wv[γ] * wv[δ]
                    sum_yz = zero(FT)
                    min_yz = f[β, γ, δ, α_x, 1, 1, b]
                    for α_z in 1:$P, α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, α_z, b]
                        sum_yz += val * (w_vel * w_spatial_x * w[α_y] * w[α_z])
                        min_yz = min(min_yz, val)
                    end
                    sh_w[β, γ, δ, α_x] = sum_yz
                    sh_min[β, γ, δ, α_x] = min_yz
                elseif ct == Int8(1)
                    w = basis.w
                    wv = basis_v.w
                    w_spatial_x = w[α_x]
                    w_vel = wv[β] * wv[γ] * wv[δ]
                    sum_yz = zero(FT)
                    wt_yz = zero(FT)
                    min_yz = typemax(FT)
                    for α_z in 1:$P, α_y in 1:$P
                        if ext_mask[α_x, α_y, α_z, ix, iy, iz]
                            wt = w_vel * w_spatial_x * w[α_y] * w[α_z]
                            val = f[β, γ, δ, α_x, α_y, α_z, b]
                            sum_yz += val * wt
                            wt_yz += wt
                            min_yz = min(min_yz, val)
                        end
                    end
                    sh_w[β, γ, δ, α_x] = sum_yz
                    sh_wt[β, γ, δ, α_x] = wt_yz
                    sh_min[β, γ, δ, α_x] = min_yz
                end
                @synchronize

                if ct != Int8(0) && β == 1 && γ == 1 && δ == 1 && α_x == 1
                    sum_total = zero(FT)
                    sum_w = zero(FT)
                    f_min = ct == Int8(2) ? sh_min[1, 1, 1, 1] : typemax(FT)
                    for a in 1:$P, d in 1:$Pv, c in 1:$Pv, r in 1:$Pv
                        sum_total += sh_w[r, c, d, a]
                        if ct == Int8(1)
                            sum_w += sh_wt[r, c, d, a]
                        end
                        f_min = min(f_min, sh_min[r, c, d, a])
                    end
                    f_bar = ct == Int8(2) ? (sum_total * FT($inv_norm)) : (sum_w > zero(FT) ? (sum_total / sum_w) : zero(FT))

                    theta = one(FT)
                    if f_min < zero(FT) && f_bar > zero(FT)
                        theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
                    elseif f_bar <= zero(FT)
                        theta = zero(FT)
                    end

                    sh_w[1, 1, 1, 1] = theta
                    sh_w[1, 1, 1, 2] = f_bar
                end
                @synchronize

                if ct == Int8(0)
                    for α_z in 1:$P, α_y in 1:$P
                        f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
                    end
                elseif ct == Int8(2)
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[1, 1, 1, 2]
                    for α_z in 1:$P, α_y in 1:$P
                        val = f[β, γ, δ, α_x, α_y, α_z, b]
                        @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                    end
                else
                    theta = sh_w[1, 1, 1, 1]
                    f_bar = sh_w[1, 1, 1, 2]
                    for α_z in 1:$P, α_y in 1:$P
                        if ext_mask[α_x, α_y, α_z, ix, iy, iz]
                            val = f[β, γ, δ, α_x, α_y, α_z, b]
                            @_fma f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
                        else
                            f[β, γ, δ, α_x, α_y, α_z, b] = zero(FT)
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

function _subcell_limiter!(
        f_array::AbstractArray{FT}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        n_active::Int, eps_tiny::Real, vnd::Val{ND}
    ) where {P, Pv, FT, ND}
    eps_ft = FT(eps_tiny)
    w = basis.w
    wv = basis_v.w
    if _use_native_cpu(f_array)
        f_vec = vec(f_array)
        vp = Val(P)
        vpv = Val(Pv)
        @_cpu_batch for b in 1:n_active
            _subcell_block_nd!(f_vec, w, wv, b, eps_ft, vp, vpv, vnd)
        end
        return nothing
    end
    backend = get_backend(f_array)
    kernel! = _subcell_limiter_kernel!(backend, 64)
    kernel!(f_array, w, wv, n_active, eps_ft, Val(P), Val(Pv), vnd; ndrange = n_active)
    return nothing
end

function _subcell_limiter!(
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
        f_vec = vec(f_array)
        vp = Val(P)
        vpv = Val(Pv)
        @_cpu_batch for b in 1:n_active
            _subcell_block_nd_masked!(f_vec, w, wv, block_coords, ext_mask, cell_type, b, eps_ft, vp, vpv, vnd)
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

end # module KernelsLimiter

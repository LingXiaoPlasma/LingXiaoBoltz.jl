module KernelsLimiter

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids
using ..Grids2D
using ..Grids3D
using ..KernelsVlasovCPU: cpu_limiter_1d!, cpu_limiter_3d!, _use_native_cpu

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
    return esc(quote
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
            f[β, γ, δ, α, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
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
    end)
end

# ------------------------------------------------------------------------------
# 2D3V limiter
# ------------------------------------------------------------------------------
macro _limiter_2d_kernels(P)
    P isa Integer || error("@_limiter_2d_kernels requires an integer literal")
    kname = Symbol("zhang_shu_limiter_2d_kernel_", P)
    inv_norm = 1.0 / (2.0^5)
    return esc(quote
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
                f[β, γ, δ, α_x, α_y, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
            end
        end

        """
            zhang_shu_limiter_2d!(f_array, basis, n_active; eps_tiny=1e-10)
            zhang_shu_limiter_2d!(pool, basis, n_active; eps_tiny=1e-10)

        Apply the branchless Zhang-Shu positivity limiter to all active 5D elements in 2D3V.
        Conserves cell-integrated ion mass to machine precision while enforcing f >= 0.
        """
        function zhang_shu_limiter_2d!(f_array::AbstractArray{FT, 6}, basis::GLLBasis{$P, FT}, n_active::Int; eps_tiny::Real = 1.0e-10) where {FT}
            backend = get_backend(f_array)
            kernel! = $(kname)(backend, ($P, $P, $P, $P))
            kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange = ($P, $P, $P, $P * n_active))
            return nothing
        end
    end)
end

# ------------------------------------------------------------------------------
# 3D3V limiter
# ------------------------------------------------------------------------------
macro _limiter_3d_kernels(P)
    P isa Integer || error("@_limiter_3d_kernels requires an integer literal")
    kname = Symbol("zhang_shu_limiter_3d_kernel_", P)
    inv_norm = 1.0 / (2.0^6)
    return esc(quote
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
                f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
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
                return zhang_shu_limiter_3d!(f_array, basis, gll_basis(Val(Pv), FT), n_active; eps_tiny = eps_tiny)
            end
            backend = get_backend(f_array)
            kernel! = $(kname)(backend, ($P, $P, $P, $P))
            kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange = ($P, $P, $P, $P * n_active))
            return nothing
        end
    end)
end

macro _limiter_3d_pair_kernels(P, Pv)
    (P isa Integer && Pv isa Integer) || error("@_limiter_3d_pair_kernels requires integer literals")
    kname = Symbol("zhang_shu_limiter_3d_kernel_", P, "_", Pv)
    inv_norm = 1.0 / (2.0^6)
    return esc(quote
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
                f[β, γ, δ, α_x, α_y, α_z, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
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
    end)
end

@_limiter_1d_kernels 2
@_limiter_1d_kernels 3
@_limiter_1d_kernels 4
@_limiter_1d_kernels 5

@_limiter_2d_kernels 2
@_limiter_2d_kernels 3
@_limiter_2d_kernels 4
@_limiter_2d_kernels 5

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
# Subcell GLL Positivity-Preserving Limiter (Phase 18, M95)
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

@inline function _subcell_velocity_slice!(
        f::AbstractArray{FT}, base::Int, wv, eps_tiny::FT, ::Val{Pv}
    ) where {FT, Pv}
    @inbounds begin
        # Fast check on this Pv^3 velocity slice
        s_min = f[base + 1]
        for k in 1:(Pv * Pv * Pv)
            s_min = min(s_min, f[base + k])
        end
        s_min >= zero(FT) && return false

        # Two rounds of isotropic 6-neighbor positive-mass subcell redistribution
        for _ in 1:2
            any_neg = false
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                i = base + β + Pv * ((γ - 1) + Pv * (δ - 1))
                val = f[i]
                val >= zero(FT) && continue
                any_neg = true
                w_i = wv[β] * wv[γ] * wv[δ]
                D = -val * w_i

                m_tot = zero(FT)
                if β > 1
                    v1 = f[i - 1]
                    v1 > zero(FT) && (m_tot += v1 * (wv[β - 1] * wv[γ] * wv[δ]))
                end
                if β < Pv
                    v2 = f[i + 1]
                    v2 > zero(FT) && (m_tot += v2 * (wv[β + 1] * wv[γ] * wv[δ]))
                end
                if γ > 1
                    v3 = f[i - Pv]
                    v3 > zero(FT) && (m_tot += v3 * (wv[β] * wv[γ - 1] * wv[δ]))
                end
                if γ < Pv
                    v4 = f[i + Pv]
                    v4 > zero(FT) && (m_tot += v4 * (wv[β] * wv[γ + 1] * wv[δ]))
                end
                stride_z = Pv * Pv
                if δ > 1
                    v5 = f[i - stride_z]
                    v5 > zero(FT) && (m_tot += v5 * (wv[β] * wv[γ] * wv[δ - 1]))
                end
                if δ < Pv
                    v6 = f[i + stride_z]
                    v6 > zero(FT) && (m_tot += v6 * (wv[β] * wv[γ] * wv[δ + 1]))
                end

                if m_tot > zero(FT)
                    frac = min(one(FT), D / m_tot)
                    keep = one(FT) - frac
                    if β > 1 && f[i - 1] > zero(FT)
                        f[i - 1] *= keep
                    end
                    if β < Pv && f[i + 1] > zero(FT)
                        f[i + 1] *= keep
                    end
                    if γ > 1 && f[i - Pv] > zero(FT)
                        f[i - Pv] *= keep
                    end
                    if γ < Pv && f[i + Pv] > zero(FT)
                        f[i + Pv] *= keep
                    end
                    if δ > 1 && f[i - stride_z] > zero(FT)
                        f[i - stride_z] *= keep
                    end
                    if δ < Pv && f[i + stride_z] > zero(FT)
                        f[i + stride_z] *= keep
                    end
                    f[i] = frac >= one(FT) ? (val + m_tot / w_i) : zero(FT)
                end
            end
            !any_neg && return false
        end

        # Check if any node in the Pv^3 slice is still negative
        sum_w = zero(FT)
        f_min = f[base + 1]
        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            i = base + β + Pv * ((γ - 1) + Pv * (δ - 1))
            v = f[i]
            sum_w += v * (wv[β] * wv[γ] * wv[δ])
            f_min = min(f_min, v)
        end
        f_min >= zero(FT) && return false

        f_bar = sum_w * FT(0.125)
        if f_bar > zero(FT)
            denom = f_bar - f_min
            theta = denom > zero(FT) ? min(one(FT), f_bar / denom) : one(FT)
            for k in 1:(Pv * Pv * Pv)
                val = f[base + k]
                f[base + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
            end
            return false
        end
        return true
    end
end

@inline function _subcell_block_1d!(
        f::AbstractArray{FT, 5}, w, b::Int, eps_tiny::FT, ::Val{P}
    ) where {FT, P}
    @inbounds begin
        f_min_blk = f[1, 1, 1, 1, b]
        for α in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            f_min_blk = min(f_min_blk, f[β, γ, δ, α, b])
        end
        f_min_blk >= zero(FT) && return nothing

        inv_2 = FT(0.5)
        any_neg_after_sp = false
        for δ in 1:P, γ in 1:P, β in 1:P
            s_w = zero(FT)
            f_min_sp = f[β, γ, δ, 1, b]
            for α in 1:P
                v = f[β, γ, δ, α, b]
                s_w += v * w[α]
                f_min_sp = min(f_min_sp, v)
            end
            f_min_sp >= zero(FT) && continue
            f_bar_sp = s_w * inv_2
            if f_bar_sp > zero(FT)
                denom = f_bar_sp - f_min_sp
                theta = denom > zero(FT) ? min(one(FT), f_bar_sp / denom) : one(FT)
                for α in 1:P
                    val = f[β, γ, δ, α, b]
                    f[β, γ, δ, α, b] = max(zero(FT), theta * (val - f_bar_sp) + f_bar_sp)
                end
            else
                any_neg_after_sp = true
            end
        end
        !any_neg_after_sp && return nothing

        # Stage 2: Velocity subcell limiting per spatial node α
        still_neg = false
        stride_v = P * P * P
        base_b = (b - 1) * P * stride_v
        for α in 1:P
            base_α = base_b + (α - 1) * stride_v
            still_neg |= _subcell_velocity_slice!(f, base_α, w, eps_tiny, Val(P))
        end
        !still_neg && return nothing

        # Block-level fallback if an entire spatial node had negative density
        sum_w = zero(FT)
        f_min = f[1, 1, 1, 1, b]
        for α in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            v = f[β, γ, δ, α, b]
            sum_w += v * (w[β] * w[γ] * w[δ] * w[α])
            f_min = min(f_min, v)
        end
        f_bar = sum_w * FT(1 / 16)
        theta = (f_min < zero(FT) && f_bar > zero(FT)) ?
            min(one(FT), f_bar / (f_bar - f_min + eps_tiny)) :
            (f_bar <= zero(FT) ? zero(FT) : one(FT))
        for α in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            val = f[β, γ, δ, α, b]
            f[β, γ, δ, α, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

@inline function _subcell_block_2d!(
        f::AbstractArray{FT, 6}, w, b::Int, eps_tiny::FT, ::Val{P}
    ) where {FT, P}
    @inbounds begin
        f_min_blk = f[1, 1, 1, 1, 1, b]
        for ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            f_min_blk = min(f_min_blk, f[β, γ, δ, ax, ay, b])
        end
        f_min_blk >= zero(FT) && return nothing

        inv_4 = FT(0.25)
        any_neg_after_sp = false
        for δ in 1:P, γ in 1:P, β in 1:P
            s_w = zero(FT)
            f_min_sp = f[β, γ, δ, 1, 1, b]
            for ay in 1:P, ax in 1:P
                v = f[β, γ, δ, ax, ay, b]
                s_w += v * (w[ax] * w[ay])
                f_min_sp = min(f_min_sp, v)
            end
            f_min_sp >= zero(FT) && continue
            f_bar_sp = s_w * inv_4
            if f_bar_sp > zero(FT)
                denom = f_bar_sp - f_min_sp
                theta = denom > zero(FT) ? min(one(FT), f_bar_sp / denom) : one(FT)
                for ay in 1:P, ax in 1:P
                    val = f[β, γ, δ, ax, ay, b]
                    f[β, γ, δ, ax, ay, b] = max(zero(FT), theta * (val - f_bar_sp) + f_bar_sp)
                end
            else
                any_neg_after_sp = true
            end
        end
        !any_neg_after_sp && return nothing

        still_neg = false
        stride_v = P * P * P
        base_b = (b - 1) * P * P * stride_v
        for ay in 1:P, ax in 1:P
            base_α = base_b + ((ay - 1) * P + (ax - 1)) * stride_v
            still_neg |= _subcell_velocity_slice!(f, base_α, w, eps_tiny, Val(P))
        end
        !still_neg && return nothing

        sum_w = zero(FT)
        f_min = f[1, 1, 1, 1, 1, b]
        for ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            v = f[β, γ, δ, ax, ay, b]
            sum_w += v * (w[β] * w[γ] * w[δ] * w[ax] * w[ay])
            f_min = min(f_min, v)
        end
        f_bar = sum_w * FT(1 / 32)
        theta = (f_min < zero(FT) && f_bar > zero(FT)) ?
            min(one(FT), f_bar / (f_bar - f_min + eps_tiny)) :
            (f_bar <= zero(FT) ? zero(FT) : one(FT))
        for ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            val = f[β, γ, δ, ax, ay, b]
            f[β, γ, δ, ax, ay, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

@inline function _subcell_block_3d!(
        f::AbstractArray{FT, 7}, w, wv, b::Int, eps_tiny::FT, ::Val{P}, ::Val{Pv}
    ) where {FT, P, Pv}
    @inbounds begin
        f_min_blk = f[1, 1, 1, 1, 1, 1, b]
        for az in 1:P, ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            f_min_blk = min(f_min_blk, f[β, γ, δ, ax, ay, az, b])
        end
        f_min_blk >= zero(FT) && return nothing

        inv_8 = FT(0.125)
        any_neg_after_sp = false
        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            s_w = zero(FT)
            f_min_sp = f[β, γ, δ, 1, 1, 1, b]
            for az in 1:P, ay in 1:P, ax in 1:P
                v = f[β, γ, δ, ax, ay, az, b]
                s_w += v * (w[ax] * w[ay] * w[az])
                f_min_sp = min(f_min_sp, v)
            end
            f_min_sp >= zero(FT) && continue
            f_bar_sp = s_w * inv_8
            if f_bar_sp > zero(FT)
                denom = f_bar_sp - f_min_sp
                theta = denom > zero(FT) ? min(one(FT), f_bar_sp / denom) : one(FT)
                for az in 1:P, ay in 1:P, ax in 1:P
                    val = f[β, γ, δ, ax, ay, az, b]
                    f[β, γ, δ, ax, ay, az, b] = max(zero(FT), theta * (val - f_bar_sp) + f_bar_sp)
                end
            else
                any_neg_after_sp = true
            end
        end
        !any_neg_after_sp && return nothing

        still_neg = false
        stride_v = Pv * Pv * Pv
        base_b = (b - 1) * P * P * P * stride_v
        for az in 1:P, ay in 1:P, ax in 1:P
            base_α = base_b + (((az - 1) * P + (ay - 1)) * P + (ax - 1)) * stride_v
            still_neg |= _subcell_velocity_slice!(f, base_α, wv, eps_tiny, Val(Pv))
        end
        !still_neg && return nothing

        sum_w = zero(FT)
        f_min = f[1, 1, 1, 1, 1, 1, b]
        for az in 1:P, ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            v = f[β, γ, δ, ax, ay, az, b]
            sum_w += v * (wv[β] * wv[γ] * wv[δ] * w[ax] * w[ay] * w[az])
            f_min = min(f_min, v)
        end
        f_bar = sum_w * FT(1 / 64)
        theta = (f_min < zero(FT) && f_bar > zero(FT)) ?
            min(one(FT), f_bar / (f_bar - f_min + eps_tiny)) :
            (f_bar <= zero(FT) ? zero(FT) : one(FT))
        for az in 1:P, ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            val = f[β, γ, δ, ax, ay, az, b]
            f[β, γ, δ, ax, ay, az, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

@kernel unsafe_indices = true function _subcell_limiter_1d_kernel!(
        f, @Const(w), n_active::Int, eps_tiny::FT, ::Val{P}
    ) where {FT, P}
    b = @index(Global, Linear)
    if b <= n_active
        _subcell_block_1d!(f, w, b, eps_tiny, Val(P))
    end
end

@kernel unsafe_indices = true function _subcell_limiter_2d_kernel!(
        f, @Const(w), n_active::Int, eps_tiny::FT, ::Val{P}
    ) where {FT, P}
    b = @index(Global, Linear)
    if b <= n_active
        _subcell_block_2d!(f, w, b, eps_tiny, Val(P))
    end
end

@kernel unsafe_indices = true function _subcell_limiter_3d_kernel!(
        f, @Const(w), @Const(wv), n_active::Int, eps_tiny::FT, ::Val{P}, ::Val{Pv}
    ) where {FT, P, Pv}
    b = @index(Global, Linear)
    if b <= n_active
        _subcell_block_3d!(f, w, wv, b, eps_tiny, Val(P), Val(Pv))
    end
end

"""
    subcell_limiter!(f_array_or_pool, basis, n_active; eps_tiny=1e-10)

Apply the two-stage GLL subcell positivity-preserving limiter in 1D3V.
Limits spatial fibers at fixed velocity node `(β, γ, δ)` first (preserving kinetic
energy and momentum exactly), followed by 1D velocity-subcell nearest-neighbor
mass redistribution.
"""
function subcell_limiter!(
        f_array::AbstractArray{FT, 5}, basis::GLLBasis{P, FT}, n_active::Int;
        eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    eps_ft = FT(eps_tiny)
    w = basis.w
    if _use_native_cpu(f_array)
        Threads.@threads :static for b in 1:n_active
            _subcell_block_1d!(f_array, w, b, eps_ft, Val(P))
        end
        return nothing
    end
    backend = get_backend(f_array)
    kernel! = _subcell_limiter_1d_kernel!(backend, 64)
    kernel!(f_array, w, n_active, eps_ft, Val(P); ndrange = n_active)
    return nothing
end

"""
    subcell_limiter_2d!(f_array_or_pool, basis, n_active; eps_tiny=1e-10)

Apply the two-stage GLL subcell positivity-preserving limiter in 2D3V.
"""
function subcell_limiter_2d!(
        f_array::AbstractArray{FT, 6}, basis::GLLBasis{P, FT}, n_active::Int;
        eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    eps_ft = FT(eps_tiny)
    w = basis.w
    if _use_native_cpu(f_array)
        Threads.@threads :static for b in 1:n_active
            _subcell_block_2d!(f_array, w, b, eps_ft, Val(P))
        end
        return nothing
    end
    backend = get_backend(f_array)
    kernel! = _subcell_limiter_2d_kernel!(backend, 64)
    kernel!(f_array, w, n_active, eps_ft, Val(P); ndrange = n_active)
    return nothing
end

"""
    subcell_limiter_3d!(f_array_or_pool, basis[, basis_v], n_active; eps_tiny=1e-10)

Apply the two-stage GLL subcell positivity-preserving limiter in 3D3V, supporting
both equal-degree and decoupled `(Px, Pv)` velocity grids.
"""
function subcell_limiter_3d!(
        f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        n_active::Int; eps_tiny::Real = 1.0e-10
    ) where {P, Pv, FT}
    eps_ft = FT(eps_tiny)
    w = basis.w
    wv = basis_v.w
    if _use_native_cpu(f_array)
        Threads.@threads :static for b in 1:n_active
            _subcell_block_3d!(f_array, w, wv, b, eps_ft, Val(P), Val(Pv))
        end
        return nothing
    end
    backend = get_backend(f_array)
    kernel! = _subcell_limiter_3d_kernel!(backend, 64)
    kernel!(f_array, w, wv, n_active, eps_ft, Val(P), Val(Pv); ndrange = n_active)
    return nothing
end

function subcell_limiter_3d!(
        f_array::AbstractArray{FT, 7}, basis::GLLBasis{P, FT}, n_active::Int;
        eps_tiny::Real = 1.0e-10
    ) where {P, FT}
    Pv = size(f_array, 1)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    return subcell_limiter_3d!(f_array, basis, basis_v, n_active; eps_tiny = eps_tiny)
end

subcell_limiter!(pool::PhaseSpacePool1D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    subcell_limiter!(pool.f, basis, n_active; kwargs...)

subcell_limiter_2d!(pool::PhaseSpacePool2D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    subcell_limiter_2d!(pool.f, basis, n_active; kwargs...)

subcell_limiter_3d!(pool::PhaseSpacePool3D3V, basis::GLLBasis, n_active::Int; kwargs...) =
    subcell_limiter_3d!(pool.f, basis, n_active; kwargs...)

end # module KernelsLimiter

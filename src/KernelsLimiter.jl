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
    zhang_shu_limiter_3d!, zhang_shu_limiter_3d_kernel!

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

end # module KernelsLimiter

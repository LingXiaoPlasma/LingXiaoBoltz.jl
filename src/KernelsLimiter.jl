module KernelsLimiter

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids
using ..Grids2D
using ..Grids3D

export zhang_shu_limiter!, zhang_shu_limiter_kernel!,
    zhang_shu_limiter_2d!, zhang_shu_limiter_2d_kernel!,
    zhang_shu_limiter_3d!, zhang_shu_limiter_3d_kernel!

@kernel unsafe_indices = true function zhang_shu_limiter_kernel!(
        f,
        @Const(basis::GLLBasis4{FT}),
        n_active::Int,
        eps_tiny::FT
    ) where {FT}
    # One workgroup per 4D element b (256 threads)
    β, γ, δ, α = @index(Local, NTuple)
    b = @index(Group, NTuple)[4]

    # Shared memory tile for element b
    sh = @localmem FT (4, 4, 4, 4)
    sh_w = @localmem FT (4, 4, 4, 4)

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
        for a in 1:4, d in 1:4, c in 1:4, r in 1:4
            v = sh[r, c, d, a]
            sum_w += sh_w[r, c, d, a]
            f_min = min(f_min, v)
        end
        # The integral of weights over [-1, 1]⁴ is 2⁴ = 16
        f_bar = sum_w * FT(1 / 16)

        theta = one(FT)
        if f_min < zero(FT) && f_bar > zero(FT)
            theta = min(one(FT), f_bar / (f_bar - f_min + eps_tiny))
        elseif f_bar <= zero(FT)
            theta = zero(FT)
        end

        # Store theta and f_bar in sh[1,1,1,1] and sh[1,1,1,2] for broadcast
        sh[1, 1, 1, 1] = theta
        sh[1, 1, 1, 2] = f_bar
    end
    @synchronize

    theta = sh[1, 1, 1, 1]
    f_bar = sh[1, 1, 1, 2]

    # Rescale nodal values
    f[β, γ, δ, α, b] = max(zero(FT), theta * (val - f_bar) + f_bar)
end

"""
    zhang_shu_limiter!(f_array, basis, n_active; eps_tiny=1e-10)
    zhang_shu_limiter!(pool, basis, n_active; eps_tiny=1e-10)

Apply the branchless Zhang-Shu positivity limiter to all active 4D elements in 1D3V.
"""
function zhang_shu_limiter!(f_array::AbstractArray{FT, 5}, basis::GLLBasis4{FT}, n_active::Int; eps_tiny::Real = 1.0e-10) where {FT}
    backend = get_backend(f_array)
    kernel! = zhang_shu_limiter_kernel!(backend, (4, 4, 4, 4))
    kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange = (4, 4, 4, 4 * n_active))
    return nothing
end

zhang_shu_limiter!(pool::PhaseSpacePool1D3V, basis::GLLBasis4, n_active::Int; kwargs...) =
    zhang_shu_limiter!(pool.f, basis, n_active; kwargs...)

@kernel unsafe_indices = true function zhang_shu_limiter_2d_kernel!(
        f,
        @Const(basis::GLLBasis4{FT}),
        n_active::Int,
        eps_tiny::FT
    ) where {FT}
    # One workgroup per 5D element b: 256 threads along (β, γ, δ, α_x)
    β, γ, δ, α_x = @index(Local, NTuple)
    b = @index(Group, NTuple)[4]

    w = basis.w
    w_spatial_x = w[α_x]
    w_vel = w[β] * w[γ] * w[δ]

    # Shared memory tiles for element b
    sh_w = @localmem FT (4, 4, 4, 4)
    sh_min = @localmem FT (4, 4, 4, 4)

    # Each thread reduces along α_y = 1:4
    sum_y = zero(FT)
    min_y = f[β, γ, δ, α_x, 1, b]
    for α_y in 1:4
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
        for a in 1:4, d in 1:4, c in 1:4, r in 1:4
            sum_total += sh_w[r, c, d, a]
            f_min = min(f_min, sh_min[r, c, d, a])
        end
        # The integral of weights over [-1, 1]⁵ is 2⁵ = 32
        f_bar = sum_total * FT(1 / 32)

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

    for α_y in 1:4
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
function zhang_shu_limiter_2d!(f_array::AbstractArray{FT, 6}, basis::GLLBasis4{FT}, n_active::Int; eps_tiny::Real = 1.0e-10) where {FT}
    backend = get_backend(f_array)
    kernel! = zhang_shu_limiter_2d_kernel!(backend, (4, 4, 4, 4))
    kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange = (4, 4, 4, 4 * n_active))
    return nothing
end

zhang_shu_limiter_2d!(pool::PhaseSpacePool2D3V, basis::GLLBasis4, n_active::Int; kwargs...) =
    zhang_shu_limiter_2d!(pool.f, basis, n_active; kwargs...)

@kernel unsafe_indices = true function zhang_shu_limiter_3d_kernel!(
        f,
        @Const(basis::GLLBasis4{FT}),
        n_active::Int,
        eps_tiny::FT
    ) where {FT}
    # One workgroup per 6D element b: 256 threads along (β, γ, δ, α_x)
    β, γ, δ, α_x = @index(Local, NTuple)
    b = @index(Group, NTuple)[4]

    w = basis.w
    w_spatial_x = w[α_x]
    w_vel = w[β] * w[γ] * w[δ]

    sh_w = @localmem FT (4, 4, 4, 4)
    sh_min = @localmem FT (4, 4, 4, 4)

    sum_yz = zero(FT)
    min_yz = f[β, γ, δ, α_x, 1, 1, b]
    for α_z in 1:4, α_y in 1:4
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
        for a in 1:4, d in 1:4, c in 1:4, r in 1:4
            sum_total += sh_w[r, c, d, a]
            f_min = min(f_min, sh_min[r, c, d, a])
        end
        # The integral of weights over [-1, 1]⁶ is 2⁶ = 64
        f_bar = sum_total * FT(1 / 64)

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

    for α_z in 1:4, α_y in 1:4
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
function zhang_shu_limiter_3d!(f_array::AbstractArray{FT, 7}, basis::GLLBasis4{FT}, n_active::Int; eps_tiny::Real = 1.0e-10) where {FT}
    backend = get_backend(f_array)
    kernel! = zhang_shu_limiter_3d_kernel!(backend, (4, 4, 4, 4))
    kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange = (4, 4, 4, 4 * n_active))
    return nothing
end

zhang_shu_limiter_3d!(pool::PhaseSpacePool3D3V, basis::GLLBasis4, n_active::Int; kwargs...) =
    zhang_shu_limiter_3d!(pool.f, basis, n_active; kwargs...)

end # module KernelsLimiter

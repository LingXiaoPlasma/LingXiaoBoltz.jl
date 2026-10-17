module KernelsLimiter

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids

export zhang_shu_limiter!, zhang_shu_limiter_kernel!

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
    # (Since workgroup is 256 threads, we can do a tree reduction or serial sum by thread 1)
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

Apply the branchless Zhang-Shu positivity limiter to all active 4D elements.
"""
function zhang_shu_limiter!(f_array::AbstractArray{FT, 5}, basis::GLLBasis4{FT}, n_active::Int; eps_tiny::Real=1e-10) where {FT}
    backend = get_backend(f_array)
    kernel! = zhang_shu_limiter_kernel!(backend, (4, 4, 4, 4))
    kernel!(f_array, basis, n_active, FT(eps_tiny); ndrange=(4, 4, 4, 4 * n_active))
    return nothing
end

zhang_shu_limiter!(pool::PhaseSpacePool1D3V, basis::GLLBasis4, n_active::Int; kwargs...) =
    zhang_shu_limiter!(pool.f, basis, n_active; kwargs...)

end # module KernelsLimiter


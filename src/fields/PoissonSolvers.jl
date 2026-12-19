module PoissonSolvers

using LinearAlgebra
using StaticArrays
using KernelAbstractions
using Atomix
using TimerOutputs
using Krylov: GmresWorkspace, gmres!

using ..BasisGLL: GLLBasis, _sv_get, _sm_get
using ..Grids: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..Grids: BlockManager
using ..TimerUtils: @optional_timeit, @_cpu_batch, @_fma
using ..KernelsMoments: compute_moments_2d!, compute_moments_3d!
using ..KernelsVlasovCPU: _use_native_cpu, _dispatch_device_or_ka_cpu
using ..KernelsVlasov2D: vlasov_dg_stage_update_2d!
using ..KernelsVlasov3D: vlasov_dg_stage_update_3d!
using ..KernelsLimiter: zhang_shu_limiter_2d!, zhang_shu_limiter_3d!,
    subcell_limiter_2d!, subcell_limiter_3d!,
    moment_preserving_limiter_2d!, moment_preserving_limiter_3d!
using ..NeutralBGK: electron_mobility_tensor
using ..Workspace: refresh_adiabatic_pressure!, validate_limiter_mode, _unwrap_val
using ..FieldKernels: _sbp_at
using ..BackendServices: _sync_cpu_ka!

export PoissonSolver2D,
    PoissonSolver3D,
    solve_poisson_2d!,
    solve_poisson_3d!,
    QuasineutralSolver2D,
    QuasineutralSolver3D,
    solve_quasineutral_2d!,
    solve_quasineutral_3d!,
    ssp_rk2_lowstorage_poisson_step_2d!,
    ssp_rk2_lowstorage_poisson_step_3d!

@inline function _copy_active!(dst::Array{FT, N}, src::Array{FT, N}, n_active::Int) where {FT, N}
    n_active <= 0 && return nothing
    stride = length(dst) ÷ size(dst, N)
    n_total = stride * n_active
    @_cpu_batch for idx in 1:n_total
        @inbounds dst[idx] = src[idx]
    end
    return nothing
end

@inline function _copy_active!(dst::AbstractArray{FT, N}, src::AbstractArray{FT, N}, n_active::Int) where {FT, N}
    n_active <= 0 && return nothing
    stride = length(dst) ÷ size(dst, N)
    copyto!(dst, 1, src, 1, stride * n_active)
    return nothing
end

const _POISSON_DEV_LOCK = ReentrantLock()
const _POISSON_DEV_CACHES = WeakKeyDict{Any, Dict{Any, Any}}()

@inline function _to_dev_like(ref_arr::AbstractArray, host_arr::AbstractArray, ::Type{T} = eltype(host_arr)) where {T}
    d = similar(ref_arr, T, size(host_arr))
    copyto!(d, host_arr)
    return d
end

@kernel function _spectral_div_2d_kernel!(
        phi_tilde, @Const(b_tilde), @Const(lam_x), @Const(lam_y),
        bar_x::Float64, bar_y::Float64, is_qn::Bool
    )
    i, j = @index(Global, NTuple)
    @inbounds begin
        if is_qn
            lx = i == 1 ? 0.0 : max(lam_x[i], 0.0)
            ly = j == 1 ? 0.0 : max(lam_y[j], 0.0)
            lam = bar_x * lx + bar_y * ly
            phi_tilde[i, j] = (i == 1 && j == 1) || lam <= 0.0 ? 0.0 : b_tilde[i, j] / lam
        else
            lam = lam_x[i] + lam_y[j]
            phi_tilde[i, j] = lam > 1.0e-10 ? b_tilde[i, j] / lam : 0.0
        end
    end
end

@kernel function _spectral_div_3d_kernel!(
        phi_tilde, @Const(b_tilde), @Const(lam_x), @Const(lam_y), @Const(lam_z),
        bar_x::Float64, bar_y::Float64, bar_z::Float64, is_qn::Bool
    )
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        if is_qn
            lx = i == 1 ? 0.0 : max(lam_x[i], 0.0)
            ly = j == 1 ? 0.0 : max(lam_y[j], 0.0)
            lz = k == 1 ? 0.0 : max(lam_z[k], 0.0)
            lam = bar_x * lx + bar_y * ly + bar_z * lz
            phi_tilde[i, j, k] = (i == 1 && j == 1 && k == 1) || lam <= 0.0 ? 0.0 : b_tilde[i, j, k] / lam
        else
            lam = lam_x[i] + lam_y[j] + lam_z[k]
            phi_tilde[i, j, k] = lam > 1.0e-10 ? b_tilde[i, j, k] / lam : 0.0
        end
    end
end

@kernel function _scatter_2d_kernel!(phi_elem, @Const(phi_glob), @Const(e2gx), @Const(e2gy))
    ax, ay, ix, iy = @index(Global, NTuple)
    @inbounds begin
        gx = e2gx[ax, ix]
        gy = e2gy[ay, iy]
        phi_elem[ax, ay, ix, iy] = (gx > 0 && gy > 0) ? phi_glob[gx, gy] : 0.0
    end
end

@kernel function _scatter_3d_kernel!(phi_elem, @Const(phi_glob), @Const(e2gx), @Const(e2gy), @Const(e2gz))
    ax, ay, az, ix, iy, iz = @index(Global, NTuple)
    @inbounds begin
        gx = e2gx[ax, ix]
        gy = e2gy[ay, iy]
        gz = e2gz[az, iz]
        phi_elem[ax, ay, az, ix, iy, iz] = (gx > 0 && gy > 0 && gz > 0) ? phi_glob[gx, gy, gz] : 0.0
    end
end

@kernel function _grad_2d_kernel!(
        ex, ey, ez, @Const(phi_elem), D,
        inv_hdx::Float64, inv_hdy::Float64,
        e0x::Float64, e0y::Float64, e0z::Float64,
        write_ez::Bool, ::Val{P}
    ) where {P}
    ax, ay, ix, iy = @index(Global, NTuple)
    FTF = eltype(ex)
    @inbounds begin
        dpx = 0.0
        dpy = 0.0
        @_fma for m in 1:P
            dpx += Float64(_sm_get(D, ax, m)) * Float64(phi_elem[m, ay, ix, iy])
            dpy += Float64(_sm_get(D, ay, m)) * Float64(phi_elem[ax, m, ix, iy])
        end
        ex[ax, ay, ix, iy] = FTF(e0x - inv_hdx * dpx)
        ey[ax, ay, ix, iy] = FTF(e0y - inv_hdy * dpy)
        if write_ez
            ez[ax, ay, ix, iy] = FTF(e0z)
        end
    end
end

@kernel function _grad_3d_kernel!(
        ex, ey, ez, @Const(phi_elem), D,
        inv_hdx::Float64, inv_hdy::Float64, inv_hdz::Float64,
        e0x::Float64, e0y::Float64, e0z::Float64, ::Val{P}
    ) where {P}
    ax, ay, az, ix, iy, iz = @index(Global, NTuple)
    FTF = eltype(ex)
    @inbounds begin
        dpx = 0.0
        dpy = 0.0
        dpz = 0.0
        @_fma for m in 1:P
            dpx += Float64(_sm_get(D, ax, m)) * Float64(phi_elem[m, ay, az, ix, iy, iz])
            dpy += Float64(_sm_get(D, ay, m)) * Float64(phi_elem[ax, m, az, ix, iy, iz])
            dpz += Float64(_sm_get(D, az, m)) * Float64(phi_elem[ax, ay, m, ix, iy, iz])
        end
        ex[ax, ay, az, ix, iy, iz] = FTF(e0x - inv_hdx * dpx)
        ey[ax, ay, az, ix, iy, iz] = FTF(e0y - inv_hdy * dpy)
        ez[ax, ay, az, ix, iy, iz] = FTF(e0z - inv_hdz * dpz)
    end
end

@kernel function _poisson2d_totq_kernel!(
        dst, @Const(src), w, weight_scale::Float64, q_val::Float64, n0_val::Float64
    )
    ax, ay, ix, iy = @index(Global, NTuple)
    @inbounds begin
        wt = Float64(_sv_get(w, ax)) * Float64(_sv_get(w, ay)) * weight_scale
        dst[ax, ay, ix, iy] = wt * (q_val * (Float64(src[ax, ay, ix, iy]) - n0_val))
    end
end

@kernel function _poisson2d_assemble_kernel!(
        B_glob, @Const(src), @Const(e2gx), @Const(e2gy), w,
        weight_scale::Float64, q_val::Float64, n0_val::Float64, mean_corr::Float64
    )
    ax, ay, ix, iy = @index(Global, NTuple)
    @inbounds begin
        gx = e2gx[ax, ix]
        gy = e2gy[ay, iy]
        if gx > 0 && gy > 0
            wt = Float64(_sv_get(w, ax)) * Float64(_sv_get(w, ay)) * weight_scale
            rho_val = (q_val * (Float64(src[ax, ay, ix, iy]) - n0_val)) - mean_corr
            Atomix.@atomic B_glob[gx, gy] += wt * rho_val
        end
    end
end

@kernel function _poisson3d_totq_kernel!(
        dst, @Const(src), w, weight_scale::Float64, q_val::Float64, n0_val::Float64
    )
    ax, ay, az, ix, iy, iz = @index(Global, NTuple)
    @inbounds begin
        wt = Float64(_sv_get(w, ax)) * Float64(_sv_get(w, ay)) * Float64(_sv_get(w, az)) * weight_scale
        dst[ax, ay, az, ix, iy, iz] = wt * (q_val * (Float64(src[ax, ay, az, ix, iy, iz]) - n0_val))
    end
end

@kernel function _poisson3d_assemble_kernel!(
        B_glob, @Const(src), @Const(e2gx), @Const(e2gy), @Const(e2gz), w,
        weight_scale::Float64, q_val::Float64, n0_val::Float64, mean_corr::Float64
    )
    ax, ay, az, ix, iy, iz = @index(Global, NTuple)
    @inbounds begin
        gx = e2gx[ax, ix]
        gy = e2gy[ay, iy]
        gz = e2gz[az, iz]
        if gx > 0 && gy > 0 && gz > 0
            wt = Float64(_sv_get(w, ax)) * Float64(_sv_get(w, ay)) * Float64(_sv_get(w, az)) * weight_scale
            rho_val = (q_val * (Float64(src[ax, ay, az, ix, iy, iz]) - n0_val)) - mean_corr
            Atomix.@atomic B_glob[gx, gy, gz] += wt * rho_val
        end
    end
end

# ==============================================================================
# 1. 1D Global SBP Operator Builder (Periodic & Dirichlet)
# ==============================================================================

function _build_1d_poisson_components(
        N::Int, L::Real, basis::GLLBasis{P, FT}; periodic::Bool = true
    ) where {P, FT}
    dx = Float64(L) / N
    half_dx = 0.5 * dx
    inv_half_dx = 1.0 / half_dx
    n_interior = P - 1

    w = Vector{Float64}(basis.w)
    D = Matrix{Float64}(basis.D)

    M_elem = half_dx .* Diagonal(w)
    K_elem = inv_half_dx .* (D' * Diagonal(w) * D)

    if periodic
        Ndof = n_interior * N
        M_glob = zeros(Float64, Ndof, Ndof)
        K_glob = zeros(Float64, Ndof, Ndof)
        elem2glob = zeros(Int, P, N)

        for e in 1:N
            # Nodes 1 … P-1 are interior to the element; node P coincides with
            # the first node of the next element (periodic wrap on e = N).
            for k in 1:n_interior
                elem2glob[k, e] = (e - 1) * n_interior + k
            end
            elem2glob[P, e] = (e % N) * n_interior + 1

            for j in 1:P, i in 1:P
                gi, gj = elem2glob[i, e], elem2glob[j, e]
                M_glob[gi, gj] += M_elem[i, j]
                K_glob[gi, gj] += K_elem[i, j]
            end
        end
    else
        # Homogeneous Dirichlet: boundary nodes fixed to 0 (excluded from DOFs)
        Ndof = n_interior * N - 1
        M_glob = zeros(Float64, Ndof, Ndof)
        K_glob = zeros(Float64, Ndof, Ndof)
        elem2glob = zeros(Int, P, N)

        for e in 1:N
            for k in 1:n_interior
                elem2glob[k, e] = (k == 1 && e == 1) ? 0 : (e - 1) * n_interior + (k - 1)
            end
            elem2glob[P, e] = e == N ? 0 : e * n_interior

            for j in 1:P, i in 1:P
                gi, gj = elem2glob[i, e], elem2glob[j, e]
                if gi > 0 && gj > 0
                    M_glob[gi, gj] += M_elem[i, j]
                    K_glob[gi, gj] += K_elem[i, j]
                end
            end
        end
    end

    M_diag = diag(M_glob)
    M_inv_sqrt = Diagonal(1.0 ./ sqrt.(M_diag))
    K_sym = M_inv_sqrt * K_glob * M_inv_sqrt
    eig = eigen(Symmetric(K_sym))

    Lambda = eig.values
    V = M_inv_sqrt * eig.vectors

    return dx, Ndof, M_diag, Lambda, V, elem2glob
end

# ==============================================================================
# 2. 2D Spectral Tensor-Product Poisson Solver
# ==============================================================================

"""
    PoissonSolver2D

High-order multidimensional tensor-product Poisson solver for 2D GLL grids.
Computes exact spectral inversion of the SBP Laplacian:
    -∇² Φ = ρ,   E = -∇Φ
with machine-precision gauge invariance and zero runtime heap allocations.
"""
struct PoissonSolver2D
    Nx::Int
    Ny::Int
    dx::Float64
    dy::Float64
    Lx::Float64
    Ly::Float64
    periodic::Tuple{Bool, Bool}
    Ndof_x::Int
    Ndof_y::Int
    Vx::Matrix{Float64}
    Vy::Matrix{Float64}
    Lambda_x::Vector{Float64}
    Lambda_y::Vector{Float64}
    M_diag_x::Vector{Float64}
    M_diag_y::Vector{Float64}
    elem2glob_x::Matrix{Int}
    elem2glob_y::Matrix{Int}
    # Preallocated scratch buffers
    B_glob::Matrix{Float64}
    B_tilde::Matrix{Float64}
    Phi_tilde::Matrix{Float64}
    Phi_glob::Matrix{Float64}
    tmp::Matrix{Float64}
    Phi_elem::Array{Float64, 4}
end

function PoissonSolver2D(
        Nx::Int,
        Ny::Int,
        Lx::Real,
        Ly::Real,
        basis::GLLBasis{P, FT};
        periodic::Tuple{Bool, Bool} = (true, true)
    ) where {P, FT}
    dx, Ndof_x, M_diag_x, Lambda_x, Vx, elem2glob_x =
        _build_1d_poisson_components(Nx, Lx, basis; periodic = periodic[1])
    dy, Ndof_y, M_diag_y, Lambda_y, Vy, elem2glob_y =
        _build_1d_poisson_components(Ny, Ly, basis; periodic = periodic[2])

    B_glob = zeros(Float64, Ndof_x, Ndof_y)
    B_tilde = zeros(Float64, Ndof_x, Ndof_y)
    Phi_tilde = zeros(Float64, Ndof_x, Ndof_y)
    Phi_glob = zeros(Float64, Ndof_x, Ndof_y)
    tmp = zeros(Float64, Ndof_x, Ndof_y)
    Phi_elem = zeros(Float64, P, P, Nx, Ny)

    return PoissonSolver2D(
        Nx, Ny, dx, dy, Float64(Lx), Float64(Ly),
        periodic, Ndof_x, Ndof_y,
        Vx, Vy, Lambda_x, Lambda_y, M_diag_x, M_diag_y,
        elem2glob_x, elem2glob_y,
        B_glob, B_tilde, Phi_tilde, Phi_glob, tmp, Phi_elem
    )
end

function PoissonSolver2D(
        fields::HybridFields2D,
        grid::PhaseGrid2D3V,
        basis::GLLBasis{P, FT};
        periodic::Tuple{Bool, Bool} = (true, true)
    ) where {P, FT}
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    Lx = Nx * grid.dx
    Ly = Ny * grid.dy
    return PoissonSolver2D(Nx, Ny, Lx, Ly, basis; periodic = periodic)
end

function PoissonSolver2D(
        Nx::Int,
        Ny::Int,
        grid::PhaseGrid2D3V,
        basis::GLLBasis{P, FT};
        periodic::Tuple{Bool, Bool} = (true, true)
    ) where {P, FT}
    Lx = Nx * grid.dx
    Ly = Ny * grid.dy
    return PoissonSolver2D(Nx, Ny, Lx, Ly, basis; periodic = periodic)
end

struct _Poisson2DDevCache{M2 <: AbstractMatrix{Float64}, V1 <: AbstractVector{Float64}, MI <: AbstractMatrix{Int}, A4 <: AbstractArray{Float64, 4}}
    Vx::M2
    Vy::M2
    Lambda_x::V1
    Lambda_y::V1
    M_diag_all::V1
    elem2glob_x::MI
    elem2glob_y::MI
    B_glob::M2
    B_tilde::M2
    Phi_tilde::M2
    Phi_glob::M2
    tmp::M2
    Phi_elem::A4
end

function _get_poisson2d_dev(ps::PoissonSolver2D, ref_arr::AbstractArray)
    dev_key = typeof(similar(ref_arr, Float64, 0))
    return lock(_POISSON_DEV_LOCK) do
        inner = get!(_POISSON_DEV_CACHES, ps.B_glob) do
            Dict{Any, Any}()
        end
        cached = get(inner, dev_key, nothing)
        cached !== nothing && return cached
        m_all = vec([ps.M_diag_x[i] * ps.M_diag_y[j] for i in 1:ps.Ndof_x, j in 1:ps.Ndof_y])
        c = _Poisson2DDevCache(
            _to_dev_like(ref_arr, ps.Vx),
            _to_dev_like(ref_arr, ps.Vy),
            _to_dev_like(ref_arr, ps.Lambda_x),
            _to_dev_like(ref_arr, ps.Lambda_y),
            _to_dev_like(ref_arr, m_all),
            _to_dev_like(ref_arr, ps.elem2glob_x, Int),
            _to_dev_like(ref_arr, ps.elem2glob_y, Int),
            similar(ref_arr, Float64, size(ps.B_glob)),
            similar(ref_arr, Float64, size(ps.B_tilde)),
            similar(ref_arr, Float64, size(ps.Phi_tilde)),
            similar(ref_arr, Float64, size(ps.Phi_glob)),
            similar(ref_arr, Float64, size(ps.tmp)),
            similar(ref_arr, Float64, size(ps.Phi_elem)),
        )
        inner[dev_key] = c
        return c
    end
end

function _solve_poisson_2d_dev!(
        Ex::AbstractArray,
        Ey::AbstractArray,
        Ez,
        Phi_out,
        src::AbstractArray,
        solver::PoissonSolver2D,
        basis::GLLBasis{P},
        dx::Real,
        dy::Real,
        q_val::Float64,
        n0_val::Float64,
        subtract_mean::Bool,
        write_ez::Bool
    ) where {P}
    be = get_backend(Ex)
    dc = _get_poisson2d_dev(solver, Ex)
    Nx, Ny = solver.Nx, solver.Ny
    half_dx = 0.5 * Float64(dx)
    half_dy = 0.5 * Float64(dy)
    wscale = half_dx * half_dy

    mean_corr = 0.0
    if subtract_mean && solver.periodic[1] && solver.periodic[2]
        _poisson2d_totq_kernel!(be)(dc.Phi_elem, src, basis.w, wscale, q_val, n0_val; ndrange = (P, P, Nx, Ny))
        _sync_cpu_ka!(be)
        mean_corr = Float64(sum(dc.Phi_elem)) / (solver.Lx * solver.Ly)
    end

    fill!(dc.B_glob, 0.0)
    _poisson2d_assemble_kernel!(be)(
        dc.B_glob, src, dc.elem2glob_x, dc.elem2glob_y, basis.w,
        wscale, q_val, n0_val, mean_corr; ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)

    mul!(dc.tmp, dc.Vx', dc.B_glob)
    mul!(dc.B_tilde, dc.tmp, dc.Vy)
    _spectral_div_2d_kernel!(be)(
        dc.Phi_tilde, dc.B_tilde, dc.Lambda_x, dc.Lambda_y, 1.0, 1.0, false;
        ndrange = (solver.Ndof_x, solver.Ndof_y)
    )
    _sync_cpu_ka!(be)

    mul!(dc.tmp, dc.Vx, dc.Phi_tilde)
    mul!(dc.Phi_glob, dc.tmp, dc.Vy')

    phi_dst = Phi_out === nothing ? dc.Phi_elem : Phi_out
    _scatter_2d_kernel!(be)(phi_dst, dc.Phi_glob, dc.elem2glob_x, dc.elem2glob_y; ndrange = (P, P, Nx, Ny))
    _sync_cpu_ka!(be)

    ez_arr = Ez === nothing ? Ex : Ez
    _grad_2d_kernel!(be)(
        Ex, Ey, ez_arr, phi_dst, basis.D,
        1.0 / half_dx, 1.0 / half_dy, 0.0, 0.0, 0.0, write_ez, Val(P);
        ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)
    return nothing
end

"""
    solve_poisson_2d!(fields::HybridFields2D, solver::PoissonSolver2D, basis::GLLBasis, grid::PhaseGrid2D3V; q=-1.0, n0=1.0)

Solve the 2D Poisson equation -∇² Φ = q (n - n0) and update `fields.Ex` and `fields.Ey` via exact SBP gradient E = -∇Φ.
"""
function solve_poisson_2d!(
        fields::HybridFields2D{FTF},
        solver::PoissonSolver2D,
        basis::GLLBasis{P},
        grid::PhaseGrid2D3V;
        q::Real = -1.0,
        n0::Real = 1.0
    ) where {FTF, P}
    if !_use_native_cpu(fields.Ex, fields.Ey, fields.n)
        return _dispatch_device_or_ka_cpu(
            _solve_poisson_2d_dev!, (fields.Ex, fields.Ey, fields.n),
            fields.Ex, fields.Ey, fields.Ez, nothing, fields.n,
            solver, basis, grid.dx, grid.dy, Float64(q), Float64(n0), true, true
        )
    end
    Nx, Ny = solver.Nx, solver.Ny
    w = basis.w
    half_dx = Float64(grid.dx * 0.5)
    half_dy = Float64(grid.dy * 0.5)
    q_val = Float64(q)
    n0_val = Float64(n0)

    # 1. Evaluate total charge and mean density correction for periodic systems
    mean_corr = 0.0
    if solver.periodic[1] && solver.periodic[2]
        tot_q = 0.0
        tot_area = solver.Lx * solver.Ly
        for iy in 1:Ny, ix in 1:Nx
            for ay in 1:P, ax in 1:P
                wt = w[ax] * w[ay] * half_dx * half_dy
                tot_q += wt * (q_val * (Float64(fields.n[ax, ay, ix, iy]) - n0_val))
            end
        end
        mean_corr = tot_q / tot_area
    end

    # 2. Assemble global RHS B_glob = ∫ ρ ψ dx dy
    fill!(solver.B_glob, 0.0)
    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:P, ax in 1:P
            gx = solver.elem2glob_x[ax, ix]
            gy = solver.elem2glob_y[ay, iy]
            if gx > 0 && gy > 0
                wt = w[ax] * w[ay] * half_dx * half_dy
                rho_val = (q_val * (Float64(fields.n[ax, ay, ix, iy]) - n0_val)) - mean_corr
                solver.B_glob[gx, gy] += wt * rho_val
            end
        end
    end

    # 3. Spectral mode forward transform: B_tilde = Vx' * B_glob * Vy
    mul!(solver.tmp, solver.Vx', solver.B_glob)
    mul!(solver.B_tilde, solver.tmp, solver.Vy)

    # 4. Diagonal eigenvalue inversion
    ndof_x = solver.Ndof_x
    ndof_y = solver.Ndof_y
    lambda_x = solver.Lambda_x
    lambda_y = solver.Lambda_y
    b_tilde = solver.B_tilde
    phi_tilde = solver.Phi_tilde
    @_cpu_batch for j in 1:ndof_y
        @inbounds for i in 1:ndof_x
            lam = lambda_x[i] + lambda_y[j]
            phi_tilde[i, j] = lam > 1.0e-10 ? b_tilde[i, j] / lam : 0.0
        end
    end

    # 5. Spectral mode backward transform: Phi_glob = Vx * Phi_tilde * Vy'
    mul!(solver.tmp, solver.Vx, solver.Phi_tilde)
    mul!(solver.Phi_glob, solver.tmp, solver.Vy')

    # 6. Scatter to element potential array
    fill!(solver.Phi_elem, 0.0)
    p_nodes = P
    elem2glob_x = solver.elem2glob_x
    elem2glob_y = solver.elem2glob_y
    phi_glob = solver.Phi_glob
    phi_elem = solver.Phi_elem
    @_cpu_batch for iy in 1:Ny
        @inbounds for ix in 1:Nx, ay in 1:p_nodes, ax in 1:p_nodes
            gx = elem2glob_x[ax, ix]
            gy = elem2glob_y[ay, iy]
            if gx > 0 && gy > 0
                phi_elem[ax, ay, ix, iy] = phi_glob[gx, gy]
            end
        end
    end

    # 7. Exact SBP differentiation: E = -∇Φ
    D = basis.D
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    ex = fields.Ex
    ey = fields.Ey
    ez = fields.Ez
    @_cpu_batch for iy in 1:Ny
        @inbounds for ix in 1:Nx, ay in 1:p_nodes, ax in 1:p_nodes
            dPhi_dx = 0.0
            dPhi_dy = 0.0
            @_fma for m in 1:p_nodes
                dPhi_dx += D[ax, m] * phi_elem[m, ay, ix, iy]
                dPhi_dy += D[ay, m] * phi_elem[ax, m, ix, iy]
            end
            ex[ax, ay, ix, iy] = FTF(-(inv_hdx * dPhi_dx))
            ey[ax, ay, ix, iy] = FTF(-(inv_hdy * dPhi_dy))
            ez[ax, ay, ix, iy] = zero(FTF)
        end
    end

    return nothing
end

"""
    solve_poisson_2d!(Ex, Ey, Phi, rho, solver::PoissonSolver2D, basis::GLLBasis, dx::Real, dy::Real; subtract_mean::Bool=true)

Pure array API for 2D Poisson solver.
"""
function solve_poisson_2d!(
        Ex::AbstractArray{FT, 4},
        Ey::AbstractArray{FT, 4},
        Phi::AbstractArray{FT, 4},
        rho::AbstractArray{FT, 4},
        solver::PoissonSolver2D,
        basis::GLLBasis{P},
        dx::Real,
        dy::Real;
        subtract_mean::Bool = true
    ) where {FT, P}
    if !_use_native_cpu(Ex, Ey, Phi, rho)
        return _dispatch_device_or_ka_cpu(
            _solve_poisson_2d_dev!, (Ex, Ey, Phi, rho),
            Ex, Ey, nothing, Phi, rho,
            solver, basis, dx, dy, 1.0, 0.0, subtract_mean, false
        )
    end
    Nx, Ny = solver.Nx, solver.Ny
    w = basis.w
    half_dx = Float64(dx * 0.5)
    half_dy = Float64(dy * 0.5)

    mean_corr = 0.0
    if subtract_mean && solver.periodic[1] && solver.periodic[2]
        tot_q = 0.0
        tot_area = solver.Lx * solver.Ly
        for iy in 1:Ny, ix in 1:Nx
            for ay in 1:P, ax in 1:P
                wt = w[ax] * w[ay] * half_dx * half_dy
                tot_q += wt * Float64(rho[ax, ay, ix, iy])
            end
        end
        mean_corr = tot_q / tot_area
    end

    fill!(solver.B_glob, 0.0)
    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:P, ax in 1:P
            gx = solver.elem2glob_x[ax, ix]
            gy = solver.elem2glob_y[ay, iy]
            if gx > 0 && gy > 0
                wt = w[ax] * w[ay] * half_dx * half_dy
                val = Float64(rho[ax, ay, ix, iy]) - mean_corr
                solver.B_glob[gx, gy] += wt * val
            end
        end
    end

    mul!(solver.tmp, solver.Vx', solver.B_glob)
    mul!(solver.B_tilde, solver.tmp, solver.Vy)

    for j in 1:solver.Ndof_y, i in 1:solver.Ndof_x
        lam = solver.Lambda_x[i] + solver.Lambda_y[j]
        if lam > 1.0e-10
            solver.Phi_tilde[i, j] = solver.B_tilde[i, j] / lam
        else
            solver.Phi_tilde[i, j] = 0.0
        end
    end

    mul!(solver.tmp, solver.Vx, solver.Phi_tilde)
    mul!(solver.Phi_glob, solver.tmp, solver.Vy')

    fill!(Phi, zero(FT))
    p_nodes = P
    elem2glob_x = solver.elem2glob_x
    elem2glob_y = solver.elem2glob_y
    phi_glob = solver.Phi_glob
    @_cpu_batch for iy in 1:Ny
        @inbounds for ix in 1:Nx, ay in 1:p_nodes, ax in 1:p_nodes
            gx = elem2glob_x[ax, ix]
            gy = elem2glob_y[ay, iy]
            if gx > 0 && gy > 0
                Phi[ax, ay, ix, iy] = FT(phi_glob[gx, gy])
            end
        end
    end

    D = basis.D
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy

    @_cpu_batch for iy in 1:Ny
        @inbounds for ix in 1:Nx, ay in 1:p_nodes, ax in 1:p_nodes
            dPhi_dx = 0.0
            dPhi_dy = 0.0
            @_fma for m in 1:p_nodes
                dPhi_dx += D[ax, m] * Float64(Phi[m, ay, ix, iy])
                dPhi_dy += D[ay, m] * Float64(Phi[ax, m, ix, iy])
            end
            Ex[ax, ay, ix, iy] = FT(-(inv_hdx * dPhi_dx))
            Ey[ax, ay, ix, iy] = FT(-(inv_hdy * dPhi_dy))
        end
    end
    return nothing
end

# ==============================================================================
# 3. 3D Spectral Tensor-Product Poisson Solver
# ==============================================================================

"""
    PoissonSolver3D

High-order multidimensional tensor-product Poisson solver for 3D GLL grids.
Computes exact spectral inversion of the SBP Laplacian in 3D:
    -∇² Φ = ρ,   E = -∇Φ
"""
struct PoissonSolver3D
    Nx::Int
    Ny::Int
    Nz::Int
    dx::Float64
    dy::Float64
    dz::Float64
    Lx::Float64
    Ly::Float64
    Lz::Float64
    periodic::NTuple{3, Bool}
    Ndof_x::Int
    Ndof_y::Int
    Ndof_z::Int
    Vx::Matrix{Float64}
    Vy::Matrix{Float64}
    Vz::Matrix{Float64}
    Lambda_x::Vector{Float64}
    Lambda_y::Vector{Float64}
    Lambda_z::Vector{Float64}
    M_diag_x::Vector{Float64}
    M_diag_y::Vector{Float64}
    M_diag_z::Vector{Float64}
    elem2glob_x::Matrix{Int}
    elem2glob_y::Matrix{Int}
    elem2glob_z::Matrix{Int}
    # Preallocated scratch buffers
    B_glob::Array{Float64, 3}
    B_tilde::Array{Float64, 3}
    Phi_tilde::Array{Float64, 3}
    Phi_glob::Array{Float64, 3}
    Phi_elem::Array{Float64, 6}
    work1::Array{Float64, 3}
    perm_yxz::Array{Float64, 3}
    work2::Array{Float64, 3}
    perm_zxy::Array{Float64, 3}
    work3::Array{Float64, 3}
    b_glob_2d::Matrix{Float64}
    phi_tilde_2d::Matrix{Float64}
    work1_2d::Matrix{Float64}
    perm_yxz_2d::Matrix{Float64}
    work2_2d::Matrix{Float64}
    perm_zxy_2d::Matrix{Float64}
    work3_2d::Matrix{Float64}
end

function PoissonSolver3D(
        Nx::Int,
        Ny::Int,
        Nz::Int,
        Lx::Real,
        Ly::Real,
        Lz::Real,
        basis::GLLBasis{P, FT};
        periodic::NTuple{3, Bool} = (true, true, true)
    ) where {P, FT}
    dx, Ndof_x, M_diag_x, Lambda_x, Vx, elem2glob_x =
        _build_1d_poisson_components(Nx, Lx, basis; periodic = periodic[1])
    dy, Ndof_y, M_diag_y, Lambda_y, Vy, elem2glob_y =
        _build_1d_poisson_components(Ny, Ly, basis; periodic = periodic[2])
    dz, Ndof_z, M_diag_z, Lambda_z, Vz, elem2glob_z =
        _build_1d_poisson_components(Nz, Lz, basis; periodic = periodic[3])

    B_glob = zeros(Float64, Ndof_x, Ndof_y, Ndof_z)
    B_tilde = zeros(Float64, Ndof_x, Ndof_y, Ndof_z)
    Phi_tilde = zeros(Float64, Ndof_x, Ndof_y, Ndof_z)
    Phi_glob = zeros(Float64, Ndof_x, Ndof_y, Ndof_z)
    Phi_elem = zeros(Float64, P, P, P, Nx, Ny, Nz)
    work1 = zeros(Float64, Ndof_x, Ndof_y, Ndof_z)
    perm_yxz = zeros(Float64, Ndof_y, Ndof_x, Ndof_z)
    work2 = zeros(Float64, Ndof_y, Ndof_x, Ndof_z)
    perm_zxy = zeros(Float64, Ndof_z, Ndof_x, Ndof_y)
    work3 = zeros(Float64, Ndof_z, Ndof_x, Ndof_y)

    b_glob_2d = reshape(B_glob, Ndof_x, Ndof_y * Ndof_z)
    phi_tilde_2d = reshape(Phi_tilde, Ndof_x, Ndof_y * Ndof_z)
    work1_2d = reshape(work1, Ndof_x, Ndof_y * Ndof_z)
    perm_yxz_2d = reshape(perm_yxz, Ndof_y, Ndof_x * Ndof_z)
    work2_2d = reshape(work2, Ndof_y, Ndof_x * Ndof_z)
    perm_zxy_2d = reshape(perm_zxy, Ndof_z, Ndof_x * Ndof_y)
    work3_2d = reshape(work3, Ndof_z, Ndof_x * Ndof_y)

    return PoissonSolver3D(
        Nx, Ny, Nz, dx, dy, dz, Float64(Lx), Float64(Ly), Float64(Lz),
        periodic, Ndof_x, Ndof_y, Ndof_z,
        Vx, Vy, Vz, Lambda_x, Lambda_y, Lambda_z,
        M_diag_x, M_diag_y, M_diag_z,
        elem2glob_x, elem2glob_y, elem2glob_z,
        B_glob, B_tilde, Phi_tilde, Phi_glob, Phi_elem,
        work1, perm_yxz, work2, perm_zxy, work3,
        b_glob_2d, phi_tilde_2d, work1_2d, perm_yxz_2d, work2_2d, perm_zxy_2d, work3_2d
    )
end

function PoissonSolver3D(
        fields::HybridFields3D,
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P, FT};
        periodic::NTuple{3, Bool} = (true, true, true)
    ) where {P, FT}
    Nx, Ny, Nz = size(fields.n, 4), size(fields.n, 5), size(fields.n, 6)
    Lx = Nx * grid.dx
    Ly = Ny * grid.dy
    Lz = Nz * grid.dz
    return PoissonSolver3D(Nx, Ny, Nz, Lx, Ly, Lz, basis; periodic = periodic)
end

function PoissonSolver3D(
        Nx::Int,
        Ny::Int,
        Nz::Int,
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P, FT};
        periodic::NTuple{3, Bool} = (true, true, true)
    ) where {P, FT}
    Lx = Nx * grid.dx
    Ly = Ny * grid.dy
    Lz = Nz * grid.dz
    return PoissonSolver3D(Nx, Ny, Nz, Lx, Ly, Lz, basis; periodic = periodic)
end

struct _Poisson3DDevCache{A3 <: AbstractArray{Float64, 3}, M2 <: AbstractMatrix{Float64}, V1 <: AbstractVector{Float64}, MI <: AbstractMatrix{Int}, A6 <: AbstractArray{Float64, 6}}
    Vx::M2
    Vy::M2
    Vz::M2
    Lambda_x::V1
    Lambda_y::V1
    Lambda_z::V1
    M_diag_all::V1
    elem2glob_x::MI
    elem2glob_y::MI
    elem2glob_z::MI
    B_glob::A3
    B_tilde::A3
    Phi_tilde::A3
    Phi_glob::A3
    Phi_elem::A6
    work1::A3
    perm_yxz::A3
    work2::A3
    perm_zxy::A3
    work3::A3
    b_glob_2d::M2
    phi_tilde_2d::M2
    work1_2d::M2
    perm_yxz_2d::M2
    work2_2d::M2
    perm_zxy_2d::M2
    work3_2d::M2
end

function _get_poisson3d_dev(ps::PoissonSolver3D, ref_arr::AbstractArray)
    dev_key = typeof(similar(ref_arr, Float64, 0))
    return lock(_POISSON_DEV_LOCK) do
        inner = get!(_POISSON_DEV_CACHES, ps.B_glob) do
            Dict{Any, Any}()
        end
        cached = get(inner, dev_key, nothing)
        cached !== nothing && return cached
        nx, ny, nz = ps.Ndof_x, ps.Ndof_y, ps.Ndof_z
        m_all = vec([ps.M_diag_x[i] * ps.M_diag_y[j] * ps.M_diag_z[k] for i in 1:nx, j in 1:ny, k in 1:nz])
        b_glob = similar(ref_arr, Float64, size(ps.B_glob))
        phi_tilde = similar(ref_arr, Float64, size(ps.Phi_tilde))
        work1 = similar(ref_arr, Float64, size(ps.work1))
        perm_yxz = similar(ref_arr, Float64, size(ps.perm_yxz))
        work2 = similar(ref_arr, Float64, size(ps.work2))
        perm_zxy = similar(ref_arr, Float64, size(ps.perm_zxy))
        work3 = similar(ref_arr, Float64, size(ps.work3))
        c = _Poisson3DDevCache(
            _to_dev_like(ref_arr, ps.Vx),
            _to_dev_like(ref_arr, ps.Vy),
            _to_dev_like(ref_arr, ps.Vz),
            _to_dev_like(ref_arr, ps.Lambda_x),
            _to_dev_like(ref_arr, ps.Lambda_y),
            _to_dev_like(ref_arr, ps.Lambda_z),
            _to_dev_like(ref_arr, m_all),
            _to_dev_like(ref_arr, ps.elem2glob_x, Int),
            _to_dev_like(ref_arr, ps.elem2glob_y, Int),
            _to_dev_like(ref_arr, ps.elem2glob_z, Int),
            b_glob,
            similar(ref_arr, Float64, size(ps.B_tilde)),
            phi_tilde,
            similar(ref_arr, Float64, size(ps.Phi_glob)),
            similar(ref_arr, Float64, size(ps.Phi_elem)),
            work1,
            perm_yxz,
            work2,
            perm_zxy,
            work3,
            reshape(b_glob, nx, ny * nz),
            reshape(phi_tilde, nx, ny * nz),
            reshape(work1, nx, ny * nz),
            reshape(perm_yxz, ny, nx * nz),
            reshape(work2, ny, nx * nz),
            reshape(perm_zxy, nz, nx * ny),
            reshape(work3, nz, nx * ny),
        )
        inner[dev_key] = c
        return c
    end
end

function _solve_poisson_3d_dev!(
        Ex::AbstractArray,
        Ey::AbstractArray,
        Ez::AbstractArray,
        Phi_out,
        src::AbstractArray,
        solver::PoissonSolver3D,
        basis::GLLBasis{P},
        dx::Real,
        dy::Real,
        dz::Real,
        q_val::Float64,
        n0_val::Float64,
        subtract_mean::Bool
    ) where {P}
    be = get_backend(Ex)
    dc = _get_poisson3d_dev(solver, Ex)
    Nx, Ny, Nz = solver.Nx, solver.Ny, solver.Nz
    half_dx = 0.5 * Float64(dx)
    half_dy = 0.5 * Float64(dy)
    half_dz = 0.5 * Float64(dz)
    wscale = half_dx * half_dy * half_dz

    mean_corr = 0.0
    if subtract_mean && solver.periodic[1] && solver.periodic[2] && solver.periodic[3]
        _poisson3d_totq_kernel!(be)(dc.Phi_elem, src, basis.w, wscale, q_val, n0_val; ndrange = (P, P, P, Nx, Ny, Nz))
        _sync_cpu_ka!(be)
        mean_corr = Float64(sum(dc.Phi_elem)) / (solver.Lx * solver.Ly * solver.Lz)
    end

    fill!(dc.B_glob, 0.0)
    _poisson3d_assemble_kernel!(be)(
        dc.B_glob, src, dc.elem2glob_x, dc.elem2glob_y, dc.elem2glob_z, basis.w,
        wscale, q_val, n0_val, mean_corr; ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)

    mul!(dc.work1_2d, dc.Vx', dc.b_glob_2d)
    permutedims!(dc.perm_yxz, dc.work1, (2, 1, 3))
    mul!(dc.work2_2d, dc.Vy', dc.perm_yxz_2d)
    permutedims!(dc.perm_zxy, dc.work2, (3, 2, 1))
    mul!(dc.work3_2d, dc.Vz', dc.perm_zxy_2d)
    permutedims!(dc.B_tilde, dc.work3, (2, 3, 1))

    _spectral_div_3d_kernel!(be)(
        dc.Phi_tilde, dc.B_tilde, dc.Lambda_x, dc.Lambda_y, dc.Lambda_z, 1.0, 1.0, 1.0, false;
        ndrange = (solver.Ndof_x, solver.Ndof_y, solver.Ndof_z)
    )
    _sync_cpu_ka!(be)

    mul!(dc.work1_2d, dc.Vx, dc.phi_tilde_2d)
    permutedims!(dc.perm_yxz, dc.work1, (2, 1, 3))
    mul!(dc.work2_2d, dc.Vy, dc.perm_yxz_2d)
    permutedims!(dc.perm_zxy, dc.work2, (3, 2, 1))
    mul!(dc.work3_2d, dc.Vz, dc.perm_zxy_2d)
    permutedims!(dc.Phi_glob, dc.work3, (2, 3, 1))

    phi_dst = Phi_out === nothing ? dc.Phi_elem : Phi_out
    _scatter_3d_kernel!(be)(
        phi_dst, dc.Phi_glob, dc.elem2glob_x, dc.elem2glob_y, dc.elem2glob_z;
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)

    _grad_3d_kernel!(be)(
        Ex, Ey, Ez, phi_dst, basis.D,
        1.0 / half_dx, 1.0 / half_dy, 1.0 / half_dz, 0.0, 0.0, 0.0, Val(P);
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)
    return nothing
end

"""
    solve_poisson_3d!(fields::HybridFields3D, solver::PoissonSolver3D, basis::GLLBasis, grid::PhaseGrid3D3V; q=-1.0, n0=1.0)

Solve the 3D Poisson equation -∇² Φ = q (n - n0) and update `fields.Ex`, `fields.Ey`, and `fields.Ez`.
"""
function solve_poisson_3d!(
        fields::HybridFields3D{FTF},
        solver::PoissonSolver3D,
        basis::GLLBasis{P},
        grid::PhaseGrid3D3V;
        q::Real = -1.0,
        n0::Real = 1.0
    ) where {FTF, P}
    if !_use_native_cpu(fields.Ex, fields.Ey, fields.Ez, fields.n)
        return _dispatch_device_or_ka_cpu(
            _solve_poisson_3d_dev!, (fields.Ex, fields.Ey, fields.Ez, fields.n),
            fields.Ex, fields.Ey, fields.Ez, nothing, fields.n,
            solver, basis, grid.dx, grid.dy, grid.dz, Float64(q), Float64(n0), true
        )
    end
    Nx, Ny, Nz = solver.Nx, solver.Ny, solver.Nz
    w = basis.w
    half_dx = Float64(grid.dx * 0.5)
    half_dy = Float64(grid.dy * 0.5)
    half_dz = Float64(grid.dz * 0.5)
    q_val = Float64(q)
    n0_val = Float64(n0)

    mean_corr = 0.0
    if solver.periodic[1] && solver.periodic[2] && solver.periodic[3]
        tot_q = 0.0
        tot_vol = solver.Lx * solver.Ly * solver.Lz
        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
            for az in 1:P, ay in 1:P, ax in 1:P
                wt = w[ax] * w[ay] * w[az] * half_dx * half_dy * half_dz
                tot_q += wt * (q_val * (Float64(fields.n[ax, ay, az, ix, iy, iz]) - n0_val))
            end
        end
        mean_corr = tot_q / tot_vol
    end

    fill!(solver.B_glob, 0.0)
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            gx = solver.elem2glob_x[ax, ix]
            gy = solver.elem2glob_y[ay, iy]
            gz = solver.elem2glob_z[az, iz]
            if gx > 0 && gy > 0 && gz > 0
                wt = w[ax] * w[ay] * w[az] * half_dx * half_dy * half_dz
                rho_val = (q_val * (Float64(fields.n[ax, ay, az, ix, iy, iz]) - n0_val)) - mean_corr
                solver.B_glob[gx, gy, gz] += wt * rho_val
            end
        end
    end

    # Mode products forward: B_tilde = B_glob x1 Vx' x2 Vy' x3 Vz'
    mul!(solver.work1_2d, solver.Vx', solver.b_glob_2d)
    permutedims!(solver.perm_yxz, solver.work1, (2, 1, 3))
    mul!(solver.work2_2d, solver.Vy', solver.perm_yxz_2d)
    permutedims!(solver.perm_zxy, solver.work2, (3, 2, 1))
    mul!(solver.work3_2d, solver.Vz', solver.perm_zxy_2d)
    permutedims!(solver.B_tilde, solver.work3, (2, 3, 1))

    # Diagonal inversion
    nx, ny, nz = solver.Ndof_x, solver.Ndof_y, solver.Ndof_z
    lambda_x = solver.Lambda_x
    lambda_y = solver.Lambda_y
    lambda_z = solver.Lambda_z
    b_tilde = solver.B_tilde
    phi_tilde = solver.Phi_tilde
    @_cpu_batch for k in 1:nz
        @inbounds for j in 1:ny, i in 1:nx
            lam = lambda_x[i] + lambda_y[j] + lambda_z[k]
            phi_tilde[i, j, k] = lam > 1.0e-10 ? b_tilde[i, j, k] / lam : 0.0
        end
    end

    # Mode products backward: Phi_glob = Phi_tilde x1 Vx x2 Vy x3 Vz
    mul!(solver.work1_2d, solver.Vx, solver.phi_tilde_2d)
    permutedims!(solver.perm_yxz, solver.work1, (2, 1, 3))
    mul!(solver.work2_2d, solver.Vy, solver.perm_yxz_2d)
    permutedims!(solver.perm_zxy, solver.work2, (3, 2, 1))
    mul!(solver.work3_2d, solver.Vz, solver.perm_zxy_2d)
    permutedims!(solver.Phi_glob, solver.work3, (2, 3, 1))

    # Scatter to element array
    fill!(solver.Phi_elem, 0.0)
    p_nodes = P
    elem2glob_x = solver.elem2glob_x
    elem2glob_y = solver.elem2glob_y
    elem2glob_z = solver.elem2glob_z
    phi_glob = solver.Phi_glob
    phi_elem = solver.Phi_elem
    @_cpu_batch for iz in 1:Nz
        @inbounds for iy in 1:Ny, ix in 1:Nx, az in 1:p_nodes, ay in 1:p_nodes, ax in 1:p_nodes
            gx = elem2glob_x[ax, ix]
            gy = elem2glob_y[ay, iy]
            gz = elem2glob_z[az, iz]
            if gx > 0 && gy > 0 && gz > 0
                phi_elem[ax, ay, az, ix, iy, iz] = phi_glob[gx, gy, gz]
            end
        end
    end

    # SBP differentiation: E = -∇Φ
    D = basis.D
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    inv_hdz = 1.0 / half_dz
    ex = fields.Ex
    ey = fields.Ey
    ez = fields.Ez

    @_cpu_batch for iz in 1:Nz
        @inbounds for iy in 1:Ny, ix in 1:Nx, az in 1:p_nodes, ay in 1:p_nodes, ax in 1:p_nodes
            dPhi_dx = 0.0
            dPhi_dy = 0.0
            dPhi_dz = 0.0
            @_fma for m in 1:p_nodes
                dPhi_dx += D[ax, m] * phi_elem[m, ay, az, ix, iy, iz]
                dPhi_dy += D[ay, m] * phi_elem[ax, m, az, ix, iy, iz]
                dPhi_dz += D[az, m] * phi_elem[ax, ay, m, ix, iy, iz]
            end
            ex[ax, ay, az, ix, iy, iz] = FTF(-(inv_hdx * dPhi_dx))
            ey[ax, ay, az, ix, iy, iz] = FTF(-(inv_hdy * dPhi_dy))
            ez[ax, ay, az, ix, iy, iz] = FTF(-(inv_hdz * dPhi_dz))
        end
    end

    return nothing
end

"""
    solve_poisson_3d!(Ex, Ey, Ez, Phi, rho, solver::PoissonSolver3D, basis::GLLBasis, dx, dy, dz; subtract_mean=true)

Pure array API for 3D Poisson solver.
"""
function solve_poisson_3d!(
        Ex::AbstractArray{FT, 6},
        Ey::AbstractArray{FT, 6},
        Ez::AbstractArray{FT, 6},
        Phi::AbstractArray{FT, 6},
        rho::AbstractArray{FT, 6},
        solver::PoissonSolver3D,
        basis::GLLBasis{P},
        dx::Real,
        dy::Real,
        dz::Real;
        subtract_mean::Bool = true
    ) where {FT, P}
    if !_use_native_cpu(Ex, Ey, Ez, Phi, rho)
        return _dispatch_device_or_ka_cpu(
            _solve_poisson_3d_dev!, (Ex, Ey, Ez, Phi, rho),
            Ex, Ey, Ez, Phi, rho,
            solver, basis, dx, dy, dz, 1.0, 0.0, subtract_mean
        )
    end
    Nx, Ny, Nz = solver.Nx, solver.Ny, solver.Nz
    w = basis.w
    half_dx = Float64(dx * 0.5)
    half_dy = Float64(dy * 0.5)
    half_dz = Float64(dz * 0.5)

    mean_corr = 0.0
    if subtract_mean && solver.periodic[1] && solver.periodic[2] && solver.periodic[3]
        tot_q = 0.0
        tot_vol = solver.Lx * solver.Ly * solver.Lz
        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
            for az in 1:P, ay in 1:P, ax in 1:P
                wt = w[ax] * w[ay] * w[az] * half_dx * half_dy * half_dz
                tot_q += wt * Float64(rho[ax, ay, az, ix, iy, iz])
            end
        end
        mean_corr = tot_q / tot_vol
    end

    fill!(solver.B_glob, 0.0)
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            gx = solver.elem2glob_x[ax, ix]
            gy = solver.elem2glob_y[ay, iy]
            gz = solver.elem2glob_z[az, iz]
            if gx > 0 && gy > 0 && gz > 0
                wt = w[ax] * w[ay] * w[az] * half_dx * half_dy * half_dz
                val = Float64(rho[ax, ay, az, ix, iy, iz]) - mean_corr
                solver.B_glob[gx, gy, gz] += wt * val
            end
        end
    end

    mul!(solver.work1_2d, solver.Vx', solver.b_glob_2d)
    permutedims!(solver.perm_yxz, solver.work1, (2, 1, 3))
    mul!(solver.work2_2d, solver.Vy', solver.perm_yxz_2d)
    permutedims!(solver.perm_zxy, solver.work2, (3, 2, 1))
    mul!(solver.work3_2d, solver.Vz', solver.perm_zxy_2d)
    permutedims!(solver.B_tilde, solver.work3, (2, 3, 1))

    nx, ny, nz = solver.Ndof_x, solver.Ndof_y, solver.Ndof_z
    lambda_x = solver.Lambda_x
    lambda_y = solver.Lambda_y
    lambda_z = solver.Lambda_z
    b_tilde = solver.B_tilde
    phi_tilde = solver.Phi_tilde
    @_cpu_batch for k in 1:nz
        @inbounds for j in 1:ny, i in 1:nx
            lam = lambda_x[i] + lambda_y[j] + lambda_z[k]
            phi_tilde[i, j, k] = lam > 1.0e-10 ? b_tilde[i, j, k] / lam : 0.0
        end
    end

    mul!(solver.work1_2d, solver.Vx, solver.phi_tilde_2d)
    permutedims!(solver.perm_yxz, solver.work1, (2, 1, 3))
    mul!(solver.work2_2d, solver.Vy, solver.perm_yxz_2d)
    permutedims!(solver.perm_zxy, solver.work2, (3, 2, 1))
    mul!(solver.work3_2d, solver.Vz, solver.perm_zxy_2d)
    permutedims!(solver.Phi_glob, solver.work3, (2, 3, 1))

    fill!(Phi, zero(FT))
    p_nodes = P
    elem2glob_x = solver.elem2glob_x
    elem2glob_y = solver.elem2glob_y
    elem2glob_z = solver.elem2glob_z
    phi_glob = solver.Phi_glob
    @_cpu_batch for iz in 1:Nz
        @inbounds for iy in 1:Ny, ix in 1:Nx, az in 1:p_nodes, ay in 1:p_nodes, ax in 1:p_nodes
            gx = elem2glob_x[ax, ix]
            gy = elem2glob_y[ay, iy]
            gz = elem2glob_z[az, iz]
            if gx > 0 && gy > 0 && gz > 0
                Phi[ax, ay, az, ix, iy, iz] = FT(phi_glob[gx, gy, gz])
            end
        end
    end

    D = basis.D
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    inv_hdz = 1.0 / half_dz

    @_cpu_batch for iz in 1:Nz
        @inbounds for iy in 1:Ny, ix in 1:Nx, az in 1:p_nodes, ay in 1:p_nodes, ax in 1:p_nodes
            dPhi_dx = 0.0
            dPhi_dy = 0.0
            dPhi_dz = 0.0
            @_fma for m in 1:p_nodes
                dPhi_dx += D[ax, m] * Float64(Phi[m, ay, az, ix, iy, iz])
                dPhi_dy += D[ay, m] * Float64(Phi[ax, m, az, ix, iy, iz])
                dPhi_dz += D[az, m] * Float64(Phi[ax, ay, m, ix, iy, iz])
            end
            Ex[ax, ay, az, ix, iy, iz] = FT(-(inv_hdx * dPhi_dx))
            Ey[ax, ay, az, ix, iy, iz] = FT(-(inv_hdy * dPhi_dy))
            Ez[ax, ay, az, ix, iy, iz] = FT(-(inv_hdz * dPhi_dz))
        end
    end

    return nothing
end

# ==============================================================================
# 4. Multidimensional Low-Storage Electrostatic Vlasov-Poisson Steppers
# ==============================================================================

@inline function _pool_with_f_ps(pool::T, f) where {T}
    return T(ntuple(i -> fieldname(T, i) === :f ? f : getfield(pool, i), fieldcount(T))...)
end

"""
    ssp_rk2_lowstorage_poisson_step_2d!(pool, fields, basis, grid, mgr, solver; dt, q=grid.qm, n0=1.0, use_limiter=true, timer=nothing, kwargs...)

Low-storage 2-register SSP-RK2 time step coupling 2D3V kinetic particles and 2D electrostatic Poisson electric field (zero full array copies).
"""
function ssp_rk2_lowstorage_poisson_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D{FTF},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager,
        solver::PoissonSolver2D;
        dt::Real,
        q::Real = grid.qm,
        n0::Real = 1.0,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        timer::Union{Nothing, TimerOutput} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing,
        kwargs...
    ) where {P, FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)
    validate_limiter_mode(limiter_mode)
    lm = _unwrap_val(limiter_mode)

    # Zero-copy 2-register SSP-RK2: f -> f0 -> f
    # Stage 1:
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_2d!(fields, solver, basis, grid; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" if basis_v === nothing
        vlasov_dg_stage_update_2d!(pool.f0, pool.f, pool.f, zero(FT), one(FT), Δt, pool, fields, basis, grid, n_active)
    else
        vlasov_dg_stage_update_2d!(pool.f0, pool.f, pool.f, zero(FT), one(FT), Δt, pool, fields, basis, basis_v, grid, n_active)
    end
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" if lm === :moment_preserving
            basis_v === nothing ? moment_preserving_limiter_2d!(pool.f0, basis, n_active; dv = grid.dv) : moment_preserving_limiter_2d!(pool.f0, basis, basis_v, n_active; dv = grid.dv)
        elseif lm === :subcell
            basis_v === nothing ? subcell_limiter_2d!(pool.f0, basis, n_active) : subcell_limiter_2d!(pool.f0, basis, basis_v, n_active)
        else
            basis_v === nothing ? zhang_shu_limiter_2d!(pool.f0, basis, n_active) : zhang_shu_limiter_2d!(pool.f0, basis, basis_v, n_active)
        end
    end

    # Stage 2:
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, _pool_with_f_ps(pool, pool.f0), basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_2d!(fields, solver, basis, grid; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" if basis_v === nothing
        vlasov_dg_stage_update_2d!(pool.f, pool.f0, pool.f, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    else
        vlasov_dg_stage_update_2d!(pool.f, pool.f0, pool.f, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, basis_v, grid, n_active)
    end
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" if lm === :moment_preserving
            basis_v === nothing ? moment_preserving_limiter_2d!(pool.f, basis, n_active; dv = grid.dv) : moment_preserving_limiter_2d!(pool.f, basis, basis_v, n_active; dv = grid.dv)
        elseif lm === :subcell
            basis_v === nothing ? subcell_limiter_2d!(pool.f, basis, n_active) : subcell_limiter_2d!(pool.f, basis, basis_v, n_active)
        else
            basis_v === nothing ? zhang_shu_limiter_2d!(pool.f, basis, n_active) : zhang_shu_limiter_2d!(pool.f, basis, basis_v, n_active)
        end
    end

    # Final moment and field update
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_2d!(fields, solver, basis, grid; q = q, n0 = n0)

    _sync_cpu_ka!(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_poisson_step_3d!(pool, fields, basis, grid, mgr, solver; dt, q=grid.qm, n0=1.0, use_limiter=true, timer=nothing, kwargs...)

Low-storage 2-register SSP-RK2 time step coupling 3D3V kinetic particles and 3D electrostatic Poisson electric field (zero full array copies).
"""
function ssp_rk2_lowstorage_poisson_step_3d!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D{FTF},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        mgr::BlockManager,
        solver::PoissonSolver3D;
        dt::Real,
        q::Real = grid.qm,
        n0::Real = 1.0,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        timer::Union{Nothing, TimerOutput} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing,
        kwargs...
    ) where {P, FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)
    validate_limiter_mode(limiter_mode)
    lm = _unwrap_val(limiter_mode)

    # Zero-copy 2-register SSP-RK2: f -> f0 -> f
    # Stage 1:
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_3d!(fields, solver, basis, grid; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" if basis_v === nothing
        vlasov_dg_stage_update_3d!(pool.f0, pool.f, pool.f, zero(FT), one(FT), Δt, pool, fields, basis, grid, n_active)
    else
        vlasov_dg_stage_update_3d!(pool.f0, pool.f, pool.f, zero(FT), one(FT), Δt, pool, fields, basis, basis_v, grid, n_active)
    end
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" if lm === :moment_preserving
            basis_v === nothing ? moment_preserving_limiter_3d!(pool.f0, basis, n_active; dv = grid.dv) : moment_preserving_limiter_3d!(pool.f0, basis, basis_v, n_active; dv = grid.dv)
        elseif lm === :subcell
            basis_v === nothing ? subcell_limiter_3d!(pool.f0, basis, n_active) : subcell_limiter_3d!(pool.f0, basis, basis_v, n_active)
        else
            basis_v === nothing ? zhang_shu_limiter_3d!(pool.f0, basis, n_active) : zhang_shu_limiter_3d!(pool.f0, basis, basis_v, n_active)
        end
    end

    # Stage 2:
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, _pool_with_f_ps(pool, pool.f0), basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_3d!(fields, solver, basis, grid; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" if basis_v === nothing
        vlasov_dg_stage_update_3d!(pool.f, pool.f0, pool.f, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    else
        vlasov_dg_stage_update_3d!(pool.f, pool.f0, pool.f, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, basis_v, grid, n_active)
    end
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" if lm === :moment_preserving
            basis_v === nothing ? moment_preserving_limiter_3d!(pool.f, basis, n_active; dv = grid.dv) : moment_preserving_limiter_3d!(pool.f, basis, basis_v, n_active; dv = grid.dv)
        elseif lm === :subcell
            basis_v === nothing ? subcell_limiter_3d!(pool.f, basis, n_active) : subcell_limiter_3d!(pool.f, basis, basis_v, n_active)
        else
            basis_v === nothing ? zhang_shu_limiter_3d!(pool.f, basis, n_active) : zhang_shu_limiter_3d!(pool.f, basis, basis_v, n_active)
        end
    end

    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_3d!(fields, solver, basis, grid; q = q, n0 = n0)

    _sync_cpu_ka!(backend)
    return nothing
end

# ==============================================================================
# 5. Multidimensional Quasineutral Collisional Potential Solvers (2D & 3D)
# ==============================================================================

"""
    QuasineutralSolver2D

Preallocated C⁰ spectral-element weak solver for the 2D electrostatic quasineutral
current-continuity equation ``\\nabla\\cdot\\mathbf{J} = 0`` with anisotropic collisional
electron mobility ``\\boldsymbol{\\mu}_e(\\mathbf{B}, \\alpha_e)``. Preconditions GMRES
using the separable spectral inverse of the wrapped [`PoissonSolver2D`](@ref) scaled by
the domain-averaged diagonal mobilities.
"""
struct QuasineutralSolver2D
    poisson::PoissonSolver2D
    nmu_xx::Array{Float64, 4}
    nmu_xy::Array{Float64, 4}
    nmu_yx::Array{Float64, 4}
    nmu_yy::Array{Float64, 4}
    qx_buf::Array{Float64, 4}
    qy_buf::Array{Float64, 4}
    fx_elem::Array{Float64, 4}
    fy_elem::Array{Float64, 4}
    b_prec::Vector{Float64}
    gmres_ws::GmresWorkspace{Float64, Float64, Vector{Float64}}
    bar_coefs::Vector{Float64}
end

function QuasineutralSolver2D(
        Nx::Int,
        Ny::Int,
        Lx::Real,
        Ly::Real,
        basis::GLLBasis{P, FT};
        periodic::Tuple{Bool, Bool} = (true, true),
        krylov_memory::Int = 200
    ) where {P, FT}
    periodic == (true, true) || throw(
        ArgumentError("QuasineutralSolver2D requires periodic = (true, true); got $periodic")
    )
    ps = PoissonSolver2D(Nx, Ny, Lx, Ly, basis; periodic = periodic)
    ndof = ps.Ndof_x * ps.Ndof_y
    mem = min(ndof, max(krylov_memory, 1))
    return QuasineutralSolver2D(
        ps,
        zeros(Float64, P, P, Nx, Ny),
        zeros(Float64, P, P, Nx, Ny),
        zeros(Float64, P, P, Nx, Ny),
        zeros(Float64, P, P, Nx, Ny),
        zeros(Float64, P, P, Nx, Ny),
        zeros(Float64, P, P, Nx, Ny),
        zeros(Float64, P, P, 1, 1),
        zeros(Float64, P, P, 1, 1),
        zeros(Float64, ndof),
        GmresWorkspace(ndof, ndof, Vector{Float64}; memory = mem),
        ones(Float64, 2)
    )
end

struct _QN2DDevCache{PC, A4 <: AbstractArray{Float64, 4}, V1 <: AbstractVector{Float64}, GWS}
    ps_dev::PC
    nmu_xx::A4
    nmu_xy::A4
    nmu_yx::A4
    nmu_yy::A4
    qx_buf::A4
    qy_buf::A4
    fx_elem::A4
    fy_elem::A4
    b_prec::V1
    gmres_ws::GWS
end

function _get_qn2d_dev(solver::QuasineutralSolver2D, ref_arr::AbstractArray)
    dev_key = typeof(similar(ref_arr, Float64, 0))
    return lock(_POISSON_DEV_LOCK) do
        inner = get!(_POISSON_DEV_CACHES, solver.b_prec) do
            Dict{Any, Any}()
        end
        cached = get(inner, dev_key, nothing)
        cached !== nothing && return cached
        ps_dev = _get_poisson2d_dev(solver.poisson, ref_arr)
        ndof = length(solver.b_prec)
        mem = length(solver.gmres_ws.V)
        sz = size(solver.nmu_xx)
        c = _QN2DDevCache(
            ps_dev,
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, ndof),
            GmresWorkspace(ndof, ndof, dev_key; memory = mem),
        )
        inner[dev_key] = c
        return c
    end
end

@kernel function _qn2d_setup_kernel!(
        nmu_xx, nmu_xy, nmu_yx, nmu_yy, qx_buf, qy_buf,
        @Const(n_arr), @Const(Bx_arr), @Const(By_arr), @Const(Bz_arr),
        @Const(b0x_arr), @Const(b0y_arr), @Const(b0z_arr),
        @Const(p_src), @Const(ubx), @Const(uby), basis::GLLBasis{P},
        hb0x::Bool, hb0y::Bool, hb0z::Bool, has_grad::Bool, pe_model::Bool,
        per_x::Bool, per_y::Bool,
        inv_dx2::Float64, inv_dy2::Float64, alpha_e::Float64, floor_val::Float64, Te_val::Float64,
        e0x::Float64, e0y::Float64, e0z::Float64, unx::Float64, uny::Float64, unz::Float64
    ) where {P}
    ax, ay, ix, iy = @index(Global, NTuple)
    @inbounds begin
        n_safe = max(Float64(n_arr[ax, ay, ix, iy]), floor_val)
        bx = Float64(Bx_arr[ax, ay, ix, iy]) + (hb0x ? Float64(b0x_arr[ax, ay, ix, iy]) : 0.0)
        by = Float64(By_arr[ax, ay, ix, iy]) + (hb0y ? Float64(b0y_arr[ax, ay, ix, iy]) : 0.0)
        bz = Float64(Bz_arr[ax, ay, ix, iy]) + (hb0z ? Float64(b0z_arr[ax, ay, ix, iy]) : 0.0)
        μ = electron_mobility_tensor(bx, by, bz, alpha_e)

        nmu_xx[ax, ay, ix, iy] = n_safe * μ[1, 1]
        nmu_xy[ax, ay, ix, iy] = n_safe * μ[1, 2]
        nmu_yx[ax, ay, ix, iy] = n_safe * μ[2, 1]
        nmu_yy[ax, ay, ix, iy] = n_safe * μ[2, 2]

        gp_x = 0.0
        gp_y = 0.0
        if has_grad
            t = (ax, ay, ix, iy)
            dp_dx = Float64(_sbp_at(p_src, t, basis, inv_dx2, per_x, Val(2), Val(1)))
            dp_dy = Float64(_sbp_at(p_src, t, basis, inv_dy2, per_y, Val(2), Val(2)))
            fac = pe_model ? inv(n_safe) : Te_val / n_safe
            gp_x = fac * dp_dx
            gp_y = fac * dp_dy
        end
        f0x = e0x + (uny * bz - unz * by) + gp_x
        f0y = e0y + (unz * bx - unx * bz) + gp_y
        f0z = e0z + (unx * by - uny * bx)
        ue0x = unx - (μ[1, 1] * f0x + μ[1, 2] * f0y + μ[1, 3] * f0z)
        ue0y = uny - (μ[2, 1] * f0x + μ[2, 2] * f0y + μ[2, 3] * f0z)
        qx_buf[ax, ay, ix, iy] = n_safe * (Float64(ubx[ax, ay, ix, iy]) - ue0x)
        qy_buf[ax, ay, ix, iy] = n_safe * (Float64(uby[ax, ay, ix, iy]) - ue0y)
    end
end

@kernel function _qn2d_flux_kernel!(
        fx_elem, fy_elem, @Const(phi_elem),
        @Const(nmu_xx), @Const(nmu_xy), @Const(nmu_yx), @Const(nmu_yy),
        D, inv_hdx::Float64, inv_hdy::Float64, ::Val{P}
    ) where {P}
    ax, ay, ix, iy = @index(Global, NTuple)
    @inbounds begin
        dpx = 0.0
        dpy = 0.0
        @_fma for m in 1:P
            dpx += Float64(_sm_get(D, ax, m)) * phi_elem[m, ay, ix, iy]
            dpy += Float64(_sm_get(D, ay, m)) * phi_elem[ax, m, ix, iy]
        end
        gx = inv_hdx * dpx
        gy = inv_hdy * dpy
        fx_elem[ax, ay, ix, iy] = nmu_xx[ax, ay, ix, iy] * gx + nmu_xy[ax, ay, ix, iy] * gy
        fy_elem[ax, ay, ix, iy] = nmu_yx[ax, ay, ix, iy] * gx + nmu_yy[ax, ay, ix, iy] * gy
    end
end

@kernel function _qn2d_div_add_kernel!(
        B_glob, @Const(e2gx), @Const(e2gy), @Const(fx), @Const(fy),
        D, w, half_dx::Float64, half_dy::Float64, ::Val{P}
    ) where {P}
    m_loc, n_loc, ix, iy = @index(Global, NTuple)
    @inbounds begin
        gx_i = e2gx[m_loc, ix]
        gy_i = e2gy[n_loc, iy]
        if gx_i > 0 && gy_i > 0
            sx = 0.0
            sy = 0.0
            @_fma for k in 1:P
                wk = Float64(_sv_get(w, k))
                sx += Float64(_sm_get(D, k, m_loc)) * wk * fx[k, n_loc, ix, iy]
                sy += Float64(_sm_get(D, k, n_loc)) * wk * fy[m_loc, k, ix, iy]
            end
            val = half_dy * Float64(_sv_get(w, n_loc)) * sx + half_dx * Float64(_sv_get(w, m_loc)) * sy
            Atomix.@atomic B_glob[gx_i, gy_i] += val
        end
    end
end

function _apply_qn_precond_2d_dev!(
        dst::AbstractVector{Float64}, ps_dev::_Poisson2DDevCache,
        ps::PoissonSolver2D, bar_x::Float64, bar_y::Float64
    )
    be = get_backend(dst)
    mul!(ps_dev.tmp, ps_dev.Vx', ps_dev.B_glob)
    mul!(ps_dev.B_tilde, ps_dev.tmp, ps_dev.Vy)
    _spectral_div_2d_kernel!(be)(
        ps_dev.Phi_tilde, ps_dev.B_tilde, ps_dev.Lambda_x, ps_dev.Lambda_y,
        bar_x, bar_y, true; ndrange = (ps.Ndof_x, ps.Ndof_y)
    )
    _sync_cpu_ka!(be)
    mul!(ps_dev.tmp, ps_dev.Vx, ps_dev.Phi_tilde)
    mul!(ps_dev.Phi_glob, ps_dev.tmp, ps_dev.Vy')
    copyto!(dst, 1, ps_dev.Phi_glob, 1, length(dst))
    return nothing
end

struct _QuasineutralOp2DDev{P, B <: GLLBasis{P}, PS <: PoissonSolver2D, PC <: _Poisson2DDevCache, QC <: _QN2DDevCache}
    ps::PS
    ps_dev::PC
    qn_dev::QC
    basis::B
    n::Int
    bar_x::Float64
    bar_y::Float64
end
Base.size(op::_QuasineutralOp2DDev) = (op.n, op.n)
Base.size(op::_QuasineutralOp2DDev, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::Type{<:_QuasineutralOp2DDev}) = Float64
Base.eltype(::_QuasineutralOp2DDev) = Float64

function LinearAlgebra.mul!(
        y::AbstractVector{Float64}, op::_QuasineutralOp2DDev{P}, x::AbstractVector{Float64}
    ) where {P}
    ps = op.ps
    ps_dev = op.ps_dev
    qn_dev = op.qn_dev
    be = get_backend(y)
    Nx, Ny = ps.Nx, ps.Ny
    Ndof_x, Ndof_y = ps.Ndof_x, ps.Ndof_y

    x_2d = reshape(x, Ndof_x, Ndof_y)
    _scatter_2d_kernel!(be)(
        ps_dev.Phi_elem, x_2d, ps_dev.elem2glob_x, ps_dev.elem2glob_y;
        ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)

    half_dx = 0.5 * ps.dx
    half_dy = 0.5 * ps.dy
    _qn2d_flux_kernel!(be)(
        qn_dev.fx_elem, qn_dev.fy_elem, ps_dev.Phi_elem,
        qn_dev.nmu_xx, qn_dev.nmu_xy, qn_dev.nmu_yx, qn_dev.nmu_yy,
        op.basis.D, 1.0 / half_dx, 1.0 / half_dy, Val(P);
        ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)

    fill!(ps_dev.B_glob, 0.0)
    _qn2d_div_add_kernel!(be)(
        ps_dev.B_glob, ps_dev.elem2glob_x, ps_dev.elem2glob_y,
        qn_dev.fx_elem, qn_dev.fy_elem,
        op.basis.D, op.basis.w, half_dx, half_dy, Val(P);
        ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)

    _apply_qn_precond_2d_dev!(y, ps_dev, ps, op.bar_x, op.bar_y)

    if ps.periodic[1] && ps.periodic[2]
        mean_x = Float64(dot(ps_dev.M_diag_all, x)) / (ps.Lx * ps.Ly)
        y .+= mean_x
    end
    return y
end

function QuasineutralSolver2D(
        fields::HybridFields2D,
        grid::PhaseGrid2D3V,
        basis::GLLBasis{P, FT};
        periodic::Tuple{Bool, Bool} = (true, true),
        krylov_memory::Int = 200
    ) where {P, FT}
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    return QuasineutralSolver2D(
        Nx, Ny, Nx * grid.dx, Ny * grid.dy, basis;
        periodic = periodic, krylov_memory = krylov_memory
    )
end

function _apply_qn_precond_2d!(dst::Vector{Float64}, solver::QuasineutralSolver2D)
    ps = solver.poisson
    mul!(ps.tmp, ps.Vx', ps.B_glob)
    mul!(ps.B_tilde, ps.tmp, ps.Vy)

    bar_x = solver.bar_coefs[1]
    bar_y = solver.bar_coefs[2]
    lam_x = ps.Lambda_x
    lam_y = ps.Lambda_y

    ndof_x = ps.Ndof_x
    ndof_y = ps.Ndof_y
    b_tilde = ps.B_tilde
    phi_tilde = ps.Phi_tilde
    @_cpu_batch for j in 1:ndof_y
        ly = j == 1 ? 0.0 : max(lam_y[j], 0.0)
        @inbounds for i in 1:ndof_x
            lx = i == 1 ? 0.0 : max(lam_x[i], 0.0)
            lam = bar_x * lx + bar_y * ly
            phi_tilde[i, j] = (i == 1 && j == 1) || lam <= 0.0 ? 0.0 : b_tilde[i, j] / lam
        end
    end

    mul!(ps.tmp, ps.Vx, ps.Phi_tilde)
    mul!(ps.Phi_glob, ps.tmp, ps.Vy')
    copyto!(dst, ps.Phi_glob)
    return nothing
end

@inline function _qn_elem_div_add_2d!(
        B_glob::Matrix{Float64},
        elem2glob_x::Matrix{Int},
        elem2glob_y::Matrix{Int},
        fx::Array{Float64, 4},
        fy::Array{Float64, 4},
        D,
        w,
        half_dx::Float64,
        half_dy::Float64,
        ix::Int,
        iy::Int,
        ix_f::Int,
        iy_f::Int,
        ::Val{P}
    ) where {P}
    @inbounds for n_loc in 1:P, m_loc in 1:P
        gx_i = elem2glob_x[m_loc, ix]
        gy_i = elem2glob_y[n_loc, iy]
        (gx_i > 0 && gy_i > 0) || continue
        sx = 0.0
        sy = 0.0
        @_fma for k in 1:P
            sx += Float64(D[k, m_loc]) * Float64(w[k]) * fx[k, n_loc, ix_f, iy_f]
            sy += Float64(D[k, n_loc]) * Float64(w[k]) * fy[m_loc, k, ix_f, iy_f]
        end
        B_glob[gx_i, gy_i] += half_dy * Float64(w[n_loc]) * sx + half_dx * Float64(w[m_loc]) * sy
    end
    return nothing
end

struct _QuasineutralOp2D{P, B <: GLLBasis{P}}
    solver::QuasineutralSolver2D
    basis::B
    n::Int
end
Base.size(op::_QuasineutralOp2D) = (op.n, op.n)
Base.size(op::_QuasineutralOp2D, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::Type{<:_QuasineutralOp2D}) = Float64
Base.eltype(::_QuasineutralOp2D) = Float64

function LinearAlgebra.mul!(
        y::Vector{Float64}, op::_QuasineutralOp2D{P}, x::Vector{Float64}
    ) where {P}
    solver = op.solver
    ps = solver.poisson
    Nx, Ny = ps.Nx, ps.Ny
    Ndof_x, Ndof_y = ps.Ndof_x, ps.Ndof_y
    elem2glob_x = ps.elem2glob_x
    elem2glob_y = ps.elem2glob_y
    phi_elem = ps.Phi_elem

    @_cpu_batch for iy in 1:Ny
        @inbounds for ix in 1:Nx, ay in 1:P, ax in 1:P
            gx = elem2glob_x[ax, ix]
            gy = elem2glob_y[ay, iy]
            phi_elem[ax, ay, ix, iy] = (gx > 0 && gy > 0) ? x[gx + Ndof_x * (gy - 1)] : 0.0
        end
    end

    fill!(ps.B_glob, 0.0)
    D = op.basis.D
    w = op.basis.w
    half_dx = 0.5 * ps.dx
    half_dy = 0.5 * ps.dy
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    fx_elem = solver.fx_elem
    fy_elem = solver.fy_elem
    nmu_xx = solver.nmu_xx
    nmu_xy = solver.nmu_xy
    nmu_yx = solver.nmu_yx
    nmu_yy = solver.nmu_yy

    @inbounds for iy in 1:Ny, ix in 1:Nx
        for ay in 1:P, ax in 1:P
            dpx = 0.0
            dpy = 0.0
            @_fma for m in 1:P
                dpx += Float64(D[ax, m]) * phi_elem[m, ay, ix, iy]
                dpy += Float64(D[ay, m]) * phi_elem[ax, m, ix, iy]
            end
            gx = inv_hdx * dpx
            gy = inv_hdy * dpy
            fx_elem[ax, ay, 1, 1] = nmu_xx[ax, ay, ix, iy] * gx + nmu_xy[ax, ay, ix, iy] * gy
            fy_elem[ax, ay, 1, 1] = nmu_yx[ax, ay, ix, iy] * gx + nmu_yy[ax, ay, ix, iy] * gy
        end
        _qn_elem_div_add_2d!(
            ps.B_glob, elem2glob_x, elem2glob_y, fx_elem, fy_elem,
            D, w, half_dx, half_dy, ix, iy, 1, 1, Val(P)
        )
    end

    _apply_qn_precond_2d!(y, solver)

    if ps.periodic[1] && ps.periodic[2]
        m_diag_x = ps.M_diag_x
        m_diag_y = ps.M_diag_y
        acc = 0.0
        @inbounds for j in 1:Ndof_y
            my = m_diag_y[j]
            col_off = Ndof_x * (j - 1)
            for i in 1:Ndof_x
                acc += m_diag_x[i] * my * x[col_off + i]
            end
        end
        mean_x = acc / (ps.Lx * ps.Ly)
        @inbounds for k in eachindex(y)
            y[k] += mean_x
        end
    end
    return y
end

function _solve_quasineutral_2d_dev_cached!(
        qn_dev::_QN2DDevCache, fields::HybridFields2D{FTF}, ps::PoissonSolver2D, basis::GLLBasis{P},
        _b0x, _b0y, _b0z, p_src, ubx, uby,
        hb0x::Bool, hb0y::Bool, hb0z::Bool, has_grad::Bool, pe_model::Bool, per_x::Bool, per_y::Bool,
        inv_dx2::Float64, inv_dy2::Float64, alpha_e::Float64, floor_val::Float64, Te_val::Float64,
        e0x::Float64, e0y::Float64, e0z::Float64, unx::Float64, uny::Float64, unz::Float64,
        itmax::Int, Nx::Int, Ny::Int
    ) where {FTF, P}
    be = get_backend(fields.Ex)
    ps_dev = qn_dev.ps_dev
    _qn2d_setup_kernel!(be)(
        qn_dev.nmu_xx, qn_dev.nmu_xy, qn_dev.nmu_yx, qn_dev.nmu_yy,
        qn_dev.qx_buf, qn_dev.qy_buf,
        fields.n, fields.Bx, fields.By, fields.Bz,
        _b0x, _b0y, _b0z, p_src, ubx, uby, basis,
        hb0x, hb0y, hb0z, has_grad, pe_model, per_x, per_y,
        inv_dx2, inv_dy2, alpha_e, floor_val, Te_val,
        e0x, e0y, e0z, unx, uny, unz;
        ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)

    n_nodes = length(qn_dev.nmu_xx)
    bar_x = max(Float64(sum(qn_dev.nmu_xx)) / n_nodes, 1.0e-30)
    bar_y = max(Float64(sum(qn_dev.nmu_yy)) / n_nodes, 1.0e-30)
    max_q = max(Float64(maximum(abs, qn_dev.qx_buf)), Float64(maximum(abs, qn_dev.qy_buf)))

    fill!(ps_dev.B_glob, 0.0)
    half_dx = 0.5 * ps.dx
    half_dy = 0.5 * ps.dy
    _qn2d_div_add_kernel!(be)(
        ps_dev.B_glob, ps_dev.elem2glob_x, ps_dev.elem2glob_y,
        qn_dev.qx_buf, qn_dev.qy_buf, basis.D, basis.w, half_dx, half_dy, Val(P);
        ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)

    rhs_scale = max(half_dx, half_dy) * max_q
    if Float64(maximum(abs, ps_dev.B_glob)) <= max(1.0e-30, 1.0e-14 * rhs_scale)
        fill!(fields.Ex, FTF(e0x))
        fill!(fields.Ey, FTF(e0y))
        fill!(fields.Ez, FTF(e0z))
        return nothing
    end

    _apply_qn_precond_2d_dev!(qn_dev.b_prec, ps_dev, ps, bar_x, bar_y)
    op_dev = _QuasineutralOp2DDev(ps, ps_dev, qn_dev, basis, length(qn_dev.b_prec), bar_x, bar_y)
    gws_dev = qn_dev.gmres_ws
    actual_itmax = itmax > 0 ? itmax : max(1000, 2 * length(qn_dev.b_prec))
    gmres!(gws_dev, op_dev, qn_dev.b_prec; atol = 0.0, rtol = 1.0e-12, itmax = actual_itmax)
    gws_dev.stats.solved || error(
        "Quasineutral 2D GMRES failed to converge in $(gws_dev.stats.niter) iterations " *
            "(status: $(gws_dev.stats.status)); increase qn_itmax/itmax or check density and magnetic field regularity"
    )

    x_2d = reshape(gws_dev.x, ps.Ndof_x, ps.Ndof_y)
    _scatter_2d_kernel!(be)(
        ps_dev.Phi_elem, x_2d, ps_dev.elem2glob_x, ps_dev.elem2glob_y;
        ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)

    _grad_2d_kernel!(be)(
        fields.Ex, fields.Ey, fields.Ez, ps_dev.Phi_elem, basis.D,
        1.0 / half_dx, 1.0 / half_dy, e0x, e0y, e0z, true, Val(P);
        ndrange = (P, P, Nx, Ny)
    )
    _sync_cpu_ka!(be)
    return nothing
end

function _solve_quasineutral_2d_dev!(
        fields::HybridFields2D, solver::QuasineutralSolver2D, ps::PoissonSolver2D, basis::GLLBasis,
        _b0x, _b0y, _b0z, p_src, ubx, uby,
        hb0x::Bool, hb0y::Bool, hb0z::Bool, has_grad::Bool, pe_model::Bool, per_x::Bool, per_y::Bool,
        inv_dx2::Float64, inv_dy2::Float64, alpha_e::Float64, floor_val::Float64, Te_val::Float64,
        e0x::Float64, e0y::Float64, e0z::Float64, unx::Float64, uny::Float64, unz::Float64,
        itmax::Int, Nx::Int, Ny::Int
    )
    qn_dev = _get_qn2d_dev(solver, fields.Ex)
    return _solve_quasineutral_2d_dev_cached!(
        qn_dev, fields, ps, basis, _b0x, _b0y, _b0z, p_src, ubx, uby,
        hb0x, hb0y, hb0z, has_grad, pe_model, per_x, per_y,
        inv_dx2, inv_dy2, alpha_e, floor_val, Te_val,
        e0x, e0y, e0z, unx, uny, unz, itmax, Nx, Ny
    )
end

"""
    solve_quasineutral_2d!(fields, solver, basis, grid; Te=0.0, gamma_e=5/3,
                           electron_model=:isothermal, electron_mass=0.0, nu_en=0.0,
                           E0=(0,0,0), un=(0,0,0), n_floor=1e-4,
                           B0x=nothing, B0y=nothing, B0z=nothing, u_bulk=nothing, itmax=0)

Solve the 2D electrostatic quasineutral current-continuity equation
``\\nabla\\cdot\\mathbf{J} = 0`` with ``\\mathbf{E} = \\mathbf{E}_0 - \\nabla\\phi`` and
collisional electron mobility tensor ``\\boldsymbol{\\mu}_e(\\mathbf{B}, \\alpha_e)``
(``\\alpha_e = m_e \\nu_{en}``), updating `fields.Ex`, `fields.Ey`, `fields.Ez`.
Passing `itmax = 0` uses `max(1000, 2 * ndof)` full GMRES iterations
(`krylov_memory` sets the initial subspace capacity on `solver`). Negative `itmax` throws `ArgumentError`.
"""
function solve_quasineutral_2d!(
        fields::HybridFields2D{FTF},
        solver::QuasineutralSolver2D,
        basis::GLLBasis{P},
        grid::PhaseGrid2D3V;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        n_floor::Real = 1.0e-4,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        u_bulk = nothing,
        itmax::Int = 0
    ) where {FTF, P}
    electron_model in (:isothermal, :adiabatic, :pe) || throw(
        ArgumentError(
            "solve_quasineutral_2d! supports electron_model in (:isothermal, :adiabatic, :pe); got :$electron_model"
        )
    )
    (isfinite(nu_en) && nu_en > 0.0 && isfinite(electron_mass) && electron_mass > 0.0) || throw(
        ArgumentError(
            "solve_quasineutral_2d! requires finite nu_en > 0 and electron_mass > 0 (got nu_en=$nu_en, electron_mass=$electron_mass)"
        )
    )
    all(isfinite, E0) || throw(ArgumentError("E0 must be finite (got $E0)"))
    all(isfinite, un) || throw(ArgumentError("un must be finite (got $un)"))
    itmax >= 0 || throw(ArgumentError("solve_quasineutral_2d! requires itmax >= 0 (got $itmax)"))

    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]
    uby = u_bulk === nothing ? fields.uy : u_bulk[2]

    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
    end
    pe_model = electron_model === :pe || electron_model === :adiabatic
    has_grad = pe_model || Te > 0.0
    p_src = pe_model ? fields.Pe : fields.n

    ps = solver.poisson
    Nx, Ny = ps.Nx, ps.Ny
    per_x, per_y = ps.periodic
    inv_dx2 = 2.0 * Float64(grid.dx_inv)
    inv_dy2 = 2.0 * Float64(grid.dy_inv)
    alpha_e = Float64(electron_mass) * Float64(nu_en)
    floor_val = Float64(n_floor)
    Te_val = Float64(Te)
    e0x = Float64(E0[1]); e0y = Float64(E0[2]); e0z = Float64(E0[3])
    unx = Float64(un[1]); uny = Float64(un[2]); unz = Float64(un[3])

    hb0x = B0x !== nothing; hb0y = B0y !== nothing; hb0z = B0z !== nothing
    _b0x = hb0x ? B0x : fields.n
    _b0y = hb0y ? B0y : fields.n
    _b0z = hb0z ? B0z : fields.n

    if !_use_native_cpu(fields.Ex, fields.n, ubx, uby)
        return _dispatch_device_or_ka_cpu(
            _solve_quasineutral_2d_dev!, (fields.Ex, fields.n, ubx, uby),
            fields, solver, ps, basis, _b0x, _b0y, _b0z, p_src, ubx, uby,
            hb0x, hb0y, hb0z, has_grad, pe_model, per_x, per_y,
            inv_dx2, inv_dy2, alpha_e, floor_val, Te_val,
            e0x, e0y, e0z, unx, uny, unz, itmax, Nx, Ny
        )
    end

    n_arr = fields.n
    Bx_arr = fields.Bx; By_arr = fields.By; Bz_arr = fields.Bz
    nmu_xx = solver.nmu_xx; nmu_xy = solver.nmu_xy
    nmu_yx = solver.nmu_yx; nmu_yy = solver.nmu_yy
    qx_buf = solver.qx_buf; qy_buf = solver.qy_buf

    sum_xx = 0.0
    sum_yy = 0.0
    max_q = 0.0
    @inbounds for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
        n_safe = max(Float64(n_arr[ax, ay, ix, iy]), floor_val)
        bx = Float64(Bx_arr[ax, ay, ix, iy]) + (hb0x ? Float64(_b0x[ax, ay, ix, iy]) : 0.0)
        by = Float64(By_arr[ax, ay, ix, iy]) + (hb0y ? Float64(_b0y[ax, ay, ix, iy]) : 0.0)
        bz = Float64(Bz_arr[ax, ay, ix, iy]) + (hb0z ? Float64(_b0z[ax, ay, ix, iy]) : 0.0)
        μ = electron_mobility_tensor(bx, by, bz, alpha_e)

        axx = n_safe * μ[1, 1]
        ayy = n_safe * μ[2, 2]
        nmu_xx[ax, ay, ix, iy] = axx
        nmu_xy[ax, ay, ix, iy] = n_safe * μ[1, 2]
        nmu_yx[ax, ay, ix, iy] = n_safe * μ[2, 1]
        nmu_yy[ax, ay, ix, iy] = ayy
        sum_xx += axx
        sum_yy += ayy

        gp_x = 0.0
        gp_y = 0.0
        if has_grad
            t = (ax, ay, ix, iy)
            dp_dx = Float64(_sbp_at(p_src, t, basis, inv_dx2, per_x, Val(2), Val(1)))
            dp_dy = Float64(_sbp_at(p_src, t, basis, inv_dy2, per_y, Val(2), Val(2)))
            fac = pe_model ? inv(n_safe) : Te_val / n_safe
            gp_x = fac * dp_dx
            gp_y = fac * dp_dy
        end
        f0x = e0x + (uny * bz - unz * by) + gp_x
        f0y = e0y + (unz * bx - unx * bz) + gp_y
        f0z = e0z + (unx * by - uny * bx)
        ue0x = unx - (μ[1, 1] * f0x + μ[1, 2] * f0y + μ[1, 3] * f0z)
        ue0y = uny - (μ[2, 1] * f0x + μ[2, 2] * f0y + μ[2, 3] * f0z)
        qx = n_safe * (Float64(ubx[ax, ay, ix, iy]) - ue0x)
        qy = n_safe * (Float64(uby[ax, ay, ix, iy]) - ue0y)
        qx_buf[ax, ay, ix, iy] = qx
        qy_buf[ax, ay, ix, iy] = qy
        max_q = max(max_q, abs(qx), abs(qy))
    end

    n_nodes = length(nmu_xx)
    solver.bar_coefs[1] = max(sum_xx / n_nodes, 1.0e-30)
    solver.bar_coefs[2] = max(sum_yy / n_nodes, 1.0e-30)

    fill!(ps.B_glob, 0.0)
    D = basis.D
    w = basis.w
    half_dx = 0.5 * ps.dx
    half_dy = 0.5 * ps.dy
    @inbounds for iy in 1:Ny, ix in 1:Nx
        _qn_elem_div_add_2d!(
            ps.B_glob, ps.elem2glob_x, ps.elem2glob_y,
            qx_buf, qy_buf,
            D, w, half_dx, half_dy, ix, iy, ix, iy, Val(P)
        )
    end

    rhs_scale = max(half_dx, half_dy) * max_q
    if maximum(abs, ps.B_glob) <= max(1.0e-30, 1.0e-14 * rhs_scale)
        Ex_arr = fields.Ex; Ey_arr = fields.Ey; Ez_arr = fields.Ez
        @_cpu_batch for i in eachindex(Ex_arr)
            @inbounds begin
                Ex_arr[i] = FTF(e0x)
                Ey_arr[i] = FTF(e0y)
                Ez_arr[i] = FTF(e0z)
            end
        end
        return nothing
    end

    _apply_qn_precond_2d!(solver.b_prec, solver)
    op = _QuasineutralOp2D(solver, basis, length(solver.b_prec))
    gws = solver.gmres_ws
    actual_itmax = itmax > 0 ? itmax : max(1000, 2 * length(solver.b_prec))
    gmres!(gws, op, solver.b_prec; atol = 0.0, rtol = 1.0e-12, itmax = actual_itmax)
    gws.stats.solved || error(
        "Quasineutral 2D GMRES failed to converge in $(gws.stats.niter) iterations " *
            "(status: $(gws.stats.status)); increase qn_itmax/itmax or check density and magnetic field regularity"
    )

    x_sol = gws.x
    Ndof_x = ps.Ndof_x
    elem2glob_x = ps.elem2glob_x
    elem2glob_y = ps.elem2glob_y
    phi_elem = ps.Phi_elem
    @_cpu_batch for iy in 1:Ny
        @inbounds for ix in 1:Nx, ay in 1:P, ax in 1:P
            gx = elem2glob_x[ax, ix]
            gy = elem2glob_y[ay, iy]
            phi_elem[ax, ay, ix, iy] = (gx > 0 && gy > 0) ? x_sol[gx + Ndof_x * (gy - 1)] : 0.0
        end
    end

    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    ex = fields.Ex; ey = fields.Ey; ez = fields.Ez
    @_cpu_batch for iy in 1:Ny
        @inbounds for ix in 1:Nx, ay in 1:P, ax in 1:P
            dpx = 0.0; dpy = 0.0
            @_fma for m in 1:P
                dpx += Float64(D[ax, m]) * phi_elem[m, ay, ix, iy]
                dpy += Float64(D[ay, m]) * phi_elem[ax, m, ix, iy]
            end
            ex[ax, ay, ix, iy] = FTF(e0x - inv_hdx * dpx)
            ey[ax, ay, ix, iy] = FTF(e0y - inv_hdy * dpy)
            ez[ax, ay, ix, iy] = FTF(e0z)
        end
    end
    return nothing
end

"""
    QuasineutralSolver3D

Preallocated C⁰ spectral-element weak solver for the 3D electrostatic quasineutral
current-continuity equation ``\\nabla\\cdot\\mathbf{J} = 0`` with anisotropic collisional
electron mobility ``\\boldsymbol{\\mu}_e(\\mathbf{B}, \\alpha_e)``.
"""
struct QuasineutralSolver3D
    poisson::PoissonSolver3D
    nmu_xx::Array{Float64, 6}
    nmu_xy::Array{Float64, 6}
    nmu_xz::Array{Float64, 6}
    nmu_yx::Array{Float64, 6}
    nmu_yy::Array{Float64, 6}
    nmu_yz::Array{Float64, 6}
    nmu_zx::Array{Float64, 6}
    nmu_zy::Array{Float64, 6}
    nmu_zz::Array{Float64, 6}
    qx_buf::Array{Float64, 6}
    qy_buf::Array{Float64, 6}
    qz_buf::Array{Float64, 6}
    fx_elem::Array{Float64, 6}
    fy_elem::Array{Float64, 6}
    fz_elem::Array{Float64, 6}
    b_prec::Vector{Float64}
    gmres_ws::GmresWorkspace{Float64, Float64, Vector{Float64}}
    bar_coefs::Vector{Float64}
end

function QuasineutralSolver3D(
        Nx::Int,
        Ny::Int,
        Nz::Int,
        Lx::Real,
        Ly::Real,
        Lz::Real,
        basis::GLLBasis{P, FT};
        periodic::NTuple{3, Bool} = (true, true, true),
        krylov_memory::Int = 120
    ) where {P, FT}
    periodic == (true, true, true) || throw(
        ArgumentError("QuasineutralSolver3D requires periodic = (true, true, true); got $periodic")
    )
    ps = PoissonSolver3D(Nx, Ny, Nz, Lx, Ly, Lz, basis; periodic = periodic)
    ndof = ps.Ndof_x * ps.Ndof_y * ps.Ndof_z
    mem = min(ndof, max(krylov_memory, 1))
    return QuasineutralSolver3D(
        ps,
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, Nx, Ny, Nz),
        zeros(Float64, P, P, P, 1, 1, 1),
        zeros(Float64, P, P, P, 1, 1, 1),
        zeros(Float64, P, P, P, 1, 1, 1),
        zeros(Float64, ndof),
        GmresWorkspace(ndof, ndof, Vector{Float64}; memory = mem),
        ones(Float64, 3)
    )
end

struct _QN3DDevCache{PC, A6 <: AbstractArray{Float64, 6}, V1 <: AbstractVector{Float64}, GWS}
    ps_dev::PC
    nmu_xx::A6
    nmu_xy::A6
    nmu_xz::A6
    nmu_yx::A6
    nmu_yy::A6
    nmu_yz::A6
    nmu_zx::A6
    nmu_zy::A6
    nmu_zz::A6
    qx_buf::A6
    qy_buf::A6
    qz_buf::A6
    fx_elem::A6
    fy_elem::A6
    fz_elem::A6
    b_prec::V1
    gmres_ws::GWS
end

function _get_qn3d_dev(solver::QuasineutralSolver3D, ref_arr::AbstractArray)
    dev_key = typeof(similar(ref_arr, Float64, 0))
    return lock(_POISSON_DEV_LOCK) do
        inner = get!(_POISSON_DEV_CACHES, solver.b_prec) do
            Dict{Any, Any}()
        end
        cached = get(inner, dev_key, nothing)
        cached !== nothing && return cached
        ps_dev = _get_poisson3d_dev(solver.poisson, ref_arr)
        ndof = length(solver.b_prec)
        mem = length(solver.gmres_ws.V)
        sz = size(solver.nmu_xx)
        c = _QN3DDevCache(
            ps_dev,
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, sz),
            similar(ref_arr, Float64, ndof),
            GmresWorkspace(ndof, ndof, dev_key; memory = mem),
        )
        inner[dev_key] = c
        return c
    end
end

@kernel function _qn3d_setup_kernel!(
        nmu_xx, nmu_xy, nmu_xz, nmu_yx, nmu_yy, nmu_yz, nmu_zx, nmu_zy, nmu_zz,
        qx_buf, qy_buf, qz_buf,
        @Const(n_arr), @Const(Bx_arr), @Const(By_arr), @Const(Bz_arr),
        @Const(b0x_arr), @Const(b0y_arr), @Const(b0z_arr),
        @Const(p_src), @Const(ubx), @Const(uby), @Const(ubz), basis::GLLBasis{P},
        hb0x::Bool, hb0y::Bool, hb0z::Bool, has_grad::Bool, pe_model::Bool,
        per_x::Bool, per_y::Bool, per_z::Bool,
        inv_dx2::Float64, inv_dy2::Float64, inv_dz2::Float64,
        alpha_e::Float64, floor_val::Float64, Te_val::Float64,
        e0x::Float64, e0y::Float64, e0z::Float64, unx::Float64, uny::Float64, unz::Float64
    ) where {P}
    ax, ay, az, ix, iy, iz = @index(Global, NTuple)
    @inbounds begin
        n_safe = max(Float64(n_arr[ax, ay, az, ix, iy, iz]), floor_val)
        bx = Float64(Bx_arr[ax, ay, az, ix, iy, iz]) + (hb0x ? Float64(b0x_arr[ax, ay, az, ix, iy, iz]) : 0.0)
        by = Float64(By_arr[ax, ay, az, ix, iy, iz]) + (hb0y ? Float64(b0y_arr[ax, ay, az, ix, iy, iz]) : 0.0)
        bz = Float64(Bz_arr[ax, ay, az, ix, iy, iz]) + (hb0z ? Float64(b0z_arr[ax, ay, az, ix, iy, iz]) : 0.0)
        μ = electron_mobility_tensor(bx, by, bz, alpha_e)

        nmu_xx[ax, ay, az, ix, iy, iz] = n_safe * μ[1, 1]
        nmu_xy[ax, ay, az, ix, iy, iz] = n_safe * μ[1, 2]
        nmu_xz[ax, ay, az, ix, iy, iz] = n_safe * μ[1, 3]
        nmu_yx[ax, ay, az, ix, iy, iz] = n_safe * μ[2, 1]
        nmu_yy[ax, ay, az, ix, iy, iz] = n_safe * μ[2, 2]
        nmu_yz[ax, ay, az, ix, iy, iz] = n_safe * μ[2, 3]
        nmu_zx[ax, ay, az, ix, iy, iz] = n_safe * μ[3, 1]
        nmu_zy[ax, ay, az, ix, iy, iz] = n_safe * μ[3, 2]
        nmu_zz[ax, ay, az, ix, iy, iz] = n_safe * μ[3, 3]

        gp_x = 0.0; gp_y = 0.0; gp_z = 0.0
        if has_grad
            t = (ax, ay, az, ix, iy, iz)
            dp_dx = Float64(_sbp_at(p_src, t, basis, inv_dx2, per_x, Val(3), Val(1)))
            dp_dy = Float64(_sbp_at(p_src, t, basis, inv_dy2, per_y, Val(3), Val(2)))
            dp_dz = Float64(_sbp_at(p_src, t, basis, inv_dz2, per_z, Val(3), Val(3)))
            fac = pe_model ? inv(n_safe) : Te_val / n_safe
            gp_x = fac * dp_dx
            gp_y = fac * dp_dy
            gp_z = fac * dp_dz
        end
        f0x = e0x + (uny * bz - unz * by) + gp_x
        f0y = e0y + (unz * bx - unx * bz) + gp_y
        f0z = e0z + (unx * by - uny * bx) + gp_z
        ue0x = unx - (μ[1, 1] * f0x + μ[1, 2] * f0y + μ[1, 3] * f0z)
        ue0y = uny - (μ[2, 1] * f0x + μ[2, 2] * f0y + μ[2, 3] * f0z)
        ue0z = unz - (μ[3, 1] * f0x + μ[3, 2] * f0y + μ[3, 3] * f0z)
        qx_buf[ax, ay, az, ix, iy, iz] = n_safe * (Float64(ubx[ax, ay, az, ix, iy, iz]) - ue0x)
        qy_buf[ax, ay, az, ix, iy, iz] = n_safe * (Float64(uby[ax, ay, az, ix, iy, iz]) - ue0y)
        qz_buf[ax, ay, az, ix, iy, iz] = n_safe * (Float64(ubz[ax, ay, az, ix, iy, iz]) - ue0z)
    end
end

@kernel function _qn3d_flux_kernel!(
        fx_elem, fy_elem, fz_elem, @Const(phi_elem),
        @Const(nmu_xx), @Const(nmu_xy), @Const(nmu_xz),
        @Const(nmu_yx), @Const(nmu_yy), @Const(nmu_yz),
        @Const(nmu_zx), @Const(nmu_zy), @Const(nmu_zz),
        D, inv_hdx::Float64, inv_hdy::Float64, inv_hdz::Float64, ::Val{P}
    ) where {P}
    ax, ay, az, ix, iy, iz = @index(Global, NTuple)
    @inbounds begin
        dpx = 0.0; dpy = 0.0; dpz = 0.0
        @_fma for m in 1:P
            dpx += Float64(_sm_get(D, ax, m)) * phi_elem[m, ay, az, ix, iy, iz]
            dpy += Float64(_sm_get(D, ay, m)) * phi_elem[ax, m, az, ix, iy, iz]
            dpz += Float64(_sm_get(D, az, m)) * phi_elem[ax, ay, m, ix, iy, iz]
        end
        gx = inv_hdx * dpx
        gy = inv_hdy * dpy
        gz = inv_hdz * dpz
        fx_elem[ax, ay, az, ix, iy, iz] =
            nmu_xx[ax, ay, az, ix, iy, iz] * gx +
            nmu_xy[ax, ay, az, ix, iy, iz] * gy +
            nmu_xz[ax, ay, az, ix, iy, iz] * gz
        fy_elem[ax, ay, az, ix, iy, iz] =
            nmu_yx[ax, ay, az, ix, iy, iz] * gx +
            nmu_yy[ax, ay, az, ix, iy, iz] * gy +
            nmu_yz[ax, ay, az, ix, iy, iz] * gz
        fz_elem[ax, ay, az, ix, iy, iz] =
            nmu_zx[ax, ay, az, ix, iy, iz] * gx +
            nmu_zy[ax, ay, az, ix, iy, iz] * gy +
            nmu_zz[ax, ay, az, ix, iy, iz] * gz
    end
end

@kernel function _qn3d_div_add_kernel!(
        B_glob, @Const(e2gx), @Const(e2gy), @Const(e2gz),
        @Const(fx), @Const(fy), @Const(fz),
        D, w, half_dx::Float64, half_dy::Float64, half_dz::Float64, ::Val{P}
    ) where {P}
    m_loc, n_loc, p_loc, ix, iy, iz = @index(Global, NTuple)
    @inbounds begin
        gx_i = e2gx[m_loc, ix]
        gy_i = e2gy[n_loc, iy]
        gz_i = e2gz[p_loc, iz]
        if gx_i > 0 && gy_i > 0 && gz_i > 0
            sx = 0.0; sy = 0.0; sz = 0.0
            @_fma for k in 1:P
                wk = Float64(_sv_get(w, k))
                sx += Float64(_sm_get(D, k, m_loc)) * wk * fx[k, n_loc, p_loc, ix, iy, iz]
                sy += Float64(_sm_get(D, k, n_loc)) * wk * fy[m_loc, k, p_loc, ix, iy, iz]
                sz += Float64(_sm_get(D, k, p_loc)) * wk * fz[m_loc, n_loc, k, ix, iy, iz]
            end
            wm = Float64(_sv_get(w, m_loc))
            wn = Float64(_sv_get(w, n_loc))
            wp = Float64(_sv_get(w, p_loc))
            val = (half_dy * half_dz) * wn * wp * sx +
                (half_dx * half_dz) * wm * wp * sy +
                (half_dx * half_dy) * wm * wn * sz
            Atomix.@atomic B_glob[gx_i, gy_i, gz_i] += val
        end
    end
end

function _apply_qn_precond_3d_dev!(
        dst::AbstractVector{Float64}, ps_dev::_Poisson3DDevCache,
        ps::PoissonSolver3D, bar_x::Float64, bar_y::Float64, bar_z::Float64
    )
    be = get_backend(dst)
    mul!(ps_dev.work1_2d, ps_dev.Vx', ps_dev.b_glob_2d)
    permutedims!(ps_dev.perm_yxz, ps_dev.work1, (2, 1, 3))
    mul!(ps_dev.work2_2d, ps_dev.Vy', ps_dev.perm_yxz_2d)
    permutedims!(ps_dev.perm_zxy, ps_dev.work2, (3, 2, 1))
    mul!(ps_dev.work3_2d, ps_dev.Vz', ps_dev.perm_zxy_2d)
    permutedims!(ps_dev.B_tilde, ps_dev.work3, (2, 3, 1))

    _spectral_div_3d_kernel!(be)(
        ps_dev.Phi_tilde, ps_dev.B_tilde, ps_dev.Lambda_x, ps_dev.Lambda_y, ps_dev.Lambda_z,
        bar_x, bar_y, bar_z, true; ndrange = (ps.Ndof_x, ps.Ndof_y, ps.Ndof_z)
    )
    _sync_cpu_ka!(be)

    mul!(ps_dev.work1_2d, ps_dev.Vx, ps_dev.phi_tilde_2d)
    permutedims!(ps_dev.perm_yxz, ps_dev.work1, (2, 1, 3))
    mul!(ps_dev.work2_2d, ps_dev.Vy, ps_dev.perm_yxz_2d)
    permutedims!(ps_dev.perm_zxy, ps_dev.work2, (3, 2, 1))
    mul!(ps_dev.work3_2d, ps_dev.Vz, ps_dev.perm_zxy_2d)
    permutedims!(ps_dev.Phi_glob, ps_dev.work3, (2, 3, 1))
    copyto!(dst, 1, ps_dev.Phi_glob, 1, length(dst))
    return nothing
end

struct _QuasineutralOp3DDev{P, B <: GLLBasis{P}, PS <: PoissonSolver3D, PC <: _Poisson3DDevCache, QC <: _QN3DDevCache}
    ps::PS
    ps_dev::PC
    qn_dev::QC
    basis::B
    n::Int
    bar_x::Float64
    bar_y::Float64
    bar_z::Float64
end
Base.size(op::_QuasineutralOp3DDev) = (op.n, op.n)
Base.size(op::_QuasineutralOp3DDev, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::Type{<:_QuasineutralOp3DDev}) = Float64
Base.eltype(::_QuasineutralOp3DDev) = Float64

function LinearAlgebra.mul!(
        y::AbstractVector{Float64}, op::_QuasineutralOp3DDev{P}, x::AbstractVector{Float64}
    ) where {P}
    ps = op.ps
    ps_dev = op.ps_dev
    qn_dev = op.qn_dev
    be = get_backend(y)
    Nx, Ny, Nz = ps.Nx, ps.Ny, ps.Nz
    Ndof_x, Ndof_y, Ndof_z = ps.Ndof_x, ps.Ndof_y, ps.Ndof_z

    x_3d = reshape(x, Ndof_x, Ndof_y, Ndof_z)
    _scatter_3d_kernel!(be)(
        ps_dev.Phi_elem, x_3d, ps_dev.elem2glob_x, ps_dev.elem2glob_y, ps_dev.elem2glob_z;
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)

    half_dx = 0.5 * ps.dx
    half_dy = 0.5 * ps.dy
    half_dz = 0.5 * ps.dz
    _qn3d_flux_kernel!(be)(
        qn_dev.fx_elem, qn_dev.fy_elem, qn_dev.fz_elem, ps_dev.Phi_elem,
        qn_dev.nmu_xx, qn_dev.nmu_xy, qn_dev.nmu_xz,
        qn_dev.nmu_yx, qn_dev.nmu_yy, qn_dev.nmu_yz,
        qn_dev.nmu_zx, qn_dev.nmu_zy, qn_dev.nmu_zz,
        op.basis.D, 1.0 / half_dx, 1.0 / half_dy, 1.0 / half_dz, Val(P);
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)

    fill!(ps_dev.B_glob, 0.0)
    _qn3d_div_add_kernel!(be)(
        ps_dev.B_glob, ps_dev.elem2glob_x, ps_dev.elem2glob_y, ps_dev.elem2glob_z,
        qn_dev.fx_elem, qn_dev.fy_elem, qn_dev.fz_elem,
        op.basis.D, op.basis.w, half_dx, half_dy, half_dz, Val(P);
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)

    _apply_qn_precond_3d_dev!(y, ps_dev, ps, op.bar_x, op.bar_y, op.bar_z)

    if ps.periodic[1] && ps.periodic[2] && ps.periodic[3]
        mean_x = Float64(dot(ps_dev.M_diag_all, x)) / (ps.Lx * ps.Ly * ps.Lz)
        y .+= mean_x
    end
    return y
end

function QuasineutralSolver3D(
        fields::HybridFields3D,
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P, FT};
        periodic::NTuple{3, Bool} = (true, true, true),
        krylov_memory::Int = 120
    ) where {P, FT}
    Nx, Ny, Nz = size(fields.n, 4), size(fields.n, 5), size(fields.n, 6)
    return QuasineutralSolver3D(
        Nx, Ny, Nz, Nx * grid.dx, Ny * grid.dy, Nz * grid.dz, basis;
        periodic = periodic, krylov_memory = krylov_memory
    )
end

function _apply_qn_precond_3d!(dst::Vector{Float64}, solver::QuasineutralSolver3D)
    ps = solver.poisson
    mul!(ps.work1_2d, ps.Vx', ps.b_glob_2d)
    permutedims!(ps.perm_yxz, ps.work1, (2, 1, 3))
    mul!(ps.work2_2d, ps.Vy', ps.perm_yxz_2d)
    permutedims!(ps.perm_zxy, ps.work2, (3, 2, 1))
    mul!(ps.work3_2d, ps.Vz', ps.perm_zxy_2d)
    permutedims!(ps.B_tilde, ps.work3, (2, 3, 1))

    bar_x = solver.bar_coefs[1]
    bar_y = solver.bar_coefs[2]
    bar_z = solver.bar_coefs[3]
    lam_x = ps.Lambda_x
    lam_y = ps.Lambda_y
    lam_z = ps.Lambda_z

    nx, ny, nz = ps.Ndof_x, ps.Ndof_y, ps.Ndof_z
    b_tilde = ps.B_tilde
    phi_tilde = ps.Phi_tilde
    @_cpu_batch for k in 1:nz
        lz = k == 1 ? 0.0 : max(lam_z[k], 0.0)
        @inbounds for j in 1:ny
            ly = j == 1 ? 0.0 : max(lam_y[j], 0.0)
            for i in 1:nx
                lx = i == 1 ? 0.0 : max(lam_x[i], 0.0)
                lam = bar_x * lx + bar_y * ly + bar_z * lz
                phi_tilde[i, j, k] = (i == 1 && j == 1 && k == 1) || lam <= 0.0 ? 0.0 : b_tilde[i, j, k] / lam
            end
        end
    end

    mul!(ps.work1_2d, ps.Vx, ps.phi_tilde_2d)
    permutedims!(ps.perm_yxz, ps.work1, (2, 1, 3))
    mul!(ps.work2_2d, ps.Vy, ps.perm_yxz_2d)
    permutedims!(ps.perm_zxy, ps.work2, (3, 2, 1))
    mul!(ps.work3_2d, ps.Vz, ps.perm_zxy_2d)
    permutedims!(ps.Phi_glob, ps.work3, (2, 3, 1))
    copyto!(dst, ps.Phi_glob)
    return nothing
end

@inline function _qn_elem_div_add_3d!(
        B_glob::Array{Float64, 3},
        elem2glob_x::Matrix{Int},
        elem2glob_y::Matrix{Int},
        elem2glob_z::Matrix{Int},
        fx::Array{Float64, 6},
        fy::Array{Float64, 6},
        fz::Array{Float64, 6},
        D,
        w,
        half_dx::Float64,
        half_dy::Float64,
        half_dz::Float64,
        ix::Int,
        iy::Int,
        iz::Int,
        ix_f::Int,
        iy_f::Int,
        iz_f::Int,
        ::Val{P}
    ) where {P}
    dyz = half_dy * half_dz
    dxz = half_dx * half_dz
    dxy = half_dx * half_dy
    @inbounds for p_loc in 1:P, n_loc in 1:P, m_loc in 1:P
        gx_i = elem2glob_x[m_loc, ix]
        gy_i = elem2glob_y[n_loc, iy]
        gz_i = elem2glob_z[p_loc, iz]
        (gx_i > 0 && gy_i > 0 && gz_i > 0) || continue
        sx = 0.0; sy = 0.0; sz = 0.0
        @_fma for k in 1:P
            sx += Float64(D[k, m_loc]) * Float64(w[k]) * fx[k, n_loc, p_loc, ix_f, iy_f, iz_f]
            sy += Float64(D[k, n_loc]) * Float64(w[k]) * fy[m_loc, k, p_loc, ix_f, iy_f, iz_f]
            sz += Float64(D[k, p_loc]) * Float64(w[k]) * fz[m_loc, n_loc, k, ix_f, iy_f, iz_f]
        end
        B_glob[gx_i, gy_i, gz_i] +=
            dyz * Float64(w[n_loc]) * Float64(w[p_loc]) * sx +
            dxz * Float64(w[m_loc]) * Float64(w[p_loc]) * sy +
            dxy * Float64(w[m_loc]) * Float64(w[n_loc]) * sz
    end
    return nothing
end

struct _QuasineutralOp3D{P, B <: GLLBasis{P}}
    solver::QuasineutralSolver3D
    basis::B
    n::Int
end
Base.size(op::_QuasineutralOp3D) = (op.n, op.n)
Base.size(op::_QuasineutralOp3D, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::Type{<:_QuasineutralOp3D}) = Float64
Base.eltype(::_QuasineutralOp3D) = Float64

function LinearAlgebra.mul!(
        y::Vector{Float64}, op::_QuasineutralOp3D{P}, x::Vector{Float64}
    ) where {P}
    solver = op.solver
    ps = solver.poisson
    Nx, Ny, Nz = ps.Nx, ps.Ny, ps.Nz
    Ndof_x, Ndof_y, Ndof_z = ps.Ndof_x, ps.Ndof_y, ps.Ndof_z
    elem2glob_x = ps.elem2glob_x
    elem2glob_y = ps.elem2glob_y
    elem2glob_z = ps.elem2glob_z
    phi_elem = ps.Phi_elem

    @_cpu_batch for iz in 1:Nz
        @inbounds for iy in 1:Ny, ix in 1:Nx, az in 1:P, ay in 1:P, ax in 1:P
            gx = elem2glob_x[ax, ix]
            gy = elem2glob_y[ay, iy]
            gz = elem2glob_z[az, iz]
            phi_elem[ax, ay, az, ix, iy, iz] = (gx > 0 && gy > 0 && gz > 0) ?
                x[gx + Ndof_x * ((gy - 1) + Ndof_y * (gz - 1))] : 0.0
        end
    end

    fill!(ps.B_glob, 0.0)
    D = op.basis.D
    w = op.basis.w
    half_dx = 0.5 * ps.dx
    half_dy = 0.5 * ps.dy
    half_dz = 0.5 * ps.dz
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    inv_hdz = 1.0 / half_dz
    fx_elem = solver.fx_elem
    fy_elem = solver.fy_elem
    fz_elem = solver.fz_elem
    nmu_xx = solver.nmu_xx; nmu_xy = solver.nmu_xy; nmu_xz = solver.nmu_xz
    nmu_yx = solver.nmu_yx; nmu_yy = solver.nmu_yy; nmu_yz = solver.nmu_yz
    nmu_zx = solver.nmu_zx; nmu_zy = solver.nmu_zy; nmu_zz = solver.nmu_zz

    @inbounds for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            dpx = 0.0; dpy = 0.0; dpz = 0.0
            @_fma for m in 1:P
                dpx += Float64(D[ax, m]) * phi_elem[m, ay, az, ix, iy, iz]
                dpy += Float64(D[ay, m]) * phi_elem[ax, m, az, ix, iy, iz]
                dpz += Float64(D[az, m]) * phi_elem[ax, ay, m, ix, iy, iz]
            end
            gx = inv_hdx * dpx
            gy = inv_hdy * dpy
            gz = inv_hdz * dpz
            fx_elem[ax, ay, az, 1, 1, 1] =
                nmu_xx[ax, ay, az, ix, iy, iz] * gx +
                nmu_xy[ax, ay, az, ix, iy, iz] * gy +
                nmu_xz[ax, ay, az, ix, iy, iz] * gz
            fy_elem[ax, ay, az, 1, 1, 1] =
                nmu_yx[ax, ay, az, ix, iy, iz] * gx +
                nmu_yy[ax, ay, az, ix, iy, iz] * gy +
                nmu_yz[ax, ay, az, ix, iy, iz] * gz
            fz_elem[ax, ay, az, 1, 1, 1] =
                nmu_zx[ax, ay, az, ix, iy, iz] * gx +
                nmu_zy[ax, ay, az, ix, iy, iz] * gy +
                nmu_zz[ax, ay, az, ix, iy, iz] * gz
        end
        _qn_elem_div_add_3d!(
            ps.B_glob, elem2glob_x, elem2glob_y, elem2glob_z,
            fx_elem, fy_elem, fz_elem, D, w, half_dx, half_dy, half_dz,
            ix, iy, iz, 1, 1, 1, Val(P)
        )
    end

    _apply_qn_precond_3d!(y, solver)

    if ps.periodic[1] && ps.periodic[2] && ps.periodic[3]
        mx = ps.M_diag_x; my = ps.M_diag_y; mz = ps.M_diag_z
        acc = 0.0
        @inbounds for k in 1:Ndof_z
            mzk = mz[k]
            k_off = Ndof_x * Ndof_y * (k - 1)
            for j in 1:Ndof_y
                myz = my[j] * mzk
                col_off = k_off + Ndof_x * (j - 1)
                for i in 1:Ndof_x
                    acc += mx[i] * myz * x[col_off + i]
                end
            end
        end
        mean_x = acc / (ps.Lx * ps.Ly * ps.Lz)
        @inbounds for idx in eachindex(y)
            y[idx] += mean_x
        end
    end
    return y
end

function _solve_quasineutral_3d_dev_cached!(
        qn_dev::_QN3DDevCache, fields::HybridFields3D{FTF}, ps::PoissonSolver3D, basis::GLLBasis{P},
        _b0x, _b0y, _b0z, p_src, ubx, uby, ubz,
        hb0x::Bool, hb0y::Bool, hb0z::Bool, has_grad::Bool, pe_model::Bool,
        per_x::Bool, per_y::Bool, per_z::Bool,
        inv_dx2::Float64, inv_dy2::Float64, inv_dz2::Float64, alpha_e::Float64, floor_val::Float64, Te_val::Float64,
        e0x::Float64, e0y::Float64, e0z::Float64, unx::Float64, uny::Float64, unz::Float64,
        itmax::Int, Nx::Int, Ny::Int, Nz::Int
    ) where {FTF, P}
    be = get_backend(fields.Ex)
    ps_dev = qn_dev.ps_dev
    _qn3d_setup_kernel!(be)(
        qn_dev.nmu_xx, qn_dev.nmu_xy, qn_dev.nmu_xz,
        qn_dev.nmu_yx, qn_dev.nmu_yy, qn_dev.nmu_yz,
        qn_dev.nmu_zx, qn_dev.nmu_zy, qn_dev.nmu_zz,
        qn_dev.qx_buf, qn_dev.qy_buf, qn_dev.qz_buf,
        fields.n, fields.Bx, fields.By, fields.Bz,
        _b0x, _b0y, _b0z, p_src, ubx, uby, ubz, basis,
        hb0x, hb0y, hb0z, has_grad, pe_model, per_x, per_y, per_z,
        inv_dx2, inv_dy2, inv_dz2, alpha_e, floor_val, Te_val,
        e0x, e0y, e0z, unx, uny, unz;
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)

    n_nodes = length(qn_dev.nmu_xx)
    bar_x = max(Float64(sum(qn_dev.nmu_xx)) / n_nodes, 1.0e-30)
    bar_y = max(Float64(sum(qn_dev.nmu_yy)) / n_nodes, 1.0e-30)
    bar_z = max(Float64(sum(qn_dev.nmu_zz)) / n_nodes, 1.0e-30)
    max_q = max(
        Float64(maximum(abs, qn_dev.qx_buf)),
        Float64(maximum(abs, qn_dev.qy_buf)),
        Float64(maximum(abs, qn_dev.qz_buf))
    )

    fill!(ps_dev.B_glob, 0.0)
    half_dx = 0.5 * ps.dx
    half_dy = 0.5 * ps.dy
    half_dz = 0.5 * ps.dz
    _qn3d_div_add_kernel!(be)(
        ps_dev.B_glob, ps_dev.elem2glob_x, ps_dev.elem2glob_y, ps_dev.elem2glob_z,
        qn_dev.qx_buf, qn_dev.qy_buf, qn_dev.qz_buf, basis.D, basis.w,
        half_dx, half_dy, half_dz, Val(P);
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)

    rhs_scale = max(half_dx * half_dy, half_dx * half_dz, half_dy * half_dz) * max_q
    if Float64(maximum(abs, ps_dev.B_glob)) <= max(1.0e-30, 1.0e-14 * rhs_scale)
        fill!(fields.Ex, FTF(e0x))
        fill!(fields.Ey, FTF(e0y))
        fill!(fields.Ez, FTF(e0z))
        return nothing
    end

    _apply_qn_precond_3d_dev!(qn_dev.b_prec, ps_dev, ps, bar_x, bar_y, bar_z)
    op_dev = _QuasineutralOp3DDev(ps, ps_dev, qn_dev, basis, length(qn_dev.b_prec), bar_x, bar_y, bar_z)
    gws_dev = qn_dev.gmres_ws
    actual_itmax = itmax > 0 ? itmax : max(1000, 2 * length(qn_dev.b_prec))
    gmres!(gws_dev, op_dev, qn_dev.b_prec; atol = 0.0, rtol = 1.0e-12, itmax = actual_itmax)
    gws_dev.stats.solved || error(
        "Quasineutral 3D GMRES failed to converge in $(gws_dev.stats.niter) iterations " *
            "(status: $(gws_dev.stats.status)); increase qn_itmax/itmax or check density and magnetic field regularity"
    )

    x_3d = reshape(gws_dev.x, ps.Ndof_x, ps.Ndof_y, ps.Ndof_z)
    _scatter_3d_kernel!(be)(
        ps_dev.Phi_elem, x_3d, ps_dev.elem2glob_x, ps_dev.elem2glob_y, ps_dev.elem2glob_z;
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)

    _grad_3d_kernel!(be)(
        fields.Ex, fields.Ey, fields.Ez, ps_dev.Phi_elem, basis.D,
        1.0 / half_dx, 1.0 / half_dy, 1.0 / half_dz, e0x, e0y, e0z, Val(P);
        ndrange = (P, P, P, Nx, Ny, Nz)
    )
    _sync_cpu_ka!(be)
    return nothing
end

function _solve_quasineutral_3d_dev!(
        fields::HybridFields3D, solver::QuasineutralSolver3D, ps::PoissonSolver3D, basis::GLLBasis,
        _b0x, _b0y, _b0z, p_src, ubx, uby, ubz,
        hb0x::Bool, hb0y::Bool, hb0z::Bool, has_grad::Bool, pe_model::Bool,
        per_x::Bool, per_y::Bool, per_z::Bool,
        inv_dx2::Float64, inv_dy2::Float64, inv_dz2::Float64, alpha_e::Float64, floor_val::Float64, Te_val::Float64,
        e0x::Float64, e0y::Float64, e0z::Float64, unx::Float64, uny::Float64, unz::Float64,
        itmax::Int, Nx::Int, Ny::Int, Nz::Int
    )
    qn_dev = _get_qn3d_dev(solver, fields.Ex)
    return _solve_quasineutral_3d_dev_cached!(
        qn_dev, fields, ps, basis, _b0x, _b0y, _b0z, p_src, ubx, uby, ubz,
        hb0x, hb0y, hb0z, has_grad, pe_model, per_x, per_y, per_z,
        inv_dx2, inv_dy2, inv_dz2, alpha_e, floor_val, Te_val,
        e0x, e0y, e0z, unx, uny, unz, itmax, Nx, Ny, Nz
    )
end

"""
    solve_quasineutral_3d!(fields, solver, basis, grid; Te=0.0, gamma_e=5/3,
                           electron_model=:isothermal, electron_mass=0.0, nu_en=0.0,
                           E0=(0,0,0), un=(0,0,0), n_floor=1e-4,
                           B0x=nothing, B0y=nothing, B0z=nothing, u_bulk=nothing, itmax=0)

Solve the 3D electrostatic quasineutral current-continuity equation
``\\nabla\\cdot\\mathbf{J} = 0`` with ``\\mathbf{E} = \\mathbf{E}_0 - \\nabla\\phi`` and
collisional electron mobility tensor ``\\boldsymbol{\\mu}_e(\\mathbf{B}, \\alpha_e)``
(``\\alpha_e = m_e \\nu_{en}``), updating `fields.Ex`, `fields.Ey`, `fields.Ez`.
Passing `itmax = 0` uses `max(1000, 2 * ndof)` full GMRES iterations
(`krylov_memory` sets the initial subspace capacity on `solver`). Negative `itmax` throws `ArgumentError`.
"""
function solve_quasineutral_3d!(
        fields::HybridFields3D{FTF},
        solver::QuasineutralSolver3D,
        basis::GLLBasis{P},
        grid::PhaseGrid3D3V;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        n_floor::Real = 1.0e-4,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        u_bulk = nothing,
        itmax::Int = 0
    ) where {FTF, P}
    electron_model in (:isothermal, :adiabatic, :pe) || throw(
        ArgumentError(
            "solve_quasineutral_3d! supports electron_model in (:isothermal, :adiabatic, :pe); got :$electron_model"
        )
    )
    (isfinite(nu_en) && nu_en > 0.0 && isfinite(electron_mass) && electron_mass > 0.0) || throw(
        ArgumentError(
            "solve_quasineutral_3d! requires finite nu_en > 0 and electron_mass > 0 (got nu_en=$nu_en, electron_mass=$electron_mass)"
        )
    )
    all(isfinite, E0) || throw(ArgumentError("E0 must be finite (got $E0)"))
    all(isfinite, un) || throw(ArgumentError("un must be finite (got $un)"))
    itmax >= 0 || throw(ArgumentError("solve_quasineutral_3d! requires itmax >= 0 (got $itmax)"))

    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]
    uby = u_bulk === nothing ? fields.uy : u_bulk[2]
    ubz = u_bulk === nothing ? fields.uz : u_bulk[3]

    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
    end
    pe_model = electron_model === :pe || electron_model === :adiabatic
    has_grad = pe_model || Te > 0.0
    p_src = pe_model ? fields.Pe : fields.n

    ps = solver.poisson
    Nx, Ny, Nz = ps.Nx, ps.Ny, ps.Nz
    per_x, per_y, per_z = ps.periodic
    inv_dx2 = 2.0 * Float64(grid.dx_inv)
    inv_dy2 = 2.0 * Float64(grid.dy_inv)
    inv_dz2 = 2.0 * Float64(grid.dz_inv)
    alpha_e = Float64(electron_mass) * Float64(nu_en)
    floor_val = Float64(n_floor)
    Te_val = Float64(Te)
    e0x = Float64(E0[1]); e0y = Float64(E0[2]); e0z = Float64(E0[3])
    unx = Float64(un[1]); uny = Float64(un[2]); unz = Float64(un[3])

    hb0x = B0x !== nothing; hb0y = B0y !== nothing; hb0z = B0z !== nothing
    _b0x = hb0x ? B0x : fields.n
    _b0y = hb0y ? B0y : fields.n
    _b0z = hb0z ? B0z : fields.n

    if !_use_native_cpu(fields.Ex, fields.n, ubx, uby, ubz)
        return _dispatch_device_or_ka_cpu(
            _solve_quasineutral_3d_dev!, (fields.Ex, fields.n, ubx, uby, ubz),
            fields, solver, ps, basis, _b0x, _b0y, _b0z, p_src, ubx, uby, ubz,
            hb0x, hb0y, hb0z, has_grad, pe_model, per_x, per_y, per_z,
            inv_dx2, inv_dy2, inv_dz2, alpha_e, floor_val, Te_val,
            e0x, e0y, e0z, unx, uny, unz, itmax, Nx, Ny, Nz
        )
    end

    n_arr = fields.n
    Bx_arr = fields.Bx; By_arr = fields.By; Bz_arr = fields.Bz
    nmu_xx = solver.nmu_xx; nmu_xy = solver.nmu_xy; nmu_xz = solver.nmu_xz
    nmu_yx = solver.nmu_yx; nmu_yy = solver.nmu_yy; nmu_yz = solver.nmu_yz
    nmu_zx = solver.nmu_zx; nmu_zy = solver.nmu_zy; nmu_zz = solver.nmu_zz
    qx_buf = solver.qx_buf; qy_buf = solver.qy_buf; qz_buf = solver.qz_buf

    sum_xx = 0.0; sum_yy = 0.0; sum_zz = 0.0
    max_q = 0.0
    @inbounds for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:P, ay in 1:P, ax in 1:P
        n_safe = max(Float64(n_arr[ax, ay, az, ix, iy, iz]), floor_val)
        bx = Float64(Bx_arr[ax, ay, az, ix, iy, iz]) + (hb0x ? Float64(_b0x[ax, ay, az, ix, iy, iz]) : 0.0)
        by = Float64(By_arr[ax, ay, az, ix, iy, iz]) + (hb0y ? Float64(_b0y[ax, ay, az, ix, iy, iz]) : 0.0)
        bz = Float64(Bz_arr[ax, ay, az, ix, iy, iz]) + (hb0z ? Float64(_b0z[ax, ay, az, ix, iy, iz]) : 0.0)
        μ = electron_mobility_tensor(bx, by, bz, alpha_e)

        axx = n_safe * μ[1, 1]
        ayy = n_safe * μ[2, 2]
        azz = n_safe * μ[3, 3]
        nmu_xx[ax, ay, az, ix, iy, iz] = axx
        nmu_xy[ax, ay, az, ix, iy, iz] = n_safe * μ[1, 2]
        nmu_xz[ax, ay, az, ix, iy, iz] = n_safe * μ[1, 3]
        nmu_yx[ax, ay, az, ix, iy, iz] = n_safe * μ[2, 1]
        nmu_yy[ax, ay, az, ix, iy, iz] = ayy
        nmu_yz[ax, ay, az, ix, iy, iz] = n_safe * μ[2, 3]
        nmu_zx[ax, ay, az, ix, iy, iz] = n_safe * μ[3, 1]
        nmu_zy[ax, ay, az, ix, iy, iz] = n_safe * μ[3, 2]
        nmu_zz[ax, ay, az, ix, iy, iz] = azz
        sum_xx += axx; sum_yy += ayy; sum_zz += azz

        gp_x = 0.0; gp_y = 0.0; gp_z = 0.0
        if has_grad
            t = (ax, ay, az, ix, iy, iz)
            dp_dx = Float64(_sbp_at(p_src, t, basis, inv_dx2, per_x, Val(3), Val(1)))
            dp_dy = Float64(_sbp_at(p_src, t, basis, inv_dy2, per_y, Val(3), Val(2)))
            dp_dz = Float64(_sbp_at(p_src, t, basis, inv_dz2, per_z, Val(3), Val(3)))
            fac = pe_model ? inv(n_safe) : Te_val / n_safe
            gp_x = fac * dp_dx
            gp_y = fac * dp_dy
            gp_z = fac * dp_dz
        end
        f0x = e0x + (uny * bz - unz * by) + gp_x
        f0y = e0y + (unz * bx - unx * bz) + gp_y
        f0z = e0z + (unx * by - uny * bx) + gp_z
        ue0x = unx - (μ[1, 1] * f0x + μ[1, 2] * f0y + μ[1, 3] * f0z)
        ue0y = uny - (μ[2, 1] * f0x + μ[2, 2] * f0y + μ[2, 3] * f0z)
        ue0z = unz - (μ[3, 1] * f0x + μ[3, 2] * f0y + μ[3, 3] * f0z)
        qx = n_safe * (Float64(ubx[ax, ay, az, ix, iy, iz]) - ue0x)
        qy = n_safe * (Float64(uby[ax, ay, az, ix, iy, iz]) - ue0y)
        qz = n_safe * (Float64(ubz[ax, ay, az, ix, iy, iz]) - ue0z)
        qx_buf[ax, ay, az, ix, iy, iz] = qx
        qy_buf[ax, ay, az, ix, iy, iz] = qy
        qz_buf[ax, ay, az, ix, iy, iz] = qz
        max_q = max(max_q, abs(qx), abs(qy), abs(qz))
    end

    n_nodes = length(nmu_xx)
    solver.bar_coefs[1] = max(sum_xx / n_nodes, 1.0e-30)
    solver.bar_coefs[2] = max(sum_yy / n_nodes, 1.0e-30)
    solver.bar_coefs[3] = max(sum_zz / n_nodes, 1.0e-30)

    fill!(ps.B_glob, 0.0)
    D = basis.D
    w = basis.w
    half_dx = 0.5 * ps.dx
    half_dy = 0.5 * ps.dy
    half_dz = 0.5 * ps.dz
    @inbounds for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        _qn_elem_div_add_3d!(
            ps.B_glob, ps.elem2glob_x, ps.elem2glob_y, ps.elem2glob_z,
            qx_buf, qy_buf, qz_buf,
            D, w, half_dx, half_dy, half_dz, ix, iy, iz, ix, iy, iz, Val(P)
        )
    end

    rhs_scale = max(half_dx * half_dy, half_dx * half_dz, half_dy * half_dz) * max_q
    if maximum(abs, ps.B_glob) <= max(1.0e-30, 1.0e-14 * rhs_scale)
        Ex_arr = fields.Ex; Ey_arr = fields.Ey; Ez_arr = fields.Ez
        @_cpu_batch for i in eachindex(Ex_arr)
            @inbounds begin
                Ex_arr[i] = FTF(e0x)
                Ey_arr[i] = FTF(e0y)
                Ez_arr[i] = FTF(e0z)
            end
        end
        return nothing
    end

    _apply_qn_precond_3d!(solver.b_prec, solver)
    op = _QuasineutralOp3D(solver, basis, length(solver.b_prec))
    gws = solver.gmres_ws
    actual_itmax = itmax > 0 ? itmax : max(1000, 2 * length(solver.b_prec))
    gmres!(gws, op, solver.b_prec; atol = 0.0, rtol = 1.0e-12, itmax = actual_itmax)
    gws.stats.solved || error(
        "Quasineutral 3D GMRES failed to converge in $(gws.stats.niter) iterations " *
            "(status: $(gws.stats.status)); increase qn_itmax/itmax or check density and magnetic field regularity"
    )

    x_sol = gws.x
    Ndof_x = ps.Ndof_x; Ndof_y = ps.Ndof_y
    elem2glob_x = ps.elem2glob_x; elem2glob_y = ps.elem2glob_y; elem2glob_z = ps.elem2glob_z
    phi_elem = ps.Phi_elem
    @_cpu_batch for iz in 1:Nz
        @inbounds for iy in 1:Ny, ix in 1:Nx, az in 1:P, ay in 1:P, ax in 1:P
            gx = elem2glob_x[ax, ix]
            gy = elem2glob_y[ay, iy]
            gz = elem2glob_z[az, iz]
            phi_elem[ax, ay, az, ix, iy, iz] = (gx > 0 && gy > 0 && gz > 0) ?
                x_sol[gx + Ndof_x * ((gy - 1) + Ndof_y * (gz - 1))] : 0.0
        end
    end

    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    inv_hdz = 1.0 / half_dz
    ex = fields.Ex; ey = fields.Ey; ez = fields.Ez
    @_cpu_batch for iz in 1:Nz
        @inbounds for iy in 1:Ny, ix in 1:Nx, az in 1:P, ay in 1:P, ax in 1:P
            dpx = 0.0; dpy = 0.0; dpz = 0.0
            @_fma for m in 1:P
                dpx += Float64(D[ax, m]) * phi_elem[m, ay, az, ix, iy, iz]
                dpy += Float64(D[ay, m]) * phi_elem[ax, m, az, ix, iy, iz]
                dpz += Float64(D[az, m]) * phi_elem[ax, ay, m, ix, iy, iz]
            end
            ex[ax, ay, az, ix, iy, iz] = FTF(e0x - inv_hdx * dpx)
            ey[ax, ay, az, ix, iy, iz] = FTF(e0y - inv_hdy * dpy)
            ez[ax, ay, az, ix, iy, iz] = FTF(e0z - inv_hdz * dpz)
        end
    end
    return nothing
end

end # module PoissonSolvers

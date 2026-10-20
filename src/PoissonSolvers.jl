module PoissonSolvers

using LinearAlgebra
using StaticArrays
using KernelAbstractions
using TimerOutputs

using ..BasisGLL: GLLBasis, GLLBasis4
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..Grids: BlockManager
using ..KernelsMoments2D: compute_moments_2d!
using ..KernelsMoments3D: compute_moments_3d!
using ..KernelsVlasov2D: vlasov_dg_stage_update_2d!
using ..KernelsVlasov3D: vlasov_dg_stage_update_3d!
using ..KernelsLimiter: zhang_shu_limiter_2d!, zhang_shu_limiter_3d!

export PoissonSolver2D,
    PoissonSolver3D,
    solve_poisson_2d!,
    solve_poisson_3d!,
    ssp_rk2_lowstorage_poisson_step_2d!,
    ssp_rk2_lowstorage_poisson_step_3d!

macro optional_timeit(to, label, expr)
    return quote
        if $(esc(to)) !== nothing
            TimerOutputs.@timeit $(esc(to)) $(esc(label)) $(esc(expr))
        else
            $(esc(expr))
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

"""
    solve_poisson_2d!(fields::HybridFields2D, solver::PoissonSolver2D, basis::GLLBasis4, grid::PhaseGrid2D3V; q=-1.0, n0=1.0)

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
    for j in 1:solver.Ndof_y, i in 1:solver.Ndof_x
        lam = solver.Lambda_x[i] + solver.Lambda_y[j]
        if lam > 1.0e-10
            solver.Phi_tilde[i, j] = solver.B_tilde[i, j] / lam
        else
            solver.Phi_tilde[i, j] = 0.0
        end
    end

    # 5. Spectral mode backward transform: Phi_glob = Vx * Phi_tilde * Vy'
    mul!(solver.tmp, solver.Vx, solver.Phi_tilde)
    mul!(solver.Phi_glob, solver.tmp, solver.Vy')

    # 6. Scatter to element potential array
    fill!(solver.Phi_elem, 0.0)
    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:P, ax in 1:P
            gx = solver.elem2glob_x[ax, ix]
            gy = solver.elem2glob_y[ay, iy]
            if gx > 0 && gy > 0
                solver.Phi_elem[ax, ay, ix, iy] = solver.Phi_glob[gx, gy]
            end
        end
    end

    # 7. Exact SBP differentiation: E = -∇Φ
    D = basis.D
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy

    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:P, ax in 1:P
            dPhi_dx = inv_hdx * sum(D[ax, m] * solver.Phi_elem[m, ay, ix, iy] for m in 1:P)
            dPhi_dy = inv_hdy * sum(D[ay, m] * solver.Phi_elem[ax, m, ix, iy] for m in 1:P)
            fields.Ex[ax, ay, ix, iy] = FTF(-dPhi_dx)
            fields.Ey[ax, ay, ix, iy] = FTF(-dPhi_dy)
            fields.Ez[ax, ay, ix, iy] = zero(FTF)
        end
    end

    return nothing
end

"""
    solve_poisson_2d!(Ex, Ey, Phi, rho, solver::PoissonSolver2D, basis::GLLBasis4, dx::Real, dy::Real; subtract_mean::Bool=true)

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
    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:P, ax in 1:P
            gx = solver.elem2glob_x[ax, ix]
            gy = solver.elem2glob_y[ay, iy]
            if gx > 0 && gy > 0
                Phi[ax, ay, ix, iy] = FT(solver.Phi_glob[gx, gy])
            end
        end
    end

    D = basis.D
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy

    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:P, ax in 1:P
            dPhi_dx = inv_hdx * sum(D[ax, m] * Float64(Phi[m, ay, ix, iy]) for m in 1:P)
            dPhi_dy = inv_hdy * sum(D[ay, m] * Float64(Phi[ax, m, ix, iy]) for m in 1:P)
            Ex[ax, ay, ix, iy] = FT(-dPhi_dx)
            Ey[ax, ay, ix, iy] = FT(-dPhi_dy)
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

    return PoissonSolver3D(
        Nx, Ny, Nz, dx, dy, dz, Float64(Lx), Float64(Ly), Float64(Lz),
        periodic, Ndof_x, Ndof_y, Ndof_z,
        Vx, Vy, Vz, Lambda_x, Lambda_y, Lambda_z,
        M_diag_x, M_diag_y, M_diag_z,
        elem2glob_x, elem2glob_y, elem2glob_z,
        B_glob, B_tilde, Phi_tilde, Phi_glob, Phi_elem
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

"""
    solve_poisson_3d!(fields::HybridFields3D, solver::PoissonSolver3D, basis::GLLBasis4, grid::PhaseGrid3D3V; q=-1.0, n0=1.0)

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
    nx, ny, nz = solver.Ndof_x, solver.Ndof_y, solver.Ndof_z
    B1 = reshape(solver.Vx' * reshape(solver.B_glob, nx, ny * nz), nx, ny, nz)
    B1_perm = permutedims(B1, (2, 1, 3))
    B2_perm = reshape(solver.Vy' * reshape(B1_perm, ny, nx * nz), ny, nx, nz)
    B2 = permutedims(B2_perm, (2, 1, 3))
    B2_perm3 = permutedims(B2, (3, 1, 2))
    B3_perm = reshape(solver.Vz' * reshape(B2_perm3, nz, nx * ny), nz, nx, ny)
    solver.B_tilde .= permutedims(B3_perm, (2, 3, 1))

    # Diagonal inversion
    for k in 1:nz, j in 1:ny, i in 1:nx
        lam = solver.Lambda_x[i] + solver.Lambda_y[j] + solver.Lambda_z[k]
        if lam > 1.0e-10
            solver.Phi_tilde[i, j, k] = solver.B_tilde[i, j, k] / lam
        else
            solver.Phi_tilde[i, j, k] = 0.0
        end
    end

    # Mode products backward: Phi_glob = Phi_tilde x1 Vx x2 Vy x3 Vz
    P1 = reshape(solver.Vx * reshape(solver.Phi_tilde, nx, ny * nz), nx, ny, nz)
    P1_perm = permutedims(P1, (2, 1, 3))
    P2_perm = reshape(solver.Vy * reshape(P1_perm, ny, nx * nz), ny, nx, nz)
    P2 = permutedims(P2_perm, (2, 1, 3))
    P2_perm3 = permutedims(P2, (3, 1, 2))
    P3_perm = reshape(solver.Vz * reshape(P2_perm3, nz, nx * ny), nz, nx, ny)
    solver.Phi_glob .= permutedims(P3_perm, (2, 3, 1))

    # Scatter to element array
    fill!(solver.Phi_elem, 0.0)
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            gx = solver.elem2glob_x[ax, ix]
            gy = solver.elem2glob_y[ay, iy]
            gz = solver.elem2glob_z[az, iz]
            if gx > 0 && gy > 0 && gz > 0
                solver.Phi_elem[ax, ay, az, ix, iy, iz] = solver.Phi_glob[gx, gy, gz]
            end
        end
    end

    # SBP differentiation: E = -∇Φ
    D = basis.D
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    inv_hdz = 1.0 / half_dz

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            dPhi_dx = inv_hdx * sum(D[ax, m] * solver.Phi_elem[m, ay, az, ix, iy, iz] for m in 1:P)
            dPhi_dy = inv_hdy * sum(D[ay, m] * solver.Phi_elem[ax, m, az, ix, iy, iz] for m in 1:P)
            dPhi_dz = inv_hdz * sum(D[az, m] * solver.Phi_elem[ax, ay, m, ix, iy, iz] for m in 1:P)
            fields.Ex[ax, ay, az, ix, iy, iz] = FTF(-dPhi_dx)
            fields.Ey[ax, ay, az, ix, iy, iz] = FTF(-dPhi_dy)
            fields.Ez[ax, ay, az, ix, iy, iz] = FTF(-dPhi_dz)
        end
    end

    return nothing
end

"""
    solve_poisson_3d!(Ex, Ey, Ez, Phi, rho, solver::PoissonSolver3D, basis::GLLBasis4, dx, dy, dz; subtract_mean=true)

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

    nx, ny, nz = solver.Ndof_x, solver.Ndof_y, solver.Ndof_z
    B1 = reshape(solver.Vx' * reshape(solver.B_glob, nx, ny * nz), nx, ny, nz)
    B1_perm = permutedims(B1, (2, 1, 3))
    B2_perm = reshape(solver.Vy' * reshape(B1_perm, ny, nx * nz), ny, nx, nz)
    B2 = permutedims(B2_perm, (2, 1, 3))
    B2_perm3 = permutedims(B2, (3, 1, 2))
    B3_perm = reshape(solver.Vz' * reshape(B2_perm3, nz, nx * ny), nz, nx, ny)
    solver.B_tilde .= permutedims(B3_perm, (2, 3, 1))

    for k in 1:nz, j in 1:ny, i in 1:nx
        lam = solver.Lambda_x[i] + solver.Lambda_y[j] + solver.Lambda_z[k]
        if lam > 1.0e-10
            solver.Phi_tilde[i, j, k] = solver.B_tilde[i, j, k] / lam
        else
            solver.Phi_tilde[i, j, k] = 0.0
        end
    end

    P1 = reshape(solver.Vx * reshape(solver.Phi_tilde, nx, ny * nz), nx, ny, nz)
    P1_perm = permutedims(P1, (2, 1, 3))
    P2_perm = reshape(solver.Vy * reshape(P1_perm, ny, nx * nz), ny, nx, nz)
    P2 = permutedims(P2_perm, (2, 1, 3))
    P2_perm3 = permutedims(P2, (3, 1, 2))
    P3_perm = reshape(solver.Vz * reshape(P2_perm3, nz, nx * ny), nz, nx, ny)
    solver.Phi_glob .= permutedims(P3_perm, (2, 3, 1))

    fill!(Phi, zero(FT))
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            gx = solver.elem2glob_x[ax, ix]
            gy = solver.elem2glob_y[ay, iy]
            gz = solver.elem2glob_z[az, iz]
            if gx > 0 && gy > 0 && gz > 0
                Phi[ax, ay, az, ix, iy, iz] = FT(solver.Phi_glob[gx, gy, gz])
            end
        end
    end

    D = basis.D
    inv_hdx = 1.0 / half_dx
    inv_hdy = 1.0 / half_dy
    inv_hdz = 1.0 / half_dz

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            dPhi_dx = inv_hdx * sum(D[ax, m] * Float64(Phi[m, ay, az, ix, iy, iz]) for m in 1:P)
            dPhi_dy = inv_hdy * sum(D[ay, m] * Float64(Phi[ax, m, az, ix, iy, iz]) for m in 1:P)
            dPhi_dz = inv_hdz * sum(D[az, m] * Float64(Phi[ax, ay, m, ix, iy, iz]) for m in 1:P)
            Ex[ax, ay, az, ix, iy, iz] = FT(-dPhi_dx)
            Ey[ax, ay, az, ix, iy, iz] = FT(-dPhi_dy)
            Ez[ax, ay, az, ix, iy, iz] = FT(-dPhi_dz)
        end
    end

    return nothing
end

# ==============================================================================
# 4. Multidimensional Low-Storage Electrostatic Vlasov-Poisson Steppers
# ==============================================================================

"""
    ssp_rk2_lowstorage_poisson_step_2d!(pool, fields, basis, grid, mgr, solver; dt, q=grid.qm, n0=1.0, use_limiter=true, timer=nothing, kwargs...)

Low-storage 2-register SSP-RK2 time step coupling 2D3V kinetic particles and 2D electrostatic Poisson electric field.
"""
function ssp_rk2_lowstorage_poisson_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D{FTF},
        basis::GLLBasis4{FT},
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager,
        solver::PoissonSolver2D;
        dt::Real,
        q::Real = grid.qm,
        n0::Real = 1.0,
        use_limiter::Bool = true,
        timer::Union{Nothing, TimerOutput} = nothing,
        kwargs...
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)

    # Stage 1:
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_2d!(fields, solver, basis, grid; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_2d!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_2d!(pool.f, basis, n_active)
    end

    # Stage 2:
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_2d!(fields, solver, basis, grid; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_2d!(pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_2d!(pool.f0, basis, n_active)
    end

    copyto!(pool.f, pool.f0)

    # Final moment and field update
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_2d!(fields, solver, basis, grid; q = q, n0 = n0)

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_poisson_step_3d!(pool, fields, basis, grid, mgr, solver; dt, q=grid.qm, n0=1.0, use_limiter=true, timer=nothing, kwargs...)

Low-storage 2-register SSP-RK2 time step coupling 3D3V kinetic particles and 3D electrostatic Poisson electric field.
"""
function ssp_rk2_lowstorage_poisson_step_3d!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D{FTF},
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT},
        mgr::BlockManager,
        solver::PoissonSolver3D;
        dt::Real,
        q::Real = grid.qm,
        n0::Real = 1.0,
        use_limiter::Bool = true,
        timer::Union{Nothing, TimerOutput} = nothing,
        kwargs...
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)

    # Stage 1:
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_3d!(fields, solver, basis, grid; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_3d!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_3d!(pool.f, basis, n_active)
    end

    # Stage 2:
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_3d!(fields, solver, basis, grid; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_3d!(pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_3d!(pool.f0, basis, n_active)
    end

    copyto!(pool.f, pool.f0)

    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_3d!(fields, solver, basis, grid; q = q, n0 = n0)

    KernelAbstractions.synchronize(backend)
    return nothing
end

end # module PoissonSolvers

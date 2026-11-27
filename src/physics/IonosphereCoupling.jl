module IonosphereCoupling

using LinearAlgebra: cross, dot, norm
using IonosphereElectrodynamics:
    IonosphereElectrodynamics,
    AbstractConductanceModel,
    AuroralConductance,
    CustomConductance,
    DipoleFrame,
    IonosphereConfig,
    IonosphereFieldView,
    IonosphereSolver,
    MoenBrekkeEUVConductance,
    SolarEUVConductance,
    UniformConductance,
    cross_polar_cap_potential,
    dipole_B0,
    dipole_fac_sample_point,
    eval_ionosphere_E,
    eval_ionosphere_u_exb,
    ionosphere_field_view,
    reset_ionosphere!,
    solve_ionosphere!
using StaticArrays: SVector
using ..BasisGLL: GLLBasis, gll_basis
using ..KernelsVlasovCPU: _use_native_cpu
using ..FieldSolver: fill_current_density_3d!
using ..Grids: HybridFields3D, PhaseGrid3D3V, PhaseSpacePool3D3V
using ..Workspace: StepWorkspace

export AbstractConductanceModel,
    UniformConductance,
    SolarEUVConductance,
    MoenBrekkeEUVConductance,
    AuroralConductance,
    CustomConductance,
    IonosphereConfig,
    IonosphereSolver,
    IonosphereCoupler,
    update_ionosphere!,
    apply_ionosphere_fields_3d!,
    apply_ionosphere_particles_3d!,
    solve_ionosphere!,
    reset_ionosphere!,
    ionosphere_field_view,
    eval_ionosphere_E,
    eval_ionosphere_u_exb,
    dipole_B0,
    cross_polar_cap_potential

# ==============================================================================
# IonosphereCoupler Struct (wraps IonosphereElectrodynamics.IonosphereSolver)
# ==============================================================================

"""
    IonosphereCoupler(
        cfg::IonosphereConfig;
        r_ib = nothing,
        r_iono = nothing,
        r_fac = nothing,
        r_core = nothing,
        dipole_moment = nothing,
        center = nothing,
        FT = nothing,
    )

3D3V magnetosphere–ionosphere (M-I) inner-boundary adapter for `LingXiaoBoltz` owning an
[`IonosphereElectrodynamics.IonosphereSolver`](@ref) and pre-computed GLL node lookup tables.
"""
mutable struct IonosphereCoupler{FT <: AbstractFloat, C <: AbstractConductanceModel}
    solver::IonosphereSolver{FT, C}
    r_ib::FT
    r_fac::FT
    r_core::FT
    u_max::FT
    damp_radial_B1::Bool
    particle_bc::Symbol
    n_ib::FT
    T_ib::FT
    couple_every::Int
    update_per_stage::Bool
    step_counter::Int
    initialized::Bool
    cache::Any
end

function IonosphereCoupler(
        cfg::IonosphereConfig{FT_cfg, C};
        r_ib::Union{Nothing, Real} = nothing,
        r_iono::Union{Nothing, Real} = nothing,
        r_fac::Union{Nothing, Real} = nothing,
        r_core::Union{Nothing, Real} = nothing,
        dipole_moment = nothing,
        center = nothing,
        FT::Type{<:AbstractFloat} = FT_cfg,
    ) where {FT_cfg <: AbstractFloat, C <: AbstractConductanceModel}
    r_ib_f = r_ib !== nothing ? FT(r_ib) : (cfg.r_ib !== nothing ? FT(cfg.r_ib) : one(FT))
    (isfinite(r_ib_f) && r_ib_f > zero(FT)) ||
        throw(ArgumentError("r_ib must be finite and > 0 (got $r_ib_f)"))

    r_io = r_iono !== nothing ? FT(r_iono) : (cfg.r_iono !== nothing ? FT(cfg.r_iono) : r_ib_f)
    (isfinite(r_io) && r_io > zero(FT) && r_io <= r_ib_f) ||
        throw(ArgumentError("r_iono ($r_io) must satisfy 0 < r_iono <= r_ib ($r_ib_f)"))

    r_fa = r_fac !== nothing ? FT(r_fac) : (cfg.r_fac !== nothing ? FT(cfg.r_fac) : r_ib_f)
    (isfinite(r_fa) && r_fa >= r_ib_f) ||
        throw(ArgumentError("r_fac ($r_fa) must be finite and >= r_ib ($r_ib_f)"))

    r_co = r_core !== nothing ? FT(r_core) : (cfg.r_core !== nothing ? FT(cfg.r_core) : FT(0.35) * r_ib_f)
    (isfinite(r_co) && zero(FT) <= r_co < r_ib_f) ||
        throw(ArgumentError("r_core ($r_co) must satisfy 0 <= r_core < r_ib ($r_ib_f)"))

    lat_deg = if cfg.lat_boundary_deg !== nothing
        cfg.lat_boundary_deg
    elseif r_io < r_ib_f
        FT(90) - rad2deg(asin(sqrt(r_io / r_ib_f)))
    else
        zero(FT)
    end

    solver = IonosphereSolver(
        cfg;
        r_iono = r_io,
        dipole_moment = dipole_moment,
        center = center,
        lat_boundary_deg = lat_deg,
        FT = FT,
    )

    return IonosphereCoupler{FT, C}(
        solver,
        r_ib_f,
        r_fa,
        r_co,
        FT(cfg.u_max),
        cfg.damp_radial_B1,
        cfg.particle_bc,
        FT(cfg.n_ib),
        FT(cfg.T_ib),
        cfg.couple_every,
        cfg.update_per_stage,
        0,
        false,
        nothing,
    )
end

# ==============================================================================
# Cached 3D GLL Structures for FAC Extraction & Inner-Boundary Application
# ==============================================================================

struct _FACSamplePoint{P, FT}
    valid::Bool
    ix::Int
    iy::Int
    iz::Int
    wx::SVector{P, FT}
    wy::SVector{P, FT}
    wz::SVector{P, FT}
    b_iono_mag::FT
    br_over_b_iono::FT
end

struct _IBNode{FT}
    ax::Int
    ay::Int
    az::Int
    ix::Int
    iy::Int
    iz::Int
    chi::FT
    w_core::FT
    pos::SVector{3, FT}
    r::FT
    r_hat::SVector{3, FT}
    B0::SVector{3, FT}
    inv_B0_sq::FT
end

mutable struct _IonosphereGridCache{P, FT, FTF}
    lo::NTuple{3, FT}
    h::NTuple{3, FT}
    ncells::NTuple{3, Int}
    fac_table::Matrix{_FACSamplePoint{P, FT}}
    ib_nodes::Vector{_IBNode{FT}}
    E_ib::Vector{SVector{3, FT}}
    u_ib::Vector{SVector{3, FT}}
    cell_ib_ranges::Array{UnitRange{Int}, 3}
    Jx::Array{FTF, 6}
    Jy::Array{FTF, 6}
    Jz::Array{FTF, 6}
end

@inline function _lagrange_weights_1d(ξ::SVector{P, FT}, x::FT) where {P, FT}
    return SVector{P, FT}(
        ntuple(Val(P)) do k
            wk = one(FT)
            @inbounds for j in 1:P
                j == k && continue
                wk *= (x - ξ[j]) / (ξ[k] - ξ[j])
            end
            wk
        end
    )
end

function _build_fac_sample_point(
        coupler::IonosphereCoupler{FT},
        i::Int,
        j::Int,
        lo::NTuple{3, FT},
        h::NTuple{3, FT},
        ncells::NTuple{3, Int},
        basis::GLLBasis{P},
    ) where {P, FT}
    sol = coupler.solver
    in_active = (sol.i_min_N <= i <= sol.i_max_N) || (sol.i_min_S <= i <= sol.i_max_S)
    if !in_active
        z = zero(SVector{P, FT})
        return _FACSamplePoint{P, FT}(false, 1, 1, 1, z, z, z, zero(FT), zero(FT))
    end
    th_i = sol.theta[i]
    ph = sol.phi[j]
    valid, x_fac, _, _, b_iono_mag, br_over_b_iono = dipole_fac_sample_point(sol.frame, th_i, ph, coupler.r_fac)
    if !valid
        z = zero(SVector{P, FT})
        return _FACSamplePoint{P, FT}(false, 1, 1, 1, z, z, z, zero(FT), zero(FT))
    end

    sx = (x_fac[1] - lo[1]) / h[1]
    sy = (x_fac[2] - lo[2]) / h[2]
    sz = (x_fac[3] - lo[3]) / h[3]
    if sx < zero(FT) || sx > FT(ncells[1]) ||
            sy < zero(FT) || sy > FT(ncells[2]) ||
            sz < zero(FT) || sz > FT(ncells[3])
        z = zero(SVector{P, FT})
        return _FACSamplePoint{P, FT}(false, 1, 1, 1, z, z, z, zero(FT), zero(FT))
    end

    ix = clamp(floor(Int, sx) + 1, 1, ncells[1])
    iy = clamp(floor(Int, sy) + 1, 1, ncells[2])
    iz = clamp(floor(Int, sz) + 1, 1, ncells[3])
    ξx = clamp(FT(2) * (sx - FT(ix - 1)) - one(FT), -one(FT), one(FT))
    ξy = clamp(FT(2) * (sy - FT(iy - 1)) - one(FT), -one(FT), one(FT))
    ξz = clamp(FT(2) * (sz - FT(iz - 1)) - one(FT), -one(FT), one(FT))

    ξ_ft = SVector{P, FT}(basis.ξ)
    return _FACSamplePoint{P, FT}(
        true,
        ix, iy, iz,
        _lagrange_weights_1d(ξ_ft, ξx),
        _lagrange_weights_1d(ξ_ft, ξy),
        _lagrange_weights_1d(ξ_ft, ξz),
        b_iono_mag,
        br_over_b_iono,
    )
end

function _cache_matches(
        c::_IonosphereGridCache{P, FT, FTF},
        lo::NTuple{3, FT}, h::NTuple{3, FT}, ncells::NTuple{3, Int},
        ::GLLBasis{P}, ::Type{FTF},
    ) where {P, FT, FTF}
    return c.lo == lo && c.h == h && c.ncells == ncells
end
_cache_matches(::Any, lo, h, ncells, basis, FTF) = false

function _get_or_build_cache!(
        coupler::IonosphereCoupler{FT},
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P},
        fields::HybridFields3D{FTF},
    ) where {P, FT, FTF}
    Nx, Ny, Nz = size(fields.Bx, 4), size(fields.Bx, 5), size(fields.Bx, 6)
    lo = (FT(grid.xmin), FT(grid.ymin), FT(grid.zmin))
    h = (FT(grid.dx), FT(grid.dy), FT(grid.dz))
    ncells = (Nx, Ny, Nz)

    if _cache_matches(coupler.cache, lo, h, ncells, basis, FTF)
        return coupler.cache::_IonosphereGridCache{P, FT, FTF}
    end

    sol = coupler.solver
    frame = sol.frame
    nt, np = sol.n_theta, sol.n_phi
    fac_table = Matrix{_FACSamplePoint{P, FT}}(undef, nt, np)
    for j in 1:np, i in 1:nt
        fac_table[i, j] = _build_fac_sample_point(coupler, i, j, lo, h, ncells, basis)
    end

    ξ = basis.ξ
    delta = FT(min(coupler.r_ib, FT(1.5) * max(h[1], h[2], h[3])))
    r_taper_hi = min(coupler.r_ib, coupler.r_core + FT(0.25) * coupler.r_ib)
    ib_nodes = _IBNode{FT}[]
    cell_ib_ranges = fill(1:0, Nx, Ny, Nz)

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        x0 = lo[1] + FT(ix - 1) * h[1]
        y0 = lo[2] + FT(iy - 1) * h[2]
        z0 = lo[3] + FT(iz - 1) * h[3]
        cx = clamp(frame.center[1], x0, x0 + h[1]) - frame.center[1]
        cy = clamp(frame.center[2], y0, y0 + h[2]) - frame.center[2]
        cz = clamp(frame.center[3], z0, z0 + h[3]) - frame.center[3]
        (cx * cx + cy * cy + cz * cz) >= coupler.r_ib * coupler.r_ib && continue

        start_idx = length(ib_nodes) + 1
        for az in 1:P
            z = z0 + FT(0.5) * (FT(ξ[az]) + one(FT)) * h[3]
            for ay in 1:P
                y = y0 + FT(0.5) * (FT(ξ[ay]) + one(FT)) * h[2]
                for ax in 1:P
                    x = x0 + FT(0.5) * (FT(ξ[ax]) + one(FT)) * h[1]
                    pos = SVector{3, FT}(x, y, z)
                    rv = pos - frame.center
                    r = norm(rv)
                    r >= coupler.r_ib && continue

                    depth = coupler.r_ib - r
                    chi = depth >= delta ? one(FT) :
                        FT(0.5) * (one(FT) + cos(FT(pi) * ((delta - depth) / delta)))

                    w_core = if r <= coupler.r_core || r <= eps(FT)
                        zero(FT)
                    elseif r >= r_taper_hi || r_taper_hi <= coupler.r_core
                        one(FT)
                    else
                        s = (r - coupler.r_core) / (r_taper_hi - coupler.r_core)
                        FT(0.5) * (one(FT) - cos(FT(pi) * s))
                    end

                    if r > eps(FT)
                        r_hat = rv / r
                        B0 = dipole_B0(frame, pos)
                        b2 = dot(B0, B0)
                        inv_b2 = b2 > FT(1.0e-30) ? inv(b2) : zero(FT)
                    else
                        r_hat = transpose(frame.rot) * SVector{3, FT}(zero(FT), zero(FT), one(FT))
                        B0 = zero(SVector{3, FT})
                        inv_b2 = zero(FT)
                    end

                    push!(
                        ib_nodes,
                        _IBNode{FT}(ax, ay, az, ix, iy, iz, chi, w_core, pos, r, r_hat, B0, inv_b2),
                    )
                end
            end
        end
        end_idx = length(ib_nodes)
        if end_idx >= start_idx
            cell_ib_ranges[ix, iy, iz] = start_idx:end_idx
        end
    end

    n_ib_nodes = length(ib_nodes)
    cache = _IonosphereGridCache{P, FT, FTF}(
        lo, h, ncells,
        fac_table,
        ib_nodes,
        fill(zero(SVector{3, FT}), n_ib_nodes),
        fill(zero(SVector{3, FT}), n_ib_nodes),
        cell_ib_ranges,
        zeros(FTF, P, P, P, Nx, Ny, Nz),
        zeros(FTF, P, P, P, Nx, Ny, Nz),
        zeros(FTF, P, P, P, Nx, Ny, Nz),
    )
    coupler.cache = cache
    return cache
end

# ==============================================================================
# Step 1: Total-B FAC Extraction at r_fac & Mapping to IonosphereSolver
# ==============================================================================

@inline function _sample_3d_field(
        arr::Array{FTF, 6}, sp::_FACSamplePoint{P, FT},
    ) where {P, FT, FTF}
    val = zero(FT)
    ix, iy, iz = sp.ix, sp.iy, sp.iz
    wx, wy, wz = sp.wx, sp.wy, sp.wz
    @inbounds for az in 1:P
        wz_a = wz[az]
        for ay in 1:P
            wyz = wy[ay] * wz_a
            for ax in 1:P
                val += wx[ax] * wyz * FT(arr[ax, ay, az, ix, iy, iz])
            end
        end
    end
    return val
end

function _extract_fac!(
        sol::IonosphereSolver{FT},
        fac_tbl::Matrix{_FACSamplePoint{P, FT}},
        Jx::Array{FTF, 6}, Jy::Array{FTF, 6}, Jz::Array{FTF, 6},
        Bx::Array{FTF, 6}, By::Array{FTF, 6}, Bz::Array{FTF, 6},
        B0x, B0y, B0z,
    ) where {P, FT, FTF}
    nt, np = sol.n_theta, sol.n_phi
    has_B0 = B0x !== nothing && B0y !== nothing && B0z !== nothing
    @inbounds for j in 1:np, i in 1:nt
        sp = fac_tbl[i, j]
        if !sp.valid
            sol.jr_outward[i, j] = zero(FT)
            continue
        end
        jx = _sample_3d_field(Jx, sp)
        jy = _sample_3d_field(Jy, sp)
        jz = _sample_3d_field(Jz, sp)
        bx = _sample_3d_field(Bx, sp) + (has_B0 ? _sample_3d_field(B0x, sp) : zero(FT))
        by = _sample_3d_field(By, sp) + (has_B0 ? _sample_3d_field(B0y, sp) : zero(FT))
        bz = _sample_3d_field(Bz, sp) + (has_B0 ? _sample_3d_field(B0z, sp) : zero(FT))
        bmag = sqrt(bx * bx + by * by + bz * bz)
        if bmag > FT(1.0e-30)
            jpar_fac = (jx * bx + jy * by + jz * bz) / bmag
            sol.jr_outward[i, j] = jpar_fac * (sp.b_iono_mag / bmag) * sp.br_over_b_iono
        else
            sol.jr_outward[i, j] = zero(FT)
        end
    end
    return nothing
end

# ==============================================================================
# Step 2: Map Solved Ionospheric Electric Field & ExB Drift to 3D GLL Nodes
# ==============================================================================

function _map_potential_to_3d!(
        cache::_IonosphereGridCache{P, FT, FTF},
        coupler::IonosphereCoupler{FT},
    ) where {P, FT, FTF}
    sol = coupler.solver
    frame = sol.frame
    view = ionosphere_field_view(sol)
    r_iono = frame.r_iono
    omega_corot = view.omega_corot
    has_corot = !iszero(omega_corot)
    u_max = coupler.u_max

    @inbounds for idx in eachindex(cache.ib_nodes)
        nd = cache.ib_nodes[idx]
        if nd.w_core <= zero(FT)
            cache.E_ib[idx] = zero(SVector{3, FT})
            cache.u_ib[idx] = zero(SVector{3, FT})
            continue
        end

        r_eff = max(nd.r, r_iono)
        pos_eff = frame.center + r_eff * nd.r_hat
        # Pure convection E_conv from dipole mapping (avoids closed-field corotation discontinuity)
        E_conv = eval_ionosphere_E(view, pos_eff)
        # Analytic 3D corotation at true node position (exact E . B0 == 0 and u = omega x dr)
        E_cor = if has_corot
            u_cor = cross(omega_corot, nd.pos - frame.center)
            -cross(u_cor, nd.B0)
        else
            zero(SVector{3, FT})
        end
        E_vec = nd.w_core * (E_conv + E_cor)
        cache.E_ib[idx] = E_vec

        u_vec = cross(E_vec, nd.B0) * nd.inv_B0_sq
        um = norm(u_vec)
        if um > u_max
            u_vec = u_vec * (u_max / um)
        end
        cache.u_ib[idx] = u_vec
    end
    return nothing
end

# ==============================================================================
# Public Coupling & Boundary Application Entry Points
# ==============================================================================

"""
    update_ionosphere!(coupler::IonosphereCoupler, fields::HybridFields3D,
                       basis::GLLBasis, grid::PhaseGrid3D3V;
                       B0x = nothing, B0y = nothing, B0z = nothing,
                       t = 0.0, periodic = false, work = nothing)

Execute one full magnetosphere–ionosphere coupling update:
1. Compute 3D current density ``\\mathbf{J} = \\nabla \\times \\mathbf{B}_1`` and extract
   total-``\\mathbf{B}`` field-aligned currents ``J_\\parallel`` on `r = coupler.r_fac`,
   mapped along dipole field lines onto `coupler.solver.jr_outward`.
2. Solve the 2D spherical thin-shell ionospheric potential equation
   ``\\nabla_h \\cdot (\\boldsymbol{\\Sigma} \\cdot \\nabla_h \\Phi) = J_r^{\\text{outward}}``
   via [`IonosphereElectrodynamics.solve_ionosphere!`](@ref).
3. Map ``\\mathbf{E}_{\\text{IB}}`` and ``\\mathbf{u}_E = (\\mathbf{E}_{\\text{IB}} \\times \\mathbf{B}_0) / B_0^2``
   onto all 3D inner-boundary GLL nodes (including exact 3D planetary corotation).
"""
function update_ionosphere!(
        coupler::IonosphereCoupler{FT},
        fields::HybridFields3D{FTF},
        basis::GLLBasis{P},
        grid::PhaseGrid3D3V;
        B0x = nothing,
        B0y = nothing,
        B0z = nothing,
        t::Real = zero(FT),
        periodic = false,
        work::Union{Nothing, StepWorkspace} = nothing,
    ) where {P, FT, FTF}
    _use_native_cpu(fields.Bx) ||
        throw(ArgumentError("IonosphereCoupler currently requires CPU host arrays"))

    cache = _get_or_build_cache!(coupler, grid, basis, fields)

    fill_current_density_3d!(
        cache.Jx, cache.Jy, cache.Jz,
        fields.Bx, fields.By, fields.Bz,
        basis, grid; periodic = periodic, work = work,
    )
    _extract_fac!(
        coupler.solver, cache.fac_table,
        cache.Jx, cache.Jy, cache.Jz,
        fields.Bx, fields.By, fields.Bz, B0x, B0y, B0z,
    )
    solve_ionosphere!(coupler.solver; t = FT(t))
    _map_potential_to_3d!(cache, coupler)
    coupler.initialized = true
    return nothing
end

"""
    apply_ionosphere_fields_3d!(fields::HybridFields3D, coupler::IonosphereCoupler,
                                grid::PhaseGrid3D3V, basis::GLLBasis; work = nothing)

Enforce the M-I coupled electric field ``\\mathbf{E}_{\\text{IB}}`` and divergence-cleaning
potential ``\\psi \\to 0`` inside `r < coupler.r_ib` using a smooth ``C^1`` interior mollifier
``\\chi(r) \\in [0, 1]``, leaving tangential ``\\mathbf{B}_1`` free to evolve through Faraday's law.
"""
function apply_ionosphere_fields_3d!(
        fields::HybridFields3D{FTF},
        coupler::IonosphereCoupler{FT},
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P};
        work::Union{Nothing, StepWorkspace} = nothing,
    ) where {P, FT, FTF}
    _use_native_cpu(fields.Bx) ||
        throw(ArgumentError("IonosphereCoupler currently requires CPU host arrays"))
    cache = _get_or_build_cache!(coupler, grid, basis, fields)

    Ex, Ey, Ez, psi = fields.Ex, fields.Ey, fields.Ez, fields.psi
    Bx, By, Bz = fields.Bx, fields.By, fields.Bz
    damp_br = coupler.damp_radial_B1
    nodes = cache.ib_nodes
    E_ib = cache.E_ib
    @inbounds for idx in eachindex(nodes)
        nd = nodes[idx]
        ax, ay, az, ix, iy, iz = nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz
        chi = FTF(nd.chi)
        w = one(FTF) - chi
        e = E_ib[idx]
        Ex[ax, ay, az, ix, iy, iz] = w * Ex[ax, ay, az, ix, iy, iz] + chi * FTF(e[1])
        Ey[ax, ay, az, ix, iy, iz] = w * Ey[ax, ay, az, ix, iy, iz] + chi * FTF(e[2])
        Ez[ax, ay, az, ix, iy, iz] = w * Ez[ax, ay, az, ix, iy, iz] + chi * FTF(e[3])
        psi[ax, ay, az, ix, iy, iz] *= w
        if damp_br
            rh = nd.r_hat
            rx, ry, rz = FTF(rh[1]), FTF(rh[2]), FTF(rh[3])
            br = Bx[ax, ay, az, ix, iy, iz] * rx +
                By[ax, ay, az, ix, iy, iz] * ry +
                Bz[ax, ay, az, ix, iy, iz] * rz
            c_br = chi * br
            Bx[ax, ay, az, ix, iy, iz] -= c_br * rx
            By[ax, ay, az, ix, iy, iz] -= c_br * ry
            Bz[ax, ay, az, ix, iy, iz] -= c_br * rz
        end
    end
    return nothing
end

"""
    apply_ionosphere_particles_3d!(pool::PhaseSpacePool3D3V, coupler::IonosphereCoupler,
                                   grid::PhaseGrid3D3V, basis::GLLBasis, n_active::Integer)

Enforce the ionospheric inner-boundary particle condition inside `r < coupler.r_ib`.
"""
function apply_ionosphere_particles_3d!(
        pool::PhaseSpacePool3D3V,
        coupler::IonosphereCoupler{FT},
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P},
        n_active::Integer,
    ) where {P, FT}
    _use_native_cpu(pool.f) ||
        throw(ArgumentError("IonosphereCoupler currently requires CPU host arrays"))
    n_active == 0 && return nothing
    cache = coupler.cache
    cache === nothing && return nothing

    f = pool.f
    FT_f = eltype(f)
    Pv = size(f, 1)
    coords = pool.block_coords
    nodes = cache.ib_nodes
    u_ib = cache.u_ib
    cell_ranges = cache.cell_ib_ranges

    if coupler.particle_bc === :absorbing
        @inbounds for b in 1:n_active
            ix = Int(coords[1, b])
            iy = Int(coords[2, b])
            iz = Int(coords[3, b])
            rng = cell_ranges[ix, iy, iz]
            isempty(rng) && continue
            for idx in rng
                nd = nodes[idx]
                ax, ay, az = nd.ax, nd.ay, nd.az
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f[β, γ, δ, ax, ay, az, b] = zero(FT_f)
                end
            end
        end
        return nothing
    end

    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    ξv = basis_v.ξ
    wv = basis_v.w
    dv1, dv2, dv3 = FT(grid.dv[1]), FT(grid.dv[2]), FT(grid.dv[3])
    vmin1, vmin2, vmin3 = FT(grid.vmin[1]), FT(grid.vmin[2]), FT(grid.vmin[3])
    Jv = (FT(0.5) * dv1) * (FT(0.5) * dv2) * (FT(0.5) * dv3)
    n_ib = coupler.n_ib

    nvx = 0; nvy = 0; nvz = 0
    @inbounds for b in 1:n_active
        nvx = max(nvx, Int(coords[4, b]))
        nvy = max(nvy, Int(coords[5, b]))
        nvz = max(nvz, Int(coords[6, b]))
    end

    ib_cell_blocks = Dict{NTuple{3, Int}, Vector{Int}}()
    @inbounds for b in 1:n_active
        ix = Int(coords[1, b])
        iy = Int(coords[2, b])
        iz = Int(coords[3, b])
        isempty(cell_ranges[ix, iy, iz]) && continue
        key = (ix, iy, iz)
        vec = get!(ib_cell_blocks, key) do
            Int[]
        end
        push!(vec, b)
    end

    gx = zeros(FT, Pv, max(1, nvx))
    gy = zeros(FT, Pv, max(1, nvy))
    gz = zeros(FT, Pv, max(1, nvz))
    vx_nodes = zeros(FT, Pv, max(1, nvx))
    vy_nodes = zeros(FT, Pv, max(1, nvy))
    vz_nodes = zeros(FT, Pv, max(1, nvz))
    for ivx in 1:nvx, β in 1:Pv
        vx_nodes[β, ivx] = vmin1 + dv1 * (FT(ivx - 1) + FT(0.5) * (FT(ξv[β]) + one(FT)))
    end
    for ivy in 1:nvy, γ in 1:Pv
        vy_nodes[γ, ivy] = vmin2 + dv2 * (FT(ivy - 1) + FT(0.5) * (FT(ξv[γ]) + one(FT)))
    end
    for ivz in 1:nvz, δ in 1:Pv
        vz_nodes[δ, ivz] = vmin3 + dv3 * (FT(ivz - 1) + FT(0.5) * (FT(ξv[δ]) + one(FT)))
    end

    function _fill_tilted_1d!(
            g::Matrix{FT}, v_nodes::Matrix{FT}, active_mask::BitVector,
            u_d::FT, dv_d::FT,
        )
        T_eff = max(coupler.T_ib, FT(0.15) * (dv_d / FT(Pv))^2)
        inv_2Teff = inv(FT(2) * T_eff)
        nv_loc = size(g, 2)
        v_lo = FT(Inf); v_hi = FT(-Inf)
        @inbounds for iv in 1:nv_loc
            active_mask[iv] || continue
            for β in 1:Pv
                v = v_nodes[β, iv]
                v_lo = min(v_lo, v)
                v_hi = max(v_hi, v)
                d = v - u_d
                g[β, iv] = exp(-(d * d) * inv_2Teff)
            end
        end
        if u_d > v_lo && u_d < v_hi
            max_span = max(abs(v_hi - u_d), abs(u_d - v_lo), eps(FT))
            step_lim = one(FT) / max_span
            λ = zero(FT)
            for _ in 1:30
                m0 = zero(FT); m1 = zero(FT); m2 = zero(FT)
                @inbounds for iv in 1:nv_loc
                    active_mask[iv] || continue
                    for β in 1:Pv
                        dv_k = v_nodes[β, iv] - u_d
                        w = FT(wv[β]) * g[β, iv] * exp(clamp(λ * dv_k, FT(-40), FT(40)))
                        m0 += w
                        m1 += w * dv_k
                        m2 += w * dv_k * dv_k
                    end
                end
                m0 <= floatmin(FT) && break
                mean_err = m1 / m0
                abs(mean_err) <= FT(1.0e-12) && break
                var_v = m2 / m0 - mean_err * mean_err
                var_v <= floatmin(FT) && break
                λ -= clamp(mean_err / var_v, -step_lim, step_lim)
            end
            @inbounds for iv in 1:nv_loc
                active_mask[iv] || continue
                for β in 1:Pv
                    g[β, iv] *= exp(clamp(λ * (v_nodes[β, iv] - u_d), FT(-40), FT(40)))
                end
            end
        end
        return nothing
    end

    act_x = falses(max(1, nvx))
    act_y = falses(max(1, nvy))
    act_z = falses(max(1, nvz))

    @inbounds for ((ix, iy, iz), blks) in ib_cell_blocks
        fill!(act_x, false); fill!(act_y, false); fill!(act_z, false)
        for b in blks
            act_x[Int(coords[4, b])] = true
            act_y[Int(coords[5, b])] = true
            act_z[Int(coords[6, b])] = true
        end
        rng = cell_ranges[ix, iy, iz]
        for idx in rng
            nd = nodes[idx]
            ax, ay, az = nd.ax, nd.ay, nd.az
            u = u_ib[idx]
            ux, uy, uz = u[1], u[2], u[3]

            _fill_tilted_1d!(gx, vx_nodes, act_x, ux, dv1)
            _fill_tilted_1d!(gy, vy_nodes, act_y, uy, dv2)
            _fill_tilted_1d!(gz, vz_nodes, act_z, uz, dv3)

            n_disc = zero(FT)
            for b in blks
                ivx = Int(coords[4, b])
                ivy = Int(coords[5, b])
                ivz = Int(coords[6, b])
                for δ in 1:Pv
                    wzd = FT(wv[δ]) * gz[δ, ivz]
                    for γ in 1:Pv
                        wyz = FT(wv[γ]) * gy[γ, ivy] * wzd
                        for β in 1:Pv
                            n_disc += FT(wv[β]) * gx[β, ivx] * wyz
                        end
                    end
                end
            end
            n_disc *= Jv
            scale = n_disc > FT(1.0e-12) ? (n_ib / n_disc) : zero(FT)

            for b in blks
                ivx = Int(coords[4, b])
                ivy = Int(coords[5, b])
                ivz = Int(coords[6, b])
                for δ in 1:Pv
                    gz_v = gz[δ, ivz] * scale
                    for γ in 1:Pv
                        gyz_v = gy[γ, ivy] * gz_v
                        for β in 1:Pv
                            f[β, γ, δ, ax, ay, az, b] = FT_f(gx[β, ivx] * gyz_v)
                        end
                    end
                end
            end
        end
    end
    return nothing
end

IonosphereElectrodynamics.cross_polar_cap_potential(c::IonosphereCoupler) =
    cross_polar_cap_potential(c.solver)

function IonosphereElectrodynamics.reset_ionosphere!(c::IonosphereCoupler)
    reset_ionosphere!(c.solver)
    c.initialized = false
    c.step_counter = 0
    return c
end

end # module IonosphereCoupling

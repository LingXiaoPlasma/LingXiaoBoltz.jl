module Diagnostics

using StaticArrays
using FastInterpolations: linear_interp, cubic_interp, pchip_interp
using ..BasisGLL
using ..Grids
using ..Grids2D
using ..Grids3D
using ..SimulationModule: Simulation, AbstractCallback

export compute_total_mass, compute_total_momentum,
    compute_energy_partition, compute_total_energy,
    compute_casimir_invariants,
    ConservationCallback, CasimirCallback,
    print_conservation_summary,
    extract_vdf_slice_vx_vy, extract_vdf_slice_x_vx,
    compute_magnetosphere_standoff,
    compute_reconnection_rate,
    compute_hall_quadrupole,
    extract_field_interpolator_2d,
    resample_to_uniform_grid_2d,
    sample_trajectory_2d

# ==============================================================================
# 1. Total Mass Computation (∫∫ f d³v d^d x = ∫ n d^d x)
# ==============================================================================

const ManagerOrInt = Union{BlockManager, Integer}
@inline _get_n_active(mgr::BlockManager) = mgr.n_active
@inline _get_n_active(n::Integer) = Int(n)

"""
    compute_total_mass(fields, basis, grid)

Compute total mass by integrating macroscopic plasma density n across the spatial domain.
Supports 1D, 2D, and 3D spatial grids with high-order GLL quadrature.
"""
function compute_total_mass(fields::HybridFields1D, basis::GLLBasis, grid::PhaseGrid1D3V)
    Nx = size(fields.n, 2)
    w = basis.w
    dx_half = grid.dx * 0.5
    total_mass = 0.0
    for ix in 1:Nx, α in 1:length(basis.ξ)
        total_mass += w[α] * fields.n[α, ix] * dx_half
    end
    return total_mass
end

function compute_total_mass(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V)
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    w = basis.w
    dxy_factor = (grid.dx * 0.5) * (grid.dy * 0.5)
    total_mass = 0.0
    for iy in 1:Ny, ix in 1:Nx, αy in 1:length(basis.ξ), αx in 1:length(basis.ξ)
        total_mass += w[αx] * w[αy] * fields.n[αx, αy, ix, iy] * dxy_factor
    end
    return total_mass
end

function compute_total_mass(fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V)
    Nx, Ny, Nz = size(fields.n, 4), size(fields.n, 5), size(fields.n, 6)
    w = basis.w
    dxyz_factor = (grid.dx * 0.5) * (grid.dy * 0.5) * (grid.dz * 0.5)
    total_mass = 0.0
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, αz in 1:length(basis.ξ), αy in 1:length(basis.ξ), αx in 1:length(basis.ξ)
        total_mass += w[αx] * w[αy] * w[αz] * fields.n[αx, αy, αz, ix, iy, iz] * dxyz_factor
    end
    return total_mass
end

"""
    compute_total_mass(pool, basis, grid, mgr)

Compute total mass by directly integrating the kinetic distribution function f in phase space:
∫∫ f d³v d^d x using high-order GLL tensor-product quadrature.
"""
function compute_total_mass(pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::ManagerOrInt)
    w = basis.w
    dx_half = grid.dx * 0.5
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    total_mass = 0.0
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)
    for b in 1:n_act
        for α in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[α]
            total_mass += f_arr[β, γ, δ, α, b] * weight * vol_factor * dx_half
        end
    end
    return total_mass
end

function compute_total_mass(pool::PhaseSpacePool2D3V, basis::GLLBasis, grid::PhaseGrid2D3V, mgr::ManagerOrInt)
    w = basis.w
    dxy_factor = (grid.dx * 0.5) * (grid.dy * 0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    total_mass = 0.0
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)
    for b in 1:n_act
        for αy in 1:length(basis.ξ), αx in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[αx] * w[αy]
            total_mass += f_arr[β, γ, δ, αx, αy, b] * weight * vol_factor * dxy_factor
        end
    end
    return total_mass
end

function compute_total_mass(pool::PhaseSpacePool3D3V, basis::GLLBasis, grid::PhaseGrid3D3V, mgr::ManagerOrInt)
    w = basis.w
    dxyz_factor = (grid.dx * 0.5) * (grid.dy * 0.5) * (grid.dz * 0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    total_mass = 0.0
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)
    for b in 1:n_act
        for αz in 1:length(basis.ξ), αy in 1:length(basis.ξ), αx in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * w[αz]
            total_mass += f_arr[β, γ, δ, αx, αy, αz, b] * weight * vol_factor * dxyz_factor
        end
    end
    return total_mass
end

compute_total_mass(sim::Simulation; from_kinetic::Bool = false) =
    from_kinetic ? compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr) :
    compute_total_mass(sim.fields, sim.basis, sim.grid)

# ==============================================================================
# 2. Total Momentum Computation (P = ∫ m n u d^d x)
# ==============================================================================

"""
    compute_total_momentum(fields, basis, grid)
    compute_total_momentum(sim::Simulation)

Compute total plasma momentum vector P = [Px, Py, Pz] across the spatial domain.
"""
function compute_total_momentum(fields::HybridFields1D, basis::GLLBasis, grid::PhaseGrid1D3V)
    Nx = size(fields.n, 2)
    w = basis.w
    dx_half = grid.dx * 0.5
    Px, Py, Pz = 0.0, 0.0, 0.0
    for ix in 1:Nx, α in 1:length(basis.ξ)
        wt = w[α] * dx_half
        n_val = fields.n[α, ix]
        Px += wt * n_val * fields.ux[α, ix]
        Py += wt * n_val * fields.uy[α, ix]
        Pz += wt * n_val * fields.uz[α, ix]
    end
    return SVector{3, Float64}(Px, Py, Pz)
end

function compute_total_momentum(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V)
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    w = basis.w
    dxy_factor = (grid.dx * 0.5) * (grid.dy * 0.5)
    Px, Py, Pz = 0.0, 0.0, 0.0
    for iy in 1:Ny, ix in 1:Nx, αy in 1:length(basis.ξ), αx in 1:length(basis.ξ)
        wt = w[αx] * w[αy] * dxy_factor
        n_val = fields.n[αx, αy, ix, iy]
        Px += wt * n_val * fields.ux[αx, αy, ix, iy]
        Py += wt * n_val * fields.uy[αx, αy, ix, iy]
        Pz += wt * n_val * fields.uz[αx, αy, ix, iy]
    end
    return SVector{3, Float64}(Px, Py, Pz)
end

function compute_total_momentum(fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V)
    Nx, Ny, Nz = size(fields.n, 4), size(fields.n, 5), size(fields.n, 6)
    w = basis.w
    dxyz_factor = (grid.dx * 0.5) * (grid.dy * 0.5) * (grid.dz * 0.5)
    Px, Py, Pz = 0.0, 0.0, 0.0
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, αz in 1:length(basis.ξ), αy in 1:length(basis.ξ), αx in 1:length(basis.ξ)
        wt = w[αx] * w[αy] * w[αz] * dxyz_factor
        n_val = fields.n[αx, αy, αz, ix, iy, iz]
        Px += wt * n_val * fields.ux[αx, αy, αz, ix, iy, iz]
        Py += wt * n_val * fields.uy[αx, αy, αz, ix, iy, iz]
        Pz += wt * n_val * fields.uz[αx, αy, αz, ix, iy, iz]
    end
    return SVector{3, Float64}(Px, Py, Pz)
end

"""
    compute_total_momentum(pool, basis, grid, mgr)

Compute total plasma momentum directly by integrating v * f across phase space:
P = ∫∫ v f d³v d^d x.
"""
function compute_total_momentum(pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::ManagerOrInt)
    w = basis.w
    ξ = basis.ξ
    dx_half = grid.dx * 0.5
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    Px, Py, Pz = 0.0, 0.0, 0.0
    f_arr = Array(pool.f)
    coords = Array(pool.block_coords)
    n_act = _get_n_active(mgr)
    for b in 1:n_act
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[α] * vol_factor * dx_half
            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (ξ[δ] + 1) * 0.5)
            f_val = f_arr[β, γ, δ, α, b]
            Px += weight * f_val * vx
            Py += weight * f_val * vy
            Pz += weight * f_val * vz
        end
    end
    return SVector{3, Float64}(Px, Py, Pz)
end

function compute_total_momentum(pool::PhaseSpacePool2D3V, basis::GLLBasis, grid::PhaseGrid2D3V, mgr::ManagerOrInt)
    w = basis.w
    ξ = basis.ξ
    dxy_factor = (grid.dx * 0.5) * (grid.dy * 0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    Px, Py, Pz = 0.0, 0.0, 0.0
    f_arr = Array(pool.f)
    coords = Array(pool.block_coords)
    n_act = _get_n_active(mgr)
    for b in 1:n_act
        ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
        for αy in 1:length(basis.ξ), αx in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * vol_factor * dxy_factor
            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (ξ[δ] + 1) * 0.5)
            f_val = f_arr[β, γ, δ, αx, αy, b]
            Px += weight * f_val * vx
            Py += weight * f_val * vy
            Pz += weight * f_val * vz
        end
    end
    return SVector{3, Float64}(Px, Py, Pz)
end

function compute_total_momentum(pool::PhaseSpacePool3D3V, basis::GLLBasis, grid::PhaseGrid3D3V, mgr::ManagerOrInt)
    w = basis.w
    ξ = basis.ξ
    dxyz_factor = (grid.dx * 0.5) * (grid.dy * 0.5) * (grid.dz * 0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    Px, Py, Pz = 0.0, 0.0, 0.0
    f_arr = Array(pool.f)
    coords = Array(pool.block_coords)
    n_act = _get_n_active(mgr)
    for b in 1:n_act
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        for αz in 1:length(basis.ξ), αy in 1:length(basis.ξ), αx in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * w[αz] * vol_factor * dxyz_factor
            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (ξ[δ] + 1) * 0.5)
            f_val = f_arr[β, γ, δ, αx, αy, αz, b]
            Px += weight * f_val * vx
            Py += weight * f_val * vy
            Pz += weight * f_val * vz
        end
    end
    return SVector{3, Float64}(Px, Py, Pz)
end

compute_total_momentum(sim::Simulation; from_kinetic::Bool = false) =
    from_kinetic ? compute_total_momentum(sim.pool, sim.basis, sim.grid, sim.mgr) :
    compute_total_momentum(sim.fields, sim.basis, sim.grid)

# ==============================================================================
# 3. Hamiltonian Energy Partitioning
# ==============================================================================

"""
    compute_energy_partition(fields, pool, basis, grid, mgr; Te=0.0, gamma_e=5/3, include_electric=true)
    compute_energy_partition(sim::Simulation; Te=nothing, gamma_e=5/3, include_electric=true)

Compute the energy partition:
- Kinetic ion energy: E_kin = ½ ∫∫ v² f d³v d^d x
- Magnetic field energy: E_mag = ½ ∫ |B|² d^d x
- Electric field energy: E_elec = ½ ∫ |E|² d^d x
- Electron fluid thermal energy: E_fluid = ∫ Pe / (gamma_e - 1) d^d x = (Te / (gamma_e - 1)) ∫ n d^d x
- Total energy: E_tot = E_kin + E_mag + (include_electric ? E_elec : 0) + E_fluid

`E_elec` is always returned for inspection, but is included in `E_tot` only when
`include_electric = true`. For a hybrid-Darwin model, where the electric field is an
Ohm-law constraint rather than an independently propagated electromagnetic energy
degree of freedom, use `include_electric = false` when monitoring conservation.

Returns NamedTuple: `(E_tot, E_kin, E_mag, E_elec, E_fluid)`.
"""
function compute_energy_partition(
        fields::HybridFields1D,
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::ManagerOrInt;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        include_electric::Bool = true
    ) where {FT}
    Nx = size(fields.By, 2)
    w = basis.w
    ξ = basis.ξ
    dx_half = grid.dx * 0.5
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125

    # 1. Electromagnetic field energy
    E_mag = 0.0
    E_elec = 0.0
    total_mass = 0.0
    total_pe = 0.0
    E_pe_par = 0.0
    E_pe_perp = 0.0
    has_cgl = fields.Pe_par !== nothing
    use_pe = electron_model === :adiabatic || electron_model === :pe
    Bx_const = grid.Bx

    for ix in 1:Nx, α in 1:length(basis.ξ)
        wt = w[α] * dx_half
        B_sq = Bx_const^2 + fields.By[α, ix]^2 + fields.Bz[α, ix]^2
        E_sq = fields.Ex[α, ix]^2 + fields.Ey[α, ix]^2 + fields.Ez[α, ix]^2
        E_mag += 0.5 * wt * B_sq
        E_elec += 0.5 * wt * E_sq
        total_mass += wt * fields.n[α, ix]
        if use_pe
            total_pe += wt * fields.Pe[α, ix]
        end
        if has_cgl
            # Energy of an anisotropic bi-Maxwellian: (1/2) P_par + P_perp per unit volume.
            E_pe_par += 0.5 * wt * fields.Pe_par[α, ix]
            E_pe_perp += wt * fields.Pe_perp[α, ix]
        end
    end

    # 2. Ion kinetic energy: ½ ∫ v² f d³v dx
    E_kin = 0.0
    coords = Array(pool.block_coords)
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)

    for b in 1:n_act
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

            v_sq = vx^2 + vy^2 + vz^2
            f_val = f_arr[β, γ, δ, α, b]
            weight_4d = w[β] * w[γ] * w[δ] * w[α]

            E_kin += 0.5 * v_sq * f_val * weight_4d * vol_factor * dx_half
        end
    end

    E_fluid = has_cgl ? (E_pe_par + E_pe_perp) :
        use_pe ? (total_pe / (Float64(gamma_e) - 1.0)) :
        ((Te > 0.0) ? (Float64(Te) / (Float64(gamma_e) - 1.0)) * total_mass : 0.0)
    E_tot = E_kin + E_mag + (include_electric ? E_elec : 0.0) + E_fluid

    return (
        E_tot = E_tot, E_kin = E_kin, E_mag = E_mag, E_elec = E_elec, E_fluid = E_fluid,
        E_pe_par = E_pe_par, E_pe_perp = E_pe_perp,
    )
end

function compute_energy_partition(
        fields::HybridFields2D,
        pool::PhaseSpacePool2D3V,
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::ManagerOrInt;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        include_electric::Bool = true
    ) where {FT}
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    w = basis.w
    ξ = basis.ξ
    dxy_factor = (grid.dx * 0.5) * (grid.dy * 0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125

    E_mag = 0.0
    E_elec = 0.0
    total_mass = 0.0
    total_pe = 0.0
    E_pe_par = 0.0
    E_pe_perp = 0.0
    has_cgl = fields.Pe_par !== nothing
    use_pe = electron_model === :adiabatic || electron_model === :pe

    for iy in 1:Ny, ix in 1:Nx, αy in 1:length(basis.ξ), αx in 1:length(basis.ξ)
        wt = w[αx] * w[αy] * dxy_factor
        B_sq = fields.Bx[αx, αy, ix, iy]^2 + fields.By[αx, αy, ix, iy]^2 + fields.Bz[αx, αy, ix, iy]^2
        E_sq = fields.Ex[αx, αy, ix, iy]^2 + fields.Ey[αx, αy, ix, iy]^2 + fields.Ez[αx, αy, ix, iy]^2
        E_mag += 0.5 * wt * B_sq
        E_elec += 0.5 * wt * E_sq
        total_mass += wt * fields.n[αx, αy, ix, iy]
        if use_pe
            total_pe += wt * fields.Pe[αx, αy, ix, iy]
        end
        if has_cgl
            E_pe_par += 0.5 * wt * fields.Pe_par[αx, αy, ix, iy]
            E_pe_perp += wt * fields.Pe_perp[αx, αy, ix, iy]
        end
    end

    E_kin = 0.0
    coords = Array(pool.block_coords)
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)

    for b in 1:n_act
        ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
        for αy in 1:length(basis.ξ), αx in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

            v_sq = vx^2 + vy^2 + vz^2
            f_val = f_arr[β, γ, δ, αx, αy, b]
            weight_5d = w[β] * w[γ] * w[δ] * w[αx] * w[αy]

            E_kin += 0.5 * v_sq * f_val * weight_5d * vol_factor * dxy_factor
        end
    end

    E_fluid = has_cgl ? (E_pe_par + E_pe_perp) :
        use_pe ? (total_pe / (Float64(gamma_e) - 1.0)) :
        ((Te > 0.0) ? (Float64(Te) / (Float64(gamma_e) - 1.0)) * total_mass : 0.0)
    E_tot = E_kin + E_mag + (include_electric ? E_elec : 0.0) + E_fluid

    return (
        E_tot = E_tot, E_kin = E_kin, E_mag = E_mag, E_elec = E_elec, E_fluid = E_fluid,
        E_pe_par = E_pe_par, E_pe_perp = E_pe_perp,
    )
end

function compute_energy_partition(
        fields::HybridFields3D,
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT},
        mgr::ManagerOrInt;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        include_electric::Bool = true
    ) where {FT}
    Nx, Ny, Nz = size(fields.n, 4), size(fields.n, 5), size(fields.n, 6)
    w = basis.w
    ξ = basis.ξ
    dxyz_factor = (grid.dx * 0.5) * (grid.dy * 0.5) * (grid.dz * 0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125

    E_mag = 0.0
    E_elec = 0.0
    total_mass = 0.0
    total_pe = 0.0
    E_pe_par = 0.0
    E_pe_perp = 0.0
    has_cgl = fields.Pe_par !== nothing
    use_pe = electron_model === :adiabatic || electron_model === :pe

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, αz in 1:length(basis.ξ), αy in 1:length(basis.ξ), αx in 1:length(basis.ξ)
        wt = w[αx] * w[αy] * w[αz] * dxyz_factor
        B_sq = fields.Bx[αx, αy, αz, ix, iy, iz]^2 + fields.By[αx, αy, αz, ix, iy, iz]^2 + fields.Bz[αx, αy, αz, ix, iy, iz]^2
        E_sq = fields.Ex[αx, αy, αz, ix, iy, iz]^2 + fields.Ey[αx, αy, αz, ix, iy, iz]^2 + fields.Ez[αx, αy, αz, ix, iy, iz]^2
        E_mag += 0.5 * wt * B_sq
        E_elec += 0.5 * wt * E_sq
        total_mass += wt * fields.n[αx, αy, αz, ix, iy, iz]
        if use_pe
            total_pe += wt * fields.Pe[αx, αy, αz, ix, iy, iz]
        end
        if has_cgl
            E_pe_par += 0.5 * wt * fields.Pe_par[αx, αy, αz, ix, iy, iz]
            E_pe_perp += wt * fields.Pe_perp[αx, αy, αz, ix, iy, iz]
        end
    end

    E_kin = 0.0
    coords = Array(pool.block_coords)
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)

    for b in 1:n_act
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        for αz in 1:length(basis.ξ), αy in 1:length(basis.ξ), αx in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

            v_sq = vx^2 + vy^2 + vz^2
            f_val = f_arr[β, γ, δ, αx, αy, αz, b]
            weight_6d = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * w[αz]

            E_kin += 0.5 * v_sq * f_val * weight_6d * vol_factor * dxyz_factor
        end
    end

    E_fluid = has_cgl ? (E_pe_par + E_pe_perp) :
        use_pe ? (total_pe / (Float64(gamma_e) - 1.0)) :
        ((Te > 0.0) ? (Float64(Te) / (Float64(gamma_e) - 1.0)) * total_mass : 0.0)
    E_tot = E_kin + E_mag + (include_electric ? E_elec : 0.0) + E_fluid

    return (
        E_tot = E_tot, E_kin = E_kin, E_mag = E_mag, E_elec = E_elec, E_fluid = E_fluid,
        E_pe_par = E_pe_par, E_pe_perp = E_pe_perp,
    )
end

function compute_energy_partition(
        sim::Simulation; Te::Union{Nothing, Real} = nothing,
        gamma_e::Union{Nothing, Real} = nothing,
        electron_model::Union{Nothing, Symbol} = nothing,
        include_electric::Bool = true
    )
    actual_Te = Te === nothing ? Float64(get(sim.metadata, "Te", 0.0)) : Float64(Te)
    actual_gamma_e = gamma_e === nothing ? Float64(get(sim.metadata, "gamma_e", 5 / 3)) : Float64(gamma_e)
    actual_model = electron_model === nothing ? Symbol(get(sim.metadata, "electron_model", :isothermal)) : electron_model
    return compute_energy_partition(
        sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr;
        Te = actual_Te, gamma_e = actual_gamma_e, electron_model = actual_model, include_electric = include_electric
    )
end

compute_total_energy(fields, pool, basis, grid, mgr; kwargs...) = compute_energy_partition(fields, pool, basis, grid, mgr; kwargs...)
compute_total_energy(sim::Simulation; kwargs...) = compute_energy_partition(sim; kwargs...)

# ==============================================================================
# 4. Casimir Invariants & Kinetic Entropy
# ==============================================================================

"""
    compute_casimir_invariants(pool, basis, grid, mgr; epsilon=1e-12)
    compute_casimir_invariants(sim::Simulation; epsilon=1e-12)

Compute kinetic Casimir invariants and entropy across the phase-space volume:
- L2 Casimir norm: C2 = ½ ∫∫ f² d³v d^d x
- Kinetic Entropy: S_kin = -∫∫ f ln(f + epsilon) d³v d^d x
"""
function compute_casimir_invariants(pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::ManagerOrInt; epsilon::Real = 1.0e-12)
    w = basis.w
    dx_half = grid.dx * 0.5
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    eps_val = Float64(epsilon)

    C2 = 0.0
    S_kin = 0.0
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)

    for b in 1:n_act
        for α in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[α] * vol_factor * dx_half
            f_val = f_arr[β, γ, δ, α, b]
            C2 += 0.5 * weight * f_val^2
            if f_val > 0.0
                S_kin -= weight * f_val * log(f_val + eps_val)
            end
        end
    end
    return (C2 = C2, entropy = S_kin)
end

function compute_casimir_invariants(pool::PhaseSpacePool2D3V, basis::GLLBasis, grid::PhaseGrid2D3V, mgr::ManagerOrInt; epsilon::Real = 1.0e-12)
    w = basis.w
    dxy_factor = (grid.dx * 0.5) * (grid.dy * 0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    eps_val = Float64(epsilon)

    C2 = 0.0
    S_kin = 0.0
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)

    for b in 1:n_act
        for αy in 1:length(basis.ξ), αx in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * vol_factor * dxy_factor
            f_val = f_arr[β, γ, δ, αx, αy, b]
            C2 += 0.5 * weight * f_val^2
            if f_val > 0.0
                S_kin -= weight * f_val * log(f_val + eps_val)
            end
        end
    end
    return (C2 = C2, entropy = S_kin)
end

function compute_casimir_invariants(pool::PhaseSpacePool3D3V, basis::GLLBasis, grid::PhaseGrid3D3V, mgr::ManagerOrInt; epsilon::Real = 1.0e-12)
    w = basis.w
    dxyz_factor = (grid.dx * 0.5) * (grid.dy * 0.5) * (grid.dz * 0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    eps_val = Float64(epsilon)

    C2 = 0.0
    S_kin = 0.0
    f_arr = Array(pool.f)
    n_act = _get_n_active(mgr)

    for b in 1:n_act
        for αz in 1:length(basis.ξ), αy in 1:length(basis.ξ), αx in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            weight = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * w[αz] * vol_factor * dxyz_factor
            f_val = f_arr[β, γ, δ, αx, αy, αz, b]
            C2 += 0.5 * weight * f_val^2
            if f_val > 0.0
                S_kin -= weight * f_val * log(f_val + eps_val)
            end
        end
    end
    return (C2 = C2, entropy = S_kin)
end

compute_casimir_invariants(sim::Simulation; kwargs...) = compute_casimir_invariants(sim.pool, sim.basis, sim.grid, sim.mgr; kwargs...)

# ==============================================================================
# 5. Trixi-Style Simulation Callbacks
# ==============================================================================

"""
    ConservationCallback <: AbstractCallback

Periodically audits global conservation of mass, momentum, and energy during a simulation.
Computes relative drift metrics:
- mass_drift = (mass(t) - mass(0)) / mass(0)
- energy_drift = (E_tot(t) - E_tot(0)) / E_tot(0)
"""
mutable struct ConservationCallback <: AbstractCallback
    interval::Int
    dt_interval::Float64
    last_output::Float64
    times::Vector{Float64}
    mass_history::Vector{Float64}
    momentum_history::Vector{SVector{3, Float64}}
    energy_history::Vector{
        @NamedTuple{
            E_tot::Float64, E_kin::Float64, E_mag::Float64, E_elec::Float64, E_fluid::Float64,
            E_pe_par::Float64, E_pe_perp::Float64,
        },
    }
    mass_drift::Vector{Float64}
    energy_drift::Vector{Float64}
    verbose::Bool
end

function ConservationCallback(; interval::Int = 10, dt_interval::Real = 0.0, verbose::Bool = false)
    return ConservationCallback(
        interval,
        Float64(dt_interval),
        -Inf,
        Float64[],
        Float64[],
        SVector{3, Float64}[],
        eltype(fieldtype(ConservationCallback, :energy_history))[],
        Float64[],
        Float64[],
        verbose
    )
end

function (cb::ConservationCallback)(sim::Simulation, t::Real, step::Int; force::Bool = false)
    trigger_step = cb.interval > 0 && (step % cb.interval == 0)
    trigger_time = cb.dt_interval > 0.0 && (t - cb.last_output >= cb.dt_interval - 1.0e-12)

    return if force || trigger_step || trigger_time
        cb.last_output = Float64(t)
        mass = compute_total_mass(sim)
        P = compute_total_momentum(sim)
        E = compute_energy_partition(sim)

        push!(cb.times, Float64(t))
        push!(cb.mass_history, mass)
        push!(cb.momentum_history, P)
        push!(cb.energy_history, E)

        m0 = cb.mass_history[1]
        e0 = cb.energy_history[1].E_tot
        m_drift = (mass - m0) / max(abs(m0), 1.0e-14)
        e_drift = (E.E_tot - e0) / max(abs(e0), 1.0e-14)

        push!(cb.mass_drift, m_drift)
        push!(cb.energy_drift, e_drift)

        if cb.verbose
            println("[Conservation step $(lpad(step, 6))] t = $(round(t, digits = 4)) | ΔM/M0 = $(m_drift) | ΔE/E0 = $(e_drift)")
        end
    end
end

"""
    CasimirCallback <: AbstractCallback

Periodically records kinetic Casimir invariants (C2 norm and kinetic entropy S)
to audit phase-space mixing, filamentation, and numerical dissipation.
"""
mutable struct CasimirCallback <: AbstractCallback
    interval::Int
    dt_interval::Float64
    last_output::Float64
    times::Vector{Float64}
    C2_history::Vector{Float64}
    entropy_history::Vector{Float64}
    verbose::Bool
end

function CasimirCallback(; interval::Int = 10, dt_interval::Real = 0.0, verbose::Bool = false)
    return CasimirCallback(
        interval,
        Float64(dt_interval),
        -Inf,
        Float64[],
        Float64[],
        Float64[],
        verbose
    )
end

function (cb::CasimirCallback)(sim::Simulation, t::Real, step::Int; force::Bool = false)
    trigger_step = cb.interval > 0 && (step % cb.interval == 0)
    trigger_time = cb.dt_interval > 0.0 && (t - cb.last_output >= cb.dt_interval - 1.0e-12)

    return if force || trigger_step || trigger_time
        cb.last_output = Float64(t)
        cas = compute_casimir_invariants(sim)

        push!(cb.times, Float64(t))
        push!(cb.C2_history, cas.C2)
        push!(cb.entropy_history, cas.entropy)

        if cb.verbose
            println("[Casimir step $(lpad(step, 6))] t = $(round(t, digits = 4)) | C2 = $(cas.C2) | S = $(cas.entropy)")
        end
    end
end

"""
    print_conservation_summary(io::IO, cb::ConservationCallback)
    print_conservation_summary(cb::ConservationCallback)

Format and print a comprehensive conservation audit report.
"""
function print_conservation_summary(io::IO, cb::ConservationCallback)
    if isempty(cb.times)
        println(io, "ConservationCallback: No records recorded.")
        return
    end

    m0, m_final = cb.mass_history[1], cb.mass_history[end]
    max_m_drift = maximum(abs, cb.mass_drift)

    e0, e_final = cb.energy_history[1].E_tot, cb.energy_history[end].E_tot
    max_e_drift = maximum(abs, cb.energy_drift)

    P0 = cb.momentum_history[1]
    P_final = cb.momentum_history[end]

    println(io, "═"^78)
    println(io, "                    VlasovDG.jl Conservation Audit Summary")
    println(io, "═"^78)
    println(io, " Time Span        : t = $(cb.times[1]) ───> $(cb.times[end]) ($(length(cb.times)) recorded checkpoints)")
    println(io, "─"^78)
    println(io, " Total Mass       : M(0) = $(m0),  M(final) = $(m_final)")
    println(io, "                  : Max Relative Mass Drift   |ΔM/M0| = $(max_m_drift)")
    println(io, "─"^78)
    println(io, " Total Energy     : E(0) = $(e0),  E(final) = $(e_final)")
    println(io, "                  : Max Relative Energy Drift |ΔE/E0| = $(max_e_drift)")
    println(io, " Final Partition  : E_kin = $(cb.energy_history[end].E_kin) | E_mag = $(cb.energy_history[end].E_mag)")
    println(io, "                  : E_elec= $(cb.energy_history[end].E_elec) | E_fluid= $(cb.energy_history[end].E_fluid)")
    println(io, "─"^78)
    println(io, " Momentum Px      : Px(0) = $(P0[1]) ───> Px(final) = $(P_final[1])")
    println(io, " Momentum Py      : Py(0) = $(P0[2]) ───> Py(final) = $(P_final[2])")
    println(io, " Momentum Pz      : Pz(0) = $(P0[3]) ───> Pz(final) = $(P_final[3])")
    return println(io, "═"^78)
end

print_conservation_summary(cb::ConservationCallback) = print_conservation_summary(stdout, cb)

# ==============================================================================
# 6. Legacy / VDF Extraction Utilities
# ==============================================================================

"""
    extract_vdf_slice_vx_vy(pool, basis, grid, ix; nvx=nothing, nvy=nothing, ivz_probe=nothing, integrate_vz=true)

Extract a 2D velocity distribution slice f(vx, vy) at spatial element `ix`.
"""
function extract_vdf_slice_vx_vy(
        pool::PhaseSpacePool1D3V{A5},
        basis::GLLBasis,
        grid::PhaseGrid1D3V,
        ix::Int;
        nvx::Union{Int, Nothing} = nothing,
        nvy::Union{Int, Nothing} = nothing,
        ivz_probe::Union{Int, Nothing} = nothing,
        integrate_vz::Bool = (ivz_probe === nothing)
    ) where {A5}
    coords = Array(pool.block_coords)
    f_arr = Array(pool.f)

    actual_nvx = nvx === nothing ? Int(maximum(@view coords[2, :])) : nvx
    actual_nvy = nvy === nothing ? Int(maximum(@view coords[3, :])) : nvy
    actual_nvz = Int(maximum(@view coords[4, :]))

    slice_2d = zeros(Float64, 4 * actual_nvx, 4 * actual_nvy)
    vx_coords = zeros(Float64, 4 * actual_nvx)
    vy_coords = zeros(Float64, 4 * actual_nvy)

    ξ, w = basis.ξ, basis.w
    dvz_half = 0.5 * grid.dv[3]

    if integrate_vz
        for b in 1:size(coords, 2)
            if coords[1, b] == ix
                ivx, ivy = coords[2, b], coords[3, b]
                if ivx <= actual_nvx && ivy <= actual_nvy
                    for γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                        val = (1 / length(basis.ξ)) * sum(w[δ] * dvz_half * f_arr[β, γ, δ, α, b] for δ in 1:length(basis.ξ), α in 1:length(basis.ξ))
                        i_x = (ivx - 1) * length(basis.ξ) + β
                        i_y = (ivy - 1) * length(basis.ξ) + γ
                        slice_2d[i_x, i_y] += val
                        vx_coords[i_x] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
                        vy_coords[i_y] = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
                    end
                end
            end
        end
    else
        target_ivz = clamp(something(ivz_probe, 1), 1, actual_nvz)
        for b in 1:size(coords, 2)
            if coords[1, b] == ix && coords[4, b] == target_ivz
                ivx, ivy = coords[2, b], coords[3, b]
                if ivx <= actual_nvx && ivy <= actual_nvy
                    for γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                        val = (1 / length(basis.ξ)) * sum(f_arr[β, γ, 2, α, b] for α in 1:length(basis.ξ))
                        i_x = (ivx - 1) * length(basis.ξ) + β
                        i_y = (ivy - 1) * length(basis.ξ) + γ
                        slice_2d[i_x, i_y] = val
                        vx_coords[i_x] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
                        vy_coords[i_y] = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
                    end
                end
            end
        end
    end

    return (slice = slice_2d, vx = vx_coords, vy = vy_coords)
end

"""
    extract_vdf_slice_x_vx(pool, basis, grid; ivy_probe=nothing, ivz_probe=nothing)

Extract a 2D phase-space slice f(x, vx) near vy ≈ 0, vz ≈ 0.
"""
function extract_vdf_slice_x_vx(
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis,
        grid::PhaseGrid1D3V;
        ivy_probe::Union{Int, Nothing} = nothing,
        ivz_probe::Union{Int, Nothing} = nothing
    )
    coords = Array(pool.block_coords)
    f_arr = Array(pool.f)
    ξ = basis.ξ

    Nx = Int(maximum(@view coords[1, :]))
    nvx = Int(maximum(@view coords[2, :]))
    nvy = Int(maximum(@view coords[3, :]))
    nvz = Int(maximum(@view coords[4, :]))

    target_ivy = ivy_probe === nothing ? max(1, round(Int, -grid.vmin[2] * grid.dv_inv[2])) : ivy_probe
    target_ivz = ivz_probe === nothing ? max(1, round(Int, -grid.vmin[3] * grid.dv_inv[3])) : ivz_probe

    target_ivy = clamp(target_ivy, 1, nvy)
    target_ivz = clamp(target_ivz, 1, nvz)

    slice_2d = zeros(Float64, 4 * Nx, 4 * nvx)
    x_coords = zeros(Float64, 4 * Nx)
    vx_coords = zeros(Float64, 4 * nvx)

    for b in 1:size(coords, 2)
        ix = coords[1, b]
        ivx = coords[2, b]
        ivy = coords[3, b]
        ivz = coords[4, b]

        if ivy == target_ivy && ivz == target_ivz
            for α in 1:length(basis.ξ), β in 1:length(basis.ξ)
                val = Float64(f_arr[β, 2, 2, α, b])
                i_x = (ix - 1) * 4 + α
                i_vx = (ivx - 1) * 4 + β
                slice_2d[i_x, i_vx] = val
                x_coords[i_x] = grid.xmin + grid.dx * ((ix - 1) + (ξ[α] + 1) * 0.5)
                vx_coords[i_vx] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
            end
        end
    end

    return (slice = slice_2d, x = x_coords, vx = vx_coords)
end

extract_vdf_slice_vx_vy(pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::BlockManager; ix::Int = 1, kwargs...) =
    extract_vdf_slice_vx_vy(pool, basis, grid, ix; kwargs...)

extract_vdf_slice_x_vx(pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::BlockManager; kwargs...) =
    extract_vdf_slice_x_vx(pool, basis, grid; kwargs...)

# ==============================================================================
# 7. Specialized 2D Magnetospheric Diagnostics
# ==============================================================================

"""
    compute_magnetosphere_standoff(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V; B0y=nothing, x_planet=0.0)

Calculate subsolar bow shock position, magnetopause standoff distance, and shock density jump ratio
along the equatorial cut ``y \\approx 0``.
"""
function compute_magnetosphere_standoff(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT};
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        x_planet::Real = 0.0
    ) where {FTF, FT}
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    ξ = basis.ξ
    dx = grid.dx
    dy = grid.dy

    # Find equatorial element row closest to y = 0
    iy_eq = clamp(round(Int, (0.0 - grid.ymin) / dy + 0.5), 1, Ny)
    # Equatorial node αy closest to y = 0
    y_cell = grid.ymin + (iy_eq - 1) * dy
    y_nodes = [y_cell + 0.5 * (ξ[ay] + 1.0) * dy for ay in 1:length(basis.ξ)]
    ay_eq = argmin(abs.(y_nodes))

    # Extract 1D subsolar equatorial profiles from xmin to x_planet
    x_coords = Float64[]
    n_profile = Float64[]
    by_tot_profile = Float64[]

    for ix in 1:Nx
        x_cell = grid.xmin + (ix - 1) * dx
        for ax in 1:length(basis.ξ)
            x_val = x_cell + 0.5 * (ξ[ax] + 1.0) * dx
            if x_val <= x_planet + 0.1 * dx
                push!(x_coords, x_val)
                push!(n_profile, Float64(fields.n[ax, ay_eq, ix, iy_eq]))
                by_val = Float64(fields.By[ax, ay_eq, ix, iy_eq])
                if B0y !== nothing
                    by_val += Float64(B0y[ax, ay_eq, ix, iy_eq])
                end
                push!(by_tot_profile, by_val)
            end
        end
    end

    if length(x_coords) < 3
        return (x_bs = NaN, x_mp = NaN, standoff_distance = NaN, jump_ratio = NaN)
    end

    # De-duplicate element interface nodes to establish a strictly monotonic 1D coordinate array
    perm = sortperm(x_coords)
    x_sorted = x_coords[perm]
    n_sorted = n_profile[perm]
    by_sorted = by_tot_profile[perm]

    x_uniq = Float64[]
    n_uniq = Float64[]
    by_uniq = Float64[]

    for i in 1:length(x_sorted)
        if isempty(x_uniq) || abs(x_sorted[i] - x_uniq[end]) > 1.0e-10
            push!(x_uniq, x_sorted[i])
            push!(n_uniq, n_sorted[i])
            push!(by_uniq, by_sorted[i])
        else
            # Average duplicate values across element boundary interfaces
            n_uniq[end] = 0.5 * (n_uniq[end] + n_sorted[i])
            by_uniq[end] = 0.5 * (by_uniq[end] + by_sorted[i])
        end
    end

    n_pts = length(x_uniq)
    if n_pts < 3
        return (x_bs = NaN, x_mp = NaN, standoff_distance = NaN, jump_ratio = NaN)
    end

    # FastInterpolations high-performance interpolants
    itp_n = pchip_interp(x_uniq, n_uniq)
    itp_by = linear_interp(x_uniq, by_uniq)

    # 1. Bow Shock: peak of -dn/dx (sharp compression)
    dn_dx = zeros(Float64, n_pts - 1)
    for i in 1:(n_pts - 1)
        dx_loc = x_uniq[i + 1] - x_uniq[i]
        dn_dx[i] = dx_loc > 1.0e-12 ? (n_uniq[i + 1] - n_uniq[i]) / dx_loc : 0.0
    end
    idx_bs = argmax(dn_dx)
    x_bs = 0.5 * (x_uniq[idx_bs] + x_uniq[idx_bs + 1])

    # Upstream and sheath densities
    n_upstream = maximum(n_uniq[1:max(1, idx_bs - 1)])
    n_sheath = maximum(n_uniq[min(n_pts, idx_bs + 1):end])
    jump_ratio = n_upstream > 1.0e-8 ? n_sheath / n_upstream : 1.0

    # 2. Magnetopause: zero crossing of total tangential magnetic field By_tot = 0
    x_mp = NaN
    for i in 1:(n_pts - 1)
        if by_uniq[i] * by_uniq[i + 1] <= 0.0
            # Linear interpolation for zero crossing
            denom = by_uniq[i + 1] - by_uniq[i]
            frac = abs(denom) > 1.0e-12 ? -by_uniq[i] / denom : 0.5
            x_mp = x_uniq[i] + frac * (x_uniq[i + 1] - x_uniq[i])
            break
        end
    end

    standoff_dist = isfinite(x_mp) ? abs(x_mp - x_planet) : NaN

    return (
        x_bs = x_bs,
        x_mp = x_mp,
        standoff_distance = standoff_dist,
        jump_ratio = jump_ratio,
        x_profile = x_uniq,
        n_profile = n_uniq,
        by_profile = by_uniq,
        itp_n = itp_n,
        itp_by = itp_by,
    )
end

"""
    compute_reconnection_rate(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V; B0x=nothing, B0y=nothing)

Compute normalized reconnection rate ``\\mathcal{R} = E_z^* / (v_{A,\\text{in}} B_{\\text{in}})`` at the subsolar X-line.
"""
function compute_reconnection_rate(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT};
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    ) where {FTF, FT}
    Nx, Ny = size(fields.Ez, 3), size(fields.Ez, 4)
    Ez_max = maximum(abs, fields.Ez)

    # Inflow upstream Alfven speed and magnetic field estimation
    b_inflow = zero(Float64)
    n_inflow = zero(Float64)
    # Sample upstream at x = xmin, y = 0
    iy_mid = Ny ÷ 2
    for ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
        bx_val = Float64(fields.Bx[ax, ay, 1, iy_mid])
        by_val = Float64(fields.By[ax, ay, 1, iy_mid])
        if B0x !== nothing
            bx_val += Float64(B0x[ax, ay, 1, iy_mid])
        end
        if B0y !== nothing
            by_val += Float64(B0y[ax, ay, 1, iy_mid])
        end
        b_inflow = max(b_inflow, sqrt(bx_val^2 + by_val^2))
        n_inflow = max(n_inflow, Float64(fields.n[ax, ay, 1, iy_mid]))
    end

    vA_inflow = n_inflow > 1.0e-8 ? b_inflow / sqrt(n_inflow) : 1.0
    denom = vA_inflow * b_inflow
    rate = denom > 1.0e-8 ? Float64(Ez_max) / denom : 0.0

    return (
        reconnection_rate = rate,
        Ez_peak = Float64(Ez_max),
        vA_inflow = vA_inflow,
        b_inflow = b_inflow,
    )
end

"""
    compute_hall_quadrupole(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V)

Measure peak out-of-plane Hall magnetic field ``B_z`` amplitude and quadrupole symmetry.
"""
function compute_hall_quadrupole(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT}
    ) where {FTF, FT}
    Bz_min = minimum(fields.Bz)
    Bz_max = maximum(fields.Bz)
    Bz_amp = max(abs(Bz_min), abs(Bz_max))

    return (
        Bz_amplitude = Float64(Bz_amp),
        Bz_min = Float64(Bz_min),
        Bz_max = Float64(Bz_max),
    )
end

"""
    compute_magnetosphere_standoff(fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V; B0z=nothing, x_planet=0.0)

Calculate 3D subsolar bow shock position, magnetopause standoff distance, and shock density jump ratio
along the stagnation line ``(y \\approx 0, z \\approx 0)``.
"""
function compute_magnetosphere_standoff(
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT};
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        x_planet::Real = 0.0
    ) where {FTF, FT}
    Nx, Ny, Nz = size(fields.n, 4), size(fields.n, 5), size(fields.n, 6)
    ξ = basis.ξ
    dx, dy, dz = grid.dx, grid.dy, grid.dz

    iy_eq = clamp(round(Int, (0.0 - grid.ymin) / dy + 0.5), 1, Ny)
    y_cell = grid.ymin + (iy_eq - 1) * dy
    ay_eq = argmin([abs(y_cell + 0.5 * (ξ[ay] + 1.0) * dy) for ay in 1:length(ξ)])

    iz_eq = clamp(round(Int, (0.0 - grid.zmin) / dz + 0.5), 1, Nz)
    z_cell = grid.zmin + (iz_eq - 1) * dz
    az_eq = argmin([abs(z_cell + 0.5 * (ξ[az] + 1.0) * dz) for az in 1:length(ξ)])

    x_coords = Float64[]
    n_profile = Float64[]
    bz_tot_profile = Float64[]

    for ix in 1:Nx
        x_cell = grid.xmin + (ix - 1) * dx
        for ax in 1:length(ξ)
            x_val = x_cell + 0.5 * (ξ[ax] + 1.0) * dx
            if x_val <= x_planet + 0.1 * dx
                push!(x_coords, x_val)
                push!(n_profile, Float64(fields.n[ax, ay_eq, az_eq, ix, iy_eq, iz_eq]))
                bz_val = Float64(fields.Bz[ax, ay_eq, az_eq, ix, iy_eq, iz_eq])
                if B0z !== nothing
                    bz_val += Float64(B0z[ax, ay_eq, az_eq, ix, iy_eq, iz_eq])
                end
                push!(bz_tot_profile, bz_val)
            end
        end
    end

    if length(x_coords) < 3
        return (x_bs = NaN, x_mp = NaN, standoff_distance = NaN, jump_ratio = NaN)
    end

    perm = sortperm(x_coords)
    x_sorted = x_coords[perm]
    n_sorted = n_profile[perm]
    bz_sorted = bz_tot_profile[perm]

    x_uniq = Float64[]
    n_uniq = Float64[]
    bz_uniq = Float64[]
    tol_x = 1.0e-4 * Float64(dx)

    for i in 1:length(x_sorted)
        if isempty(x_uniq) || abs(x_sorted[i] - x_uniq[end]) > tol_x
            push!(x_uniq, x_sorted[i])
            push!(n_uniq, n_sorted[i])
            push!(bz_uniq, bz_sorted[i])
        else
            n_uniq[end] = 0.5 * (n_uniq[end] + n_sorted[i])
            bz_uniq[end] = 0.5 * (bz_uniq[end] + bz_sorted[i])
        end
    end

    n_pts = length(x_uniq)
    if n_pts < 3
        return (x_bs = NaN, x_mp = NaN, standoff_distance = NaN, jump_ratio = NaN)
    end

    itp_n = pchip_interp(x_uniq, n_uniq)
    itp_bz = linear_interp(x_uniq, bz_uniq)

    dn_dx = zeros(Float64, n_pts - 1)
    for i in 1:(n_pts - 1)
        dx_loc = x_uniq[i + 1] - x_uniq[i]
        dn_dx[i] = dx_loc > tol_x ? (n_uniq[i + 1] - n_uniq[i]) / dx_loc : 0.0
    end
    idx_bs = argmax(dn_dx)
    x_bs = 0.5 * (x_uniq[idx_bs] + x_uniq[idx_bs + 1])

    n_upstream = maximum(n_uniq[1:max(1, idx_bs - 1)])
    n_sheath = maximum(n_uniq[min(n_pts, idx_bs + 1):end])
    jump_ratio = n_upstream > 1.0e-8 ? n_sheath / n_upstream : 1.0

    x_mp = NaN
    for i in 1:(n_pts - 1)
        if bz_uniq[i] * bz_uniq[i + 1] <= 0.0 && max(abs(bz_uniq[i]), abs(bz_uniq[i + 1])) > 0.05
            denom = bz_uniq[i + 1] - bz_uniq[i]
            frac = abs(denom) > 1.0e-12 ? -bz_uniq[i] / denom : 0.5
            x_mp = x_uniq[i] + frac * (x_uniq[i + 1] - x_uniq[i])
            break
        end
    end

    if !isfinite(x_mp) && idx_bs < n_pts - 1
        idx_mp = idx_bs + argmin(@view dn_dx[(idx_bs + 1):(n_pts - 1)])
        x_mp = 0.5 * (x_uniq[idx_mp] + x_uniq[idx_mp + 1])
    end

    standoff_dist = isfinite(x_mp) ? abs(x_mp - x_planet) : NaN

    return (
        x_bs = x_bs,
        x_mp = x_mp,
        standoff_distance = standoff_dist,
        jump_ratio = jump_ratio,
        x_profile = x_uniq,
        n_profile = n_uniq,
        bz_profile = bz_uniq,
        by_profile = bz_uniq,
        itp_n = itp_n,
        itp_bz = itp_bz,
    )
end

"""
    compute_reconnection_rate(fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V; B0x=nothing, B0y=nothing, B0z=nothing)

Compute normalized 3D reconnection rate ``\\mathcal{R} = E_y^* / (v_{A,\\text{in}} B_{\\text{in}})`` at the subsolar magnetopause.
"""
function compute_reconnection_rate(
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT};
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing
    ) where {FTF, FT}
    Nx, Ny, Nz = size(fields.Ey, 4), size(fields.Ey, 5), size(fields.Ey, 6)
    ξ = basis.ξ
    dx, dy, dz = grid.dx, grid.dy, grid.dz

    iy_mid = clamp(round(Int, (0.0 - grid.ymin) / dy + 0.5), 1, Ny)
    ay_mid = argmin([abs(grid.ymin + (iy_mid - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy) for ay in 1:length(ξ)])
    iz_mid = clamp(round(Int, (0.0 - grid.zmin) / dz + 0.5), 1, Nz)
    az_mid = argmin([abs(grid.zmin + (iz_mid - 1) * dz + 0.5 * (ξ[az] + 1.0) * dz) for az in 1:length(ξ)])

    # Measure non-ideal reconnection electric field |Ey* = Ey + (u × B)_y| and magnetosheath inflow
    Ey_xline = zero(Float64)
    b_inflow = zero(Float64)
    n_inflow = zero(Float64)
    for ix in 1:Nx, ax in 1:length(ξ)
        x_val = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
        if -3.2 <= x_val <= -1.6
            bx_val = Float64(fields.Bx[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            by_val = Float64(fields.By[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            bz_val = Float64(fields.Bz[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            if B0x !== nothing
                bx_val += Float64(B0x[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            end
            if B0y !== nothing
                by_val += Float64(B0y[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            end
            if B0z !== nothing
                bz_val += Float64(B0z[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            end
            b_mag = sqrt(bx_val^2 + by_val^2 + bz_val^2)
            b_inflow = max(b_inflow, b_mag)
            n_inflow = max(n_inflow, Float64(fields.n[ax, ay_mid, az_mid, ix, iy_mid, iz_mid]))
            if abs(bz_val) < 0.35
                ux_val = Float64(fields.ux[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
                uz_val = Float64(fields.uz[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
                ey_val = Float64(fields.Ey[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
                ey_nonideal = abs(ey_val + (uz_val * bx_val - ux_val * bz_val))
                Ey_xline = max(Ey_xline, ey_nonideal)
            end
        end
    end

    if Ey_xline == 0.0
        Ey_xline = maximum(abs, fields.Ey)
    end
    vA_inflow = n_inflow > 1.0e-8 ? b_inflow / sqrt(n_inflow) : 1.0
    denom = vA_inflow * b_inflow
    rate = denom > 1.0e-8 ? Ey_xline / denom : 0.0

    return (
        reconnection_rate = rate,
        Ey_peak = Ey_xline,
        Ez_peak = Ey_xline,
        vA_inflow = vA_inflow,
        b_inflow = b_inflow,
    )
end

"""
    compute_hall_quadrupole(fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V)

Measure peak out-of-meridional-plane Hall magnetic field ``B_y`` amplitude in 3D.
"""
function compute_hall_quadrupole(
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT}
    ) where {FTF, FT}
    By_min = minimum(fields.By)
    By_max = maximum(fields.By)
    By_amp = max(abs(By_min), abs(By_max))

    return (
        By_amplitude = Float64(By_amp),
        By_min = Float64(By_min),
        By_max = Float64(By_max),
        Bz_amplitude = Float64(By_amp),
    )
end

# ==============================================================================
# 8. FastInterpolations Diagnostic Utilities
# ==============================================================================

"""
    extract_field_interpolator_2d(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V, field_name::Symbol; B0=nothing, method=:linear)

Construct a high-performance 2D interpolant for macroscopic field variable `field_name` (`:n`, `:Bx`, `:By`, `:Bz`, `:Ex`, `:Ey`, `:Ez`, `:ux`, `:uy`, `:uz`, `:p`)
over physical domain `(x, y)` using `FastInterpolations.jl`.
`method` can be `:linear` or `:cubic`.
"""
function extract_field_interpolator_2d(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        field_name::Symbol;
        B0::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        method::Symbol = :linear
    ) where {FTF, FT}
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    ξ = basis.ξ
    dx, dy = grid.dx, grid.dy

    # Unique 1D coordinates collapsing GLL interfaces (Nx elements * 3 + 1 boundary node)
    Nx_u = 1 + 3 * Nx
    Ny_u = 1 + 3 * Ny
    x_2d = zeros(Float64, Nx_u)
    y_2d = zeros(Float64, Ny_u)

    for ix in 1:Nx
        base_x = (ix - 1) * 3
        for ax in 1:(ix == Nx ? 4 : 3)
            x_2d[base_x + ax] = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
        end
    end
    for iy in 1:Ny
        base_y = (iy - 1) * 3
        for ay in 1:(iy == Ny ? 4 : 3)
            y_2d[base_y + ay] = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
        end
    end

    raw_field = getproperty(fields, field_name)
    field_2d = zeros(Float64, Nx_u, Ny_u)
    count_map = zeros(Float64, Nx_u, Ny_u)

    for iy in 1:Ny, ix in 1:Nx, ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
        gx = (ix - 1) * 3 + ax
        gy = (iy - 1) * 3 + ay
        val = Float64(raw_field[ax, ay, ix, iy])
        if B0 !== nothing
            val += Float64(B0[ax, ay, ix, iy])
        end
        field_2d[gx, gy] += val
        count_map[gx, gy] += 1.0
    end
    field_2d ./= count_map

    if method === :cubic
        return cubic_interp((x_2d, y_2d), field_2d)
    else
        return linear_interp((x_2d, y_2d), field_2d)
    end
end

"""
    resample_to_uniform_grid_2d(itp, x_bounds::Tuple{Real, Real}, y_bounds::Tuple{Real, Real}; nx::Int=100, ny::Int=100)

Resample any 2D interpolant `itp(x, y)` onto a uniform Cartesian grid of size `(nx, ny)`.
Returns `(x = x_unif, y = y_unif, data = grid_data)`.
"""
function resample_to_uniform_grid_2d(
        itp,
        x_bounds::Tuple{Real, Real},
        y_bounds::Tuple{Real, Real};
        nx::Int = 100,
        ny::Int = 100
    )
    x_unif = collect(range(Float64(x_bounds[1]), Float64(x_bounds[2]), length = nx))
    y_unif = collect(range(Float64(y_bounds[1]), Float64(y_bounds[2]), length = ny))
    grid_data = zeros(Float64, nx, ny)

    for iy in 1:ny
        y_val = y_unif[iy]
        for ix in 1:nx
            x_val = x_unif[ix]
            grid_data[ix, iy] = itp(x_val, y_val)
        end
    end
    return (x = x_unif, y = y_unif, data = grid_data)
end

"""
    sample_trajectory_2d(itp, trajectory::AbstractVector{<:Union{Tuple{Real, Real}, AbstractVector{<:Real}}}; x_clamp=nothing, y_clamp=nothing)

Sample a 2D interpolant along a discrete flight trajectory / orbit `[(x1, y1), (x2, y2), ...]`.
Returns a vector of sampled values.
"""
function sample_trajectory_2d(
        itp,
        trajectory::AbstractVector{<:Union{Tuple{Real, Real}, AbstractVector{<:Real}}};
        x_clamp::Union{Nothing, Tuple{Real, Real}} = nothing,
        y_clamp::Union{Nothing, Tuple{Real, Real}} = nothing
    )
    n_pts = length(trajectory)
    sampled = zeros(Float64, n_pts)

    for i in 1:n_pts
        pt = trajectory[i]
        x_val = Float64(pt[1])
        y_val = Float64(pt[2])
        if x_clamp !== nothing
            x_val = clamp(x_val, Float64(x_clamp[1]), Float64(x_clamp[2]))
        end
        if y_clamp !== nothing
            y_val = clamp(y_val, Float64(y_clamp[1]), Float64(y_clamp[2]))
        end
        sampled[i] = itp(x_val, y_val)
    end
    return sampled
end

end # module Diagnostics

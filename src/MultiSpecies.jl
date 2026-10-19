module MultiSpecies

using KernelAbstractions
using StaticArrays
using ..BasisGLL: GLLBasis4
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..KernelsMoments: compute_moments!
using ..KernelsMoments2D: compute_moments_2d!
using ..FieldSolver: solve_fields_subcycled!, compute_ohm_electric_field!
using ..FieldSolver2D: solve_fields_subcycled_2d!, compute_ohm_electric_field_2d!
using ..TimeIntegration: ssp_rk2_lowstorage_vlasov_step!, ssp_rk2_lowstorage_hybrid_step_2d!

export IonSpecies, Proton, Alpha, Oxygen,
    MultiSpeciesState1D, MultiSpeciesState2D,
    compute_multispecies_moments_1d!, compute_multispecies_moments_2d!,
    step_multispecies_1d!, step_multispecies_2d!

"""
    IonSpecies{FT}

Represents a distinct kinetic ion species in a multi-species hybrid plasma:
- `name`: Human-readable identifier (e.g. `:proton`, `:alpha`, `:oxygen`)
- `qm`: Charge-to-mass ratio (q / m) normalized to proton (e / m_p)
- `charge`: Charge number Z (in units of elementary charge e)
- `mass`: Mass number A (in units of proton mass m_p)
"""
struct IonSpecies{FT}
    name::Symbol
    qm::FT
    charge::FT
    mass::FT
end

Proton(::Type{FT} = Float64) where {FT} = IonSpecies{FT}(:proton, FT(1.0), FT(1.0), FT(1.0))
Alpha(::Type{FT} = Float64) where {FT} = IonSpecies{FT}(:alpha, FT(0.5), FT(2.0), FT(4.0))
Oxygen(::Type{FT} = Float64) where {FT} = IonSpecies{FT}(:oxygen, FT(1 / 16), FT(1.0), FT(16.0))

"""
    MultiSpeciesState1D{FT, VP, VM, VA}

Holds multiple kinetic ion species and their allocated phase-space pools in 1D3V.
"""
struct MultiSpeciesState1D{FT, VP <: AbstractVector, VM <: AbstractVector, VA <: AbstractVector}
    species::Vector{IonSpecies{FT}}
    pools::VP
    mgrs::VM
    n_s::VA
    ux_s::VA
    uy_s::VA
    uz_s::VA
end

function MultiSpeciesState1D(
        species::Vector{IonSpecies{FT}},
        pools::AbstractVector,
        mgrs::AbstractVector,
        n_s::AbstractVector,
        ux_s::AbstractVector,
        uy_s::AbstractVector,
        uz_s::AbstractVector
    ) where {FT}
    return MultiSpeciesState1D{FT, typeof(pools), typeof(mgrs), typeof(n_s)}(
        species, pools, mgrs, n_s, ux_s, uy_s, uz_s
    )
end

"""
    MultiSpeciesState2D{FT, VP, VA}

Holds multiple kinetic ion species and their allocated phase-space pools in 2D3V.
"""
struct MultiSpeciesState2D{FT, VP <: AbstractVector, VA <: AbstractVector}
    species::Vector{IonSpecies{FT}}
    pools::VP
    n_s::VA
    ux_s::VA
    uy_s::VA
    uz_s::VA
end

function MultiSpeciesState2D(
        species::Vector{IonSpecies{FT}},
        pools::AbstractVector,
        n_s::AbstractVector,
        ux_s::AbstractVector,
        uy_s::AbstractVector,
        uz_s::AbstractVector
    ) where {FT}
    return MultiSpeciesState2D{FT, typeof(pools), typeof(n_s)}(
        species, pools, n_s, ux_s, uy_s, uz_s
    )
end

"""
    compute_multispecies_moments_1d!(fields, state, basis, grid)

Compute individual species moments (n_s, u_s) and synthesize the composite
quasineutral electron density n_e = sum(Z_s * n_s) and total ion current J_i = sum(Z_s * n_s * u_s),
storing effective ion velocity u_eff = J_i / (e * n_e) in fields.
"""
function compute_multispecies_moments_1d!(
        fields::HybridFields1D,
        state::MultiSpeciesState1D{FT},
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT}
    ) where {FT}
    fill!(fields.n, zero(FT))
    fill!(fields.ux, zero(FT))
    fill!(fields.uy, zero(FT))
    fill!(fields.uz, zero(FT))

    for (s_idx, sp) in enumerate(state.species)
        pool = state.pools[s_idx]
        mgr = state.mgrs[s_idx]
        ns = state.n_s[s_idx]
        uxs = state.ux_s[s_idx]
        uys = state.uy_s[s_idx]
        uzs = state.uz_s[s_idx]

        dummy_fields = HybridFields1D(
            fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez,
            ns, uxs, uys, uzs, fields.Pe
        )
        compute_moments!(dummy_fields, pool, basis, grid, mgr)

        Zs = sp.charge
        @inbounds for i in eachindex(fields.n)
            n_val = ns[i]
            fields.n[i] += Zs * n_val
            fields.ux[i] += Zs * n_val * uxs[i]
            fields.uy[i] += Zs * n_val * uys[i]
            fields.uz[i] += Zs * n_val * uzs[i]
        end
    end

    @inbounds for i in eachindex(fields.n)
        ne = max(fields.n[i], FT(1.0e-6))
        fields.ux[i] /= ne
        fields.uy[i] /= ne
        fields.uz[i] /= ne
    end

    return nothing
end

"""
    compute_multispecies_moments_2d!(fields, state, basis, grid)

Compute composite electron density n_e and total ion current J_i across multiple species in 2D3V.
"""
function compute_multispecies_moments_2d!(
        fields::HybridFields2D,
        state::MultiSpeciesState2D{FT},
        basis::GLLBasis4{FT},
        grid::PhaseGrid2D3V{FT}
    ) where {FT}
    fill!(fields.n, zero(FT))
    fill!(fields.ux, zero(FT))
    fill!(fields.uy, zero(FT))
    fill!(fields.uz, zero(FT))

    for (s_idx, sp) in enumerate(state.species)
        pool = state.pools[s_idx]
        ns = state.n_s[s_idx]
        uxs = state.ux_s[s_idx]
        uys = state.uy_s[s_idx]
        uzs = state.uz_s[s_idx]

        dummy_fields = HybridFields2D(
            fields.Bx, fields.By, fields.Bz, fields.psi,
            fields.Ex, fields.Ey, fields.Ez,
            ns, uxs, uys, uzs, fields.Pe
        )
        compute_moments_2d!(dummy_fields, pool, basis, grid)

        Zs = sp.charge
        @inbounds for i in eachindex(fields.n)
            n_val = ns[i]
            fields.n[i] += Zs * n_val
            fields.ux[i] += Zs * n_val * uxs[i]
            fields.uy[i] += Zs * n_val * uys[i]
            fields.uz[i] += Zs * n_val * uzs[i]
        end
    end

    @inbounds for i in eachindex(fields.n)
        ne = max(fields.n[i], FT(1.0e-6))
        fields.ux[i] /= ne
        fields.uy[i] /= ne
        fields.uz[i] /= ne
    end

    return nothing
end

"""
    step_multispecies_1d!(state, fields, basis, grid, dt; N_sub_fields=4, gamma_e=5/3, T_e=0.5, eta=0.0)

Advance a multi-ion species 1D3V hybrid plasma by time step dt:
1. Subcycled Faraday update of B
2. Generalized Ohm's law update of E with multi-species current
3. Advance each ion distribution function f_s using species-specific q_s / m_s
4. Recompute composite moments
"""
function step_multispecies_1d!(
        state::MultiSpeciesState1D{FT},
        fields::HybridFields1D,
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT},
        dt::Real;
        N_sub_fields::Int = 4,
        gamma_e::Real = 5 / 3,
        T_e::Real = 0.5,
        eta::Real = 0.0
    ) where {FT}
    Δt = FT(dt)

    solve_fields_subcycled!(
        fields, basis, grid.dx_inv, Δt;
        n_sub = N_sub_fields,
        Te = FT(T_e),
        eta = FT(eta)
    )

    compute_ohm_electric_field!(
        fields, basis, grid.dx_inv;
        Te = FT(T_e),
        eta = FT(eta)
    )

    for (s_idx, sp) in enumerate(state.species)
        pool = state.pools[s_idx]
        mgr = state.mgrs[s_idx]

        sp_grid = PhaseGrid1D3V(
            grid.xmin, grid.dx, grid.dx_inv,
            grid.vmin, grid.dv, grid.dv_inv,
            sp.qm, grid.Bx
        )

        ssp_rk2_lowstorage_vlasov_step!(pool, fields, basis, sp_grid, mgr; dt = Δt)
    end

    compute_multispecies_moments_1d!(fields, state, basis, grid)

    return nothing
end

"""
    step_multispecies_2d!(state, fields, basis, grid, dt; N_sub_fields=4, gamma_e=5/3, T_e=0.5, eta=0.0)

Advance a multi-ion species 2D3V hybrid plasma by time step dt.
"""
function step_multispecies_2d!(
        state::MultiSpeciesState2D{FT},
        fields::HybridFields2D,
        basis::GLLBasis4{FT},
        grid::PhaseGrid2D3V{FT},
        dt::Real;
        N_sub_fields::Int = 4,
        gamma_e::Real = 5 / 3,
        T_e::Real = 0.5,
        eta::Real = 0.0
    ) where {FT}
    Δt = FT(dt)

    solve_fields_subcycled_2d!(
        fields, basis, grid, Δt;
        n_sub = N_sub_fields,
        Te = FT(T_e),
        eta = FT(eta)
    )

    compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = FT(T_e),
        eta = FT(eta)
    )

    for (s_idx, sp) in enumerate(state.species)
        pool = state.pools[s_idx]

        sp_grid = PhaseGrid2D3V(
            grid.xmin, grid.dx, grid.dx_inv,
            grid.ymin, grid.dy, grid.dy_inv,
            grid.vmin, grid.dv, grid.dv_inv,
            sp.qm, grid.ch, grid.cp
        )

        ssp_rk2_lowstorage_hybrid_step_2d!(
            pool, fields, basis, sp_grid, Δt;
            n_sub = 1,
            Te = T_e,
            eta = eta
        )
    end

    compute_multispecies_moments_2d!(fields, state, basis, grid)

    return nothing
end

end # module MultiSpecies

module MultiSpecies

using KernelAbstractions
using StaticArrays
using ..BasisGLL: GLLBasis4
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..KernelsMoments: compute_moments!
using ..KernelsMoments2D: compute_moments_2d!
using ..KernelsMoments3D: compute_moments_3d!
using ..Boundaries: DomainBoundaries3D
using ..Obstacles: SphericalObstacle
using ..TimeIntegration: _strang_hybrid_step!, _hybrid_step
using ..Collisions: CoulombCollisionOperator, CoulombWorkspace, coulomb_collision_step!,
    create_coulomb_workspace

export IonSpecies, Proton, Alpha, Oxygen,
    MultiSpeciesState1D, MultiSpeciesState2D, MultiSpeciesState3D,
    MultiSpeciesWorkspace, create_multispecies_workspace,
    compute_multispecies_moments_1d!, compute_multispecies_moments_2d!,
    compute_multispecies_moments_3d!,
    step_multispecies_1d!, step_multispecies_2d!, step_multispecies_3d!,
    strang_coulomb_step_1d!, strang_coulomb_step_2d!, strang_coulomb_step_3d!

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
    MultiSpeciesState3D{FT, VP, VM, VA}

Holds multiple kinetic ion species and their allocated phase-space pools in 3D3V.
Mirrors [`MultiSpeciesState1D`](@ref), including the per-species block managers that
3D sparse pools need for their active-block count.
"""
struct MultiSpeciesState3D{FT, VP <: AbstractVector, VM <: AbstractVector, VA <: AbstractVector}
    species::Vector{IonSpecies{FT}}
    pools::VP
    mgrs::VM
    n_s::VA
    ux_s::VA
    uy_s::VA
    uz_s::VA
end

function MultiSpeciesState3D(
        species::Vector{IonSpecies{FT}},
        pools::AbstractVector,
        mgrs::AbstractVector,
        n_s::AbstractVector,
        ux_s::AbstractVector,
        uy_s::AbstractVector,
        uz_s::AbstractVector
    ) where {FT}
    return MultiSpeciesState3D{FT, typeof(pools), typeof(mgrs), typeof(n_s)}(
        species, pools, mgrs, n_s, ux_s, uy_s, uz_s
    )
end

"""
    MultiSpeciesWorkspace{FT, A}

Scratch space reused by the multi-species steppers.  `ubulk` holds the
mass-density-weighted ion bulk velocity used by the motional term of the Ohm law;
it is distinct from `fields.ux/uy/uz`, which store the *charge-weighted* velocity
`J_i / n_e` used by the Hall term.
"""
struct MultiSpeciesWorkspace{FT, A}
    ubulk::NTuple{3, A}
end

function create_multispecies_workspace(
        fields::Union{HybridFields1D, HybridFields2D, HybridFields3D}
    )
    FT = eltype(fields.n)
    # Seed with the charge-weighted velocity so the very first step is well defined;
    # the moments update overwrites it with the mass-weighted value.
    u = (copy(fields.ux), copy(fields.uy), copy(fields.uz))
    return MultiSpeciesWorkspace{FT, typeof(u[1])}(u)
end

"""
    compute_multispecies_moments_1d!(fields, state, basis, grid; ubulk=nothing)

Compute individual species moments (n_s, u_s) and synthesize the composite
quasineutral electron density n_e = sum(Z_s * n_s) and total ion current J_i = sum(Z_s * n_s * u_s),
storing effective ion velocity u_eff = J_i / (e * n_e) in fields.

When `ubulk` (a tuple of three field arrays) is supplied it receives the
mass-density-weighted bulk velocity `sum_s m_s n_s u_s / sum_s m_s n_s`, which is the
velocity entering `-u x B`; the charge-weighted `fields.u` remains the Hall velocity.
"""
function compute_multispecies_moments_1d!(
        fields::HybridFields1D,
        state::MultiSpeciesState1D{FT},
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT};
        ubulk = nothing
    ) where {FT}
    fill!(fields.n, zero(FT))
    fill!(fields.ux, zero(FT))
    fill!(fields.uy, zero(FT))
    fill!(fields.uz, zero(FT))
    msum = ubulk === nothing ? nothing : similar(fields.n)
    if ubulk !== nothing
        msum .= zero(FT)
        fill!(ubulk[1], zero(FT))
        fill!(ubulk[2], zero(FT))
        fill!(ubulk[3], zero(FT))
    end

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
        ms = sp.mass
        @inbounds for i in eachindex(fields.n)
            n_val = ns[i]
            zn = Zs * n_val
            fields.n[i] += zn
            fields.ux[i] += zn * uxs[i]
            fields.uy[i] += zn * uys[i]
            fields.uz[i] += zn * uzs[i]
            if msum !== nothing
                mn = ms * n_val
                msum[i] += mn
                ubulk[1][i] += mn * uxs[i]
                ubulk[2][i] += mn * uys[i]
                ubulk[3][i] += mn * uzs[i]
            end
        end
    end

    @inbounds for i in eachindex(fields.n)
        ne = max(fields.n[i], FT(1.0e-6))
        fields.ux[i] /= ne
        fields.uy[i] /= ne
        fields.uz[i] /= ne
        if msum !== nothing
            mt = max(msum[i], FT(1.0e-12))
            ubulk[1][i] /= mt
            ubulk[2][i] /= mt
            ubulk[3][i] /= mt
        end
    end

    return nothing
end

"""
    compute_multispecies_moments_2d!(fields, state, basis, grid; ubulk=nothing)

Compute composite electron density n_e and total ion current J_i across multiple species in 2D3V.
`ubulk` behaves exactly as in the 1D variant.
"""
function compute_multispecies_moments_2d!(
        fields::HybridFields2D,
        state::MultiSpeciesState2D{FT},
        basis::GLLBasis4{FT},
        grid::PhaseGrid2D3V{FT};
        ubulk = nothing
    ) where {FT}
    fill!(fields.n, zero(FT))
    fill!(fields.ux, zero(FT))
    fill!(fields.uy, zero(FT))
    fill!(fields.uz, zero(FT))
    msum = ubulk === nothing ? nothing : similar(fields.n)
    if ubulk !== nothing
        msum .= zero(FT)
        fill!(ubulk[1], zero(FT))
        fill!(ubulk[2], zero(FT))
        fill!(ubulk[3], zero(FT))
    end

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
        ms = sp.mass
        @inbounds for i in eachindex(fields.n)
            n_val = ns[i]
            zn = Zs * n_val
            fields.n[i] += zn
            fields.ux[i] += zn * uxs[i]
            fields.uy[i] += zn * uys[i]
            fields.uz[i] += zn * uzs[i]
            if msum !== nothing
                mn = ms * n_val
                msum[i] += mn
                ubulk[1][i] += mn * uxs[i]
                ubulk[2][i] += mn * uys[i]
                ubulk[3][i] += mn * uzs[i]
            end
        end
    end

    @inbounds for i in eachindex(fields.n)
        ne = max(fields.n[i], FT(1.0e-6))
        fields.ux[i] /= ne
        fields.uy[i] /= ne
        fields.uz[i] /= ne
        if msum !== nothing
            mt = max(msum[i], FT(1.0e-12))
            ubulk[1][i] /= mt
            ubulk[2][i] /= mt
            ubulk[3][i] /= mt
        end
    end

    return nothing
end

# Composite moments for the shared-field Strang step: quasineutral `n_e = Σ Z_s n_s`, the
# charge-weighted Hall velocity in `fields.u`, the mass-weighted velocity in `ubulk`.
struct _CompositeMoments{S, B, G, U}
    state::S
    basis::B
    grid::G
    ubulk::U
end

(m::_CompositeMoments{<:MultiSpeciesState1D})(hs) =
    compute_multispecies_moments_1d!(first(hs).fields, m.state, m.basis, m.grid; ubulk = m.ubulk)
(m::_CompositeMoments{<:MultiSpeciesState2D})(hs) =
    compute_multispecies_moments_2d!(first(hs).fields, m.state, m.basis, m.grid; ubulk = m.ubulk)
(m::_CompositeMoments{<:MultiSpeciesState3D})(hs) =
    compute_multispecies_moments_3d!(first(hs).fields, m.state, m.basis, m.grid; ubulk = m.ubulk)

"""
    step_multispecies_1d!(state, fields, basis, grid, dt; N_sub_fields=4, gamma_e=5/3, T_e=0.5, eta=0.0,
                          coulomb=nothing, coulomb_ws=nothing, ws=nothing, use_limiter=true)

Advance a multi-ion species 1D3V hybrid plasma by time step dt with the Strang coupling of
the single-species steppers, second order in `dt`: a subcycled field half step, a
two-register SSP-RK2 Vlasov step in which **all species take each stage together** with E
from the composite moments (mass-weighted bulk velocity in the motional term), and a second
field half step.  B is advanced only in the two half steps.

When a `CoulombCollisionOperator` is supplied the step becomes a Strang splitting
(`coulomb_collision_step!` with `dt/2`, the Vlasov/field update, then `dt/2` of collisions);
see [`strang_coulomb_step_1d!`](@ref).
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
        eta::Real = 0.0,
        coulomb::Union{Nothing, CoulombCollisionOperator} = nothing,
        coulomb_ws::Union{Nothing, CoulombWorkspace} = nothing,
        ws::Union{Nothing, MultiSpeciesWorkspace} = nothing,
        use_limiter::Bool = true
    ) where {FT}
    Δt = FT(dt)
    mws = ws === nothing ? create_multispecies_workspace(fields) : ws
    ubulk = mws.ubulk
    cws = coulomb === nothing ? nothing :
        (coulomb_ws === nothing ? create_coulomb_workspace(state) : coulomb_ws)
    if cws !== nothing
        coulomb_collision_step!(state, basis, grid, FT(0.5) * Δt; op = coulomb, ws = cws)
    end

    o = (;
        n_sub = N_sub_fields, Te = FT(T_e), electron_model = :isothermal, electron_mass = 0.0,
        eta = FT(eta), n_floor = 1.0e-4, use_limiter = use_limiter, periodic = true, bc = nothing,
        timer = nothing, work = nothing, u_bulk = ubulk,
    )
    hs = [
        _hybrid_step(
            state.pools[s], fields, basis,
            PhaseGrid1D3V(grid.xmin, grid.dx, grid.dx_inv, grid.vmin, grid.dv, grid.dv_inv, sp.qm, grid.Bx),
            state.mgrs[s].n_active, o
        ) for (s, sp) in enumerate(state.species)
    ]

    _strang_hybrid_step!(Val(:lowstorage_rk2), hs, _CompositeMoments(state, basis, grid, ubulk), Δt)

    if cws !== nothing
        coulomb_collision_step!(state, basis, grid, FT(0.5) * Δt; op = coulomb, ws = cws)
    end

    compute_multispecies_moments_1d!(fields, state, basis, grid; ubulk = ubulk)

    return nothing
end

"""
    strang_coulomb_step_1d!(state, fields, basis, grid, dt; op=..., ws=nothing, kwargs...)

Strang-split 1D3V multi-species step: half a Coulomb collision step, the usual hybrid
field/kinetic step, then the second half of the collision step.  `ws` is an optional
[`CoulombWorkspace`](@ref) reused across calls.
"""
function strang_coulomb_step_1d!(
        state::MultiSpeciesState1D{FT},
        fields::HybridFields1D,
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT},
        dt::Real;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        ws::Union{Nothing, CoulombWorkspace} = nothing,
        kwargs...
    ) where {FT}
    return step_multispecies_1d!(
        state, fields, basis, grid, dt;
        coulomb = op, coulomb_ws = ws, kwargs...
    )
end

"""
    step_multispecies_2d!(state, fields, basis, grid, dt; N_sub_fields=4, gamma_e=5/3, T_e=0.5, eta=0.0,
                          coulomb=nothing, coulomb_ws=nothing, ws=nothing, use_limiter=true)

Advance a multi-ion species 2D3V hybrid plasma by time step dt, with the shared-field
Strang coupling of [`step_multispecies_1d!`](@ref).  A `CoulombCollisionOperator`
turns the update into a Strang splitting; see [`strang_coulomb_step_2d!`](@ref).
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
        eta::Real = 0.0,
        coulomb::Union{Nothing, CoulombCollisionOperator} = nothing,
        coulomb_ws::Union{Nothing, CoulombWorkspace} = nothing,
        ws::Union{Nothing, MultiSpeciesWorkspace} = nothing,
        use_limiter::Bool = true
    ) where {FT}
    Δt = FT(dt)
    mws = ws === nothing ? create_multispecies_workspace(fields) : ws
    ubulk = mws.ubulk
    cws = coulomb === nothing ? nothing :
        (coulomb_ws === nothing ? create_coulomb_workspace(state) : coulomb_ws)
    if cws !== nothing
        coulomb_collision_step!(state, basis, grid, FT(0.5) * Δt; op = coulomb, ws = cws)
    end

    o = (;
        n_sub = N_sub_fields, Te = FT(T_e), electron_model = :isothermal, electron_mass = 0.0,
        eta = FT(eta), n_floor = 1.0e-4, use_limiter = use_limiter, periodic = true,
        B0x = nothing, B0y = nothing, B0z = nothing, obstacle = nothing, bcs = nothing,
        halo_begin = nothing, halo_wait = nothing, timer = nothing, work = nothing, u_bulk = ubulk,
    )
    hs = [
        _hybrid_step(
            state.pools[s], fields, basis,
            PhaseGrid2D3V(
                grid.xmin, grid.dx, grid.dx_inv, grid.ymin, grid.dy, grid.dy_inv,
                grid.vmin, grid.dv, grid.dv_inv, sp.qm, grid.ch, grid.cp
            ),
            size(state.pools[s].f, 6), o
        ) for (s, sp) in enumerate(state.species)
    ]

    _strang_hybrid_step!(Val(:lowstorage_rk2), hs, _CompositeMoments(state, basis, grid, ubulk), Δt)

    if cws !== nothing
        coulomb_collision_step!(state, basis, grid, FT(0.5) * Δt; op = coulomb, ws = cws)
    end

    compute_multispecies_moments_2d!(fields, state, basis, grid; ubulk = ubulk)

    return nothing
end

"""
    strang_coulomb_step_2d!(state, fields, basis, grid, dt; op=..., ws=nothing, kwargs...)

Strang-split 2D3V multi-species step: half a Coulomb collision step, the usual hybrid
field/kinetic step, then the second half of the collision step.
"""
function strang_coulomb_step_2d!(
        state::MultiSpeciesState2D{FT},
        fields::HybridFields2D,
        basis::GLLBasis4{FT},
        grid::PhaseGrid2D3V{FT},
        dt::Real;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        ws::Union{Nothing, CoulombWorkspace} = nothing,
        kwargs...
    ) where {FT}
    return step_multispecies_2d!(
        state, fields, basis, grid, dt;
        coulomb = op, coulomb_ws = ws, kwargs...
    )
end

"""
    compute_multispecies_moments_3d!(fields, state, basis, grid; ubulk=nothing)

3D twin of [`compute_multispecies_moments_2d!`](@ref): fills the quasineutral electron
density `n_e = Σ Z_s n_s`, the charge-weighted Hall velocity `J_i/n_e` in `fields.u`,
and (when `ubulk` is given) the mass-weighted bulk velocity in `ubulk`.
"""
function compute_multispecies_moments_3d!(
        fields::HybridFields3D,
        state::MultiSpeciesState3D{FT},
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT};
        ubulk = nothing
    ) where {FT}
    fill!(fields.n, zero(FT))
    fill!(fields.ux, zero(FT))
    fill!(fields.uy, zero(FT))
    fill!(fields.uz, zero(FT))
    msum = ubulk === nothing ? nothing : similar(fields.n)
    if ubulk !== nothing
        msum .= zero(FT)
        fill!(ubulk[1], zero(FT))
        fill!(ubulk[2], zero(FT))
        fill!(ubulk[3], zero(FT))
    end

    for (s_idx, sp) in enumerate(state.species)
        pool = state.pools[s_idx]
        nact = state.mgrs[s_idx].n_active
        ns = state.n_s[s_idx]
        uxs = state.ux_s[s_idx]
        uys = state.uy_s[s_idx]
        uzs = state.uz_s[s_idx]

        dummy_fields = HybridFields3D(
            fields.Bx, fields.By, fields.Bz, fields.psi,
            fields.Ex, fields.Ey, fields.Ez,
            ns, uxs, uys, uzs, fields.Pe
        )
        compute_moments_3d!(dummy_fields, pool, basis, grid, nact)

        Zs = sp.charge
        ms = sp.mass
        @inbounds for i in eachindex(fields.n)
            n_val = ns[i]
            zn = Zs * n_val
            fields.n[i] += zn
            fields.ux[i] += zn * uxs[i]
            fields.uy[i] += zn * uys[i]
            fields.uz[i] += zn * uzs[i]
            if msum !== nothing
                mn = ms * n_val
                msum[i] += mn
                ubulk[1][i] += mn * uxs[i]
                ubulk[2][i] += mn * uys[i]
                ubulk[3][i] += mn * uzs[i]
            end
        end
    end

    @inbounds for i in eachindex(fields.n)
        ne = max(fields.n[i], FT(1.0e-6))
        fields.ux[i] /= ne
        fields.uy[i] /= ne
        fields.uz[i] /= ne
        if msum !== nothing
            mt = max(msum[i], FT(1.0e-12))
            ubulk[1][i] /= mt
            ubulk[2][i] /= mt
            ubulk[3][i] /= mt
        end
    end

    return nothing
end

"""
    step_multispecies_3d!(state, fields, basis, grid, dt; N_sub_fields=4, T_e=0.5, eta=0.0,
                          electron_model=:isothermal, coulomb=nothing, coulomb_ws=nothing,
                          ws=nothing, bcs=nothing, obstacle=nothing, use_limiter=true)

Advance a multi-ion species 3D3V hybrid plasma by one time step, with the shared-field
Strang coupling of [`step_multispecies_1d!`](@ref): composite Ohm's law (mass-weighted bulk
velocity in the motional term) re-evaluated at every Vlasov stage, B advanced only in the
two field half steps.  Passing a
`CoulombCollisionOperator` turns the update into a Strang splitting.
"""
function step_multispecies_3d!(
        state::MultiSpeciesState3D{FT},
        fields::HybridFields3D,
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT},
        dt::Real;
        N_sub_fields::Int = 4,
        T_e::Real = 0.5,
        eta::Real = 0.0,
        electron_model::Symbol = :isothermal,
        coulomb::Union{Nothing, CoulombCollisionOperator} = nothing,
        coulomb_ws::Union{Nothing, CoulombWorkspace} = nothing,
        ws::Union{Nothing, MultiSpeciesWorkspace} = nothing,
        bcs::Union{Nothing, DomainBoundaries3D} = nothing,
        obstacle::Union{Nothing, SphericalObstacle} = nothing,
        use_limiter::Bool = true,
        halo_begin = nothing,
        halo_wait = nothing
    ) where {FT}
    Δt = FT(dt)
    mws = ws === nothing ? create_multispecies_workspace(fields) : ws
    ubulk = mws.ubulk
    cws = coulomb === nothing ? nothing :
        (coulomb_ws === nothing ? create_coulomb_workspace(state) : coulomb_ws)
    if cws !== nothing
        coulomb_collision_step!(state, basis, grid, FT(0.5) * Δt; op = coulomb, ws = cws)
    end

    o = (;
        n_sub = N_sub_fields, Te = FT(T_e), electron_model = electron_model, electron_mass = 0.0,
        eta = FT(eta), n_floor = 1.0e-4, use_limiter = use_limiter, periodic = true,
        B0x = nothing, B0y = nothing, B0z = nothing, obstacle = obstacle, bcs = bcs,
        halo_begin = halo_begin, halo_wait = halo_wait, timer = nothing, work = nothing, u_bulk = ubulk,
    )
    hs = [
        _hybrid_step(
            state.pools[s], fields, basis,
            PhaseGrid3D3V(
                grid.xmin, grid.dx, grid.dx_inv, grid.ymin, grid.dy, grid.dy_inv,
                grid.zmin, grid.dz, grid.dz_inv, grid.vmin, grid.dv, grid.dv_inv,
                sp.qm, grid.ch, grid.cp
            ),
            state.mgrs[s].n_active, o
        ) for (s, sp) in enumerate(state.species)
    ]

    _strang_hybrid_step!(Val(:lowstorage_rk2), hs, _CompositeMoments(state, basis, grid, ubulk), Δt)

    if cws !== nothing
        coulomb_collision_step!(state, basis, grid, FT(0.5) * Δt; op = coulomb, ws = cws)
    end

    compute_multispecies_moments_3d!(fields, state, basis, grid; ubulk = ubulk)

    return nothing
end

"""
    strang_coulomb_step_3d!(state, fields, basis, grid, dt; op=..., ws=nothing, kwargs...)

Strang-split 3D3V multi-species step: half a Coulomb collision step, the usual hybrid
field/kinetic step, then the second half of the collision step.
"""
function strang_coulomb_step_3d!(
        state::MultiSpeciesState3D{FT},
        fields::HybridFields3D,
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT},
        dt::Real;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        ws::Union{Nothing, CoulombWorkspace} = nothing,
        kwargs...
    ) where {FT}
    return step_multispecies_3d!(
        state, fields, basis, grid, dt;
        coulomb = op, coulomb_ws = ws, kwargs...
    )
end

end # module MultiSpecies

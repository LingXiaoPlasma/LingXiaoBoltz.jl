module MultiSpecies

using KernelAbstractions
using LingXiaoBase: AbstractPlasmaSpecies
using StaticArrays
using ..BasisGLL: GLLBasis
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V
using ..Grids: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..KernelsMoments: compute_moments!, compute_moments_2d!, compute_moments_3d!
using ..Boundaries: DomainBoundaries3D
using ..Obstacles: AbstractObstacle
using ..TimeIntegration: _strang_hybrid_step!, _hybrid_step
using ..TimerUtils: @_cpu_batch, @_fma
using ..Workspace: StepWorkspace, create_field_workspace
using ..Collisions: CoulombCollisionOperator, CoulombWorkspace, coulomb_collision_step!,
    create_coulomb_workspace

export IonSpecies, Proton, Alpha, Oxygen,
    MultiSpeciesState, MultiSpeciesState1D, MultiSpeciesState2D, MultiSpeciesState3D,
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
struct IonSpecies{FT} <: AbstractPlasmaSpecies
    name::Symbol
    qm::FT
    charge::FT
    mass::FT
end

"""
    Proton(FT=Float64) -> IonSpecies{FT}

Construct a proton (`H⁺`, `qm = 1`, `charge = 1`, `mass = 1`) [`IonSpecies`](@ref).
"""
Proton(::Type{FT} = Float64) where {FT} = IonSpecies{FT}(:proton, FT(1.0), FT(1.0), FT(1.0))

"""
    Alpha(FT=Float64) -> IonSpecies{FT}

Construct an alpha particle (`He²⁺`, `qm = 1/2`, `charge = 2`, `mass = 4`) [`IonSpecies`](@ref).
"""
Alpha(::Type{FT} = Float64) where {FT} = IonSpecies{FT}(:alpha, FT(0.5), FT(2.0), FT(4.0))

"""
    Oxygen(FT=Float64) -> IonSpecies{FT}

Construct a singly ionized oxygen (`O⁺`, `qm = 1/16`, `charge = 1`, `mass = 16`) [`IonSpecies`](@ref).
"""
Oxygen(::Type{FT} = Float64) where {FT} = IonSpecies{FT}(:oxygen, FT(1 / 16), FT(1.0), FT(16.0))

"""
    MultiSpeciesState{ND, FT, VP, VM, VA}

Holds multiple kinetic ion species and their allocated phase-space pools in `ND`D3V.
For `ND == 2`, `mgrs` is `nothing` (dense spatial grid). Aliased as
`MultiSpeciesState1D`, `MultiSpeciesState2D`, and `MultiSpeciesState3D`.
"""
struct MultiSpeciesState{ND, FT, VP <: AbstractVector, VM, VA <: AbstractVector}
    species::Vector{IonSpecies{FT}}
    pools::VP
    mgrs::VM
    n_s::VA
    ux_s::VA
    uy_s::VA
    uz_s::VA
end

function MultiSpeciesState{ND}(
        species::Vector{IonSpecies{FT}},
        pools::AbstractVector,
        mgrs,
        n_s::AbstractVector,
        ux_s::AbstractVector,
        uy_s::AbstractVector,
        uz_s::AbstractVector
    ) where {ND, FT}
    return MultiSpeciesState{ND, FT, typeof(pools), typeof(mgrs), typeof(n_s)}(
        species, pools, mgrs, n_s, ux_s, uy_s, uz_s
    )
end

function MultiSpeciesState{ND, FT}(
        species::Vector{IonSpecies{FT}},
        pools::AbstractVector,
        mgrs,
        n_s::AbstractVector,
        ux_s::AbstractVector,
        uy_s::AbstractVector,
        uz_s::AbstractVector
    ) where {ND, FT}
    return MultiSpeciesState{ND, FT, typeof(pools), typeof(mgrs), typeof(n_s)}(
        species, pools, mgrs, n_s, ux_s, uy_s, uz_s
    )
end

function MultiSpeciesState{2}(
        species::Vector{IonSpecies{FT}},
        pools::AbstractVector,
        n_s::AbstractVector,
        ux_s::AbstractVector,
        uy_s::AbstractVector,
        uz_s::AbstractVector
    ) where {FT}
    return MultiSpeciesState{2, FT, typeof(pools), Nothing, typeof(n_s)}(
        species, pools, nothing, n_s, ux_s, uy_s, uz_s
    )
end

function MultiSpeciesState{2, FT}(
        species::Vector{IonSpecies{FT}},
        pools::AbstractVector,
        n_s::AbstractVector,
        ux_s::AbstractVector,
        uy_s::AbstractVector,
        uz_s::AbstractVector
    ) where {FT}
    return MultiSpeciesState{2, FT, typeof(pools), Nothing, typeof(n_s)}(
        species, pools, nothing, n_s, ux_s, uy_s, uz_s
    )
end

"""
    MultiSpeciesState1D

Alias for [`MultiSpeciesState{1}`](@ref) in 1D3V.
"""
const MultiSpeciesState1D = MultiSpeciesState{1}

"""
    MultiSpeciesState2D

Alias for [`MultiSpeciesState{2}`](@ref) in 2D3V.
"""
const MultiSpeciesState2D = MultiSpeciesState{2}

"""
    MultiSpeciesState3D

Alias for [`MultiSpeciesState{3}`](@ref) in 3D3V.
"""
const MultiSpeciesState3D = MultiSpeciesState{3}

"""
    MultiSpeciesWorkspace{FT, A, SW}

Scratch space reused by the multi-species steppers. `ubulk` holds the
mass-density-weighted ion bulk velocity used by the motional term of the Ohm law;
it is distinct from `fields.ux/uy/uz`, which store the *charge-weighted* velocity
`J_i / n_e` used by the Hall term. `msum` accumulates mass density during
moment reductions without aliasing electron density. `step_work` caches the
field-solver scratch workspace across steps.
"""
struct MultiSpeciesWorkspace{FT, A, SW <: Union{Nothing, StepWorkspace}}
    ubulk::NTuple{3, A}
    msum::A
    step_work::SW
end

function MultiSpeciesWorkspace{FT, A}(u::NTuple{3, A}) where {FT, A}
    return MultiSpeciesWorkspace{FT, A, Nothing}(u, similar(u[1]), nothing)
end

"""
    create_multispecies_workspace(fields; step_work=nothing) -> MultiSpeciesWorkspace

Allocate reusable multi-species scratch buffers (`ubulk`, `msum`, and `step_work`) matching
the shape and backend of `fields`. Pass an existing `step_work::StepWorkspace` to share
field-solver scratch with a [`Simulation`](@ref) instead of allocating a duplicate.
"""
function create_multispecies_workspace(
        fields::Union{HybridFields1D, HybridFields2D, HybridFields3D};
        step_work::Union{Nothing, StepWorkspace} = nothing
    )
    FT = eltype(fields.n)
    # Seed with the charge-weighted velocity so the very first step is well defined;
    # the moments update overwrites it with the mass-weighted value.
    u = (copy(fields.ux), copy(fields.uy), copy(fields.uz))
    sw = step_work === nothing ? create_field_workspace(fields) : step_work
    return MultiSpeciesWorkspace{FT, typeof(u[1]), typeof(sw)}(u, similar(u[1]), sw)
end

function _compute_species_moments!(
        ::Val{1}, fields::HybridFields1D, state::MultiSpeciesState1D, pool::PhaseSpacePool1D3V, s_idx::Int,
        basis::GLLBasis{P, FT}, grid::PhaseGrid1D3V{FT}, ns, uxs, uys, uzs
    ) where {P, FT}
    dummy = HybridFields1D(
        fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez,
        ns, uxs, uys, uzs, fields.Pe
    )
    return compute_moments!(dummy, pool, basis, grid, state.mgrs[s_idx])
end

function _compute_species_moments!(
        ::Val{2}, fields::HybridFields2D, state::MultiSpeciesState2D, pool::PhaseSpacePool2D3V, s_idx::Int,
        basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT}, ns, uxs, uys, uzs
    ) where {P, FT}
    dummy = HybridFields2D(
        fields.Bx, fields.By, fields.Bz, fields.psi,
        fields.Ex, fields.Ey, fields.Ez,
        ns, uxs, uys, uzs, fields.Pe
    )
    return compute_moments_2d!(dummy, pool, basis, grid)
end

function _compute_species_moments!(
        ::Val{3}, fields::HybridFields3D, state::MultiSpeciesState3D, pool::PhaseSpacePool3D3V, s_idx::Int,
        basis::GLLBasis{P, FT}, grid::PhaseGrid3D3V{FT}, ns, uxs, uys, uzs
    ) where {P, FT}
    dummy = HybridFields3D(
        fields.Bx, fields.By, fields.Bz, fields.psi,
        fields.Ex, fields.Ey, fields.Ez,
        ns, uxs, uys, uzs, fields.Pe
    )
    return compute_moments_3d!(dummy, pool, basis, grid, state.mgrs[s_idx].n_active)
end

function _accum_species_moments!(
        n_arr::Array, ux_arr::Array, uy_arr::Array, uz_arr::Array,
        ns::Array, uxs::Array, uys::Array, uzs::Array,
        Zs, ms, m_buf, ubulk
    )
    n_tot = length(n_arr)
    if m_buf === nothing
        @_cpu_batch for i in 1:n_tot
            @inbounds begin
                zn = Zs * ns[i]
                n_arr[i] += zn
                ux_arr[i] = @_fma(zn * uxs[i] + ux_arr[i])
                uy_arr[i] = @_fma(zn * uys[i] + uy_arr[i])
                uz_arr[i] = @_fma(zn * uzs[i] + uz_arr[i])
            end
        end
    else
        ub1, ub2, ub3 = ubulk
        @_cpu_batch for i in 1:n_tot
            @inbounds begin
                n_val = ns[i]
                zn = Zs * n_val
                mn = ms * n_val
                n_arr[i] += zn
                ux_arr[i] = @_fma(zn * uxs[i] + ux_arr[i])
                uy_arr[i] = @_fma(zn * uys[i] + uy_arr[i])
                uz_arr[i] = @_fma(zn * uzs[i] + uz_arr[i])
                m_buf[i] += mn
                ub1[i] = @_fma(mn * uxs[i] + ub1[i])
                ub2[i] = @_fma(mn * uys[i] + ub2[i])
                ub3[i] = @_fma(mn * uzs[i] + ub3[i])
            end
        end
    end
    return nothing
end

function _accum_species_moments!(
        n_arr, ux_arr, uy_arr, uz_arr, ns, uxs, uys, uzs, Zs, ms, m_buf, ubulk
    )
    @. n_arr += Zs * ns
    @. ux_arr += Zs * ns * uxs
    @. uy_arr += Zs * ns * uys
    @. uz_arr += Zs * ns * uzs
    if m_buf !== nothing
        @. m_buf += ms * ns
        @. ubulk[1] += ms * ns * uxs
        @. ubulk[2] += ms * ns * uys
        @. ubulk[3] += ms * ns * uzs
    end
    return nothing
end

function _norm_species_moments!(
        n_arr::Array{FT}, ux_arr::Array{FT}, uy_arr::Array{FT}, uz_arr::Array{FT},
        m_buf, ubulk
    ) where {FT}
    n_tot = length(n_arr)
    ne_floor = FT(1.0e-6)
    mt_floor = FT(1.0e-12)
    if m_buf === nothing
        @_cpu_batch for i in 1:n_tot
            @inbounds begin
                inv_ne = one(FT) / max(n_arr[i], ne_floor)
                ux_arr[i] *= inv_ne
                uy_arr[i] *= inv_ne
                uz_arr[i] *= inv_ne
            end
        end
    else
        ub1, ub2, ub3 = ubulk
        @_cpu_batch for i in 1:n_tot
            @inbounds begin
                inv_ne = one(FT) / max(n_arr[i], ne_floor)
                inv_mt = one(FT) / max(m_buf[i], mt_floor)
                ux_arr[i] *= inv_ne
                uy_arr[i] *= inv_ne
                uz_arr[i] *= inv_ne
                ub1[i] *= inv_mt
                ub2[i] *= inv_mt
                ub3[i] *= inv_mt
            end
        end
    end
    return nothing
end

function _norm_species_moments!(
        n_arr::AbstractArray{FT}, ux_arr, uy_arr, uz_arr, m_buf, ubulk
    ) where {FT}
    ne_floor = FT(1.0e-6)
    mt_floor = FT(1.0e-12)
    if m_buf === nothing
        @. ux_arr /= max(n_arr, ne_floor)
        @. uy_arr /= max(n_arr, ne_floor)
        @. uz_arr /= max(n_arr, ne_floor)
    else
        ub1, ub2, ub3 = ubulk
        @. ux_arr /= max(n_arr, ne_floor)
        @. uy_arr /= max(n_arr, ne_floor)
        @. uz_arr /= max(n_arr, ne_floor)
        @. ub1 /= max(m_buf, mt_floor)
        @. ub2 /= max(m_buf, mt_floor)
        @. ub3 /= max(m_buf, mt_floor)
    end
    return nothing
end

function _compute_multispecies_moments!(
        dim::Val{ND},
        fields,
        state::MultiSpeciesState{ND, FT},
        basis::GLLBasis{P, FT},
        grid;
        ubulk = nothing,
        msum = nothing,
        hs = nothing
    ) where {ND, P, FT}
    fill!(fields.n, zero(FT))
    fill!(fields.ux, zero(FT))
    fill!(fields.uy, zero(FT))
    fill!(fields.uz, zero(FT))
    m_buf = ubulk === nothing ? nothing : (msum === nothing ? similar(fields.n) : msum)
    if ubulk !== nothing
        fill!(m_buf, zero(FT))
        fill!(ubulk[1], zero(FT))
        fill!(ubulk[2], zero(FT))
        fill!(ubulk[3], zero(FT))
    end

    for (s_idx, sp) in enumerate(state.species)
        ns = state.n_s[s_idx]
        uxs = state.ux_s[s_idx]
        uys = state.uy_s[s_idx]
        uzs = state.uz_s[s_idx]
        pool_s = hs === nothing ? state.pools[s_idx] : hs[s_idx].pool
        _compute_species_moments!(dim, fields, state, pool_s, s_idx, basis, grid, ns, uxs, uys, uzs)
        _accum_species_moments!(
            fields.n, fields.ux, fields.uy, fields.uz,
            ns, uxs, uys, uzs,
            sp.charge, sp.mass, m_buf, ubulk
        )
    end

    _norm_species_moments!(fields.n, fields.ux, fields.uy, fields.uz, m_buf, ubulk)
    return nothing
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
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT};
        ubulk = nothing
    ) where {P, FT}
    return _compute_multispecies_moments!(Val(1), fields, state, basis, grid; ubulk = ubulk)
end

"""
    compute_multispecies_moments_2d!(fields, state, basis, grid; ubulk=nothing)

Compute composite electron density n_e and total ion current J_i across multiple species in 2D3V.
`ubulk` behaves exactly as in the 1D variant.
"""
function compute_multispecies_moments_2d!(
        fields::HybridFields2D,
        state::MultiSpeciesState2D{FT},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT};
        ubulk = nothing
    ) where {P, FT}
    return _compute_multispecies_moments!(Val(2), fields, state, basis, grid; ubulk = ubulk)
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
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT};
        ubulk = nothing
    ) where {P, FT}
    return _compute_multispecies_moments!(Val(3), fields, state, basis, grid; ubulk = ubulk)
end

# Composite moments for the shared-field Strang step: quasineutral `n_e = Σ Z_s n_s`, the
# charge-weighted Hall velocity in `fields.u`, the mass-weighted velocity in `ubulk`.
struct _CompositeMoments{ND, S, B, G, U, M}
    state::S
    basis::B
    grid::G
    ubulk::U
    msum::M
end

_CompositeMoments(state::MultiSpeciesState{ND}, basis, grid, ubulk, msum) where {ND} =
    _CompositeMoments{ND, typeof(state), typeof(basis), typeof(grid), typeof(ubulk), typeof(msum)}(
    state, basis, grid, ubulk, msum
)

(m::_CompositeMoments{ND})(hs) where {ND} =
    _compute_multispecies_moments!(Val(ND), first(hs).fields, m.state, m.basis, m.grid; ubulk = m.ubulk, msum = m.msum, hs = hs)

@inline _species_grid(::Val{1}, g::PhaseGrid1D3V, qm) =
    PhaseGrid1D3V(g.xmin, g.dx, g.dx_inv, g.vmin, g.dv, g.dv_inv, qm, g.Bx)
@inline _species_grid(::Val{2}, g::PhaseGrid2D3V, qm) =
    PhaseGrid2D3V(g.xmin, g.dx, g.dx_inv, g.ymin, g.dy, g.dy_inv, g.vmin, g.dv, g.dv_inv, qm, g.ch, g.cp)
@inline _species_grid(::Val{3}, g::PhaseGrid3D3V, qm) =
    PhaseGrid3D3V(
    g.xmin, g.dx, g.dx_inv, g.ymin, g.dy, g.dy_inv,
    g.zmin, g.dz, g.dz_inv, g.vmin, g.dv, g.dv_inv,
    qm, g.ch, g.cp
)

@inline _species_n_active(::Val{1}, state::MultiSpeciesState, s::Int) = state.mgrs[s].n_active
@inline _species_n_active(::Val{2}, state::MultiSpeciesState, s::Int) = size(state.pools[s].f, 6)
@inline _species_n_active(::Val{3}, state::MultiSpeciesState, s::Int) = state.mgrs[s].n_active

@inline function _build_species_hybrid(dim, state, fields, basis, grid, opts, s::Int)
    return _hybrid_step(
        state.pools[s], fields, basis,
        _species_grid(dim, grid, state.species[s].qm),
        _species_n_active(dim, state, s), opts
    )
end

function _step_multispecies!(
        dim::Val{ND},
        state::MultiSpeciesState{ND, FT},
        fields,
        basis::GLLBasis{P, FT},
        grid,
        dt::Real,
        opts;
        stepper::Symbol = :lowstorage_rk2,
        coulomb::Union{Nothing, CoulombCollisionOperator} = nothing,
        coulomb_ws::Union{Nothing, CoulombWorkspace} = nothing,
        ws::Union{Nothing, MultiSpeciesWorkspace} = nothing
    ) where {ND, P, FT}
    stepper in (:lowstorage_rk2, :ssprk3) ||
        throw(ArgumentError("multi-species stepper must be :lowstorage_rk2 or :ssprk3 (got :$stepper)"))
    Δt = FT(dt)
    mws = ws === nothing ? create_multispecies_workspace(fields) : ws
    ubulk = mws.ubulk
    cws = coulomb === nothing ? nothing :
        (coulomb_ws === nothing ? create_coulomb_workspace(state) : coulomb_ws)
    if cws !== nothing
        coulomb_collision_step!(state, basis, grid, FT(0.5) * Δt; op = coulomb, ws = cws)
    end

    nsp = length(state.species)
    cm = _CompositeMoments(state, basis, grid, ubulk, mws.msum)
    if stepper === :ssprk3
        if nsp == 1
            hs = (_build_species_hybrid(dim, state, fields, basis, grid, opts, 1),)
            _strang_hybrid_step!(Val(:ssprk3), hs, cm, Δt)
        elseif nsp == 2
            hs = ntuple(s -> _build_species_hybrid(dim, state, fields, basis, grid, opts, s), Val(2))
            _strang_hybrid_step!(Val(:ssprk3), hs, cm, Δt)
        elseif nsp == 3
            hs = ntuple(s -> _build_species_hybrid(dim, state, fields, basis, grid, opts, s), Val(3))
            _strang_hybrid_step!(Val(:ssprk3), hs, cm, Δt)
        elseif nsp == 4
            hs = ntuple(s -> _build_species_hybrid(dim, state, fields, basis, grid, opts, s), Val(4))
            _strang_hybrid_step!(Val(:ssprk3), hs, cm, Δt)
        else
            hs_vec = [
                _build_species_hybrid(dim, state, fields, basis, grid, opts, s) for s in 1:nsp
            ]
            _strang_hybrid_step!(Val(:ssprk3), hs_vec, cm, Δt)
        end
    else
        if nsp == 1
            hs = (_build_species_hybrid(dim, state, fields, basis, grid, opts, 1),)
            _strang_hybrid_step!(Val(:lowstorage_rk2), hs, cm, Δt)
        elseif nsp == 2
            hs = ntuple(s -> _build_species_hybrid(dim, state, fields, basis, grid, opts, s), Val(2))
            _strang_hybrid_step!(Val(:lowstorage_rk2), hs, cm, Δt)
        elseif nsp == 3
            hs = ntuple(s -> _build_species_hybrid(dim, state, fields, basis, grid, opts, s), Val(3))
            _strang_hybrid_step!(Val(:lowstorage_rk2), hs, cm, Δt)
        elseif nsp == 4
            hs = ntuple(s -> _build_species_hybrid(dim, state, fields, basis, grid, opts, s), Val(4))
            _strang_hybrid_step!(Val(:lowstorage_rk2), hs, cm, Δt)
        else
            hs_vec = [
                _build_species_hybrid(dim, state, fields, basis, grid, opts, s) for s in 1:nsp
            ]
            _strang_hybrid_step!(Val(:lowstorage_rk2), hs_vec, cm, Δt)
        end
    end

    if cws !== nothing
        coulomb_collision_step!(state, basis, grid, FT(0.5) * Δt; op = coulomb, ws = cws)
    end

    _compute_multispecies_moments!(dim, fields, state, basis, grid; ubulk = ubulk, msum = mws.msum)

    return nothing
end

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
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT},
        dt::Real;
        N_sub_fields::Int = 4,
        field_solver::Symbol = :explicit_rk3,
        gamma_e::Real = 5 / 3,
        T_e::Real = 0.5,
        eta::Real = 0.0,
        eta_h::Real = 0.0,
        electron_model::Symbol = :isothermal,
        cgl_isotropization_rate::Real = 0.0,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        n_floor::Real = 1.0e-4,
        stepper::Symbol = :lowstorage_rk2,
        coulomb::Union{Nothing, CoulombCollisionOperator} = nothing,
        coulomb_ws::Union{Nothing, CoulombWorkspace} = nothing,
        ws::Union{Nothing, MultiSpeciesWorkspace} = nothing,
        use_limiter::Bool = true,
        limiter_mode::Symbol = :zhang_shu,
        upwind_fields::Bool = true,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        periodic::Bool = true,
        bc = nothing,
        timer = nothing
    ) where {P, FT}
    mws = ws === nothing ? create_multispecies_workspace(fields) : ws
    opts = (;
        n_sub = N_sub_fields, field_solver = field_solver, Te = FT(T_e), gamma_e = FT(gamma_e),
        electron_model = electron_model,
        cgl_isotropization_rate = Float64(cgl_isotropization_rate),
        electron_mass = Float64(electron_mass),
        nu_en = Float64(nu_en), un = (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        eta = FT(eta), eta_h = FT(eta_h), upwind_fields = upwind_fields,
        upwind_alpha_w = FT(upwind_alpha_w), upwind_iso_alpha = FT(upwind_iso_alpha),
        n_floor = Float64(n_floor),
        use_limiter = use_limiter, limiter_mode = limiter_mode,
        periodic = periodic, bc = bc,
        timer = timer, work = mws.step_work, u_bulk = mws.ubulk,
    )
    return _step_multispecies!(
        Val(1), state, fields, basis, grid, dt, opts;
        stepper = stepper, coulomb = coulomb, coulomb_ws = coulomb_ws, ws = mws
    )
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
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT},
        dt::Real;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        ws::Union{Nothing, CoulombWorkspace} = nothing,
        kwargs...
    ) where {P, FT}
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
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        dt::Real;
        N_sub_fields::Int = 4,
        field_solver::Symbol = :explicit_rk3,
        gamma_e::Real = 5 / 3,
        T_e::Real = 0.5,
        eta::Real = 0.0,
        eta_h::Real = 0.0,
        electron_model::Symbol = :isothermal,
        cgl_isotropization_rate::Real = 0.0,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        n_floor::Real = 1.0e-4,
        stepper::Symbol = :lowstorage_rk2,
        coulomb::Union{Nothing, CoulombCollisionOperator} = nothing,
        coulomb_ws::Union{Nothing, CoulombWorkspace} = nothing,
        ws::Union{Nothing, MultiSpeciesWorkspace} = nothing,
        use_limiter::Bool = true,
        limiter_mode::Symbol = :zhang_shu,
        upwind_fields::Bool = true,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        periodic = true,
        B0x = nothing,
        B0y = nothing,
        B0z = nothing,
        obstacle = nothing,
        bcs = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        timer = nothing
    ) where {P, FT}
    mws = ws === nothing ? create_multispecies_workspace(fields) : ws
    opts = (;
        n_sub = N_sub_fields, field_solver = field_solver, Te = FT(T_e), gamma_e = FT(gamma_e),
        electron_model = electron_model,
        cgl_isotropization_rate = Float64(cgl_isotropization_rate),
        electron_mass = Float64(electron_mass),
        nu_en = Float64(nu_en), un = (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        eta = FT(eta), eta_h = FT(eta_h), upwind_fields = upwind_fields,
        upwind_alpha_w = FT(upwind_alpha_w), upwind_iso_alpha = FT(upwind_iso_alpha),
        n_floor = Float64(n_floor),
        use_limiter = use_limiter, limiter_mode = limiter_mode, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obstacle, bcs = bcs,
        halo_begin = halo_begin, halo_wait = halo_wait, timer = timer,
        work = mws.step_work, u_bulk = mws.ubulk,
    )
    return _step_multispecies!(
        Val(2), state, fields, basis, grid, dt, opts;
        stepper = stepper, coulomb = coulomb, coulomb_ws = coulomb_ws, ws = mws
    )
end

"""
    strang_coulomb_step_2d!(state, fields, basis, grid, dt; op=..., ws=nothing, kwargs...)

Strang-split 2D3V multi-species step: half a Coulomb collision step, the usual hybrid
field/kinetic step, then the second half of the collision step.
"""
function strang_coulomb_step_2d!(
        state::MultiSpeciesState2D{FT},
        fields::HybridFields2D,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        dt::Real;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        ws::Union{Nothing, CoulombWorkspace} = nothing,
        kwargs...
    ) where {P, FT}
    return step_multispecies_2d!(
        state, fields, basis, grid, dt;
        coulomb = op, coulomb_ws = ws, kwargs...
    )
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
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        dt::Real;
        N_sub_fields::Int = 4,
        field_solver::Symbol = :explicit_rk3,
        gamma_e::Real = 5 / 3,
        T_e::Real = 0.5,
        eta::Real = 0.0,
        eta_h::Real = 0.0,
        electron_model::Symbol = :isothermal,
        cgl_isotropization_rate::Real = 0.0,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        n_floor::Real = 1.0e-4,
        stepper::Symbol = :lowstorage_rk2,
        coulomb::Union{Nothing, CoulombCollisionOperator} = nothing,
        coulomb_ws::Union{Nothing, CoulombWorkspace} = nothing,
        ws::Union{Nothing, MultiSpeciesWorkspace} = nothing,
        bcs::Union{Nothing, DomainBoundaries3D} = nothing,
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        B0x = nothing,
        B0y = nothing,
        B0z = nothing,
        periodic = true,
        use_limiter::Bool = true,
        limiter_mode::Symbol = :zhang_shu,
        upwind_fields::Bool = true,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        halo_begin = nothing,
        halo_wait = nothing,
        timer = nothing
    ) where {P, FT}
    mws = ws === nothing ? create_multispecies_workspace(fields) : ws
    opts = (;
        n_sub = N_sub_fields, field_solver = field_solver, Te = FT(T_e), gamma_e = FT(gamma_e),
        electron_model = electron_model,
        cgl_isotropization_rate = Float64(cgl_isotropization_rate),
        electron_mass = Float64(electron_mass),
        nu_en = Float64(nu_en), un = (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        eta = FT(eta), eta_h = FT(eta_h), upwind_fields = upwind_fields,
        upwind_alpha_w = FT(upwind_alpha_w), upwind_iso_alpha = FT(upwind_iso_alpha),
        n_floor = Float64(n_floor),
        use_limiter = use_limiter, limiter_mode = limiter_mode, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obstacle, bcs = bcs,
        halo_begin = halo_begin, halo_wait = halo_wait, timer = timer,
        work = mws.step_work, u_bulk = mws.ubulk,
    )
    return _step_multispecies!(
        Val(3), state, fields, basis, grid, dt, opts;
        stepper = stepper, coulomb = coulomb, coulomb_ws = coulomb_ws, ws = mws
    )
end

"""
    strang_coulomb_step_3d!(state, fields, basis, grid, dt; op=..., ws=nothing, kwargs...)

Strang-split 3D3V multi-species step: half a Coulomb collision step, the usual hybrid
field/kinetic step, then the second half of the collision step.
"""
function strang_coulomb_step_3d!(
        state::MultiSpeciesState3D{FT},
        fields::HybridFields3D,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        dt::Real;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        ws::Union{Nothing, CoulombWorkspace} = nothing,
        kwargs...
    ) where {P, FT}
    return step_multispecies_3d!(
        state, fields, basis, grid, dt;
        coulomb = op, coulomb_ws = ws, kwargs...
    )
end

end # module MultiSpecies

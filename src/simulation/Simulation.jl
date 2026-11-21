module SimulationModule

using KernelAbstractions
using StaticArrays
using TimerOutputs: TimerOutputs, TimerOutput, reset_timer!, print_timer
using ..TimerUtils: @optional_timeit

using ..BasisGLL: GLLBasis, GLLBasis4, gll_basis, gll_basis4
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager,
    create_dense_grid_1d3v,
    PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V, create_dense_grid_2d3v,
    PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V, create_dense_grid_3d3v
using ..BlockSparse: create_sparse_grid_1d3v, create_sparse_grid_2d3v, create_sparse_grid_3d3v,
    activate_halo_blocks!, prune_empty_blocks!
using ..TimeIntegration: ssp_rk3_vlasov_step!, ssp_rk3_hybrid_step!, ssp_rk2_lowstorage_hybrid_step!,
    ssp_rk2_lowstorage_poisson_step!,
    ssp_rk3_hybrid_step_2d!, ssp_rk2_lowstorage_hybrid_step_2d!,
    ssp_rk3_hybrid_step_3d!, ssp_rk2_lowstorage_hybrid_step_3d!,
    quasineutral_step!, quasineutral_step_2d!, quasineutral_step_3d!
import ..TimeIntegration: compute_vlasov_dt, compute_faraday_nsub
using ..KernelsMoments: compute_moments!, compute_moments_2d!, compute_moments_3d!
using ..Boundaries: BoundaryCondition1D
using ..PoissonSolvers: PoissonSolver2D, PoissonSolver3D,
    QuasineutralSolver2D, QuasineutralSolver3D,
    ssp_rk2_lowstorage_poisson_step_2d!, ssp_rk2_lowstorage_poisson_step_3d!
using ..NeutralBGK: BGKCollisionOperator
using ..IonosphereCoupling: IonosphereCoupler
using ..MultiSpecies: IonSpecies, MultiSpeciesState, MultiSpeciesWorkspace,
    create_multispecies_workspace,
    compute_multispecies_moments_1d!, compute_multispecies_moments_2d!,
    compute_multispecies_moments_3d!,
    step_multispecies_1d!, step_multispecies_2d!, step_multispecies_3d!
using ..Workspace: StepWorkspace, create_step_workspace, validate_electron_model
using ..ElectronClosure: initialize_electron_pressure!
import ..IO: save_checkpoint, load_checkpoint, write_vtk_fields, write_vtk_vdf, write_pvtr_fields

export Simulation, step!, run_simulation!, adapt_sparse_blocks!, species_state, compute_faraday_nsub,
    AbstractCallback, VTKCallback, SummaryCallback,
    save_checkpoint, write_vtk_fields, write_vtk_vdf,
    reset_timer!, print_timer

"""
    Simulation

High-level simulation state container bundling mathematical grid, basis, macroscopic fields,
phase-space block pool, active block manager, and hierarchical performance timer.
"""
mutable struct Simulation{FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend, Work}
    grid::Grid
    basis::Basis
    fields::Fields
    pool::Pool
    mgr::Mgr
    backend::Backend
    work::Work
    t::FT
    step::Int
    dt::FT
    cfl::FT
    n_subcycles::Int
    stepper::Symbol
    metadata::Dict{String, Any}
    timer::TimerOutput
end


# Outer constructor with 14 arguments (defaults timer to TimerOutput())
function Simulation{FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend, Work}(
        grid, basis, fields, pool, mgr, backend, work::Work,
        t, step, dt, cfl, n_subcycles, stepper::Symbol,
        metadata::Dict{String, Any} = Dict{String, Any}()
    ) where {FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend, Work}
    return Simulation{FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend, Work}(
        grid, basis, fields, pool, mgr, backend, work,
        t, step, dt, cfl, n_subcycles, stepper, metadata, TimerOutput()
    )
end

"""
    Simulation{FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend}(grid, basis, fields, pool,
        mgr, backend, t, step, dt, cfl, n_subcycles, [stepper], [metadata])

Backwards-compatible constructors that derive `Work` from the discretisation and build a
fresh [`StepWorkspace`](@ref).  Passing the nine `Simulation` type parameters explicitly is
therefore still valid.
"""
function Simulation{FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend}(
        grid, basis, fields, pool, mgr, backend,
        t, step, dt, cfl, n_subcycles, stepper::Symbol,
        metadata::Dict{String, Any} = Dict{String, Any}()
    ) where {FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend}
    work = create_step_workspace(backend, fields, pool)
    return Simulation{FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend, typeof(work)}(
        grid, basis, fields, pool, mgr, backend, work,
        t, step, dt, cfl, n_subcycles, stepper, metadata, TimerOutput()
    )
end

# Outer constructor for backward compatibility with 12 arguments (defaults stepper to :ssprk3, timer to TimerOutput())
function Simulation{FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend}(
        grid, basis, fields, pool, mgr, backend,
        t, step, dt, cfl, n_subcycles, metadata::Dict{String, Any} = Dict{String, Any}()
    ) where {FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend}
    work = create_step_workspace(backend, fields, pool)
    return Simulation{FT, FTF, Grid, Basis, Fields, Pool, Mgr, Backend, typeof(work)}(
        grid, basis, fields, pool, mgr, backend, work,
        t, step, dt, cfl, n_subcycles, :ssprk3, metadata, TimerOutput()
    )
end

# Outer constructor to directly build Simulation from load_checkpoint NamedTuple
function Simulation(loaded::NamedTuple, backend = CPU())
    FT = eltype(loaded.grid.xmin)
    FTF = loaded.fields isa HybridFields2D ? eltype(loaded.fields.Bx) : eltype(loaded.fields.By)
    stepper = hasproperty(loaded, :stepper) ? loaded.stepper : :ssprk3
    timer = hasproperty(loaded, :timer) ? loaded.timer : TimerOutput()
    work = create_step_workspace(backend, loaded.fields, loaded.pool)
    return Simulation{FT, FTF, typeof(loaded.grid), typeof(loaded.basis), typeof(loaded.fields), typeof(loaded.pool), typeof(loaded.mgr), typeof(backend), typeof(work)}(
        loaded.grid, loaded.basis, loaded.fields, loaded.pool, loaded.mgr, backend, work,
        loaded.t, loaded.step, loaded.dt, loaded.cfl, loaded.n_subcycles, stepper, loaded.metadata, timer
    )
end

# Enable clean unpacking: grid, pool, fields, mgr = sim
function Base.iterate(sim::Simulation, state = 1)
    if state == 1
        return (sim.grid, 2)
    elseif state == 2
        return (sim.pool, 3)
    elseif state == 3
        return (sim.fields, 4)
    elseif state == 4
        return (sim.mgr, 5)
    else
        return nothing
    end
end

"""
    Simulation(backend; dim=nothing, Nx=16, Ny=nothing, Nz=nothing, Nv=(8, 8, 8),
               x_bounds=(0.0, 10.0), y_bounds=nothing, z_bounds=nothing,
               v_bounds=((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
               FT=Float64, FTF=Float64, sparse=false, stepper=:ssprk3,
               low_storage=(stepper == :lowstorage_rk2 || stepper == :poisson_rk2),
               max_blocks=nothing, max_blocks_factor=4, initial_blocks=nothing,
               Bx=nothing, qm=1.0, ch=1.0, cp=0.1, cfl=0.4,
               periodic_x=true, periodic_y=true, periodic_z=true, periodic_v=false,
               P=4, Pv=P, Te=0.0, gamma_e=5/3, electron_model=:isothermal,
               electron_mass=0.0, nu_en=0.0, E0=(0.0, 0.0, 0.0), un=nothing,
               collisions=nothing, limiter_mode=:zhang_shu, partition=nothing)

Construct a high-level `Simulation` object for 1D3V, 2D3V, or 3D3V dense or block-sparse grids.
`stepper` selects `:ssprk3` (3-register SSP-RK3), `:lowstorage_rk2` (2-register SSP-RK2),
`:poisson_rk2` (2-register electrostatic Vlasov–Poisson in 1D/2D/3D), `:quasineutral`
(periodic 1D/2D/3D electrostatic quasineutrality), or `:vlasov_rk3` (1D frozen-field Vlasov).
`Bx` defaults to `1.0` in 1D and `0.0` in 2D/3D unless passed explicitly.

`electron_model` selects the electron pressure closure (`:isothermal`, `:adiabatic`, `:pe`,
`:cgl`, `:inertial`), where `:inertial` requires `electron_mass > 0`. `nu_en` adds
electron-neutral collisional drag `-m_e ν_en (u_e - u_n)`, `E0` supplies an external/background
electric field, and `collisions` accepts a `BGKCollisionOperator`. All model options are stored
in `sim.metadata` and forwarded by `step!`, so a single `Simulation` call determines the configuration.
"""
function Simulation(
        backend;
        dim::Union{Nothing, Integer} = nothing,
        Nx::Integer = 16,
        Ny::Union{Nothing, Integer} = nothing,
        Nz::Union{Nothing, Integer} = nothing,
        Nv::Union{Integer, NTuple{3, Integer}} = (8, 8, 8),
        x_bounds::Tuple{Real, Real} = (0.0, 10.0),
        y_bounds::Union{Nothing, Tuple{Real, Real}} = nothing,
        z_bounds::Union{Nothing, Tuple{Real, Real}} = nothing,
        v_bounds::Union{Tuple{Real, Real}, NTuple{3, Tuple{Real, Real}}} = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        FT::Type = Float64,
        FTF::Type = Float64,
        sparse::Bool = false,
        stepper::Symbol = :ssprk3,
        low_storage::Bool = (stepper == :lowstorage_rk2 || stepper == :poisson_rk2),
        max_blocks::Union{Nothing, Integer} = nothing,
        max_blocks_factor::Integer = 4,
        initial_blocks = nothing,
        Bx::Union{Nothing, Real} = nothing,
        qm::Real = 1.0,
        ch::Real = 1.0,
        cp::Real = 0.1,
        cfl::Real = 0.4,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_z::Bool = true,
        periodic_v::Bool = false,
        P::Int = 4,
        Pv::Int = P,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        un::Union{Nothing, NTuple{3, Real}} = nothing,
        collisions = nothing,
        ionosphere = nothing,
        species = nothing,
        field_solver::Symbol = :explicit_rk3,
        limiter_mode::Symbol = :zhang_shu,
        adapt_sparse::Bool = false,
        adapt_interval::Int = 1,
        f_spawn::Real = 1.0e-6,
        f_prune::Real = 1.0e-8,
        partition = nothing
    )
    validate_electron_model(electron_model)
    stepper in (:ssprk3, :lowstorage_rk2, :poisson_rk2, :vlasov_rk3, :quasineutral) ||
        throw(ArgumentError("unknown stepper = $(repr(stepper)); expected :ssprk3, :lowstorage_rk2, :poisson_rk2, :vlasov_rk3, or :quasineutral"))
    (collisions === nothing || collisions isa BGKCollisionOperator) ||
        throw(ArgumentError("collisions must be nothing or a BGKCollisionOperator (got $(typeof(collisions)))"))
    (ionosphere === nothing || ionosphere isa IonosphereCoupler) ||
        throw(ArgumentError("ionosphere must be nothing or an IonosphereCoupler (got $(typeof(ionosphere)))"))
    limiter_mode in (:zhang_shu, :subcell, :none) ||
        throw(ArgumentError("unknown limiter_mode = $(repr(limiter_mode)); expected :zhang_shu, :subcell, or :none"))
    field_solver in (:explicit_rk3, :implicit_midpoint) ||
        throw(ArgumentError("unknown field_solver = $(repr(field_solver)); expected :explicit_rk3 or :implicit_midpoint"))
    field_solver === :implicit_midpoint && !(stepper in (:ssprk3, :lowstorage_rk2)) &&
        throw(ArgumentError("field_solver = :implicit_midpoint requires stepper = :ssprk3 or :lowstorage_rk2 (got :$stepper)"))
    species_vec = if species === nothing
        nothing
    else
        sp_raw = collect(species)
        !isempty(sp_raw) || throw(ArgumentError("species must be non-empty when provided"))
        all(s -> s isa IonSpecies, sp_raw) ||
            throw(ArgumentError("every element of species must be an IonSpecies"))
        stepper in (:ssprk3, :lowstorage_rk2) ||
            throw(ArgumentError("multi-species Simulation requires stepper = :ssprk3 or :lowstorage_rk2 (got :$stepper)"))
        !sparse || throw(ArgumentError("multi-species Simulation currently requires dense grids (sparse = false)"))
        !adapt_sparse || throw(ArgumentError("multi-species Simulation does not support adapt_sparse = true"))
        collisions === nothing ||
            throw(ArgumentError("multi-species Simulation does not support single-species BGK collisions"))
        ionosphere === nothing ||
            throw(ArgumentError("multi-species Simulation does not support ionosphere coupling"))
        [IonSpecies{FT}(s.name, FT(s.qm), FT(s.charge), FT(s.mass)) for s in sp_raw]
    end
    effective_qm = species_vec === nothing ? qm : species_vec[1].qm
    adapt_sparse && !sparse &&
        throw(ArgumentError("adapt_sparse = true requires sparse = true"))
    adapt_sparse && partition !== nothing &&
        throw(ArgumentError("adapt_sparse = true is not supported with distributed partition"))
    adapt_interval >= 1 ||
        throw(ArgumentError("adapt_interval must be >= 1 (got $adapt_interval)"))
    f_spawn_f = Float64(f_spawn)
    f_prune_f = Float64(f_prune)
    (isfinite(f_spawn_f) && f_spawn_f > 0.0) ||
        throw(ArgumentError("f_spawn must be finite and > 0 (got $f_spawn)"))
    (isfinite(f_prune_f) && f_prune_f >= 0.0) ||
        throw(ArgumentError("f_prune must be finite and >= 0 (got $f_prune)"))
    f_prune_f <= f_spawn_f ||
        throw(ArgumentError("f_prune ($f_prune) must be <= f_spawn ($f_spawn)"))
    gamma_e >= 1 || throw(ArgumentError("gamma_e must be >= 1 (got $gamma_e)"))
    electron_mass >= 0 || throw(ArgumentError("electron_mass must be non-negative (got $electron_mass)"))
    electron_model === :inertial && electron_mass <= 0 &&
        throw(ArgumentError("electron_model = :inertial requires electron_mass > 0"))

    nu_en_f = Float64(nu_en)
    e0_f = (Float64(E0[1]), Float64(E0[2]), Float64(E0[3]))
    actual_un = un === nothing ? (collisions === nothing ? (0.0, 0.0, 0.0) : collisions.un) :
        (Float64(un[1]), Float64(un[2]), Float64(un[3]))
    (isfinite(nu_en_f) && nu_en_f >= 0.0) || throw(ArgumentError("nu_en must be non-negative (got $nu_en)"))
    all(isfinite, e0_f) || throw(ArgumentError("E0 must be finite (got $E0)"))
    all(isfinite, actual_un) || throw(ArgumentError("un must be finite (got $actual_un)"))
    nu_en_f > 0.0 && !(electron_mass > 0.0) &&
        throw(ArgumentError("nu_en > 0 requires electron_mass > 0 (m_e / m_i)"))
    collisions !== nothing && low_storage &&
        throw(ArgumentError("collisions requires 3-register storage (low_storage = false)"))
    collisions !== nothing && stepper === :poisson_rk2 &&
        throw(ArgumentError("stepper = :poisson_rk2 does not support BGK collisions"))
    nu_en_f > 0.0 && stepper === :poisson_rk2 &&
        throw(ArgumentError("stepper = :poisson_rk2 does not support electron-neutral collisions (nu_en > 0)"))
    nu_en_f > 0.0 && stepper === :vlasov_rk3 &&
        throw(ArgumentError("stepper = :vlasov_rk3 has frozen fields and does not support electron-neutral collisions (nu_en > 0)"))

    basis = gll_basis(Val(P), FT)
    actual_dim = dim === nothing ? ((Nz !== nothing || z_bounds !== nothing) ? 3 : ((Ny !== nothing || y_bounds !== nothing) ? 2 : 1)) : dim
    if ionosphere !== nothing
        actual_dim == 3 || throw(ArgumentError("ionosphere coupling requires dim = 3 (got dim = $actual_dim)"))
        stepper in (:ssprk3, :lowstorage_rk2) || throw(
            ArgumentError("ionosphere coupling requires stepper = :ssprk3 or :lowstorage_rk2 (got :$stepper)")
        )
    end
    stepper === :vlasov_rk3 && actual_dim != 1 &&
        throw(ArgumentError("stepper = :vlasov_rk3 is currently supported only in dim = 1 (got dim = $actual_dim)"))
    if stepper === :quasineutral
        low_storage && throw(ArgumentError("stepper = :quasineutral requires low_storage = false"))
        (nu_en_f > 0.0 && electron_mass > 0.0) ||
            throw(ArgumentError("stepper = :quasineutral requires nu_en > 0 and electron_mass > 0"))
        electron_model in (:isothermal, :adiabatic, :pe) ||
            throw(ArgumentError("stepper = :quasineutral supports electron_model in (:isothermal, :adiabatic, :pe); got :$electron_model"))
        periodic_x || throw(ArgumentError("stepper = :quasineutral requires periodic_x = true"))
        (actual_dim >= 2 && !periodic_y) &&
            throw(ArgumentError("stepper = :quasineutral requires periodic_y = true"))
        (actual_dim == 3 && !periodic_z) &&
            throw(ArgumentError("stepper = :quasineutral requires periodic_z = true"))
        partition === nothing ||
            throw(ArgumentError("stepper = :quasineutral does not support distributed partition"))
    end
    any(!iszero, e0_f) && !(stepper in (:quasineutral, :vlasov_rk3)) &&
        throw(ArgumentError("nonzero background E0 is only supported with stepper = :quasineutral or :vlasov_rk3 (got :$stepper)"))

    if actual_dim == 3
        actual_Ny = Ny === nothing ? Nx : Ny
        actual_Nz = Nz === nothing ? Nx : Nz
        global_dims_3d = (Int(Nx), Int(actual_Ny), Int(actual_Nz))
        actual_yb = y_bounds === nothing ? x_bounds : y_bounds
        actual_zb = z_bounds === nothing ? x_bounds : z_bounds
        actual_xb = x_bounds
        if partition !== nothing
            # Distributed run: keep the global element size and allocate only the local
            # subdomain.  A partition covering the whole domain therefore reproduces the
            # undecomposed grid exactly.
            dx_g = (x_bounds[2] - x_bounds[1]) / Nx
            dy_g = (actual_yb[2] - actual_yb[1]) / actual_Ny
            dz_g = (actual_zb[2] - actual_zb[1]) / actual_Nz
            x0 = x_bounds[1] + (first(partition.ix_range) - 1) * dx_g
            y0 = actual_yb[1] + (first(partition.iy_range) - 1) * dy_g
            z0 = actual_zb[1] + (first(partition.iz_range) - 1) * dz_g
            Nx = length(partition.ix_range)
            actual_Ny = length(partition.iy_range)
            actual_Nz = length(partition.iz_range)
            actual_xb = (x0, x0 + Nx * dx_g)
            actual_yb = (y0, y0 + actual_Ny * dy_g)
            actual_zb = (z0, z0 + actual_Nz * dz_g)
        end
        if sparse
            nvx, nvy, nvz = Nv isa Integer ? (Int(Nv), Int(Nv), Int(Nv)) : (Int(Nv[1]), Int(Nv[2]), Int(Nv[3]))
            total_dense = Nx * actual_Ny * actual_Nz * nvx * nvy * nvz
            m_blocks = max_blocks === nothing ?
                min(total_dense, max(Nx * actual_Ny * actual_Nz * max_blocks_factor, 32)) : Int(max_blocks)
            init_blocks = initial_blocks === nothing ? NTuple{6, Int}[] : initial_blocks
            res = create_sparse_grid_3d3v(
                backend;
                Nx = Nx,
                Ny = actual_Ny,
                Nz = actual_Nz,
                Nv = Nv,
                x_bounds = actual_xb,
                y_bounds = actual_yb,
                z_bounds = actual_zb,
                v_bounds = v_bounds,
                max_blocks = m_blocks,
                initial_blocks = init_blocks,
                FT = FT,
                FTF = FTF,
                qm = effective_qm,
                ch = ch,
                cp = cp,
                periodic_x = periodic_x,
                periodic_y = periodic_y,
                periodic_z = periodic_z,
                periodic_v = periodic_v,
                low_storage = low_storage,
                P = P,
                Pv = Pv,
                electron_model = electron_model
            )
        else
            res = create_dense_grid_3d3v(
                backend;
                Nx = Nx,
                Ny = actual_Ny,
                Nz = actual_Nz,
                Nv = Nv,
                x_bounds = actual_xb,
                y_bounds = actual_yb,
                z_bounds = actual_zb,
                v_bounds = v_bounds,
                FT = FT,
                FTF = FTF,
                qm = effective_qm,
                ch = ch,
                cp = cp,
                periodic_x = periodic_x,
                periodic_y = periodic_y,
                periodic_z = periodic_z,
                periodic_v = periodic_v,
                low_storage = low_storage,
                P = P,
                Pv = Pv,
                electron_model = electron_model
            )
        end
        grid, pool, fields, mgr = res.grid, res.pool, res.fields, res.mgr
        Bx !== nothing && fill!(fields.Bx, FTF(Bx))
    elseif actual_dim == 2
        actual_Ny = Ny === nothing ? Nx : Ny
        actual_yb = y_bounds === nothing ? x_bounds : y_bounds
        if sparse
            nvx, nvy, nvz = Nv isa Integer ? (Int(Nv), Int(Nv), Int(Nv)) : (Int(Nv[1]), Int(Nv[2]), Int(Nv[3]))
            total_dense = Nx * actual_Ny * nvx * nvy * nvz
            m_blocks = max_blocks === nothing ?
                min(total_dense, max(Nx * actual_Ny * max_blocks_factor, 32)) : Int(max_blocks)
            init_blocks = initial_blocks === nothing ? NTuple{5, Int}[] : initial_blocks
            res = create_sparse_grid_2d3v(
                backend;
                Nx = Nx,
                Ny = actual_Ny,
                Nv = Nv,
                x_bounds = x_bounds,
                y_bounds = actual_yb,
                v_bounds = v_bounds,
                max_blocks = m_blocks,
                initial_blocks = init_blocks,
                FT = FT,
                FTF = FTF,
                qm = effective_qm,
                ch = ch,
                cp = cp,
                periodic_x = periodic_x,
                periodic_y = periodic_y,
                periodic_v = periodic_v,
                low_storage = low_storage,
                P = P,
                electron_model = electron_model
            )
        else
            res = create_dense_grid_2d3v(
                backend;
                Nx = Nx,
                Ny = actual_Ny,
                Nv = Nv,
                x_bounds = x_bounds,
                y_bounds = actual_yb,
                v_bounds = v_bounds,
                FT = FT,
                FTF = FTF,
                qm = effective_qm,
                ch = ch,
                cp = cp,
                periodic_x = periodic_x,
                periodic_y = periodic_y,
                periodic_v = periodic_v,
                low_storage = low_storage,
                P = P,
                electron_model = electron_model
            )
        end
        grid, pool, fields, mgr = res.grid, res.pool, res.fields, res.mgr
        Bx !== nothing && fill!(fields.Bx, FTF(Bx))
    elseif sparse
        nvx, nvy, nvz = Nv isa Integer ? (Int(Nv), Int(Nv), Int(Nv)) : (Int(Nv[1]), Int(Nv[2]), Int(Nv[3]))
        total_dense = Nx * nvx * nvy * nvz
        m_blocks = max_blocks === nothing ? min(total_dense, max(Nx * max_blocks_factor, 32)) : Int(max_blocks)
        init_blocks = initial_blocks === nothing ?
            [(ix, max(1, nvx ÷ 2), max(1, nvy ÷ 2), max(1, nvz ÷ 2)) for ix in 1:Nx] : initial_blocks

        grid, pool, fields, mgr = create_sparse_grid_1d3v(
            backend;
            Nx = Nx,
            Nv = Nv,
            x_bounds = x_bounds,
            v_bounds = v_bounds,
            max_blocks = m_blocks,
            initial_blocks = init_blocks,
            FT = FT,
            FTF = FTF,
            Bx = Bx === nothing ? 1.0 : Bx,
            qm = effective_qm,
            periodic_x = periodic_x,
            periodic_v = periodic_v,
            low_storage = low_storage,
            P = P,
            electron_model = electron_model
        )
    else
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = Nx,
            Nv = Nv,
            x_bounds = x_bounds,
            v_bounds = v_bounds,
            FT = FT,
            FTF = FTF,
            Bx = Bx === nothing ? 1.0 : Bx,
            qm = effective_qm,
            periodic_x = periodic_x,
            periodic_v = periodic_v,
            low_storage = low_storage,
            P = P,
            electron_model = electron_model
        )
    end

    ms_state = nothing
    ms_ws = nothing
    if species_vec !== nothing
        nsp = length(species_vec)
        pools = Vector{typeof(pool)}(undef, nsp)
        pools[1] = pool
        mgrs_vec = actual_dim == 2 ? nothing : Vector{typeof(mgr)}(undef, nsp)
        if mgrs_vec !== nothing
            mgrs_vec[1] = mgr
        end
        for s in 2:nsp
            sp_qm = species_vec[s].qm
            if actual_dim == 3
                res_s = create_dense_grid_3d3v(
                    backend;
                    Nx = Nx, Ny = actual_Ny, Nz = actual_Nz, Nv = Nv,
                    x_bounds = actual_xb, y_bounds = actual_yb, z_bounds = actual_zb,
                    v_bounds = v_bounds, FT = FT, FTF = FTF, qm = sp_qm, ch = ch, cp = cp,
                    periodic_x = periodic_x, periodic_y = periodic_y, periodic_z = periodic_z,
                    periodic_v = periodic_v, low_storage = low_storage, P = P, Pv = Pv,
                    electron_model = electron_model
                )
                pools[s] = res_s.pool
                mgrs_vec[s] = res_s.mgr
            elseif actual_dim == 2
                res_s = create_dense_grid_2d3v(
                    backend;
                    Nx = Nx, Ny = actual_Ny, Nv = Nv,
                    x_bounds = x_bounds, y_bounds = actual_yb, v_bounds = v_bounds,
                    FT = FT, FTF = FTF, qm = sp_qm, ch = ch, cp = cp,
                    periodic_x = periodic_x, periodic_y = periodic_y, periodic_v = periodic_v,
                    low_storage = low_storage, P = P, electron_model = electron_model
                )
                pools[s] = res_s.pool
            else
                _, pool_s, _, mgr_s = create_dense_grid_1d3v(
                    backend;
                    Nx = Nx, Nv = Nv, x_bounds = x_bounds, v_bounds = v_bounds,
                    FT = FT, FTF = FTF, Bx = Bx === nothing ? 1.0 : Bx, qm = sp_qm,
                    periodic_x = periodic_x, periodic_v = periodic_v,
                    low_storage = low_storage, P = P, electron_model = electron_model
                )
                pools[s] = pool_s
                mgrs_vec[s] = mgr_s
            end
        end
        n_s = [zero(fields.n) for _ in 1:nsp]
        ux_s = [zero(fields.ux) for _ in 1:nsp]
        uy_s = [zero(fields.uy) for _ in 1:nsp]
        uz_s = [zero(fields.uz) for _ in 1:nsp]
        ms_state = actual_dim == 2 ?
            MultiSpeciesState{2}(species_vec, pools, n_s, ux_s, uy_s, uz_s) :
            MultiSpeciesState{actual_dim}(species_vec, pools, mgrs_vec, n_s, ux_s, uy_s, uz_s)
        ms_ws = create_multispecies_workspace(fields)
    end

    initialize_electron_pressure!(fields, Te; gamma_e = gamma_e, electron_model = electron_model)
    if any(!iszero, e0_f)
        fill!(fields.Ex, FTF(e0_f[1]))
        fill!(fields.Ey, FTF(e0_f[2]))
        fill!(fields.Ez, FTF(e0_f[3]))
    end
    nv_tuple = Nv isa Integer ? (Int(Nv), Int(Nv), Int(Nv)) : (Int(Nv[1]), Int(Nv[2]), Int(Nv[3]))
    meta = Dict{String, Any}(
        "Te" => Float64(Te), "gamma_e" => Float64(gamma_e),
        "electron_model" => electron_model,
        "electron_mass" => Float64(electron_mass),
        "nu_en" => nu_en_f,
        "E0" => e0_f,
        "un" => actual_un,
        "collisions" => collisions,
        "ionosphere" => ionosphere,
        "multispecies" => ms_state,
        "multispecies_ws" => ms_ws,
        "field_solver" => field_solver,
        "limiter_mode" => limiter_mode,
        "periodic_x" => Bool(periodic_x),
        "periodic_y" => Bool(periodic_y),
        "periodic_z" => Bool(periodic_z),
        "periodic_v" => Bool(periodic_v),
        "sparse" => Bool(sparse),
        "adapt_sparse" => Bool(adapt_sparse),
        "adapt_interval" => Int(adapt_interval),
        "f_spawn" => f_spawn_f,
        "f_prune" => f_prune_f,
        "Nv" => nv_tuple,
        "Nx" => Int(Nx),
        "Ny" => actual_dim >= 2 ? Int(Ny === nothing ? Nx : (partition === nothing ? Ny : length(partition.iy_range))) : 1,
        "Nz" => actual_dim == 3 ? Int(Nz === nothing ? Nx : (partition === nothing ? Nz : length(partition.iz_range))) : 1,
        "pruned_mass" => 0.0,
        "last_n_spawned" => 0,
        "last_n_pruned" => 0,
        "partition" => partition,
        "global_dims" => actual_dim == 3 ? global_dims_3d : nothing
    )

    sim = Simulation{FT, FTF, typeof(grid), typeof(basis), typeof(fields), typeof(pool), typeof(mgr), typeof(backend)}(
        grid, basis, fields, pool, mgr, backend,
        zero(FT), 0, zero(FT), FT(cfl), 1, stepper, meta
    )
    if stepper === :poisson_rk2
        if actual_dim == 2
            sim.work.poisson_solver = PoissonSolver2D(fields, grid, basis; periodic = (periodic_x, periodic_y))
        elseif actual_dim == 3
            sim.work.poisson_solver = PoissonSolver3D(fields, grid, basis; periodic = (periodic_x, periodic_y, periodic_z))
        end
    elseif stepper === :quasineutral
        if actual_dim == 2
            sim.work.quasineutral_solver = QuasineutralSolver2D(fields, grid, basis; periodic = (periodic_x, periodic_y))
        elseif actual_dim == 3
            sim.work.quasineutral_solver = QuasineutralSolver3D(fields, grid, basis; periodic = (periodic_x, periodic_y, periodic_z))
        end
    end
    return sim
end

@inline function _meta_float(d::Dict{String, Any}, k::String, def::FT) where {FT <: AbstractFloat}
    v = get(d, k, def)
    v isa Float64 && return FT(v)
    v isa Float32 && return FT(v)
    v isa Int && return FT(v)
    throw(TypeError(:_meta_float, k, Union{Float64, Float32, Int}, v))
end
@inline function _meta_sym(d::Dict{String, Any}, k::String, def::Symbol)
    v = get(d, k, def)
    v isa Symbol && return v
    throw(TypeError(:_meta_sym, k, Symbol, v))
end
@inline function _meta_bool(d::Dict{String, Any}, k::String, def::Bool)
    v = get(d, k, def)
    v isa Bool && return v
    throw(TypeError(:_meta_bool, k, Bool, v))
end
@inline function _meta_int(d::Dict{String, Any}, k::String, def::Int)
    v = get(d, k, def)
    v isa Int && return v
    throw(TypeError(:_meta_int, k, Int, v))
end
@inline function _meta_ntuple3_int(d::Dict{String, Any}, k::String, def::NTuple{3, Int})
    v = get(d, k, def)
    v isa NTuple{3, Int} && return v
    throw(TypeError(:_meta_ntuple3_int, k, NTuple{3, Int}, v))
end
@inline function _meta_ntuple3(d::Dict{String, Any}, k::String, def::NTuple{3, Float64})
    v = get(d, k, def)
    v isa NTuple{3, Float64} && return v
    throw(TypeError(:_meta_ntuple3, k, NTuple{3, Float64}, v))
end
@inline function _meta_bgk(d::Dict{String, Any}, k::String = "collisions")
    v = get(d, k, nothing)
    v === nothing && return nothing
    v isa BGKCollisionOperator && return v
    throw(TypeError(:_meta_bgk, k, Union{Nothing, BGKCollisionOperator}, v))
end
@inline function _meta_ionosphere(d::Dict{String, Any}, k::String = "ionosphere")
    v = get(d, k, nothing)
    v === nothing && return nothing
    v isa IonosphereCoupler && return v
    throw(TypeError(:_meta_ionosphere, k, Union{Nothing, IonosphereCoupler}, v))
end
@inline function _meta_multispecies(d::Dict{String, Any}, k::String = "multispecies")
    v = get(d, k, nothing)
    v === nothing && return nothing
    v isa MultiSpeciesState && return v
    throw(TypeError(:_meta_multispecies, k, Union{Nothing, MultiSpeciesState}, v))
end
@inline function _meta_multispecies_ws(d::Dict{String, Any}, k::String = "multispecies_ws")
    v = get(d, k, nothing)
    v === nothing && return nothing
    v isa MultiSpeciesWorkspace && return v
    throw(TypeError(:_meta_multispecies_ws, k, Union{Nothing, MultiSpeciesWorkspace}, v))
end

"""
    species_state(sim::Simulation) -> Union{Nothing, MultiSpeciesState}

Return the [`MultiSpeciesState`](@ref) attached to a multi-species [`Simulation`](@ref)
(created via `Simulation(...; species = [...])`), or `nothing` for a single-species simulation.
"""
@inline species_state(sim::Simulation) = _meta_multispecies(sim.metadata)

@inline function _get_poisson_solver_2d!(sim::Simulation)
    s = sim.work.poisson_solver
    if s === nothing
        px = _meta_bool(sim.metadata, "periodic_x", true)
        py = _meta_bool(sim.metadata, "periodic_y", true)
        s = PoissonSolver2D(sim.fields, sim.grid, sim.basis; periodic = (px, py))
        sim.work.poisson_solver = s
    end
    return s::PoissonSolver2D
end

@inline function _get_poisson_solver_3d!(sim::Simulation)
    s = sim.work.poisson_solver
    if s === nothing
        px = _meta_bool(sim.metadata, "periodic_x", true)
        py = _meta_bool(sim.metadata, "periodic_y", true)
        pz = _meta_bool(sim.metadata, "periodic_z", true)
        s = PoissonSolver3D(sim.fields, sim.grid, sim.basis; periodic = (px, py, pz))
        sim.work.poisson_solver = s
    end
    return s::PoissonSolver3D
end

@inline function _get_quasineutral_solver_2d!(sim::Simulation)
    s = sim.work.quasineutral_solver
    if s === nothing
        px = _meta_bool(sim.metadata, "periodic_x", true)
        py = _meta_bool(sim.metadata, "periodic_y", true)
        s = QuasineutralSolver2D(sim.fields, sim.grid, sim.basis; periodic = (px, py))
        sim.work.quasineutral_solver = s
    end
    return s::QuasineutralSolver2D
end

@inline function _get_quasineutral_solver_3d!(sim::Simulation)
    s = sim.work.quasineutral_solver
    if s === nothing
        px = _meta_bool(sim.metadata, "periodic_x", true)
        py = _meta_bool(sim.metadata, "periodic_y", true)
        pz = _meta_bool(sim.metadata, "periodic_z", true)
        s = QuasineutralSolver3D(sim.fields, sim.grid, sim.basis; periodic = (px, py, pz))
        sim.work.quasineutral_solver = s
    end
    return s::QuasineutralSolver3D
end

function _step_3d!(
        sim::Simulation, actual_dt, n_sub, field_solver, apply_limiter, limiter_mode,
        boundary_cond, halo_begin, halo_wait, Te, gamma_e, electron_model, electron_mass,
        nu_en, E0, un, collisions, ionosphere;
        kwargs...
    )
    stepper = sim.stepper
    return if stepper === :poisson_rk2
        collisions === nothing ||
            throw(ArgumentError("stepper = :poisson_rk2 does not support BGK collisions"))
        ionosphere === nothing ||
            throw(ArgumentError("stepper = :poisson_rk2 does not support ionosphere coupling"))
        solver = _get_poisson_solver_3d!(sim)
        ssp_rk2_lowstorage_poisson_step_3d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr, solver;
            dt = actual_dt,
            use_limiter = apply_limiter,
            timer = sim.timer,
            kwargs...
        )
    elseif stepper === :quasineutral
        ionosphere === nothing ||
            throw(ArgumentError("stepper = :quasineutral does not support ionosphere coupling"))
        solver = _get_quasineutral_solver_3d!(sim)
        per = _meta_bool(sim.metadata, "periodic_x", true) &&
            _meta_bool(sim.metadata, "periodic_y", true) &&
            _meta_bool(sim.metadata, "periodic_z", true)
        quasineutral_step_3d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr, solver;
            dt = actual_dt,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            periodic = per,
            bcs = boundary_cond,
            halo_begin = halo_begin,
            halo_wait = halo_wait,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            E0 = E0,
            un = un,
            collisions = collisions,
            work = sim.work,
            kwargs...
        )
    elseif stepper === :lowstorage_rk2
        per_3d = (
            _meta_bool(sim.metadata, "periodic_x", true),
            _meta_bool(sim.metadata, "periodic_y", true),
            _meta_bool(sim.metadata, "periodic_z", true),
        )
        ssp_rk2_lowstorage_hybrid_step_3d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
            field_solver = field_solver,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            bcs = boundary_cond,
            halo_begin = halo_begin,
            halo_wait = halo_wait,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            un = un,
            collisions = collisions,
            ionosphere = ionosphere,
            t = sim.t,
            work = sim.work,
            periodic = per_3d,
            kwargs...
        )
    elseif stepper === :ssprk3
        per_3d = (
            _meta_bool(sim.metadata, "periodic_x", true),
            _meta_bool(sim.metadata, "periodic_y", true),
            _meta_bool(sim.metadata, "periodic_z", true),
        )
        ssp_rk3_hybrid_step_3d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
            field_solver = field_solver,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            bcs = boundary_cond,
            halo_begin = halo_begin,
            halo_wait = halo_wait,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            un = un,
            collisions = collisions,
            ionosphere = ionosphere,
            t = sim.t,
            work = sim.work,
            periodic = per_3d,
            kwargs...
        )
    else
        throw(ArgumentError("stepper = $(repr(stepper)) is not supported in 3D3V"))
    end
end

function _step_2d!(
        sim::Simulation, actual_dt, n_sub, field_solver, apply_limiter, limiter_mode,
        boundary_cond, halo_begin, halo_wait, Te, gamma_e, electron_model, electron_mass,
        nu_en, E0, un, collisions;
        kwargs...
    )
    stepper = sim.stepper
    return if stepper === :poisson_rk2
        collisions === nothing ||
            throw(ArgumentError("stepper = :poisson_rk2 does not support BGK collisions"))
        solver = _get_poisson_solver_2d!(sim)
        ssp_rk2_lowstorage_poisson_step_2d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr, solver;
            dt = actual_dt,
            use_limiter = apply_limiter,
            timer = sim.timer,
            kwargs...
        )
    elseif stepper === :quasineutral
        solver = _get_quasineutral_solver_2d!(sim)
        per = _meta_bool(sim.metadata, "periodic_x", true) && _meta_bool(sim.metadata, "periodic_y", true)
        quasineutral_step_2d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr, solver;
            dt = actual_dt,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            periodic = per,
            bcs = boundary_cond,
            halo_begin = halo_begin,
            halo_wait = halo_wait,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            E0 = E0,
            un = un,
            collisions = collisions,
            work = sim.work,
            kwargs...
        )
    elseif stepper === :lowstorage_rk2
        per_2d = (
            _meta_bool(sim.metadata, "periodic_x", true),
            _meta_bool(sim.metadata, "periodic_y", true),
        )
        ssp_rk2_lowstorage_hybrid_step_2d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
            field_solver = field_solver,
            bcs = boundary_cond,
            halo_begin = halo_begin,
            halo_wait = halo_wait,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            un = un,
            collisions = collisions,
            work = sim.work,
            periodic = per_2d,
            kwargs...
        )
    elseif stepper === :ssprk3
        per_2d = (
            _meta_bool(sim.metadata, "periodic_x", true),
            _meta_bool(sim.metadata, "periodic_y", true),
        )
        ssp_rk3_hybrid_step_2d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
            field_solver = field_solver,
            bcs = boundary_cond,
            halo_begin = halo_begin,
            halo_wait = halo_wait,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            un = un,
            collisions = collisions,
            work = sim.work,
            periodic = per_2d,
            kwargs...
        )
    else
        throw(ArgumentError("stepper = $(repr(stepper)) is not supported in 2D3V"))
    end
end

function _step_1d!(
        sim::Simulation, actual_dt, n_sub, field_solver, apply_limiter, limiter_mode,
        boundary_cond, Te, gamma_e, electron_model, electron_mass,
        nu_en, E0, e0_explicit::Bool, un, collisions;
        kwargs...
    )
    stepper = sim.stepper
    return if stepper === :poisson_rk2
        ssp_rk2_lowstorage_poisson_step!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            timer = sim.timer,
            Te = Te,
            electron_model = electron_model,
            electron_mass = electron_mass,
            collisions = collisions,
            work = sim.work,
            kwargs...
        )
    elseif stepper === :quasineutral
        per = _meta_bool(sim.metadata, "periodic_x", true)
        quasineutral_step!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            periodic = per,
            bc = boundary_cond,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            E0 = E0,
            un = un,
            collisions = collisions,
            work = sim.work,
            kwargs...
        )
    elseif stepper === :vlasov_rk3
        if e0_explicit
            FTF_t = eltype(sim.fields.Ex)
            fill!(sim.fields.Ex, FTF_t(E0[1]))
            fill!(sim.fields.Ey, FTF_t(E0[2]))
            fill!(sim.fields.Ez, FTF_t(E0[3]))
        end
        ssp_rk3_vlasov_step!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            bc = boundary_cond,
            timer = sim.timer,
            Te = Te,
            electron_model = electron_model,
            electron_mass = electron_mass,
            collisions = collisions,
            work = sim.work,
            kwargs...
        )
    elseif stepper === :lowstorage_rk2
        per = _meta_bool(sim.metadata, "periodic_x", true)
        ssp_rk2_lowstorage_hybrid_step!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
            field_solver = field_solver,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            periodic = per,
            bc = boundary_cond,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            un = un,
            collisions = collisions,
            work = sim.work,
            kwargs...
        )
    elseif stepper === :ssprk3
        per = _meta_bool(sim.metadata, "periodic_x", true)
        ssp_rk3_hybrid_step!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
            field_solver = field_solver,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            periodic = per,
            bc = boundary_cond,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            nu_en = nu_en,
            un = un,
            collisions = collisions,
            work = sim.work,
            kwargs...
        )
    else
        throw(ArgumentError("unknown stepper = $(repr(stepper))"))
    end
end

function _cfl_dt(sim::Simulation, cfl, E0, kwargs)
    dt_base = if sim.grid isa PhaseGrid2D3V || sim.grid isa PhaseGrid3D3V
        compute_vlasov_dt(
            sim.grid, sim.fields, sim.basis;
            c_cfl = cfl,
            B0x = get(kwargs, :B0x, nothing),
            B0y = get(kwargs, :B0y, nothing),
            B0z = get(kwargs, :B0z, nothing),
            E0 = E0
        )
    else
        compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = cfl, E0 = E0)
    end
    ms = _meta_multispecies(sim.metadata)
    if ms !== nothing
        max_qm = maximum(sp -> abs(sp.qm), ms.species)
        q0 = abs(sim.grid.qm)
        if max_qm > q0 && q0 > zero(q0)
            dt_base *= q0 / max_qm
        end
    end
    return dt_base
end

"""
    compute_vlasov_dt(sim::Simulation; c_cfl = sim.cfl, E0 = sim.metadata["E0"], kwargs...)

Compute the CFL-stable time step for `sim` using its current fields, grid, basis, and
background electric field `E0`.
"""
function compute_vlasov_dt(
        sim::Simulation;
        c_cfl::Real = sim.cfl,
        E0::NTuple{3, Real} = _meta_ntuple3(sim.metadata, "E0", (0.0, 0.0, 0.0)),
        kwargs...
    )
    return _cfl_dt(sim, c_cfl, E0, kwargs)
end

function _refresh_moments_if_empty!(sim::Simulation, nf::Real)
    if Float64(maximum(sim.fields.n)) <= 0.0 && sim.mgr.n_active > 0
        ms = _meta_multispecies(sim.metadata)
        if ms !== nothing
            ms_ws = _meta_multispecies_ws(sim.metadata)
            ub = ms_ws === nothing ? nothing : ms_ws.ubulk
            if sim.grid isa PhaseGrid3D3V
                compute_multispecies_moments_3d!(sim.fields, ms, sim.basis, sim.grid; ubulk = ub)
            elseif sim.grid isa PhaseGrid2D3V
                compute_multispecies_moments_2d!(sim.fields, ms, sim.basis, sim.grid; ubulk = ub)
            else
                compute_multispecies_moments_1d!(sim.fields, ms, sim.basis, sim.grid; ubulk = ub)
            end
        elseif sim.grid isa PhaseGrid3D3V
            compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active; n_floor = nf)
        elseif sim.grid isa PhaseGrid2D3V
            compute_moments_2d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active; n_floor = nf)
        else
            compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active; n_floor = nf)
        end
    end
    return nothing
end

"""
    compute_faraday_nsub(sim::Simulation, dt = nothing; kwargs...)

Compute an even SSP-RK3 Faraday subcycle count `n_sub` for `sim` over macro step `dt` (defaulting to
`sim.dt > 0 ? sim.dt : compute_vlasov_dt(sim)`) satisfying the Hall-whistler, resistive/Pedersen-diffusion,
motional, and Dedner-GLM CFL conditions. Refreshes ion moments first if `sim.fields.n` is uninitialized.
"""
function compute_faraday_nsub(
        sim::Simulation,
        dt::Union{Nothing, Real} = nothing;
        electron_model::Symbol = _meta_sym(sim.metadata, "electron_model", :isothermal),
        electron_mass::Real = _meta_float(sim.metadata, "electron_mass", 0.0),
        nu_en::Real = _meta_float(sim.metadata, "nu_en", 0.0),
        n_floor::Real = 1.0e-4,
        kwargs...
    )
    dt_val = dt === nothing ? (sim.dt > 0 ? sim.dt : compute_vlasov_dt(sim)) : dt
    _refresh_moments_if_empty!(sim, n_floor)
    return compute_faraday_nsub(
        sim.grid, sim.fields, sim.basis, dt_val;
        electron_model = electron_model,
        electron_mass = electron_mass,
        nu_en = nu_en,
        n_floor = n_floor,
        kwargs...
    )
end

"""
    adapt_sparse_blocks!(sim::Simulation; activate=true, prune=true,
                         f_spawn=sim.metadata["f_spawn"], f_prune=sim.metadata["f_prune"])

Run dynamic block-sparse velocity/spatial halo activation and/or empty-block pruning on a
`sparse = true` [`Simulation`](@ref). Invalidates cached collision cell maps in `sim.work`
whenever the active block list changes, and accumulates any pruned mass into
`sim.metadata["pruned_mass"]`. Returns `(n_spawned, n_pruned, pruned_mass)`.
"""
function adapt_sparse_blocks!(
        sim::Simulation;
        activate::Bool = true,
        prune::Bool = true,
        f_spawn::Real = _meta_float(sim.metadata, "f_spawn", 1.0e-6),
        f_prune::Real = _meta_float(sim.metadata, "f_prune", 1.0e-8)
    )
    _meta_bool(sim.metadata, "sparse", false) ||
        throw(ArgumentError("adapt_sparse_blocks! requires a Simulation created with sparse = true"))
    f_spawn_f = Float64(f_spawn)
    f_prune_f = Float64(f_prune)
    (isfinite(f_spawn_f) && f_spawn_f > 0.0) ||
        throw(ArgumentError("f_spawn must be finite and > 0 (got $f_spawn)"))
    (isfinite(f_prune_f) && f_prune_f >= 0.0) ||
        throw(ArgumentError("f_prune must be finite and >= 0 (got $f_prune)"))
    (!activate || !prune || f_prune_f <= f_spawn_f) ||
        throw(ArgumentError("f_prune ($f_prune) must be <= f_spawn ($f_spawn)"))

    Nv = _meta_ntuple3_int(sim.metadata, "Nv", (0, 0, 0))
    Nv[1] > 0 || throw(ArgumentError("Simulation metadata is missing valid Nv for sparse adaptation"))
    px = _meta_bool(sim.metadata, "periodic_x", true)
    py = _meta_bool(sim.metadata, "periodic_y", true)
    pz = _meta_bool(sim.metadata, "periodic_z", true)
    pv = _meta_bool(sim.metadata, "periodic_v", false)

    n_spawned = 0
    n_pruned = 0
    pruned_mass = 0.0

    @optional_timeit sim.timer "Sparse Adaptation" begin
        if sim.grid isa PhaseGrid3D3V
            Nx = size(sim.fields.n, 4)
            Ny = size(sim.fields.n, 5)
            Nz = size(sim.fields.n, 6)
            if activate
                n_spawned = activate_halo_blocks!(
                    sim.pool, sim.basis, sim.grid, sim.mgr, Nv;
                    Nx = Nx, Ny = Ny, Nz = Nz, f_spawn = f_spawn_f,
                    periodic_x = px, periodic_y = py, periodic_z = pz, periodic_v = pv
                )
            end
            if prune && f_prune_f > 0.0
                res = prune_empty_blocks!(
                    sim.pool, sim.basis, sim.grid, sim.mgr, Nv;
                    Nx = Nx, Ny = Ny, Nz = Nz, f_prune = f_prune_f,
                    periodic_x = px, periodic_y = py, periodic_z = pz, periodic_v = pv
                )
                n_pruned = res.n_pruned
                pruned_mass = res.pruned_mass
            end
        elseif sim.grid isa PhaseGrid2D3V
            Nx = size(sim.fields.n, 3)
            Ny = size(sim.fields.n, 4)
            if activate
                n_spawned = activate_halo_blocks!(
                    sim.pool, sim.basis, sim.grid, sim.mgr, Nv;
                    Nx = Nx, Ny = Ny, f_spawn = f_spawn_f,
                    periodic_x = px, periodic_y = py, periodic_v = pv
                )
            end
            if prune && f_prune_f > 0.0
                res = prune_empty_blocks!(
                    sim.pool, sim.basis, sim.grid, sim.mgr, Nv;
                    Nx = Nx, Ny = Ny, f_prune = f_prune_f,
                    periodic_x = px, periodic_y = py, periodic_v = pv
                )
                n_pruned = res.n_pruned
                pruned_mass = res.pruned_mass
            end
        else
            Nx = size(sim.fields.n, 2)
            if activate
                n_spawned = activate_halo_blocks!(
                    sim.pool, sim.basis, sim.grid, sim.mgr, Nv;
                    Nx = Nx, f_spawn = f_spawn_f, periodic_x = px, periodic_v = pv
                )
            end
            if prune && f_prune_f > 0.0
                res = prune_empty_blocks!(
                    sim.pool, sim.basis, sim.grid, sim.mgr, Nv;
                    Nx = Nx, f_prune = f_prune_f, periodic_x = px, periodic_v = pv
                )
                n_pruned = res.n_pruned
                pruned_mass = res.pruned_mass
            end
        end

        if n_spawned > 0 || n_pruned > 0
            sim.work.coll_offsets = nothing
            sim.work.coll_blocks = nothing
        end
        if activate
            sim.metadata["last_n_spawned"] = n_spawned
        end
        if prune
            sim.metadata["last_n_pruned"] = n_pruned
            if pruned_mass != 0.0
                sim.metadata["pruned_mass"] = _meta_float(sim.metadata, "pruned_mass", 0.0) + pruned_mass
            end
        end
    end

    return (n_spawned = n_spawned, n_pruned = n_pruned, pruned_mass = pruned_mass)
end

"""
    step!(sim::Simulation; dt=nothing, cfl=sim.cfl, n_sub=5, c_sub=0.6, min_nsub=2, max_nsub=100_000,
          apply_limiter=true, limiter_mode=sim.metadata["limiter_mode"], boundary_cond=nothing,
          Te=sim.metadata["Te"], gamma_e=sim.metadata["gamma_e"],
          electron_model=sim.metadata["electron_model"],
          electron_mass=sim.metadata["electron_mass"],
          nu_en=sim.metadata["nu_en"], E0=nothing, un=sim.metadata["un"],
          collisions=sim.metadata["collisions"], ionosphere=sim.metadata["ionosphere"],
          adapt_sparse=sim.metadata["adapt_sparse"], kwargs...)

Advance the simulation by one time step. Pass `n_sub = :auto` to adapt the Faraday subcycle count
to the instantaneous whistler/resistive/GLM CFL limit via [`compute_faraday_nsub`](@ref). When
`adapt_sparse = true` (on a `sparse = true` simulation), halo blocks are activated before and empty
blocks pruned after steps matching `adapt_interval`. Keyword overrides apply to this step without
mutating `sim.metadata`; for `:quasineutral`, `qn_itmax` may also be passed in `kwargs...`.
"""
function step!(
        sim::Simulation;
        dt = nothing,
        cfl = sim.cfl,
        n_sub::Union{Integer, Symbol} = 5,
        c_sub::Real = 0.6,
        min_nsub::Integer = 2,
        max_nsub::Integer = 100_000,
        apply_limiter::Bool = true,
        limiter_mode::Symbol = _meta_sym(sim.metadata, "limiter_mode", :zhang_shu),
        boundary_cond = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        Te::Real = _meta_float(sim.metadata, "Te", 0.0),
        gamma_e::Real = _meta_float(sim.metadata, "gamma_e", 5 / 3),
        electron_model::Symbol = _meta_sym(sim.metadata, "electron_model", :isothermal),
        electron_mass::Real = _meta_float(sim.metadata, "electron_mass", 0.0),
        nu_en::Real = _meta_float(sim.metadata, "nu_en", 0.0),
        E0 = nothing,
        un::Tuple{Real, Real, Real} = _meta_ntuple3(sim.metadata, "un", (0.0, 0.0, 0.0)),
        collisions = _meta_bgk(sim.metadata, "collisions"),
        ionosphere = _meta_ionosphere(sim.metadata, "ionosphere"),
        field_solver::Symbol = _meta_sym(sim.metadata, "field_solver", :explicit_rk3),
        adapt_sparse::Bool = _meta_bool(sim.metadata, "adapt_sparse", false),
        kwargs...
    )
    validate_electron_model(electron_model)
    field_solver in (:explicit_rk3, :implicit_midpoint) ||
        throw(ArgumentError("unknown field_solver = $(repr(field_solver)); expected :explicit_rk3 or :implicit_midpoint"))
    field_solver === :implicit_midpoint && !(sim.stepper in (:ssprk3, :lowstorage_rk2)) &&
        throw(ArgumentError("field_solver = :implicit_midpoint requires stepper = :ssprk3 or :lowstorage_rk2 (got :$(sim.stepper))"))
    limiter_mode in (:zhang_shu, :subcell, :none) || throw(
        ArgumentError("unknown limiter_mode = $(repr(limiter_mode)); expected :zhang_shu, :subcell, or :none")
    )
    isfinite(Te) || throw(ArgumentError("Te must be finite (got $Te)"))
    (isfinite(gamma_e) && gamma_e >= 1.0) || throw(ArgumentError("gamma_e must be finite and >= 1 (got $gamma_e)"))
    (isfinite(electron_mass) && electron_mass >= 0.0) ||
        throw(ArgumentError("electron_mass must be finite and >= 0 (got $electron_mass)"))
    electron_model === :inertial && !(electron_mass > 0.0) &&
        throw(ArgumentError("electron_model = :inertial requires electron_mass > 0"))
    (isfinite(nu_en) && nu_en >= 0.0) || throw(ArgumentError("nu_en must be finite and >= 0 (got $nu_en)"))
    all(isfinite, un) || throw(ArgumentError("un must be finite (got $un)"))
    (collisions === nothing || collisions isa BGKCollisionOperator) || throw(
        ArgumentError("collisions must be nothing or a BGKCollisionOperator (got $(typeof(collisions)))")
    )
    (ionosphere === nothing || ionosphere isa IonosphereCoupler) || throw(
        ArgumentError("ionosphere must be nothing or an IonosphereCoupler (got $(typeof(ionosphere)))")
    )
    if ionosphere !== nothing
        sim.grid isa PhaseGrid3D3V || throw(
            ArgumentError("ionosphere coupling is supported only in 3D3V simulations")
        )
        sim.stepper in (:ssprk3, :lowstorage_rk2) || throw(
            ArgumentError("stepper = :$(sim.stepper) does not support ionosphere coupling")
        )
        get(kwargs, :obstacle, nothing) === nothing || throw(
            ArgumentError("cannot specify both `obstacle` and `ionosphere` simultaneously")
        )
    end
    collisions !== nothing && sim.stepper in (:lowstorage_rk2, :poisson_rk2) && throw(
        ArgumentError("stepper = :$(sim.stepper) does not support BGK collisions")
    )
    if sim.grid isa PhaseGrid1D3V && boundary_cond isa BoundaryCondition1D
        (boundary_cond.left !== :periodic || boundary_cond.right !== :periodic) &&
            _meta_bool(sim.metadata, "periodic_x", true) && throw(
            ArgumentError("non-periodic BoundaryCondition1D requires Simulation(...; periodic_x = false)")
        )
    end
    if n_sub isa Integer
        n_sub >= 1 || throw(ArgumentError("n_sub must be >= 1 (got $n_sub)"))
    elseif n_sub !== :auto
        throw(ArgumentError("n_sub must be a positive Integer or :auto (got $(repr(n_sub)))"))
    end

    e0_explicit = E0 !== nothing
    if e0_explicit
        E0 isa Tuple{Real, Real, Real} || throw(ArgumentError("E0 must be a 3-tuple of Real (got $(repr(E0)))"))
        e0_val = (Float64(E0[1]), Float64(E0[2]), Float64(E0[3]))
    else
        e0_val = _meta_ntuple3(sim.metadata, "E0", (0.0, 0.0, 0.0))
    end
    all(isfinite, e0_val) || throw(ArgumentError("E0 must be finite (got $e0_val)"))
    any(!iszero, e0_val) && !(sim.stepper in (:quasineutral, :vlasov_rk3)) && throw(
        ArgumentError("nonzero background E0 is only supported with stepper = :quasineutral or :vlasov_rk3 (got :$(sim.stepper))")
    )
    nu_en > 0.0 && sim.stepper in (:poisson_rk2, :vlasov_rk3) && throw(
        ArgumentError("stepper = :$(sim.stepper) does not support electron-neutral collisions (nu_en > 0)")
    )
    nu_en > 0.0 && !(electron_mass > 0.0) && throw(
        ArgumentError("nu_en > 0 requires electron_mass > 0 (m_e / m_i)")
    )
    if dt === nothing
        (isfinite(cfl) && cfl > 0.0) || throw(ArgumentError("cfl must be finite and > 0 (got $cfl)"))
        actual_dt = _cfl_dt(sim, cfl, e0_val, kwargs)
        (isfinite(actual_dt) && actual_dt > zero(actual_dt)) || throw(
            DomainError(actual_dt, "step!: computed CFL time step is non-positive or non-finite (fields may have diverged)")
        )
    else
        (isfinite(dt) && dt >= 0.0) || throw(ArgumentError("dt must be finite and >= 0 (got $dt)"))
        actual_dt = dt
    end
    sim.dt = actual_dt
    n_sub_int = if n_sub isa Integer
        Int(n_sub)
    elseif field_solver === :implicit_midpoint
        1
    elseif sim.stepper in (:ssprk3, :lowstorage_rk2)
        nf = get(kwargs, :n_floor, 1.0e-4)
        _refresh_moments_if_empty!(sim, nf)
        if sim.grid isa PhaseGrid1D3V
            compute_faraday_nsub(
                sim.grid, sim.fields, sim.basis, actual_dt;
                eta = get(kwargs, :eta, 0.0), eta_h = get(kwargs, :eta_h, 0.0),
                upwind_fields = get(kwargs, :upwind_fields, true),
                upwind_alpha_w = get(kwargs, :upwind_alpha_w, 0.0), n_floor = nf,
                electron_model = electron_model, electron_mass = electron_mass, nu_en = nu_en,
                c_sub = c_sub, min_nsub = min_nsub, max_nsub = max_nsub
            )
        else
            compute_faraday_nsub(
                sim.grid, sim.fields, sim.basis, actual_dt;
                eta = get(kwargs, :eta, 0.0), eta_h = get(kwargs, :eta_h, 0.0),
                upwind_fields = get(kwargs, :upwind_fields, true),
                upwind_alpha_w = get(kwargs, :upwind_alpha_w, 0.0), n_floor = nf,
                electron_model = electron_model, electron_mass = electron_mass, nu_en = nu_en,
                c_sub = c_sub, min_nsub = min_nsub, max_nsub = max_nsub,
                B0x = get(kwargs, :B0x, nothing),
                B0y = get(kwargs, :B0y, nothing),
                B0z = get(kwargs, :B0z, nothing)
            )
        end
    else
        1
    end

    if adapt_sparse
        _meta_bool(sim.metadata, "sparse", false) ||
            throw(ArgumentError("adapt_sparse = true requires a Simulation created with sparse = true"))
        (halo_begin === nothing && halo_wait === nothing) ||
            throw(ArgumentError("adapt_sparse = true is not supported with distributed halo exchange"))
        adapt_int = _meta_int(sim.metadata, "adapt_interval", 1)
        if sim.step % adapt_int == 0
            adapt_sparse_blocks!(sim; activate = true, prune = false)
        end
    end

    ms = _meta_multispecies(sim.metadata)
    if ms !== nothing
        collisions === nothing ||
            throw(ArgumentError("multi-species Simulation does not support single-species BGK collisions"))
        ionosphere === nothing ||
            throw(ArgumentError("multi-species Simulation does not support ionosphere coupling"))
        ms_ws = _meta_multispecies_ws(sim.metadata)
        eta_val = get(kwargs, :eta, 0.0)
        eta_h_val = get(kwargs, :eta_h, 0.0)
        upw_val = get(kwargs, :upwind_fields, true)
        upw_aw = get(kwargs, :upwind_alpha_w, 0.0)
        nf_val = get(kwargs, :n_floor, 1.0e-4)
        coulomb_op = get(kwargs, :coulomb, nothing)
        coulomb_ws = get(kwargs, :coulomb_ws, nothing)
        if sim.grid isa PhaseGrid3D3V
            per_3d = (
                _meta_bool(sim.metadata, "periodic_x", true),
                _meta_bool(sim.metadata, "periodic_y", true),
                _meta_bool(sim.metadata, "periodic_z", true),
            )
            step_multispecies_3d!(
                ms, sim.fields, sim.basis, sim.grid, actual_dt;
                N_sub_fields = n_sub_int, field_solver = field_solver, gamma_e = gamma_e, T_e = Te,
                eta = eta_val, eta_h = eta_h_val,
                electron_model = electron_model, electron_mass = electron_mass,
                nu_en = nu_en, un = un, n_floor = nf_val,
                stepper = sim.stepper, coulomb = coulomb_op, coulomb_ws = coulomb_ws,
                ws = ms_ws, bcs = boundary_cond, obstacle = get(kwargs, :obstacle, nothing),
                B0x = get(kwargs, :B0x, nothing), B0y = get(kwargs, :B0y, nothing), B0z = get(kwargs, :B0z, nothing),
                periodic = per_3d, use_limiter = apply_limiter, limiter_mode = limiter_mode,
                upwind_fields = upw_val, upwind_alpha_w = upw_aw,
                halo_begin = halo_begin, halo_wait = halo_wait, timer = sim.timer
            )
        elseif sim.grid isa PhaseGrid2D3V
            per_2d = (
                _meta_bool(sim.metadata, "periodic_x", true),
                _meta_bool(sim.metadata, "periodic_y", true),
            )
            step_multispecies_2d!(
                ms, sim.fields, sim.basis, sim.grid, actual_dt;
                N_sub_fields = n_sub_int, field_solver = field_solver, gamma_e = gamma_e, T_e = Te,
                eta = eta_val, eta_h = eta_h_val,
                electron_model = electron_model, electron_mass = electron_mass,
                nu_en = nu_en, un = un, n_floor = nf_val,
                stepper = sim.stepper, coulomb = coulomb_op, coulomb_ws = coulomb_ws,
                ws = ms_ws, bcs = boundary_cond, obstacle = get(kwargs, :obstacle, nothing),
                B0x = get(kwargs, :B0x, nothing), B0y = get(kwargs, :B0y, nothing), B0z = get(kwargs, :B0z, nothing),
                periodic = per_2d, use_limiter = apply_limiter, limiter_mode = limiter_mode,
                upwind_fields = upw_val, upwind_alpha_w = upw_aw,
                halo_begin = halo_begin, halo_wait = halo_wait, timer = sim.timer
            )
        else
            per_1d = _meta_bool(sim.metadata, "periodic_x", true)
            step_multispecies_1d!(
                ms, sim.fields, sim.basis, sim.grid, actual_dt;
                N_sub_fields = n_sub_int, field_solver = field_solver, gamma_e = gamma_e, T_e = Te,
                eta = eta_val, eta_h = eta_h_val,
                electron_model = electron_model, electron_mass = electron_mass,
                nu_en = nu_en, un = un, n_floor = nf_val,
                stepper = sim.stepper, coulomb = coulomb_op, coulomb_ws = coulomb_ws,
                ws = ms_ws, bc = boundary_cond, periodic = per_1d,
                use_limiter = apply_limiter, limiter_mode = limiter_mode,
                upwind_fields = upw_val, upwind_alpha_w = upw_aw, timer = sim.timer
            )
        end
    elseif sim.grid isa PhaseGrid3D3V
        _step_3d!(
            sim, actual_dt, n_sub_int, field_solver, apply_limiter, limiter_mode,
            boundary_cond, halo_begin, halo_wait, Te, gamma_e, electron_model, electron_mass,
            nu_en, e0_val, un, collisions, ionosphere;
            kwargs...
        )
    elseif sim.grid isa PhaseGrid2D3V
        _step_2d!(
            sim, actual_dt, n_sub_int, field_solver, apply_limiter, limiter_mode,
            boundary_cond, halo_begin, halo_wait, Te, gamma_e, electron_model, electron_mass,
            nu_en, e0_val, un, collisions;
            kwargs...
        )
    else
        _step_1d!(
            sim, actual_dt, n_sub_int, field_solver, apply_limiter, limiter_mode,
            boundary_cond, Te, gamma_e, electron_model, electron_mass,
            nu_en, e0_val, e0_explicit, un, collisions;
            kwargs...
        )
    end

    sim.t += actual_dt
    sim.step += 1
    sim.n_subcycles = n_sub_int
    if adapt_sparse
        adapt_int = _meta_int(sim.metadata, "adapt_interval", 1)
        f_prune_val = _meta_float(sim.metadata, "f_prune", 1.0e-8)
        if f_prune_val > 0.0 && sim.step % adapt_int == 0
            adapt_sparse_blocks!(sim; activate = false, prune = true)
        end
    end
    return actual_dt
end

"""
    AbstractCallback

Abstract supertype for simulation event callbacks.
"""
abstract type AbstractCallback end

"""
    VTKCallback <: AbstractCallback

Periodically export hybrid macroscopic fields and optionally ion velocity distribution functions (VDFs) to VTK format.
"""
mutable struct VTKCallback <: AbstractCallback
    interval::Float64
    prefix::String
    outdir::String
    save_vdf::Bool
    vdf_spatial_idx::Tuple
    last_output::Float64
end

function VTKCallback(;
        interval::Real = 1.0, prefix::AbstractString = "sim", outdir::AbstractString = "vtk_output",
        save_vdf::Bool = false, vdf_spatial_idx::Tuple = ()
    )
    mkpath(outdir)
    return VTKCallback(Float64(interval), String(prefix), String(outdir), save_vdf, vdf_spatial_idx, -Inf)
end

function (cb::VTKCallback)(sim::Simulation, t::Real, step::Int; force::Bool = false)
    return if force || (t - cb.last_output >= cb.interval - 1.0e-12)
        cb.last_output = Float64(t)
        base_name = string(cb.prefix, "_", lpad(step, 6, '0'))
        fpath = joinpath(cb.outdir, base_name)
        write_vtk_fields(fpath, sim)
        if cb.save_vdf && !isempty(cb.vdf_spatial_idx)
            vdf_path = string(fpath, "_vdf")
            write_vtk_vdf(vdf_path, sim, cb.vdf_spatial_idx...)
        end
    end
end

"""
    SummaryCallback <: AbstractCallback

Periodically print time step status to standard output.
"""
mutable struct SummaryCallback <: AbstractCallback
    interval::Int
end
SummaryCallback(; interval::Int = 10) = SummaryCallback(interval)

function (cb::SummaryCallback)(sim::Simulation, t::Real, step::Int; force::Bool = false)
    return if force || (step % cb.interval == 0)
        println(stdout, "[Step $(lpad(step, 6))]  t = $(round(t, digits = 4)), dt = $(round(sim.dt, digits = 6)), subcycles = $(sim.n_subcycles)")
    end
end

"""
    run_simulation!(sim::Simulation; tspan=(0.0, 1.0), dt=nothing, cfl=sim.cfl,
                    max_steps=1_000_000, min_dt_ratio=1e-4, callbacks=nothing,
                    show_timer=true, verbose=true, kwargs...)

Trixi-style simulation driver advancing `sim` from `tspan[1]` to `tspan[2]`.
Profiles all sub-stages with `sim.timer`, invokes callbacks, and prints a formatted `TimerOutputs` table.
Throws `DomainError` if `sim.t` or `dt` becomes non-finite/non-positive, if the CFL step collapses
below `min_dt_ratio * dt_init`, or if the step count exceeds `max_steps`.
"""
function run_simulation!(
        sim::Simulation;
        tspan::Tuple{Real, Real} = (0.0, 1.0),
        dt = nothing,
        cfl::Real = sim.cfl,
        max_steps::Integer = 1_000_000,
        min_dt_ratio::Real = 1.0e-4,
        callbacks = nothing,
        show_timer::Bool = true,
        verbose::Bool = true,
        kwargs...
    )
    all(isfinite, tspan) || throw(ArgumentError("run_simulation! requires finite tspan (got $tspan)"))
    max_steps >= 1 || throw(ArgumentError("run_simulation! requires max_steps >= 1 (got $max_steps)"))
    (isfinite(min_dt_ratio) && 0.0 <= min_dt_ratio < 1.0) || throw(
        ArgumentError("run_simulation! requires finite 0 <= min_dt_ratio < 1 (got $min_dt_ratio)")
    )
    t_start, t_end = typeof(sim.t)(tspan[1]), typeof(sim.t)(tspan[2])
    sim.t = t_start
    cblist = callbacks === nothing ? AbstractCallback[] : (callbacks isa AbstractVector ? callbacks : [callbacks])

    e0_dt = haskey(kwargs, :E0) ? kwargs[:E0] : _meta_ntuple3(sim.metadata, "E0", (0.0, 0.0, 0.0))
    (e0_dt isa Tuple{Real, Real, Real} && all(isfinite, e0_dt)) ||
        throw(ArgumentError("E0 must be a finite 3-tuple of Real (got $(repr(e0_dt)))"))
    if t_start < t_end
        if dt === nothing
            (isfinite(cfl) && cfl > 0.0) || throw(ArgumentError("cfl must be finite and > 0 (got $cfl)"))
        else
            (isfinite(dt) && dt > 0.0) ||
                throw(ArgumentError("run_simulation! requires finite dt > 0 when tspan[1] < tspan[2] (got $dt)"))
        end
    end

    # Initial callback call at t = t_start
    for cb in cblist
        @optional_timeit sim.timer "IO & Callbacks" cb(sim, sim.t, sim.step; force = true)
    end

    if verbose
        println("Starting simulation: t = $t_start to $t_end (stepper: $(sim.stepper))")
    end

    t_tol = max(eps(typeof(sim.t)) * 10, eps(max(abs(t_start), abs(t_end))) * 10)
    steps_taken = 0
    dt_init = 0.0
    min_ratio_f = Float64(min_dt_ratio)
    while sim.t < t_end - t_tol
        steps_taken < max_steps || throw(
            DomainError(
                steps_taken,
                "run_simulation!: exceeded max_steps = $max_steps at t = $(sim.t) (target t_end = $t_end)"
            )
        )
        isfinite(sim.t) || throw(
            DomainError(sim.t, "run_simulation!: simulation time became non-finite at step $(sim.step)")
        )
        dt_cand = dt === nothing ? _cfl_dt(sim, cfl, e0_dt, kwargs) : dt
        (isfinite(dt_cand) && dt_cand > zero(dt_cand)) || throw(
            DomainError(
                dt_cand,
                "run_simulation!: non-positive or non-finite time step at t = $(sim.t), step = $(sim.step) (fields or moments may have diverged)"
            )
        )
        if dt === nothing
            if dt_init == 0.0
                dt_init = Float64(dt_cand)
            elseif min_ratio_f > 0.0 && Float64(dt_cand) < dt_init * min_ratio_f
                throw(
                    DomainError(
                        dt_cand,
                        "run_simulation!: CFL dt collapsed below min_dt_ratio * dt_init ($(dt_cand) < $(dt_init * min_ratio_f)) at t = $(sim.t), step = $(sim.step)"
                    )
                )
            end
        end
        rem = t_end - sim.t
        taking_final = dt_cand >= rem
        dt_step = taking_final ? rem : typeof(sim.t)(dt_cand)
        (isfinite(dt_step) && dt_step > zero(dt_step)) || throw(
            DomainError(dt_step, "run_simulation!: non-positive or non-finite remaining step at t = $(sim.t), step = $(sim.step)")
        )
        scale_t = max(abs(sim.t), abs(t_end))
        if !taking_final && !(scale_t + dt_step > scale_t)
            throw(
                DomainError(
                    dt_step,
                    "run_simulation!: time step underflowed below floating-point precision of tspan at t = $(sim.t), step = $(sim.step)"
                )
            )
        end

        step!(sim; dt = dt_step, kwargs...)
        steps_taken += 1
        if taking_final && sim.t < t_end
            sim.t = t_end
        end

        for cb in cblist
            @optional_timeit sim.timer "IO & Callbacks" cb(sim, sim.t, sim.step)
        end
    end

    # Final callback call at t = t_end
    for cb in cblist
        @optional_timeit sim.timer "IO & Callbacks" cb(sim, sim.t, sim.step; force = true)
    end

    if verbose
        println("Simulation completed: final t = $(sim.t), total steps = $(sim.step)")
    end

    if show_timer
        print_timer(stdout, sim.timer)
        println(stdout)
    end

    return sim
end

# IO wrappers for Simulation
function save_checkpoint(filepath::AbstractString, sim::Simulation; metadata::AbstractDict = Dict{String, Any}())
    merged_meta = copy(sim.metadata)
    merge!(merged_meta, metadata)

    return save_checkpoint(
        filepath, sim.grid, sim.basis, sim.fields, sim.pool, sim.mgr;
        t = sim.t,
        step = sim.step,
        dt = sim.dt,
        cfl = sim.cfl,
        n_subcycles = sim.n_subcycles,
        stepper = sim.stepper,
        metadata = merged_meta
    )
end

function write_vtk_fields(filepath::AbstractString, sim::Simulation)
    part = get(sim.metadata, "partition", nothing)
    if part !== nothing && sim.grid isa PhaseGrid3D3V
        gdims = get(sim.metadata, "global_dims", nothing)
        return write_pvtr_fields(filepath, part, sim.grid, sim.basis, sim.fields; global_dims = gdims)
    end
    return write_vtk_fields(filepath, sim.grid, sim.basis, sim.fields)
end

function write_vtk_vdf(filepath::AbstractString, sim::Simulation, ix::Int; α_spatial::Int = 0)
    return write_vtk_vdf(filepath, sim.grid, sim.basis, sim.pool, sim.mgr, ix; α_spatial = α_spatial)
end

function write_vtk_vdf(filepath::AbstractString, sim::Simulation, ix::Int, iy::Int)
    return write_vtk_vdf(filepath, sim.grid, sim.basis, sim.pool, sim.mgr, ix, iy)
end

function write_vtk_vdf(filepath::AbstractString, sim::Simulation, ix::Int, iy::Int, iz::Int)
    return write_vtk_vdf(filepath, sim.grid, sim.basis, sim.pool, sim.mgr, ix, iy, iz)
end

end # module SimulationModule

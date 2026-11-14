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
using ..BlockSparse: create_sparse_grid_1d3v, create_sparse_grid_2d3v, create_sparse_grid_3d3v
using ..TimeIntegration: ssp_rk3_vlasov_step!, ssp_rk3_hybrid_step!, ssp_rk2_lowstorage_hybrid_step!,
    ssp_rk2_lowstorage_poisson_step!, compute_vlasov_dt,
    ssp_rk3_hybrid_step_2d!, ssp_rk2_lowstorage_hybrid_step_2d!,
    ssp_rk3_hybrid_step_3d!, ssp_rk2_lowstorage_hybrid_step_3d!
using ..PoissonSolvers: PoissonSolver2D, PoissonSolver3D,
    ssp_rk2_lowstorage_poisson_step_2d!, ssp_rk2_lowstorage_poisson_step_3d!
using ..SpatialAMR: QuadtreeGrid2D, AMRFields2D, create_quadtree_2d, allocate_amr_fields_2d,
    adapt_grid!, step_amr_fields!
using ..Workspace: StepWorkspace, create_step_workspace, empty_step_workspace, validate_electron_model
using ..ElectronClosure: initialize_electron_pressure!
import ..IO: save_checkpoint, load_checkpoint, write_vtk_fields, write_vtk_vdf

export Simulation, step!, run_simulation!,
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
    Simulation(backend; dim=1, Nx, Ny=nothing, Nv, x_bounds, y_bounds=nothing, v_bounds, FT=Float64, FTF=Float64,
               sparse=false, stepper=:ssprk3, low_storage=false, max_blocks_factor=4,
               Bx=1.0, qm=1.0, ch=1.0, cp=0.1, cfl=0.4,
               electron_model=:isothermal, electron_mass=0.0, kwargs...)

Construct a high-level `Simulation` object for either 1D3V, 2D3V or 3D3V dense or dynamically
block-sparse grids.
`stepper` can be `:ssprk3` (3-register Shu-Osher SSP-RK3) or `:lowstorage_rk2` (2-register SSP-RK2, saving 33% memory).

`electron_model` selects the electron pressure closure (`:isothermal`, `:pe`, `:cgl`) and,
together with a positive `electron_mass`, the `:inertial` model that adds
`(m_e / n) ∂_t J` to the Ohm law.  Both are stored in `sim.metadata` and forwarded by
`step!`, so a single `Simulation` call fully determines the field model.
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
        Bx::Real = 1.0,
        qm::Real = 1.0,
        ch::Real = 1.0,
        cp::Real = 0.1,
        cfl::Real = 0.4,
        amr::Bool = false,
        max_amr_level::Integer = 3,
        adapt_interval::Integer = 5,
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
        limiter_mode::Symbol = :zhang_shu,
        partition = nothing
    )
    validate_electron_model(electron_model)
    limiter_mode in (:zhang_shu, :subcell, :none) ||
        throw(ArgumentError("unknown limiter_mode = $(repr(limiter_mode)); expected :zhang_shu, :subcell, or :none"))
    gamma_e >= 1 || throw(ArgumentError("gamma_e must be >= 1 (got $gamma_e)"))
    electron_mass >= 0 || throw(ArgumentError("electron_mass must be non-negative (got $electron_mass)"))
    electron_model === :inertial && electron_mass <= 0 &&
        throw(ArgumentError("electron_model = :inertial requires electron_mass > 0"))
    basis = gll_basis(Val(P), FT)
    actual_dim = dim === nothing ? ((Nz !== nothing || z_bounds !== nothing) ? 3 : ((Ny !== nothing || y_bounds !== nothing) ? 2 : 1)) : dim

    if actual_dim == 3
        actual_Ny = Ny === nothing ? Nx : Ny
        actual_Nz = Nz === nothing ? Nx : Nz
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
                qm = qm,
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
                qm = qm,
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
    elseif actual_dim == 2 && amr
        actual_Ny = Ny === nothing ? Nx : Ny
        actual_yb = y_bounds === nothing ? x_bounds : y_bounds
        tree = create_quadtree_2d(Nx, actual_Ny; x_bounds = x_bounds, y_bounds = actual_yb, max_level = Int(max_amr_level))
        amr_fields = allocate_amr_fields_2d(tree, FT)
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
            qm = qm,
            ch = ch,
            cp = cp,
            periodic_x = periodic_x,
            periodic_y = periodic_y,
            periodic_v = periodic_v,
            low_storage = low_storage,
            P = P
        )
        grid, pool, fields, mgr = tree, res.pool, amr_fields, res.mgr
        meta = Dict{String, Any}("amr" => true, "adapt_interval" => Int(adapt_interval))
        work = empty_step_workspace(FTF)
        return Simulation{FT, FTF, typeof(grid), typeof(basis), typeof(fields), typeof(pool), typeof(mgr), typeof(backend), typeof(work)}(
            grid, basis, fields, pool, mgr, backend, work,
            zero(FT), 0, zero(FT), FT(cfl), 1, stepper, meta
        )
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
                qm = qm,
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
                qm = qm,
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
    elseif sparse
        nvx, nvy, nvz = Nv isa Integer ? (Nv, Nv, Nv) : Nv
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
            Bx = Bx,
            qm = qm,
            periodic_x = periodic_x,
            low_storage = low_storage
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
            Bx = Bx,
            qm = qm,
            periodic_x = periodic_x,
            periodic_v = periodic_v,
            low_storage = low_storage,
            P = P,
            electron_model = electron_model
        )
    end

    initialize_electron_pressure!(fields, Te; gamma_e = gamma_e, electron_model = electron_model)
    meta = Dict{String, Any}(
        "Te" => Float64(Te), "gamma_e" => Float64(gamma_e),
        "electron_model" => electron_model,
        "electron_mass" => Float64(electron_mass),
        "limiter_mode" => limiter_mode,
        "periodic_x" => Bool(periodic_x),
        "periodic_y" => Bool(periodic_y),
        "periodic_z" => Bool(periodic_z)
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
@inline function _meta_int(d::Dict{String, Any}, k::String, def::Int)
    v = get(d, k, def)
    v isa Int && return v
    v isa Int32 && return Int(v)
    throw(TypeError(:_meta_int, k, Union{Int, Int32}, v))
end
@inline function _meta_bool(d::Dict{String, Any}, k::String, def::Bool)
    v = get(d, k, def)
    v isa Bool && return v
    throw(TypeError(:_meta_bool, k, Bool, v))
end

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

function _step_3d!(
        sim::Simulation, actual_dt, n_sub, apply_limiter, limiter_mode,
        boundary_cond, halo_begin, halo_wait, Te, gamma_e, electron_model, electron_mass;
        kwargs...
    )
    stepper = sim.stepper
    return if stepper === :poisson_rk2
        solver = _get_poisson_solver_3d!(sim)
        ssp_rk2_lowstorage_poisson_step_3d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr, solver;
            dt = actual_dt,
            use_limiter = apply_limiter,
            timer = sim.timer,
            kwargs...
        )
    elseif stepper === :lowstorage_rk2
        ssp_rk2_lowstorage_hybrid_step_3d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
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
            work = sim.work,
            kwargs...
        )
    else
        ssp_rk3_hybrid_step_3d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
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
            work = sim.work,
            kwargs...
        )
    end
end

function _step_2d!(
        sim::Simulation, actual_dt, n_sub, apply_limiter, limiter_mode,
        boundary_cond, halo_begin, halo_wait, Te, gamma_e, electron_model, electron_mass;
        kwargs...
    )
    stepper = sim.stepper
    return if stepper === :poisson_rk2
        solver = _get_poisson_solver_2d!(sim)
        ssp_rk2_lowstorage_poisson_step_2d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr, solver;
            dt = actual_dt,
            use_limiter = apply_limiter,
            timer = sim.timer,
            kwargs...
        )
    elseif stepper === :lowstorage_rk2
        ssp_rk2_lowstorage_hybrid_step_2d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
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
            work = sim.work,
            kwargs...
        )
    else
        ssp_rk3_hybrid_step_2d!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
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
            work = sim.work,
            kwargs...
        )
    end
end

function _step_1d!(
        sim::Simulation, actual_dt, n_sub, apply_limiter, limiter_mode,
        boundary_cond, Te, gamma_e, electron_model, electron_mass;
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
            work = sim.work,
            kwargs...
        )
    elseif stepper === :vlasov_rk3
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
            work = sim.work,
            kwargs...
        )
    elseif stepper === :lowstorage_rk2
        ssp_rk2_lowstorage_hybrid_step!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            bc = boundary_cond,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            work = sim.work,
            kwargs...
        )
    else
        ssp_rk3_hybrid_step!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = actual_dt,
            n_sub = n_sub,
            use_limiter = apply_limiter,
            limiter_mode = limiter_mode,
            bc = boundary_cond,
            timer = sim.timer,
            Te = Te,
            gamma_e = gamma_e,
            electron_model = electron_model,
            electron_mass = electron_mass,
            work = sim.work,
            kwargs...
        )
    end
end

"""
    step!(sim::Simulation; dt=nothing, cfl=sim.cfl, apply_limiter=true, boundary_cond=nothing, kwargs...)

Advance the simulation by one coupled hybrid time step.
"""
function step!(
        sim::Simulation;
        dt = nothing,
        cfl = sim.cfl,
        n_sub::Integer = 5,
        apply_limiter::Bool = true,
        limiter_mode::Symbol = _meta_sym(sim.metadata, "limiter_mode", :zhang_shu),
        boundary_cond = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        Te::Real = _meta_float(sim.metadata, "Te", 0.0),
        gamma_e::Real = _meta_float(sim.metadata, "gamma_e", 5 / 3),
        electron_model::Symbol = _meta_sym(sim.metadata, "electron_model", :isothermal),
        electron_mass::Real = _meta_float(sim.metadata, "electron_mass", 0.0),
        kwargs...
    )
    if sim.grid isa QuadtreeGrid2D
        actual_dt = dt === nothing ? typeof(sim.t)(0.01) : typeof(sim.t)(dt)
        sim.dt = actual_dt
        adapt_interval = _meta_int(sim.metadata, "adapt_interval", 5)
        if sim.step > 0 && sim.step % adapt_interval == 0
            adapt_grid!(sim.grid, sim.fields; kwargs...)
        end
        step_amr_fields!(sim.grid, sim.fields, actual_dt; kwargs...)
        sim.t += actual_dt
        sim.step += 1
        return actual_dt
    end

    actual_dt = dt === nothing ? compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = cfl) : dt
    sim.dt = actual_dt
    n_sub_int = Int(n_sub)

    if sim.grid isa PhaseGrid3D3V
        _step_3d!(
            sim, actual_dt, n_sub_int, apply_limiter, limiter_mode,
            boundary_cond, halo_begin, halo_wait, Te, gamma_e, electron_model, electron_mass;
            kwargs...
        )
    elseif sim.grid isa PhaseGrid2D3V
        _step_2d!(
            sim, actual_dt, n_sub_int, apply_limiter, limiter_mode,
            boundary_cond, halo_begin, halo_wait, Te, gamma_e, electron_model, electron_mass;
            kwargs...
        )
    else
        _step_1d!(
            sim, actual_dt, n_sub_int, apply_limiter, limiter_mode,
            boundary_cond, Te, gamma_e, electron_model, electron_mass;
            kwargs...
        )
    end

    sim.t += actual_dt
    sim.step += 1
    sim.n_subcycles = n_sub_int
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
    run_simulation!(sim::Simulation; tspan=(0.0, 1.0), dt=nothing, callbacks=nothing, show_timer=true, verbose=true, kwargs...)

Trixi-style simulation driver advancing `sim` from `tspan[1]` to `tspan[2]`.
Profiles all sub-stages with `sim.timer`, invokes callbacks, and prints a formatted `TimerOutputs` table.
"""
function run_simulation!(
        sim::Simulation;
        tspan::Tuple{Real, Real} = (0.0, 1.0),
        dt = nothing,
        callbacks = nothing,
        show_timer::Bool = true,
        verbose::Bool = true,
        kwargs...
    )
    t_start, t_end = typeof(sim.t)(tspan[1]), typeof(sim.t)(tspan[2])
    sim.t = t_start
    cblist = callbacks === nothing ? AbstractCallback[] : (callbacks isa AbstractVector ? callbacks : [callbacks])

    # Initial callback call at t = t_start
    for cb in cblist
        @optional_timeit sim.timer "IO & Callbacks" cb(sim, sim.t, sim.step; force = true)
    end

    if verbose
        println("Starting simulation: t = $t_start to $t_end (stepper: $(sim.stepper))")
    end

    while sim.t < t_end - eps(typeof(sim.t)) * 10
        dt_cand = dt === nothing ? (sim.grid isa QuadtreeGrid2D ? typeof(sim.t)(0.01) : compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = sim.cfl)) : dt
        dt_step = min(dt_cand, t_end - sim.t)

        step!(sim; dt = dt_step, kwargs...)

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

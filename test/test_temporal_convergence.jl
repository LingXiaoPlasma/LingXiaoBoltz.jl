using Test
using Printf
using KernelAbstractions
using VlasovDG
using VlasovDG.CFLAlleviation, VlasovDG.IMEX, VlasovDG.MultiSpecies

# ==============================================================================
# Temporal order of accuracy of the coupled hybrid steppers (Phase 14, M66)
#
# Spatial resolution is fixed and only `dt` is refined, against a reference run at
# dt/16 of the coarsest level, so the measured slope is the order in time of the
# *coupled* (f, B) update — the property the stepper names promise.  The limiter is
# off because its activation pattern changes with `dt`.
#
# The initial state is a smooth drifting Maxwellian with a transverse magnetic
# perturbation on a periodic box of length 2π, so moments, Ohm's law, the Hall term
# and Faraday's law all contribute at O(1).
# ==============================================================================

const _TC_V = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
const _TC_L = 2π

function _tc_sim(dim, stepper)
    return dim == 1 ?
        Simulation(CPU(); dim = 1, Nx = 3, Nv = 3, x_bounds = (0.0, _TC_L), v_bounds = _TC_V, stepper = stepper) :
        dim == 2 ?
        Simulation(
            CPU(); dim = 2, Nx = 3, Ny = 2, Nv = 2, x_bounds = (0.0, _TC_L), y_bounds = (0.0, _TC_L),
            v_bounds = _TC_V, stepper = stepper
        ) :
        Simulation(
            CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, _TC_L), y_bounds = (0.0, _TC_L),
            z_bounds = (0.0, _TC_L), v_bounds = _TC_V, stepper = stepper
        )
end

# Physical coordinate of node `a` in element `i` along a spatial axis.
_tc_x(xmin, dx, ξ, i, a) = xmin + dx * ((i - 1) + (ξ[a] + 1) / 2)

function _tc_phase(grid, ξ, idx, nodes)
    dim = length(idx)
    x = _tc_x(grid.xmin, grid.dx, ξ, idx[1], nodes[1])
    y = dim >= 2 ? _tc_x(grid.ymin, grid.dy, ξ, idx[2], nodes[2]) : 0.0
    z = dim >= 3 ? _tc_x(grid.zmin, grid.dz, ξ, idx[3], nodes[3]) : 0.0
    return x + 0.5 * y + 0.25 * z
end

function _tc_init!(sim)
    pool, fields, grid, ξ = sim.pool, sim.fields, sim.grid, sim.basis.ξ
    P = length(ξ)
    dim = ndims(pool.f) - 4
    coords = Array(pool.block_coords)
    vth2 = 2 * 0.7^2
    for b in axes(pool.f, ndims(pool.f)), sn in CartesianIndices(ntuple(_ -> P, dim)), vn in CartesianIndices((P, P, P))
        si = ntuple(d -> coords[d, b], dim)
        φ = _tc_phase(grid, ξ, si, Tuple(sn))
        v = ntuple(d -> grid.vmin[d] + grid.dv[d] * ((coords[dim + d, b] - 1) + (ξ[vn[d]] + 1) / 2), 3)
        n = 1 + 0.1 * sin(φ)
        u = (0.0, -0.1 * cos(φ), -0.1 * sin(φ))
        pool.f[Tuple(vn)..., Tuple(sn)..., b] = n / (π * vth2)^1.5 * exp(-sum((v .- u) .^ 2) / vth2)
    end
    for I in CartesianIndices(fields.By)
        sn = ntuple(d -> I[d], dim)
        si = ntuple(d -> I[dim + d], dim)
        φ = _tc_phase(grid, ξ, si, sn)
        fields.By[I] = 0.1 * cos(φ)
        fields.Bz[I] = 0.1 * sin(φ)
        dim > 1 && (fields.Bx[I] = 1.0)
    end
    return sim
end

const _TC_STEPPERS = (
    (1, :ssprk3, ssp_rk3_hybrid_step!),
    (1, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step!),
    (2, :ssprk3, ssp_rk3_hybrid_step_2d!),
    (2, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step_2d!),
    (3, :ssprk3, ssp_rk3_hybrid_step_3d!),
    (3, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step_3d!),
)

function _tc_run(dim, stepper, step!, dt; T = 0.2, n_sub = 4)
    sim = _tc_init!(_tc_sim(dim, stepper))
    for _ in 1:round(Int, T / dt)
        step!(
            sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
            dt = dt, n_sub = n_sub, use_limiter = false, work = sim.work
        )
    end
    return copy(sim.pool.f), copy(sim.fields.By)
end

"""
    temporal_orders(dim, stepper, step!) -> (errors_f, orders_f, orders_B)

Max-norm errors of `f` at dt = 0.02, 0.01, 0.005 against dt = 0.00125, and the
observed orders between consecutive levels for `f` and `By`.
"""
function temporal_orders(dim, stepper, step!)
    dts = (0.02, 0.01, 0.005)
    f_ref, B_ref = _tc_run(dim, stepper, step!, dts[end] / 4)
    runs = map(dt -> _tc_run(dim, stepper, step!, dt), dts)
    ef = [maximum(abs, r[1] .- f_ref) for r in runs]
    eB = [maximum(abs, r[2] .- B_ref) for r in runs]
    return ef, log2.(ef[1:2] ./ ef[2:3]), log2.(eB[1:2] ./ eB[2:3])
end

@testset "Temporal order of the coupled hybrid steppers" begin
    for (dim, stepper, step!) in _TC_STEPPERS
        ef, of, oB = temporal_orders(dim, stepper, step!)
        @info @sprintf(
            "%dD %-15s  err_f = %.2e %.2e %.2e   order f = %.2f %.2f   order B = %.2f %.2f",
            dim, stepper, ef..., of..., oB...
        )
        @testset "$(dim)D $(stepper)" begin
            # Second order in time (M67 Strang coupling; the per-stage interleaving it
            # replaced measured 1.0-1.25).
            @test minimum(of) >= 1.8
            @test minimum(oB) >= 1.8
        end
    end
end

# ------------------------------------------------------------------------------
# Multi-species steps (Phase 14, M68).  They share the Strang driver: composite
# moments, one E per Vlasov stage for all species, B advanced only in the two field
# half steps.  Before M68 the 2D/3D steps advanced B once more per species.
# ------------------------------------------------------------------------------

_ms_scratch(dim, sim) = dim == 1 ? allocate_fields_1d(CPU(), size(sim.fields.By, 2)) :
    dim == 2 ? allocate_fields_2d(CPU(), size(sim.fields.By)[3:4]...) :
    allocate_fields_3d(CPU(), size(sim.fields.By)[4:6]...)

function _ms_state(dim, sims, species)
    d = [_ms_scratch(dim, s) for s in sims]
    args = (species, [s.pool for s in sims])
    rest = ([x.n for x in d], [x.ux for x in d], [x.uy for x in d], [x.uz for x in d])
    return dim == 1 ? MultiSpeciesState1D(args..., [s.mgr for s in sims], rest...) :
        dim == 2 ? MultiSpeciesState2D(args..., rest...) :
        MultiSpeciesState3D(args..., [s.mgr for s in sims], rest...)
end

const _MS_STEP = (step_multispecies_1d!, step_multispecies_2d!, step_multispecies_3d!)
const _RK2_STEP = (ssp_rk2_lowstorage_hybrid_step!, ssp_rk2_lowstorage_hybrid_step_2d!, ssp_rk2_lowstorage_hybrid_step_3d!)

@testset "Multi-species step with one species == single-species step" begin
    for dim in (1, 2, 3)
        a = _tc_init!(_tc_sim(dim, :lowstorage_rk2))
        b = _tc_init!(_tc_sim(dim, :lowstorage_rk2))
        _RK2_STEP[dim](a.pool, a.fields, a.basis, a.grid, a.mgr; dt = 0.01, n_sub = 4, Te = 0.5)
        _MS_STEP[dim](_ms_state(dim, [b], [Proton(Float64)]), b.fields, b.basis, b.grid, 0.01; N_sub_fields = 4, T_e = 0.5)
        @test maximum(abs, a.pool.f .- b.pool.f) < 1.0e-12
        @test maximum(abs, a.fields.By .- b.fields.By) < 1.0e-12
    end
end

function _ms_run(dim, dt; T = 0.2)
    p = _tc_init!(_tc_sim(dim, :lowstorage_rk2))
    a = _tc_init!(_tc_sim(dim, :lowstorage_rk2))
    a.pool.f .*= 0.05                                    # alphas: 5 % of the proton density
    # Limiter off, as in the single-species gate: on this coarse velocity grid it clips
    # slightly negative tail values, which reduces the measured order to ~1.
    st = _ms_state(dim, [p, a], [Proton(Float64), Alpha(Float64)])
    for _ in 1:round(Int, T / dt)
        _MS_STEP[dim](st, p.fields, p.basis, p.grid, dt; N_sub_fields = 4, T_e = 0.5, use_limiter = false)
    end
    return copy(p.pool.f), copy(a.pool.f), copy(p.fields.By)
end

@testset "Temporal order of the multi-species steps (H⁺ + He²⁺)" begin
    for dim in (1, 2, 3)
        dts = (0.02, 0.01, 0.005)
        ref = _ms_run(dim, dts[end] / 4)
        runs = map(dt -> _ms_run(dim, dt), dts)
        orders = map(1:3) do k                           # f_p, f_α, By
            e = [maximum(abs, r[k] .- ref[k]) for r in runs]
            log2.(e[1:2] ./ e[2:3])
        end
        @info @sprintf(
            "%dD multi-species  order f_p = %.2f %.2f   f_α = %.2f %.2f   By = %.2f %.2f",
            dim, orders[1]..., orders[2]..., orders[3]...
        )
        @test minimum(minimum.(orders)) >= 1.8
    end
end

# ------------------------------------------------------------------------------
# IMEX and LTS hybrid steps (Phase 14, M68).  Both run on the Strang driver with E
# re-evaluated at every Vlasov stage: IMEX with one predictor-corrector pass per
# implicit stage, LTS with time-interpolated shell neighbours.  Before M68 both
# were Lie-split with E frozen across the step and measured order ~1.
# Nv = 3 so that r_core = 1.5 gives both core and tail blocks.
# ------------------------------------------------------------------------------

_alt_sim(dim) = dim == 1 ?
    _tc_init!(Simulation(CPU(); dim = 1, Nx = 3, Nv = 3, x_bounds = (0.0, _TC_L), v_bounds = _TC_V)) :
    _tc_init!(
        Simulation(
            CPU(); dim = 2, Nx = 3, Ny = 2, Nv = 3, x_bounds = (0.0, _TC_L), y_bounds = (0.0, _TC_L), v_bounds = _TC_V
        )
    )

_imex_step!(s, dt) = (ndims(s.pool.f) == 5 ? imex_ark2_hybrid_step_1d! : imex_ark2_hybrid_step_2d!)(
    s.pool, s.fields, s.basis, s.grid, s.mgr; dt = dt, n_sub = 4, use_limiter = false
)
function _lts_hybrid!(s, dt)
    sh = classify_velocity_shells(s.grid, s.pool, s.mgr; r_core = 1.5)
    return (ndims(s.pool.f) == 5 ? lts_hybrid_step_1d! : lts_hybrid_step_2d!)(
        s.pool, s.fields, s.basis, s.grid, s.mgr, sh; dt = dt, n_sub = 4
    )
end

@testset "Temporal order of the IMEX and LTS hybrid steps" begin
    for (name, step!) in (("IMEX", _imex_step!), ("LTS", _lts_hybrid!)), dim in (1, 2)
        run(dt) = (
            s = _alt_sim(dim); for _ in 1:round(Int, 0.2 / dt)
                step!(s, dt)
            end; (copy(s.pool.f), copy(s.fields.By))
        )
        ref = run(0.00125)
        rs = map(run, (0.02, 0.01, 0.005))
        orders = map(1:2) do k
            e = [maximum(abs, r[k] .- ref[k]) for r in rs]
            log2.(e[1:2] ./ e[2:3])
        end
        @info @sprintf("%dD %-4s hybrid  order f = %.2f %.2f   By = %.2f %.2f", dim, name, orders[1]..., orders[2]...)
        @test minimum(minimum.(orders)) >= 1.8
    end
end

# ------------------------------------------------------------------------------
# CGL electron pressures (Phase 14, M74).  The double-adiabatic invariant advance is
# a third sub-flow, composed symmetrically: Φ_P(dt/2) Φ_B(dt/2) Φ_A(dt) Φ_B(dt/2)
# Φ_P(dt/2), with Heun inside Φ_P and fresh moments before each half step.  Before
# M74 it was one forward-Euler Φ_P(dt) at the end of the step, first order in the
# pressures (and, in 2D, in f and B through Ohm's law: measured 1.1-1.3).
# ------------------------------------------------------------------------------

function _cgl_sim(dim, stepper)
    kw = dim == 1 ? (; dim = 1, Nx = 3, Nv = 3, x_bounds = (0.0, _TC_L)) :
        dim == 2 ? (; dim = 2, Nx = 3, Ny = 2, Nv = 2, x_bounds = (0.0, _TC_L), y_bounds = (0.0, _TC_L)) :
        (; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, _TC_L), y_bounds = (0.0, _TC_L), z_bounds = (0.0, _TC_L))
    s = _tc_init!(Simulation(CPU(); kw..., v_bounds = _TC_V, stepper, electron_model = :cgl))
    s.fields.Pe_par .= 0.3 .+ 0.5 .* s.fields.By       # smooth anisotropic pressure
    s.fields.Pe_perp .= 0.25 .+ 0.5 .* s.fields.Bz
    return s
end

function _cgl_run(dim, stepper, dt; T = 0.2)
    s = _cgl_sim(dim, stepper)
    for _ in 1:round(Int, T / dt)
        step!(s; dt, Te = 0.3, electron_model = :cgl, apply_limiter = false)
    end
    return copy(s.pool.f), copy(s.fields.By), copy(s.fields.Pe_par), copy(s.fields.Pe_perp)
end

@testset "Temporal order with the CGL electron closure" begin
    for (dim, stepper) in ((1, :ssprk3), (2, :ssprk3), (2, :lowstorage_rk2), (3, :ssprk3))
        ref = _cgl_run(dim, stepper, 0.00125)
        rs = map(dt -> _cgl_run(dim, stepper, dt), (0.02, 0.01, 0.005))
        orders = map(1:4) do k                            # f, By, Pe_par, Pe_perp
            e = [maximum(abs, r[k] .- ref[k]) for r in rs]
            log2.(e[1:2] ./ e[2:3])
        end
        @info @sprintf(
            "%dD %-15s CGL  order f = %.2f %.2f  By = %.2f %.2f  Pe_par = %.2f %.2f  Pe_perp = %.2f %.2f",
            dim, stepper, orders[1]..., orders[2]..., orders[3]..., orders[4]...
        )
        @test minimum(minimum.(orders)) >= 1.8
    end
end

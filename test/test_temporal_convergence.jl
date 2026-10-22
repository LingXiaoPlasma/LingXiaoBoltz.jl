using Test
using Printf
using KernelAbstractions
using VlasovDG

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
            @test minimum(of) > 0.8        # convergent at all
            # M66 gate: second order in time. Broken until the coupling is fixed (M67).
            @test_broken minimum(of) >= 1.8
            @test_broken minimum(oB) >= 1.8
        end
    end
end

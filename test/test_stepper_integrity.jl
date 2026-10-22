using Test
using Random
using KernelAbstractions
using VlasovDG

# ==============================================================================
# Stepper integrity (Phase 14, M64/M65)
#
# Properties the hybrid steppers must satisfy *exactly*, checked on non-uniform
# random states.  The uniform states used by `reference_fingerprints.jl` make every
# stencil trivially exact, which is why these defects went unnoticed:
#
#   M64  a fused stage update equals `c_base*f_base + c_src*f_src + c_dt*RHS(f_src)`
#        computed through the unfused `rhs` path, and refuses to run in place;
#   M65  the workspace (`work`) path and the allocating (`work = nothing`) path of
#        every hybrid stepper give bitwise identical results.
# ==============================================================================

const _V3 = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))

_sim(dim; kw...) = dim == 1 ?
    Simulation(CPU(); dim = 1, Nx = 6, Nv = 3, x_bounds = (0.0, 1.0), v_bounds = _V3, kw...) :
    dim == 2 ?
    Simulation(CPU(); dim = 2, Nx = 3, Ny = 3, Nv = 2, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = _V3, kw...) :
    Simulation(
        CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = _V3, kw...
    )

function _randomise!(sim; seed = 7)
    rng = Xoshiro(seed)
    sim.pool.f .= 1 .+ 0.2 .* rand(rng, size(sim.pool.f)...)
    for name in (:Ex, :Ey, :Ez, :By, :Bz)
        a = getfield(sim.fields, name)
        a .= 0.3 .* (rand(rng, size(a)...) .- 0.5)
    end
    return sim
end

_dim(sim) = ndims(sim.pool.f) - 4

_rhs!(sim, n) = _dim(sim) == 1 ? vlasov_dg_rhs!(sim.pool, sim.fields, sim.basis, sim.grid, n) :
    _dim(sim) == 2 ? vlasov_dg_rhs_2d!(sim.pool, sim.fields, sim.basis, sim.grid, n) :
    vlasov_dg_rhs_3d!(sim.pool, sim.fields, sim.basis, sim.grid, n)

_update!(sim, args...) = _dim(sim) == 1 ? vlasov_dg_stage_update!(args..., sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 5)) :
    _dim(sim) == 2 ? vlasov_dg_stage_update_2d!(args..., sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 6)) :
    vlasov_dg_stage_update_3d!(args..., sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 7))

@testset "Stepper integrity (M64: fused stage update)" begin
    for dim in (1, 2, 3)
        sim = _randomise!(_sim(dim))
        p = sim.pool
        n = size(p.f, ndims(p.f))
        base = 1 .+ 0.1 .* rand(Xoshiro(3), size(p.f)...)
        c_base, c_src, c_dt = 0.75, 0.25, 0.25 * 0.01

        _rhs!(sim, n)
        expected = c_base .* base .+ c_src .* p.f .+ c_dt .* p.rhs

        out = similar(p.f)
        _update!(sim, out, p.f, base, c_base, c_src, c_dt)
        @test maximum(abs, out .- expected) < 1.0e-13

        # Running in place used to be silently wrong (stencils read updated nodes).
        @test_throws ArgumentError _update!(sim, p.f, p.f, base, c_base, c_src, c_dt)
    end

    # SSP-RK3 needs `pool.rhs` as a third register.
    sim = _sim(2; stepper = :lowstorage_rk2)
    @test length(sim.pool.rhs) == 0
    @test_throws ArgumentError ssp_rk3_hybrid_step_2d!(
        sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr; dt = 1.0e-3
    )
end

const _HYBRID_STEPPERS = (
    (1, :ssprk3, ssp_rk3_hybrid_step!),
    (1, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step!),
    (2, :ssprk3, ssp_rk3_hybrid_step_2d!),
    (2, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step_2d!),
    (3, :ssprk3, ssp_rk3_hybrid_step_3d!),
    (3, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step_3d!),
)

function _hybrid_state(dim, stepper, step!, use_work; nsteps = 3)
    sim = _randomise!(_sim(dim; stepper = stepper))
    if dim > 1
        sim.fields.Bx .= 1 .+ 0.1 .* (rand(Xoshiro(11), size(sim.fields.Bx)...) .- 0.5)
    end
    work = use_work ? create_step_workspace(CPU(), sim.fields, sim.pool) : nothing
    for _ in 1:nsteps
        step!(sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr; dt = 2.0e-3, n_sub = 3, work = work)
    end
    names = dim == 1 ? (:By, :Bz, :Ex, :Ey, :Ez) : (:Bx, :By, :Bz, :psi, :Ex, :Ey, :Ez)
    return copy(sim.pool.f), map(nm -> copy(getfield(sim.fields, nm)), names)
end

@testset "Stepper integrity (M65: workspace path == allocating path)" begin
    for (dim, stepper, step!) in _HYBRID_STEPPERS
        f_w, F_w = _hybrid_state(dim, stepper, step!, true)
        f_n, F_n = _hybrid_state(dim, stepper, step!, false)
        @testset "$(dim)D $(stepper)" begin
            @test f_w == f_n
            @test all(F_w .== F_n)
        end
    end
end

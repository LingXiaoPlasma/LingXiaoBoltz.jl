using Test
using Random
using KernelAbstractions
using LingXiaoBoltz

@isdefined(is_full_tier) || include(joinpath(@__DIR__, "test_utils.jl"))

const _CPU_PS_2D = is_full_tier() ? (2, 3, 4, 5) : (3, 4)
const _CPU_PS_3D = is_full_tier() ? (2, 3, 4, 5) : (4,)

# ==============================================================================
# Native CPU Vlasov kernels
#
# Host arrays dispatch to the element-loop kernels in `src/KernelsVlasovCPU.jl`;
# the KernelAbstractions kernels stay in use for device arrays.  The native path
# reproduces the KA arithmetic term for term, so the two must agree *bitwise*, on
# random data with random fields and ghost planes, at every supported degree.
# ==============================================================================

const _K2 = LingXiaoBoltz.KernelsVlasovCPU

function _random_2d(P; seed = 1, periodic = true)
    sim = Simulation(
        CPU(); dim = 2, Nx = 3, Ny = 2, Nv = (2, 3, 2), P = P,
        periodic_x = periodic, periodic_y = periodic,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    )
    p, F, rng = sim.pool, sim.fields, Xoshiro(seed)
    p.f .= 1 .+ 0.1 .* rand(rng, size(p.f)...)
    p.f0 .= 1 .+ 0.1 .* rand(rng, size(p.f)...)
    for a in (F.Ex, F.Ey, F.Ez, F.Bx, F.By, F.Bz)
        a .= 0.4 .* (rand(rng, size(a)...) .- 0.5)
    end
    for a in (p.f_bc_x_left, p.f_bc_x_right, p.f_bc_y_left, p.f_bc_y_right)
        a .= rand(rng, size(a)...)
    end
    return sim
end

function _stage_2d(sim, dest; force_ka)
    _K2._FORCE_KA_CPU[] = force_ka
    try
        vlasov_dg_stage_update_2d!(
            dest, sim.pool.f, sim.pool.f0, 0.75, 0.25, 0.0025,
            sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 6)
        )
    finally
        _K2._FORCE_KA_CPU[] = false
    end
    return dest
end

@testset "Native CPU 2D3V stage update == KernelAbstractions kernel (bitwise)" begin
    for P in _CPU_PS_2D
        sim = _random_2d(P)
        ka = _stage_2d(sim, similar(sim.pool.f); force_ka = true)
        native = _stage_2d(sim, similar(sim.pool.f); force_ka = false)
        @test native == ka
    end

    # Non-periodic: physical ghost planes and zero-velocity-boundary faces are exercised.
    sim = Simulation(
        CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 2, periodic_x = false, periodic_y = false,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    )
    rng = Xoshiro(9)
    sim.pool.f .= rand(rng, size(sim.pool.f)...)
    sim.pool.f_bc_x_left .= rand(rng, size(sim.pool.f_bc_x_left)...)
    sim.pool.f_bc_y_right .= rand(rng, size(sim.pool.f_bc_y_right)...)
    sim.fields.Ex .= 0.2
    sim.fields.Bz .= -0.3
    @test _stage_2d(sim, similar(sim.pool.f); force_ka = false) ==
        _stage_2d(sim, similar(sim.pool.f); force_ka = true)

    # Moments: deterministic element loop vs atomic KA kernel, equal to round-off.
    for P in (is_full_tier() ? (3, 4, 5) : (3, 4))
        sim = _random_2d(P)
        F = sim.fields
        mom(force) = begin
            _K2._FORCE_KA_CPU[] = force
            try
                compute_moments_2d!(F, sim.pool, sim.basis, sim.grid, size(sim.pool.f, 6))
            finally
                _K2._FORCE_KA_CPU[] = false
            end
            map(copy, (F.n, F.ux, F.uy, F.uz))
        end
        ka, native = mom(true), mom(false)
        @test all(isapprox.(native, ka; rtol = 1.0e-13))
    end

    # A full coupled step through the public API is unchanged by the dispatch.
    a, b = _random_2d(4; seed = 3), _random_2d(4; seed = 3)
    _K2._FORCE_KA_CPU[] = true
    try
        step!(a; dt = 1.0e-3)
    finally
        _K2._FORCE_KA_CPU[] = false
    end
    step!(b; dt = 1.0e-3)
    @test isapprox(a.pool.f, b.pool.f; rtol = 1.0e-13)
    @test isapprox(a.fields.By, b.fields.By; rtol = 1.0e-13)

    # 2D Zhang-Shu positivity limiter: bitwise agreement with KA kernel for all P.
    for P in _CPU_PS_2D
        sim_l = _random_2d(P; seed = 41 + P)
        f_orig = copy(sim_l.pool.f)
        f_orig[:, :, :, :, :, 1] .-= 0.9
        f_orig[:, :, :, :, :, 2] .-= 1.5
        f_ka = copy(f_orig)
        f_host = copy(f_orig)
        _K2._FORCE_KA_CPU[] = true
        try
            zhang_shu_limiter_2d!(f_ka, sim_l.basis, size(f_ka, 6))
        finally
            _K2._FORCE_KA_CPU[] = false
        end
        zhang_shu_limiter_2d!(f_host, sim_l.basis, size(f_host, 6))
        @test f_host == f_ka
    end

    # 2D Masked Zhang-Shu & Subcell limiters + cut-cell sub-cell FV stage update: bitwise KA vs native CPU for all P.
    obs2 = SphericalObstacle(; center = (0.5, 0.5, 0.0), radius = 0.35, field_bc = :insulating)
    for P in _CPU_PS_2D
        sim_m = _random_2d(P; seed = 61 + P)
        mask2 = LingXiaoBoltz.Obstacles._get_obstacle_spatial_mask(sim_m.fields, obs2, sim_m.grid, sim_m.basis, sim_m.work)
        n_act = size(sim_m.pool.f, 6)
        d_ka, d_host = similar(sim_m.pool.f), similar(sim_m.pool.f)
        _K2._FORCE_KA_CPU[] = true
        try
            vlasov_dg_stage_update_2d!(
                d_ka, sim_m.pool.f, sim_m.pool.f0, 0.75, 0.25, 0.0025,
                sim_m.pool, sim_m.fields, sim_m.basis, sim_m.grid, n_act;
                cell_type = mask2.cell_type
            )
        finally
            _K2._FORCE_KA_CPU[] = false
        end
        vlasov_dg_stage_update_2d!(
            d_host, sim_m.pool.f, sim_m.pool.f0, 0.75, 0.25, 0.0025,
            sim_m.pool, sim_m.fields, sim_m.basis, sim_m.grid, n_act;
            cell_type = mask2.cell_type
        )
        @test d_host == d_ka

        f_orig = copy(sim_m.pool.f)
        f_orig[:, :, :, :, :, 1] .-= 0.95
        f_orig[:, :, :, :, :, 2] .-= 1.15
        f_orig[:, :, :, 1, 1, :] .-= 0.95
        for lim! in (zhang_shu_limiter_2d!, subcell_limiter_2d!)
            f_ka, f_host = copy(f_orig), copy(f_orig)
            _K2._FORCE_KA_CPU[] = true
            try
                lim!(f_ka, sim_m.basis, n_act, mask2.ext_mask, mask2.cell_type, sim_m.pool.block_coords)
            finally
                _K2._FORCE_KA_CPU[] = false
            end
            lim!(f_host, sim_m.basis, n_act, mask2.ext_mask, mask2.cell_type, sim_m.pool.block_coords)
            @test f_host == f_ka
            @test minimum(f_host) >= 0
        end
    end
end

# ------------------------------------------------------------------------------
# 3D3V
# ------------------------------------------------------------------------------

function _random_3d(P; seed = 1, periodic = true)
    sim = Simulation(
        CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 1, 2), P = P,
        periodic_x = periodic, periodic_y = periodic, periodic_z = periodic,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    )
    p, F, rng = sim.pool, sim.fields, Xoshiro(seed)
    p.f .= 1 .+ 0.1 .* rand(rng, size(p.f)...)
    p.f0 .= 1 .+ 0.1 .* rand(rng, size(p.f)...)
    for a in (F.Ex, F.Ey, F.Ez, F.Bx, F.By, F.Bz)
        a .= 0.4 .* (rand(rng, size(a)...) .- 0.5)
    end
    for a in (p.f_bc_x_left, p.f_bc_x_right, p.f_bc_y_left, p.f_bc_y_right, p.f_bc_z_left, p.f_bc_z_right)
        a .= rand(rng, size(a)...)
    end
    return sim
end

function _with_ka(f, force)
    _K2._FORCE_KA_CPU[] = force
    try
        return f()
    finally
        _K2._FORCE_KA_CPU[] = false
    end
end

_stage_3d(sim, dest) = vlasov_dg_stage_update_3d!(
    dest, sim.pool.f, sim.pool.f0, 0.75, 0.25, 0.0025,
    sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 7)
)

@testset "Native CPU 3D3V kernels == KernelAbstractions kernels" begin
    for P in _CPU_PS_3D, periodic in (true, false)
        sim = _random_3d(P; periodic)
        ka = _with_ka(() -> (d = similar(sim.pool.f); _stage_3d(sim, d); d), true)
        native = _with_ka(() -> (d = similar(sim.pool.f); _stage_3d(sim, d); d), false)
        @test native == ka
    end

    for P in (is_full_tier() ? (3, 4, 5) : (4,))
        sim = _random_3d(P)
        F = sim.fields
        mom(force) = _with_ka(force) do
            compute_moments_3d!(F, sim.pool, sim.basis, sim.grid, size(sim.pool.f, 7))
            map(copy, (F.n, F.ux, F.uy, F.uz))
        end
        @test all(isapprox.(mom(false), mom(true); rtol = 1.0e-13))
    end

    a, b = _random_3d(4; seed = 5), _random_3d(4; seed = 5)
    _with_ka(() -> step!(a; dt = 1.0e-3), true)
    step!(b; dt = 1.0e-3)
    @test isapprox(a.pool.f, b.pool.f; rtol = 1.0e-13)
    @test isapprox(a.fields.By, b.fields.By; rtol = 1.0e-13)
end

@testset "Native CPU 3D3V limiter == KernelAbstractions kernel (bitwise)" begin
    for P in _CPU_PS_3D
        sim = _random_3d(P; seed = 11)
        # Mix of blocks: some with negative nodes (limited), some all-positive.
        sim.pool.f .-= 0.95 .* rand(Xoshiro(12), size(sim.pool.f)...) .* (rand(Xoshiro(13), size(sim.pool.f)...) .< 0.05)
        sim.pool.f[:, :, :, :, :, :, 1] .-= 2.0                    # a block with f̄ < 0 (θ = 0)
        a, b = copy(sim.pool.f), copy(sim.pool.f)
        n = size(a, 7)
        _with_ka(() -> zhang_shu_limiter_3d!(a, sim.basis, n), true)
        _with_ka(() -> zhang_shu_limiter_3d!(b, sim.basis, n), false)
        @test a == b
        @test minimum(b) >= 0
    end

    # 3D Masked Zhang-Shu & Subcell limiters + cut-cell sub-cell FV stage update (including Pv != P): bitwise KA vs native CPU.
    obs3 = SphericalObstacle(; center = (0.5, 0.5, 0.5), radius = 0.35, field_bc = :insulating)
    for (P, Pv) in (is_full_tier() ? ((2, 2), (3, 3), (4, 4), (5, 5), (4, 2)) : ((4, 4), (4, 2)))
        sim = Simulation(
            CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 1, 2), P = P, Pv = Pv,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        )
        rng = Xoshiro(71 + P + 10 * Pv)
        sim.pool.f .= 1 .+ 0.2 .* rand(rng, size(sim.pool.f)...)
        sim.pool.f0 .= 1 .+ 0.2 .* rand(rng, size(sim.pool.f0)...)
        for a in (sim.fields.Ex, sim.fields.Ey, sim.fields.Ez, sim.fields.Bx, sim.fields.By, sim.fields.Bz)
            a .= 0.4 .* (rand(rng, size(a)...) .- 0.5)
        end
        mask3 = LingXiaoBoltz.Obstacles._get_obstacle_spatial_mask(sim.fields, obs3, sim.grid, sim.basis, sim.work)
        n = size(sim.pool.f, 7)
        d_ka, d_host = similar(sim.pool.f), similar(sim.pool.f)
        _with_ka(() -> vlasov_dg_stage_update_3d!(d_ka, sim.pool.f, sim.pool.f0, 0.75, 0.25, 0.0025, sim.pool, sim.fields, sim.basis, sim.grid, n; cell_type = mask3.cell_type), true)
        _with_ka(() -> vlasov_dg_stage_update_3d!(d_host, sim.pool.f, sim.pool.f0, 0.75, 0.25, 0.0025, sim.pool, sim.fields, sim.basis, sim.grid, n; cell_type = mask3.cell_type), false)
        @test d_host == d_ka

        sim.pool.f .-= 1.15 .* (rand(Xoshiro(81 + P), size(sim.pool.f)...) .< 0.15)
        for lim! in (zhang_shu_limiter_3d!, subcell_limiter_3d!)
            a, b = copy(sim.pool.f), copy(sim.pool.f)
            _with_ka(() -> lim!(a, sim.basis, n, mask3.ext_mask, mask3.cell_type, sim.pool.block_coords), true)
            _with_ka(() -> lim!(b, sim.basis, n, mask3.ext_mask, mask3.cell_type, sim.pool.block_coords), false)
            @test a == b
            @test minimum(b) >= 0
        end
        if P == Pv
            a7, b7 = copy(sim.pool.f), copy(sim.pool.f)
            _with_ka(() -> zhang_shu_limiter_3d!(a7, sim.basis, sim.basis, n, mask3.ext_mask, mask3.cell_type, sim.pool.block_coords), true)
            _with_ka(() -> zhang_shu_limiter_3d!(b7, sim.basis, sim.basis, n, mask3.ext_mask, mask3.cell_type, sim.pool.block_coords), false)
            @test a7 == b7
            @test minimum(b7) >= 0
        end
    end
end

# ------------------------------------------------------------------------------
# 1D3V
# ------------------------------------------------------------------------------

function _random_1d(P; seed = 1, periodic = true)
    sim = Simulation(
        CPU(); dim = 1, Nx = 4, Nv = (2, 3, 2), P = P, periodic_x = periodic,
        x_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), Bx = 0.7
    )
    p, F, rng = sim.pool, sim.fields, Xoshiro(seed)
    p.f .= 1 .+ 0.1 .* rand(rng, size(p.f)...)
    p.f0 .= 1 .+ 0.1 .* rand(rng, size(p.f)...)
    for a in (F.Ex, F.Ey, F.Ez, F.By, F.Bz)
        a .= 0.4 .* (rand(rng, size(a)...) .- 0.5)
    end
    p.f_bc_left .= rand(rng, size(p.f_bc_left)...)
    p.f_bc_right .= rand(rng, size(p.f_bc_right)...)
    return sim
end

_stage_1d(sim, dest) = vlasov_dg_stage_update!(
    dest, sim.pool.f, sim.pool.f0, 0.75, 0.25, 0.0025,
    sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 5)
)

@testset "Native CPU 1D3V kernels == KernelAbstractions kernels" begin
    for P in (2, 3, 4, 5), periodic in (true, false)
        sim = _random_1d(P; periodic)
        ka = _with_ka(() -> (d = similar(sim.pool.f); _stage_1d(sim, d); d), true)
        native = _with_ka(() -> (d = similar(sim.pool.f); _stage_1d(sim, d); d), false)
        @test native == ka
    end

    for P in (3, 4, 5)
        sim = _random_1d(P)
        F = sim.fields
        mom(force) = _with_ka(force) do
            compute_moments!(F, sim.pool, sim.basis, sim.grid, size(sim.pool.f, 5))
            map(copy, (F.n, F.ux, F.uy, F.uz))
        end
        @test all(isapprox.(mom(false), mom(true); rtol = 1.0e-13))
    end

    for P in (2, 3, 4, 5)
        sim = _random_1d(P; seed = 21)
        sim.pool.f .-= 0.95 .* rand(Xoshiro(22), size(sim.pool.f)...) .* (rand(Xoshiro(23), size(sim.pool.f)...) .< 0.05)
        sim.pool.f[:, :, :, :, 1] .-= 2.0                          # a block with f̄ < 0 (θ = 0)
        a, b = copy(sim.pool.f), copy(sim.pool.f)
        n = size(a, 5)
        _with_ka(() -> zhang_shu_limiter!(a, sim.basis, n), true)
        _with_ka(() -> zhang_shu_limiter!(b, sim.basis, n), false)
        @test a == b
        @test minimum(b) >= 0
    end

    a, b = _random_1d(4; seed = 7), _random_1d(4; seed = 7)
    _with_ka(() -> step!(a; dt = 1.0e-3), true)
    step!(b; dt = 1.0e-3)
    @test isapprox(a.pool.f, b.pool.f; rtol = 1.0e-13)
    @test isapprox(a.fields.By, b.fields.By; rtol = 1.0e-13)
end

# ------------------------------------------------------------------------------
# Device field kernels.  `_FORCE_KA_CPU[] = true` sends the field operators
# through the device kernels of `FieldKernels` on the KA CPU backend, so they are
# checked against the host loops without a GPU.
# ------------------------------------------------------------------------------

function _ohm_both(sim, ohm!; Te = 0.5, eta = 0.01)
    F = sim.fields
    rng = Xoshiro(31)
    for nm in propertynames(F)
        a = getproperty(F, nm)
        a isa AbstractArray || continue
        a .= nm === :n ? 1 .+ 0.3 .* rand(rng, size(a)...) : 0.3 .* (rand(rng, size(a)...) .- 0.5)
    end
    run(force) = _with_ka(force) do
        ohm!(F; Te, eta)
        map(copy, (F.Ex, F.Ey, F.Ez))
    end
    return run(true), run(false)
end

@testset "Device field kernels == host field loops" begin
    for P in (3, 4)
        s1 = _random_1d(P)
        ka, host = _ohm_both(s1, (F; kw...) -> compute_ohm_electric_field!(F, s1.basis, s1.grid.dx_inv; kw...))
        @test all(ka .== host)

        s2 = _random_2d(P)
        ka, host = _ohm_both(s2, (F; kw...) -> compute_ohm_electric_field_2d!(F, s2.basis, s2.grid.dx_inv, s2.grid.dy_inv; kw...))
        @test all(ka .== host)

        s3 = _random_3d(P)
        ka, host = _ohm_both(s3, (F; kw...) -> compute_ohm_electric_field_3d!(F, s3.basis, s3.grid.dx_inv, s3.grid.dy_inv, s3.grid.dz_inv; kw...))
        @test all(ka .== host)

        # Non-periodic SBP derivative, all axes.
        for (sim, derivs) in (
                (s2, (LingXiaoBoltz.FieldSolver2D.spatial_derivative_gll_2d_x!, LingXiaoBoltz.FieldSolver2D.spatial_derivative_gll_2d_y!)),
                (
                    s3, (
                        LingXiaoBoltz.FieldSolver3D.spatial_derivative_gll_3d_x!, LingXiaoBoltz.FieldSolver3D.spatial_derivative_gll_3d_y!,
                        LingXiaoBoltz.FieldSolver3D.spatial_derivative_gll_3d_z!,
                    ),
                ),
            )
            u = sim.fields.By
            for d! in derivs, periodic in (true, false)
                a, b = similar(u), similar(u)
                _with_ka(() -> d!(a, u, sim.basis, 3.0; periodic), true)
                _with_ka(() -> d!(b, u, sim.basis, 3.0; periodic), false)
                @test a == b
            end
        end
    end

    # Closures without a device implementation fail clearly, not with scalar indexing.
    @test LingXiaoBoltz.FieldKernels.require_host_closure(:cgl, zeros(2)) === nothing
    @test_throws ArgumentError LingXiaoBoltz.FieldKernels.require_host_closure(:cgl, view(zeros(4), 1:2))
end

# Fused device subcycler: forced onto the KA CPU backend, a whole Faraday
# subcycle must reproduce the host loops bitwise, with and without Te and :pe.
@testset "Fused device subcycler == host subcycler (bitwise)" begin
    for (sim, sub!) in (
                (_random_1d(4), (s; kw...) -> solve_fields_subcycled!(s.fields, s.basis, s.grid.dx_inv, 0.01; n_sub = 3, kw...)),
                (_random_2d(4), (s; kw...) -> solve_fields_subcycled_2d!(s.fields, s.basis, s.grid, 0.01; n_sub = 3, kw...)),
                (_random_3d(4), (s; kw...) -> solve_fields_subcycled_3d!(s.fields, s.basis, s.grid, 0.01; n_sub = 3, kw...)),
            ), kw in ((; Te = 0.0), (; Te = 0.5, eta = 0.02), (; electron_model = :pe, Te = 0.5)), periodic in (true, false)
        F = sim.fields
        rng = Xoshiro(41)
        for nm in propertynames(F)
            a = getproperty(F, nm)
            a isa AbstractArray || continue
            a .= nm === :n ? 1 .+ 0.3 .* rand(rng, size(a)...) : 0.2 .* (rand(rng, size(a)...) .- 0.5)
        end
        init = Dict(nm => copy(getproperty(F, nm)) for nm in propertynames(F) if getproperty(F, nm) isa AbstractArray)
        run(force) = _with_ka(force) do
            for (nm, v) in init
                copyto!(getproperty(F, nm), v)
            end
            sub!(sim; periodic, kw...)
            Dict(nm => copy(getproperty(F, nm)) for nm in keys(init))
        end
        ka, host = run(true), run(false)
        @test all(ka[k] == host[k] for k in keys(init))
    end
end

# ------------------------------------------------------------------------------
# Device boundary and obstacle kernels: forced onto the KA CPU backend they
# must reproduce the host loops for every face type and obstacle shape — bitwise,
# except the inflow Maxwellian's `exp` (see `_ka_vs_host`).
# ------------------------------------------------------------------------------

function _snapshot(sim)
    out = Dict{Symbol, Any}()
    for nm in propertynames(sim.fields)
        a = getproperty(sim.fields, nm)
        a isa AbstractArray && (out[nm] = copy(a))
    end
    for nm in propertynames(sim.pool)
        a = getproperty(sim.pool, nm)
        (a isa AbstractArray && eltype(a) <: AbstractFloat) && (out[Symbol(:pool_, nm)] = copy(a))
    end
    return out
end

function _restore!(sim, snap)
    for (k, v) in snap
        s = string(k)
        dst = startswith(s, "pool_") ? getproperty(sim.pool, Symbol(s[6:end])) : getproperty(sim.fields, k)
        copyto!(dst, v)
    end
    return
end

# `rtol = 0` demands bitwise equality.  Only the inflow ghost Maxwellian gets
# `rtol = 1e-14`: its `exp` runs in POCL's math library on the KA CPU backend, which
# differs from Julia's by 1 ulp for some arguments (a device math library can too).
# The obstacle ramp (`cos`, `exp`) happens to be bitwise and is tested as such.
function _ka_vs_host(sim, op!; rtol = 0.0)
    init = _snapshot(sim)
    run(force) = (_restore!(sim, init); _with_ka(op!, force); _snapshot(sim))
    a, b = run(true), run(false)
    _restore!(sim, init)
    same(x, y) = rtol == 0 ? x == y : isapprox(x, y; rtol, atol = rtol * max(maximum(abs, y), eps()))
    return all(same(a[k], b[k]) for k in keys(init))
end

@testset "Device boundary kernels == host loops (bitwise)" begin
    inflow = InflowBoundary(; n0 = 1.2, u0 = (0.8, 0.1, -0.05), T0 = 0.4, B1_ext = (0.1, -0.2, 0.3))
    faces = (PeriodicBoundary(), inflow, OutflowBoundary(), ConductingWallBoundary())

    # 1D: every left/right combination.
    for left in (:periodic, :inflow, :outflow), right in (:periodic, :outflow, :reflecting)
        sim = _random_1d(4; periodic = false)
        bc = BoundaryCondition1D(; left, right, n_sw = 1.1, u_sw = (0.7, 0.0, 0.1), vth_sw = 0.6, B_sw = (0.2, -0.1))
        @test _ka_vs_host(
            sim, () -> LingXiaoBoltz.Boundaries.apply_boundary_conditions!(sim.fields, sim.pool, sim.basis, sim.grid, bc);
            rtol = left === :inflow ? 1.0e-14 : 0.0
        )
    end

    # 2D: each face type on each face (others periodic), plus a magnetosphere-like mix.
    cases2 = Any[DomainBoundaries2D(; x_min = fc) for fc in faces[2:3]]
    append!(cases2, [DomainBoundaries2D(; x_max = fc) for fc in faces[2:4]])
    append!(cases2, [DomainBoundaries2D(; y_min = fc, y_max = fc) for fc in faces[2:3]])
    push!(cases2, DomainBoundaries2D(; x_min = inflow, x_max = OutflowBoundary(), y_min = OutflowBoundary(), y_max = OutflowBoundary()))
    for bcs in cases2
        sim = _random_2d(4; seed = 3, periodic = false)
        has_inflow = any(fc -> fc isa InflowBoundary, (bcs.x_min, bcs.x_max, bcs.y_min, bcs.y_max))
        @test _ka_vs_host(
            sim, () -> apply_domain_boundaries_2d!(sim.fields, sim.pool, sim.basis, sim.grid, bcs, size(sim.pool.f, 6));
            rtol = has_inflow ? 1.0e-14 : 0.0
        )
    end

    # 3D: each face type on each of the six faces, plus an all-wall box.
    if is_full_tier()
        names3 = (:x_min, :x_max, :y_min, :y_max, :z_min, :z_max)
        for nm in names3, fc in faces[2:4]
            bcs = DomainBoundaries3D(; NamedTuple{(nm,)}((fc,))...)
            sim = _random_3d(4; seed = 5, periodic = false)
            @test _ka_vs_host(
                sim, () -> apply_domain_boundaries_3d!(sim.fields, sim.pool, sim.basis, sim.grid, bcs, size(sim.pool.f, 7));
                rtol = fc isa InflowBoundary ? 1.0e-14 : 0.0
            )
        end
        walls = DomainBoundaries3D(; NamedTuple{names3}(ntuple(_ -> ConductingWallBoundary(), 6))...)
        sim = _random_3d(3; seed = 6, periodic = false)
        @test _ka_vs_host(sim, () -> apply_domain_boundaries_3d!(sim.fields, sim.pool, sim.basis, sim.grid, walls, size(sim.pool.f, 7)))
    else
        out = OutflowBoundary()
        wall = ConductingWallBoundary()
        for bcs in (
                DomainBoundaries3D(; x_min = inflow, x_max = out, y_min = wall, y_max = inflow, z_min = out, z_max = wall),
                DomainBoundaries3D(; x_min = out, x_max = wall, y_min = inflow, y_max = out, z_min = wall, z_max = inflow),
                DomainBoundaries3D(; x_min = wall, x_max = inflow, y_min = out, y_max = wall, z_min = inflow, z_max = out),
            )
            sim = _random_3d(4; seed = 5, periodic = false)
            @test _ka_vs_host(
                sim, () -> apply_domain_boundaries_3d!(sim.fields, sim.pool, sim.basis, sim.grid, bcs, size(sim.pool.f, 7));
                rtol = 1.0e-14
            )
        end
    end
end

@testset "Device obstacle kernels == host loops (bitwise)" begin
    shapes = (
        SphericalObstacle(; center = (0.5, 0.5, 0.5), radius = 0.3),
        SphericalObstacle(; center = (0.5, 0.5, 0.5), radius = 0.3, field_bc = :dielectric),
        SphericalObstacle(; center = (0.5, 0.5, 0.5), radius = 0.3, field_bc = :insulating),
        CylindricalObstacle(; center = (0.5, 0.5, 0.5), radius = 0.25, axis = :y),
        EllipsoidalObstacle(; center = (0.5, 0.5, 0.5), semi_axes = (0.35, 0.25, 0.3)),
    )
    for obs in shapes
        s2 = _random_2d(4; seed = 7)
        @test _ka_vs_host(s2, () -> apply_obstacle_particles_2d!(s2.pool, obs, s2.grid, s2.basis, size(s2.pool.f, 6)))
        @test _ka_vs_host(s2, () -> apply_obstacle_fields_2d!(s2.fields, obs, s2.grid, s2.basis))
        s3 = _random_3d(4; seed = 8)
        @test _ka_vs_host(s3, () -> apply_obstacle_particles_3d!(s3.pool, obs, s3.grid, s3.basis, size(s3.pool.f, 7)))
        @test _ka_vs_host(s3, () -> apply_obstacle_fields_3d!(s3.fields, obs, s3.grid, s3.basis))
    end
end

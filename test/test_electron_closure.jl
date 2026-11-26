using Test
using LingXiaoBoltz
using KernelAbstractions

@isdefined(warm_alloc) || include(joinpath(@__DIR__, "test_utils.jl"))

# ==============================================================================
# Anisotropic (CGL), adiabatic, array-pressure, and inertial electron closures
#
# Acceptance checks
#   1. mirror-force identity `b·(∇·P_e) = ∂_s P_∥ - (P_∥ - P_⊥) b·∇ln B` ≤ 2% at N = 32,
#      improving under refinement;
#   2. `:pe` (array pressure) reproduces the isothermal closure for `Pe = n Te`;
#   3. the isothermal default is untouched (no anisotropic arrays, no energy terms);
#   4. CGL pressures stay positive and the energy partition closes;
#   5. `:inertial` fails loudly instead of silently degrading.
# ==============================================================================

"""
    mirror_force_relative_error(N; P = 4, B0 = 1.0, B1 = 0.4, L = 1.0, Ppar = 1.0, Pperp = 0.5)

Static 2D field `B = (B0, B1 cos(2πx/L), 0)` (so `∇·B = 0` and `b` varies with `x`), with
uniform `(P_∥, P_⊥)`.  The parallel projection of the discrete `∇·P_e` is compared with the
analytic mirror force `-(P_∥ - P_⊥) b·∇ln B`.
"""
function mirror_force_relative_error(N; P = 4, B0 = 1.0, B1 = 0.4, L = 1.0, Ppar = 1.0, Pperp = 0.5)
    sim = Simulation(
        CPU(); dim = 2, Nx = N, Ny = 1, Nv = (2, 2, 2),
        x_bounds = (0.0, L), y_bounds = (0.0, 1.0),
        electron_model = :cgl, P = P
    )
    fields, basis, grid = sim.fields, sim.basis, sim.grid
    FT = eltype(fields.Bx)
    k = FT(2π / L)

    fields.Bx .= FT(B0)
    fields.n .= FT(1)
    fields.ux .= 0
    fields.uy .= 0
    fields.uz .= 0
    fields.Pe_par .= FT(Ppar)
    fields.Pe_perp .= FT(Pperp)

    Ny = size(fields.Bx, 4)
    ξ = basis.ξ
    for iy in 1:Ny, ix in 1:N, ay in 1:P, ax in 1:P
        x = grid.xmin + grid.dx * (FT(ix - 1) + (ξ[ax] + 1) * FT(0.5))
        fields.By[ax, ay, ix, iy] = FT(B1) * cos(k * x)
        fields.Bz[ax, ay, ix, iy] = 0
    end

    Ppx = similar(fields.Bx)
    Ppy = similar(fields.Bx)
    Ppz = similar(fields.Bx)
    LingXiaoBoltz.cgl_pressure_divergence_2d!(
        Ppx, Ppy, Ppz, fields, basis, grid.dx_inv, grid.dy_inv;
        periodic = true, work = sim.work
    )

    num_sq = 0.0
    ref_sq = 0.0
    for iy in 1:Ny, ix in 1:N, ay in 1:P, ax in 1:P
        x = grid.xmin + grid.dx * (FT(ix - 1) + (ξ[ax] + 1) * FT(0.5))
        by = FT(B1) * cos(k * x)
        Bmag2 = FT(B0)^2 + by^2
        Bmag = sqrt(Bmag2)
        bx = FT(B0) / Bmag
        b = (bx, by / Bmag, zero(FT))
        divP = (Ppx[ax, ay, ix, iy], Ppy[ax, ay, ix, iy], Ppz[ax, ay, ix, iy])
        num = b[1] * divP[1] + b[2] * divP[2] + b[3] * divP[3]
        dlnB_dx = (by * (-k * FT(B1) * sin(k * x))) / Bmag2
        ref = -FT(Ppar - Pperp) * bx * dlnB_dx
        num_sq += (num - ref)^2
        ref_sq += ref^2
    end
    return sqrt(num_sq / ref_sq)
end

@testset "Electron closure (CGL)" begin
    @testset "isothermal default is untouched" begin
        sim = Simulation(CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0))
        @test sim.fields.Pe_par === nothing
        @test sim.fields.Pe_perp === nothing
        @test sim.metadata["electron_model"] === :isothermal
        @test all(iszero, sim.fields.Pe)
        step!(sim; dt = 1.0e-4)
        @test isfinite(sum(sim.fields.Ex))
        # No anisotropic contribution was introduced.
        E = compute_energy_partition(sim)
        @test E.E_pe_par == 0.0
        @test E.E_pe_perp == 0.0
    end

    @testset "allocation follows electron_model" begin
        sim = Simulation(
            CPU(); dim = 1, Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        @test sim.fields.Pe_par !== nothing
        @test size(sim.fields.Pe_par) == size(sim.fields.n)
        @test all(sim.fields.Pe_par .≈ 0.5 .* sim.fields.n)
        @test cgl_pressure_available(sim.fields)
    end

    @testset "unknown / unimplemented models fail loudly" begin
        sim = Simulation(CPU(); dim = 2, Nx = 3, Ny = 3, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0))
        @test_throws ArgumentError Simulation(
            CPU(); dim = 2, Nx = 3, Ny = 3, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), electron_model = :bogus
        )
        # `:inertial` needs a positive electron mass; without one it fails loudly.
        @test_throws ArgumentError compute_ohm_electric_field_2d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv; electron_model = :inertial
        )
        # CGL Ohm's law needs the anisotropic arrays.
        @test_throws ArgumentError compute_ohm_electric_field_2d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv; electron_model = :cgl
        )
    end

    @testset ":pe reproduces :isothermal for Pe = n Te" begin
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (3, 3, 3),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), Te = 0.5
        )
        step!(sim; dt = 1.0e-4)
        sim.fields.Pe .= 0.5 .* sim.fields.n

        compute_ohm_electric_field_2d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
            Te = 0.5, electron_model = :isothermal
        )
        E_iso = copy(sim.fields.Ex)
        compute_ohm_electric_field_2d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
            Te = 0.5, electron_model = :pe
        )
        @test maximum(abs, sim.fields.Ex .- E_iso) <= 1.0e-12 * max(1.0, maximum(abs, E_iso))
    end

    @testset ":adiabatic closure (Pe = Te n^γ)" begin
        for dim in (1, 2, 3)
            kw = dim == 1 ? (; Nx = 6, x_bounds = (0.0, 1.0)) :
                dim == 2 ? (; Nx = 4, Ny = 4, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)) :
                (; Nx = 3, Ny = 3, Nz = 3, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0))
            sim = Simulation(
                CPU(); dim = dim, Nv = (2, 2, 2), Te = 0.5, gamma_e = 5 / 3,
                electron_model = :adiabatic, kw...
            )
            @test sim.fields.Pe_par === nothing
            @test sim.fields.Pe_perp === nothing
            @test sim.metadata["electron_model"] === :adiabatic
            @test sim.metadata["gamma_e"] ≈ 5 / 3
            sim.pool.f .= 0.1
            step!(sim; dt = 1.0e-5)
            @test all(isfinite, sim.fields.Pe)
            @test all(isfinite, sim.fields.Ex)
            E = compute_energy_partition(sim)
            @test E.E_pe_par == 0.0
            @test E.E_pe_perp == 0.0
            @test E.E_fluid > 0.0
        end

        # For gamma_e = 1.0, :adiabatic must reproduce :isothermal to round-off.
        sim1 = Simulation(
            CPU(); dim = 1, Nx = 8, Nv = (3, 3, 3), x_bounds = (0.0, 1.0),
            Te = 0.6, gamma_e = 1.0, electron_model = :adiabatic
        )
        for ix in 1:8, α in 1:4
            x = (ix - 1 + (sim1.basis.ξ[α] + 1) / 2) / 8
            sim1.fields.n[α, ix] = 1.0 + 0.1 * cos(2π * x)
        end
        compute_ohm_electric_field!(
            sim1.fields, sim1.basis, sim1.grid.dx_inv;
            Te = 0.6, gamma_e = 1.0, electron_model = :adiabatic, periodic = true
        )
        E_ad1 = copy(sim1.fields.Ex)
        compute_ohm_electric_field!(
            sim1.fields, sim1.basis, sim1.grid.dx_inv;
            Te = 0.6, electron_model = :isothermal, periodic = true
        )
        @test maximum(abs, E_ad1 .- sim1.fields.Ex) <= 1.0e-12
    end

    @testset "mirror-force identity" begin
        err32 = mirror_force_relative_error(32)
        err16 = mirror_force_relative_error(16)
        @test err32 <= 0.02
        @test 0.0 < err32 < err16
    end

    @testset "CGL positivity and energy partition" begin
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (3, 3, 3),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        # Seed a non-trivial density and pressure anisotropy.
        for iy in 1:4, ix in 1:4, ay in 1:4, ax in 1:4
            x = (ix - 1 + (sim.basis.ξ[ax] + 1) / 2) / 4
            sim.fields.n[ax, ay, ix, iy] = 1.0 + 0.2 * cos(2π * x)
            sim.fields.Pe_par[ax, ay, ix, iy] = 0.6 * sim.fields.n[ax, ay, ix, iy]
            sim.fields.Pe_perp[ax, ay, ix, iy] = 0.4 * sim.fields.n[ax, ay, ix, iy]
            sim.fields.ux[ax, ay, ix, iy] = 0.1
        end

        for _ in 1:50
            step!(sim; dt = 1.0e-4)
        end
        @test minimum(sim.fields.Pe_par) >= 0.0
        @test minimum(sim.fields.Pe_perp) >= 0.0
        @test all(isfinite, sim.fields.Pe_par)
        @test all(isfinite, sim.fields.Pe_perp)

        E = compute_energy_partition(sim)
        @test E.E_pe_par > 0.0
        @test E.E_pe_perp > 0.0
        @test E.E_fluid ≈ E.E_pe_par + E.E_pe_perp
        @test E.E_tot ≈ E.E_kin + E.E_mag + E.E_elec + E.E_fluid rtol = 1.0e-12
    end

    @testset "CGL state survives a checkpoint round-trip" begin
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        for iy in 1:4, ix in 1:4, ay in 1:4, ax in 1:4
            sim.fields.Pe_par[ax, ay, ix, iy] = 0.6
            sim.fields.Pe_perp[ax, ay, ix, iy] = 0.4
        end
        path = joinpath(mktempdir(), "cgl_checkpoint.jld2")
        save_checkpoint(
            path, sim.grid, sim.basis, sim.fields, sim.pool, sim.mgr;
            t = sim.t, step = sim.step, dt = 1.0e-4, cfl = 0.4,
            n_subcycles = 5, stepper = :ssprk3, metadata = sim.metadata
        )
        loaded = load_checkpoint(path)
        @test loaded.fields.Pe_par !== nothing
        @test loaded.fields.Pe_par ≈ Array(sim.fields.Pe_par)
        @test loaded.fields.Pe_perp ≈ Array(sim.fields.Pe_perp)
    end

    @testset "1D and 3D CGL Ohm solvers run" begin
        sim1 = Simulation(
            CPU(); dim = 1, Nx = 8, Nv = (2, 2, 2), x_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        step!(sim1; dt = 1.0e-4)
        @test all(isfinite, sim1.fields.Ex)

        sim3 = Simulation(
            CPU(); dim = 3, Nx = 3, Ny = 3, Nz = 3, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        step!(sim3; dt = 1.0e-5)
        @test all(isfinite, sim3.fields.Pe_par)
        @test minimum(sim3.fields.Pe_par) >= 0.0
    end

    @testset "CGL zero-allocation with StepWorkspace" begin
        function _cgl_allocs(sim)
            compute_ohm_electric_field_2d!(
                sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
                Te = 0.5, electron_model = :cgl, work = sim.work
            )
            advance_electron_pressure_cgl!(
                sim.fields, sim.basis, sim.grid, 1.0e-5;
                n_sub = 2, periodic = true, work = sim.work
            )
            a_ohm = @allocated compute_ohm_electric_field_2d!(
                sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
                Te = 0.5, electron_model = :cgl, work = sim.work
            )
            a_adv = @allocated advance_electron_pressure_cgl!(
                sim.fields, sim.basis, sim.grid, 1.0e-5;
                n_sub = 2, periodic = true, work = sim.work
            )
            return (a_ohm, a_adv)
        end
        sim2 = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        a_ohm, a_adv = _cgl_allocs(sim2)
        @test a_ohm == 0
        @test a_adv == 0
    end
end

# ==============================================================================
# Electron inertia (`electron_model = :inertial`)
#
# The inertia term adds `E_in = (m_e / n) (J - J_prev) / dt_sub` on top of the
# isothermal Ohm law.  The discrete `J` used by the Ohm solver and by
# `fill_current_density_2d!` is the same SBP curl, so the two checks below are exact:
#   1. `J_prev ≡ J` gives a zero correction, i.e. the isothermal field bit for bit;
#   2. a scaled snapshot reproduces `m_e (J - J_prev) / (n dt_sub)` node-wise.
# ==============================================================================
@testset "Electron inertia" begin
    sim = Simulation(
        CPU(); dim = 2, Nx = 8, Ny = 4, Nv = (3, 3, 3),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 0.5), Te = 0.5
    )
    fields, basis, grid = sim.fields, sim.basis, sim.grid
    step!(sim; dt = 1.0e-5)

    compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv; Te = 0.5, electron_model = :isothermal
    )
    E_iso = copy(fields.Ex)

    J = (similar(fields.Bx), similar(fields.Bx), similar(fields.Bx))
    fill_current_density_2d!(
        J[1], J[2], J[3], fields.Bx, fields.By, fields.Bz, basis,
        grid.dx_inv, grid.dy_inv; work = sim.work
    )
    J_now = map(copy, J)

    # 1. Zero time derivative: the inertia term vanishes identically.
    compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = 0.5, electron_model = :inertial, electron_mass = 0.05, dt_sub = 1.0e-5,
        J_prev = J, work = sim.work
    )
    @test maximum(abs, fields.Ex .- E_iso) == 0.0

    # 2. Half the previous current: the correction is the discrete backward difference.
    for j in J
        j .*= 0.5
    end
    m_e = 0.05
    dt_sub = 1.0e-5
    compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = 0.5, electron_model = :inertial, electron_mass = m_e, dt_sub = dt_sub,
        J_prev = J, work = sim.work
    )
    dEx = fields.Ex .- E_iso
    expected = similar(dEx)
    @. expected = m_e * (J_now[1] - J[1]) / (max(fields.n, 1.0e-4) * dt_sub)
    @test maximum(abs, dEx .- expected) <= 1.0e-10 * max(maximum(abs, expected), 1.0e-12)

    # The whole sub-cycled step runs and reuses the workspace buffers.
    simi = Simulation(
        CPU(); dim = 2, Nx = 6, Ny = 4, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 0.5),
        Te = 0.5, electron_model = :inertial, electron_mass = 0.02
    )
    for _ in 1:3
        step!(simi; dt = 1.0e-5)
    end
    @test simi.metadata["electron_mass"] == 0.02
    @test simi.work.J_prev !== nothing
    @test all(isfinite, simi.fields.Ex)
    @test all(isfinite, simi.fields.Bz)

    # A positive mass is required; `:inertial` without it fails loudly.
    @test_throws ArgumentError Simulation(
        CPU(); dim = 1, Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0),
        electron_model = :inertial
    )
    @test_throws ArgumentError Simulation(
        CPU(); dim = 1, Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0),
        electron_model = :inertial, electron_mass = -1.0
    )

    sim3 = Simulation(
        CPU(); dim = 3, Nx = 3, Ny = 3, Nz = 3, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
        Te = 0.5, electron_model = :inertial, electron_mass = 0.02
    )
    step!(sim3; dt = 1.0e-6)
    @test sim3.work.J_prev !== nothing
    @test all(isfinite, sim3.fields.Ex)

    # 2D diagonal-mode Helmholtz exactness: (I + ∇×((m_e/n) ∇×)) dB = R_0
    # For divergence-free mode R_0 = ( -sin(x+y), sin(x+y), cos(x+y) ) with k = (1, 1), k² = 2,
    # uniform n = 1.0 => exact solution dB = R_0 / (1 + 2 * m_e).
    sim2h = Simulation(
        CPU(); dim = 2, Nx = 8, Ny = 8, Nv = (2, 2, 2),
        x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
        electron_model = :inertial, electron_mass = 0.25
    )
    f2, b2, g2 = sim2h.fields, sim2h.basis, sim2h.grid
    f2.n .= 1.0
    f2.Ex .= 0.0; f2.Ey .= 0.0; f2.Ez .= 0.0
    dBx = zeros(size(f2.Bx)); dBy = zeros(size(f2.By)); dBz = zeros(size(f2.Bz))
    for iy in 1:8, ix in 1:8, ay in 1:4, ax in 1:4
        x = g2.xmin + g2.dx * (ix - 1 + 0.5 * (b2.ξ[ax] + 1.0))
        y = g2.ymin + g2.dy * (iy - 1 + 0.5 * (b2.ξ[ay] + 1.0))
        dBx[ax, ay, ix, iy] = -sin(x + y)
        dBy[ax, ay, ix, iy] = sin(x + y)
        dBz[ax, ay, ix, iy] = cos(x + y)
    end
    rhs_x = copy(dBx); rhs_y = copy(dBy); rhs_z = copy(dBz)
    invs2 = (g2.dx_inv, g2.dy_inv)
    LingXiaoBoltz.FieldSolver._solve_inertial_helmholtz_nd!(
        dBx, dBy, dBz, f2, b2, invs2, 0.25, 1.0e-4, (true, true), Val(2); work = sim2h.work
    )
    fac2 = inv(1.0 + 2.0 * 0.25)
    @test maximum(abs, dBx .- fac2 .* rhs_x) < 1.0e-3
    @test maximum(abs, dBy .- fac2 .* rhs_y) < 1.0e-3
    @test maximum(abs, dBz .- fac2 .* rhs_z) < 1.0e-3
    # Allocation-free with work (evaluated inside a function to avoid top-level global boxing)
    copyto!(dBx, rhs_x); copyto!(dBy, rhs_y); copyto!(dBz, rhs_z)
    _alloc_helm2 = (dx, dy, dz, f, b, iv, w) -> @allocated LingXiaoBoltz.FieldSolver._solve_inertial_helmholtz_nd!(
        dx, dy, dz, f, b, iv, 0.25, 1.0e-4, (true, true), Val(2); work = w
    )
    @test _alloc_helm2(dBx, dBy, dBz, f2, b2, invs2, sim2h.work) == 0

    # 3D Helmholtz exactness on k = (1, 1, 1), k² = 3 with divergence-free R_0 = (1, -1, 0) cos(x+y+z)
    sim3h = Simulation(
        CPU(); dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2),
        x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
        electron_model = :inertial, electron_mass = 0.2
    )
    f3, b3, g3 = sim3h.fields, sim3h.basis, sim3h.grid
    f3.n .= 1.0
    f3.Ex .= 0.0; f3.Ey .= 0.0; f3.Ez .= 0.0
    dBx3 = zeros(size(f3.Bx)); dBy3 = zeros(size(f3.By)); dBz3 = zeros(size(f3.Bz))
    for iz in 1:4, iy in 1:4, ix in 1:4, az in 1:4, ay in 1:4, ax in 1:4
        x = g3.xmin + g3.dx * (ix - 1 + 0.5 * (b3.ξ[ax] + 1.0))
        y = g3.ymin + g3.dy * (iy - 1 + 0.5 * (b3.ξ[ay] + 1.0))
        z = g3.zmin + g3.dz * (iz - 1 + 0.5 * (b3.ξ[az] + 1.0))
        dBx3[ax, ay, az, ix, iy, iz] = cos(x + y + z)
        dBy3[ax, ay, az, ix, iy, iz] = -cos(x + y + z)
    end
    rhs3_x = copy(dBx3); rhs3_y = copy(dBy3); rhs3_z = copy(dBz3)
    invs3 = (g3.dx_inv, g3.dy_inv, g3.dz_inv)
    LingXiaoBoltz.FieldSolver._solve_inertial_helmholtz_nd!(
        dBx3, dBy3, dBz3, f3, b3, invs3, 0.2, 1.0e-4, (true, true, true), Val(3); work = sim3h.work
    )
    fac3 = inv(1.0 + 3.0 * 0.2)
    @test maximum(abs, dBx3 .- fac3 .* rhs3_x) < 1.0e-2
    @test maximum(abs, dBy3 .- fac3 .* rhs3_y) < 1.0e-2
    @test maximum(abs, dBz3) < 1.0e-2
    copyto!(dBx3, rhs3_x); copyto!(dBy3, rhs3_y); copyto!(dBz3, rhs3_z)
    _alloc_helm3 = (dx, dy, dz, f, b, iv, w) -> @allocated LingXiaoBoltz.FieldSolver._solve_inertial_helmholtz_nd!(
        dx, dy, dz, f, b, iv, 0.2, 1.0e-4, (true, true, true), Val(3); work = w
    )
    @test _alloc_helm3(dBx3, dBy3, dBz3, f3, b3, invs3, sim3h.work) == 0
end

@testset "Dynamic :pe electron pressure evolution" begin
    # 1. Exact Ohmic heating rate: ∂Pe/∂t = (γ_e - 1) η |J|² for uniform u_e = 0, J_z = ∂By/∂x
    sim1 = Simulation(
        CPU(); dim = 1, Nx = 8, Nv = (2, 2, 2), x_bounds = (0.0, 2π),
        Te = 0.5, gamma_e = 5 / 3, electron_model = :pe
    )
    fields, basis, grid = sim1.fields, sim1.basis, sim1.grid
    fields.n .= 1.0
    fields.ux .= 0.0; fields.uy .= 0.0; fields.uz .= 0.0
    fields.Pe .= 0.5
    for ix in 1:8, α in 1:4
        x = grid.xmin + grid.dx * (ix - 1 + 0.5 * (basis.ξ[α] + 1.0))
        fields.By[α, ix] = sin(x)
        fields.Bz[α, ix] = 0.0
    end
    # J_z = cos(x), u_ex = 0 => div(u_e) = 0, u_e·∇Pe = 0 => exact ΔPe = (γ_e - 1) η cos²(x) dt
    eta = 0.1
    dt_ohmic = 0.05
    advance_electron_pressure_pe!(fields, basis, grid, dt_ohmic; gamma_e = 5 / 3, eta = eta, n_sub = 2, work = sim1.work)
    max_err = 0.0
    for ix in 1:8, α in 1:4
        x = grid.xmin + grid.dx * (ix - 1 + 0.5 * (basis.ξ[α] + 1.0))
        expected = 0.5 + (5 / 3 - 1.0) * eta * cos(x)^2 * dt_ohmic
        max_err = max(max_err, abs(fields.Pe[α, ix] - expected))
    end
    @test max_err < 1.0e-4

    # 2. Pure advection with uniform u_ex = 1.0: Pe(x, T) = 1 + 0.2 cos(x - T)
    fields.By .= 0.0; fields.Bz .= 0.0
    fields.ux .= 1.0
    for ix in 1:8, α in 1:4
        x = grid.xmin + grid.dx * (ix - 1 + 0.5 * (basis.ξ[α] + 1.0))
        fields.Pe[α, ix] = 1.0 + 0.2 * cos(x)
    end
    T_adv = 0.2
    advance_electron_pressure_pe!(fields, basis, grid, T_adv; gamma_e = 5 / 3, eta = 0.0, n_sub = 20, work = sim1.work)
    adv_err = 0.0
    for ix in 1:8, α in 1:4
        x = grid.xmin + grid.dx * (ix - 1 + 0.5 * (basis.ξ[α] + 1.0))
        adv_err = max(adv_err, abs(fields.Pe[α, ix] - (1.0 + 0.2 * cos(x - T_adv))))
    end
    @test adv_err < 5.0e-4

    # 3. Compressive heating: u_ex = 0.2 sin(x) => div(u_e) = 0.2 cos(x), Pe starts uniform = 1.0
    fields.Pe .= 1.0
    for ix in 1:8, α in 1:4
        x = grid.xmin + grid.dx * (ix - 1 + 0.5 * (basis.ξ[α] + 1.0))
        fields.ux[α, ix] = 0.2 * sin(x)
    end
    dt_c = 0.01
    advance_electron_pressure_pe!(fields, basis, grid, dt_c; gamma_e = 5 / 3, eta = 0.0, n_sub = 4, work = sim1.work)
    # At x ≈ π (cos(x) < 0, compression), Pe > 1; at x ≈ 0 (cos(x) > 0, expansion), Pe < 1
    @test maximum(fields.Pe) > 1.002
    @test minimum(fields.Pe) < 0.998
    @test warm_alloc(advance_electron_pressure_pe!, fields, basis, grid, dt_c; gamma_e = 5 / 3, eta = 0.0, n_sub = 2, work = sim1.work) == 0

    # 4. End-to-end 1D/2D/3D Simulation / step! with dynamic :pe and Ohmic heating
    for dim in (1, 2, 3)
        kw = dim == 1 ? (; Nx = 6, x_bounds = (0.0, 2π)) :
            dim == 2 ? (; Nx = 4, Ny = 4, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π)) :
            (; Nx = 3, Ny = 3, Nz = 3, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π))
        sim = Simulation(
            CPU(); dim = dim, Nv = (2, 2, 2), Te = 0.5, gamma_e = 5 / 3,
            electron_model = :pe, kw...
        )
        sim.pool.f .= 0.1
        sim.fields.Pe .= 0.5
        if dim == 1
            for ix in 1:6, α in 1:4
                x = sim.grid.xmin + sim.grid.dx * (ix - 1 + 0.5 * (sim.basis.ξ[α] + 1.0))
                sim.fields.By[α, ix] = 0.5 * sin(x)
            end
        elseif dim == 2
            for iy in 1:4, ix in 1:4, ay in 1:4, ax in 1:4
                x = sim.grid.xmin + sim.grid.dx * (ix - 1 + 0.5 * (sim.basis.ξ[ax] + 1.0))
                sim.fields.Bz[ax, ay, ix, iy] = 0.5 * sin(x)
            end
        else
            for iz in 1:3, iy in 1:3, ix in 1:3, az in 1:4, ay in 1:4, ax in 1:4
                x = sim.grid.xmin + sim.grid.dx * (ix - 1 + 0.5 * (sim.basis.ξ[ax] + 1.0))
                sim.fields.Bz[ax, ay, az, ix, iy, iz] = 0.5 * sin(x)
            end
        end
        pe_sum0 = sum(sim.fields.Pe)
        step!(sim; dt = 1.0e-3, eta = 0.1, apply_limiter = false)
        @test all(isfinite, sim.fields.Pe)
        @test minimum(sim.fields.Pe) >= 0.0
        # Ohmic heating increases total electron pressure
        @test sum(sim.fields.Pe) > pe_sum0
    end
end

@testset "CGL Firehose / Mirror Isotropization" begin
    # 1. Exact firehose clamping (P_par - P_perp = B^2) & energy conservation
    sim = Simulation(
        CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
        Te = 0.5, electron_model = :cgl, cgl_isotropization_rate = Inf
    )
    f = sim.fields
    f.Bx .= 1.0; f.By .= 0.0; f.Bz .= 0.0 # B^2 = 1.0
    f.Pe_par .= 4.0; f.Pe_perp .= 1.0     # P_par - P_perp = 3 > B^2 = 1 (firehose unstable)
    U0 = 0.5 .* f.Pe_par .+ f.Pe_perp
    isotropize_cgl_pressure!(f, 0.01; rate = Inf, mode = :marginal)
    U1 = 0.5 .* f.Pe_par .+ f.Pe_perp
    @test maximum(abs, U1 .- U0) < 1.0e-14
    @test maximum(abs, (f.Pe_par .- f.Pe_perp) .- 1.0) < 1.0e-14
    @test minimum(f.Pe_par) >= 0.0 && minimum(f.Pe_perp) >= 0.0

    # 2. Exact mirror clamping (2 P_perp (P_perp - P_par) = B^2 P_par) & energy conservation
    f.Pe_par .= 0.2; f.Pe_perp .= 2.5     # 2*2.5*(2.3) = 11.5 > 0.2 (mirror unstable)
    U0 = 0.5 .* f.Pe_par .+ f.Pe_perp
    isotropize_cgl_pressure!(f, 0.01; rate = Inf, mode = :marginal)
    U1 = 0.5 .* f.Pe_par .+ f.Pe_perp
    @test maximum(abs, U1 .- U0) < 1.0e-14
    mirror_res = @. 2.0 * f.Pe_perp * (f.Pe_perp - f.Pe_par) - 1.0 * f.Pe_par
    @test maximum(abs, mirror_res) < 1.0e-13

    # 3. Stable anisotropic state is untouched in :marginal mode
    f.Pe_par .= 1.2; f.Pe_perp .= 1.0     # P_par - P_perp = 0.2 < B^2 = 1.0
    isotropize_cgl_pressure!(f, 0.01; rate = Inf, mode = :marginal)
    @test all(f.Pe_par .== 1.2) && all(f.Pe_perp .== 1.0)

    # 4. Finite-rate :isotropic relaxation matches e^(-nu dt) and allocates 0 B
    f.Pe_par .= 1.8; f.Pe_perp .= 0.9     # P_iso = 1.2
    U0 = 0.5 .* f.Pe_par .+ f.Pe_perp
    isotropize_cgl_pressure!(f, 0.1; rate = 5.0, mode = :isotropic)
    @test maximum(abs, (0.5 .* f.Pe_par .+ f.Pe_perp) .- U0) < 1.0e-14
    @test maximum(abs, f.Pe_par .- (1.2 + 0.6 * exp(-0.5))) < 1.0e-14
    @test maximum(abs, f.Pe_perp .- (1.2 - 0.3 * exp(-0.5))) < 1.0e-14
    _alloc_iso = (fld) -> @allocated isotropize_cgl_pressure!(fld, 0.01; rate = 5.0, mode = :marginal)
    _alloc_iso(f)
    @test _alloc_iso(f) == 0

    # 5. End-to-end 1D/2D/3D Simulation / step! with cgl_isotropization_rate = Inf
    for dim in (1, 2, 3)
        kw = dim == 1 ? (; Nx = 4, x_bounds = (0.0, 1.0), Bx = 1.0) :
            dim == 2 ? (; Nx = 3, Ny = 3, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), Bx = 1.0) :
            (; Nx = 2, Ny = 2, Nz = 2, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), Bx = 1.0)
        sim_c = Simulation(
            CPU(); dim = dim, Nv = (2, 2, 2), Te = 0.5,
            electron_model = :cgl, cgl_isotropization_rate = Inf, kw...
        )
        sim_c.pool.f .= 0.1
        sim_c.fields.Pe_par .= 3.0
        sim_c.fields.Pe_perp .= 0.5
        step!(sim_c; dt = 1.0e-4)
        @test all(isfinite, sim_c.fields.Pe_par) && all(isfinite, sim_c.fields.Pe_perp)
        @test minimum(sim_c.fields.Pe_par) >= 0.0 && minimum(sim_c.fields.Pe_perp) >= 0.0
        # After clamping, firehose excess P_par - P_perp <= B^2 (here B^2 >= 1)
        @test maximum(sim_c.fields.Pe_par .- sim_c.fields.Pe_perp) <= 1.05
    end
end

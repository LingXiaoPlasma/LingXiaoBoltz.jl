using Test
using LingXiaoBoltz
using LingXiaoBoltz.Collisions, LingXiaoBoltz.IMEX, LingXiaoBoltz.MultiSpecies
using Exosphere: exosphere_profile
using KernelAbstractions

# ==============================================================================
# CUDA backend equivalence
#
# Skipped unless CUDA.jl is installed *and* a functional device is present, so
# the CPU-only CI matrix stays green.
# ==============================================================================

function _cuda_available()
    Base.find_package("CUDA") === nothing && return nothing
    try
        Base.eval(@__MODULE__, :(import CUDA))
        cuda_mod = Base.invokelatest(() -> getfield(@__MODULE__, :CUDA))
        return Base.invokelatest(() -> cuda_mod.functional()) ? cuda_mod : nothing
    catch err
        @warn "CUDA.jl is present but could not be loaded; skipping device tests" exception = err
        return nothing
    end
end

const _CUDA_MOD = _cuda_available()

function _run_boltz_cuda_tests(CUDA)
        @test device_kind(CUDA.CUDABackend()) isa String
        ws = device_workspace(CUDA.CUDABackend(), Float64, 4, 4)
        @test ws isa CUDA.CuArray
        @test size(ws) == (4, 4)

        hb = pinned_buffer(CUDA.CUDABackend(), Float32, 8)
        @test length(hb) == 8

        src = CUDA.zeros(Float64, 4)
        dst = zeros(Float64, 4)
        stage_to_host!(dst, src)
        @test all(iszero, dst)

        # CPU versus device agreement for the 1D Vlasov RHS
        backend_cpu = CPU()
        backend_gpu = CUDA.CUDABackend()
        sim_c = Simulation(backend_cpu; dim = 1, Nx = 4, Nv = 3, FT = Float64, FTF = Float64, P = 4)
        sim_g = Simulation(backend_gpu; dim = 1, Nx = 4, Nv = 3, FT = Float64, FTF = Float64, P = 4)

        copyto!(sim_g.pool.f, Array(sim_c.pool.f))
        for name in (:n, :ux, :uy, :uz, :Ex, :Ey, :Ez, :By, :Bz)
            copyto!(getfield(sim_g.fields, name), Array(getfield(sim_c.fields, name)))
        end

        vlasov_dg_rhs!(sim_c.pool, sim_c.fields, sim_c.basis, sim_c.grid, sim_c.mgr.n_active)
        vlasov_dg_rhs!(sim_g.pool, sim_g.fields, sim_g.basis, sim_g.grid, sim_g.mgr.n_active)
        sync_backend(backend_gpu)

        rhs_cpu = Array(sim_c.pool.rhs)
        rhs_gpu = Array(sim_g.pool.rhs)
        denom = max(maximum(abs.(rhs_cpu)), eps(Float64))
        @test maximum(abs.(rhs_gpu .- rhs_cpu)) / denom <= 1.0e-12

        # Coupled hybrid step on the device: field solvers, Ohm's law and the
        # moment reduction run as device kernels, scalar indexing disallowed.
        CUDA.allowscalar(false)
        rel(a, b) = maximum(abs.(Array(a) .- Array(b))) / max(maximum(abs.(Array(b))), eps())
        vb = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        for dim in (1, 2, 3), stepper in (:ssprk3, :lowstorage_rk2)
            kw = dim == 1 ? (; Nx = 4, Nv = 2, x_bounds = (0.0, 2π)) :
                dim == 2 ? (; Nx = 3, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π)) :
                (; Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π))
            c = Simulation(backend_cpu; dim, kw..., v_bounds = vb, stepper)
            g = Simulation(backend_gpu; dim, kw..., v_bounds = vb, stepper)
            c.pool.f .= 1 .+ 0.1 .* sin.(reshape(1:length(c.pool.f), size(c.pool.f)))
            c.fields.By .= 0.1 .* cos.(reshape(1:length(c.fields.By), size(c.fields.By)))
            copyto!(g.pool.f, c.pool.f)
            copyto!(g.fields.By, c.fields.By)
            for _ in 1:3
                step!(c; dt = 1.0e-3, Te = 0.5)
                step!(g; dt = 1.0e-3, Te = 0.5)
            end
            sync_backend(backend_gpu)
            @test rel(g.pool.f, c.pool.f) <= 1.0e-12
            @test rel(g.fields.By, c.fields.By) <= 1.0e-12
            # Ex comes from gradients of the small By and pe; the device moment
            # reductions sum in a nondeterministic order, so it varies between runs
            # (measured 2e-13 … 1.01e-12 over repeats, with f and By at 1e-15).
            @test rel(g.fields.Ex, c.fields.Ex) <= 5.0e-12
        end

        # Domain boundaries and immersed obstacles on the device: open
        # domains with inflow/outflow/wall faces and a body, CPU vs device.
        inflow = InflowBoundary(; n0 = 1.0, u0 = (1.0, 0.0, 0.0), T0 = 0.3, B1_ext = (0.0, 0.4, 0.0))
        cases = (
            (
                2, (; Nx = 6, Ny = 4, Nv = 2, x_bounds = (-3.0, 3.0), y_bounds = (-2.0, 2.0)),
                DomainBoundaries2D(; x_min = inflow, x_max = OutflowBoundary(), y_min = OutflowBoundary(), y_max = OutflowBoundary()),
                SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 0.8),
            ),
            (
                3, (; Nx = 3, Ny = 3, Nz = 3, Nv = 2, x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0), z_bounds = (-3.0, 3.0)),
                DomainBoundaries3D(;
                    x_min = inflow, x_max = OutflowBoundary(), y_min = ConductingWallBoundary(),
                    y_max = ConductingWallBoundary(), z_min = OutflowBoundary(), z_max = OutflowBoundary()
                ),
                EllipsoidalObstacle(; center = (0.0, 0.0, 0.0), semi_axes = (1.0, 0.8, 0.9), field_bc = :dielectric),
            ),
        )
        for (dim, kw, bcs, obs) in cases
            common = (; dim, kw..., v_bounds = vb, periodic_x = false, periodic_y = false)
            common = dim == 3 ? (; common..., periodic_z = false) : common
            c = Simulation(backend_cpu; common...)
            g = Simulation(backend_gpu; common...)
            c.pool.f .= 0.1 .* (1 .+ 0.1 .* sin.(reshape(1:length(c.pool.f), size(c.pool.f))))
            c.fields.By .= 0.4
            copyto!(g.pool.f, c.pool.f)
            copyto!(g.fields.By, c.fields.By)
            for _ in 1:3
                step!(c; dt = 2.0e-3, Te = 0.3, obstacle = obs, boundary_cond = bcs)
                step!(g; dt = 2.0e-3, Te = 0.3, obstacle = obs, boundary_cond = bcs)
            end
            sync_backend(backend_gpu)
            @test rel(g.pool.f, c.pool.f) <= 1.0e-12
            @test rel(g.fields.By, c.fields.By) <= 1.0e-12
            @test rel(g.fields.n, c.fields.n) <= 1.0e-12
        end

        # IMEX implicit velocity stage.  The device solves each local system
        # by Gaussian elimination and iterates the block coupling Jacobi-style; the
        # host uses LAPACK and Gauss–Seidel.  Both iterate to the same tolerance, so
        # with the defaults they reach the same solution.
        for (dim, solve!) in ((1, solve_implicit_velocity_stage_1d!), (2, solve_implicit_velocity_stage_2d!)), c_dt in (2.0e-2, 1.0e-1)
            kw = dim == 1 ? (; Nx = 4, Nv = 3, x_bounds = (0.0, 2π)) :
                (; Nx = 3, Ny = 2, Nv = 3, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π))
            c = Simulation(backend_cpu; dim, kw..., v_bounds = vb)
            g = Simulation(backend_gpu; dim, kw..., v_bounds = vb)
            fstar = 0.2 .+ 0.05 .* sin.(reshape(1:length(c.pool.f), size(c.pool.f)))
            c.fields.Ex .= 0.1 .* cos.(reshape(1:length(c.fields.Ex), size(c.fields.Ex)))
            c.fields.By .= 0.5
            c.fields.Bz .= 0.3
            dim == 2 && (c.fields.Bx .= 1.0)
            for nm in (:Ex, :By, :Bz)
                copyto!(getproperty(g.fields, nm), getproperty(c.fields, nm))
            end
            dim == 2 && copyto!(g.fields.Bx, c.fields.Bx)
            out_c = similar(fstar)
            solve!(out_c, fstar, c.fields, c.pool, c.grid, c.basis, c.mgr, c_dt)
            fs_g = CUDA.CuArray(fstar)
            out_g = similar(fs_g)
            solve!(out_g, fs_g, g.fields, g.pool, g.grid, g.basis, g.mgr, c_dt)
            sync_backend(backend_gpu)
            @test rel(out_g, out_c) <= 1.0e-12
        end

        # Full IMEX hybrid step, and the :cgl / :inertial closures, on the device.
        for (dim, st!) in ((1, imex_ark2_hybrid_step_1d!), (2, imex_ark2_hybrid_step_2d!))
            kw = dim == 1 ? (; Nx = 4, Nv = 3, x_bounds = (0.0, 2π)) :
                (; Nx = 3, Ny = 2, Nv = 3, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π))
            c = Simulation(backend_cpu; dim, kw..., v_bounds = vb)
            g = Simulation(backend_gpu; dim, kw..., v_bounds = vb)
            c.pool.f .= 0.2 .+ 0.05 .* sin.(reshape(1:length(c.pool.f), size(c.pool.f)))
            c.fields.By .= 0.5
            copyto!(g.pool.f, c.pool.f)
            copyto!(g.fields.By, c.fields.By)
            for dt in (1.0e-3, 2.0e-2, 2.0e-2)
                st!(c.pool, c.fields, c.basis, c.grid, c.mgr; dt, Te = 0.3)
                st!(g.pool, g.fields, g.basis, g.grid, g.mgr; dt, Te = 0.3)
            end
            sync_backend(backend_gpu)
            @test rel(g.pool.f, c.pool.f) <= 1.0e-12
        end
        for dim in (1, 2, 3), em in (:cgl, :inertial)
            kw = dim == 1 ? (; Nx = 4, Nv = 3, x_bounds = (0.0, 2π)) :
                dim == 2 ? (; Nx = 3, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π)) :
                (; Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π))
            me = em === :inertial ? 0.01 : 0.0
            c = Simulation(backend_cpu; dim, kw..., v_bounds = vb, electron_model = em, electron_mass = me)
            g = Simulation(backend_gpu; dim, kw..., v_bounds = vb, electron_model = em, electron_mass = me)
            c.pool.f .= 0.2 .+ 0.05 .* sin.(reshape(1:length(c.pool.f), size(c.pool.f)))
            c.fields.By .= 0.1 .* cos.(reshape(1:length(c.fields.By), size(c.fields.By)))
            dim > 1 && (c.fields.Bx .= 1.0)
            if em === :cgl
                c.fields.Pe_par .= 0.3
                c.fields.Pe_perp .= 0.3 .+ 0.02 .* sin.(reshape(1:length(c.fields.Pe_perp), size(c.fields.Pe_perp)))
            end
            for nm in propertynames(c.fields)
                a = getproperty(c.fields, nm)
                a isa AbstractArray && copyto!(getproperty(g.fields, nm), a)
            end
            copyto!(g.pool.f, c.pool.f)
            skw = (; dt = 1.0e-3, Te = 0.3, electron_model = em, electron_mass = me)
            for _ in 1:3
                step!(c; skw...)
                step!(g; skw...)
            end
            sync_backend(backend_gpu)
            @test rel(g.pool.f, c.pool.f) <= 1.0e-12
            @test rel(g.fields.By, c.fields.By) <= 1.0e-12
            em === :cgl && @test rel(g.fields.Pe_perp, c.fields.Pe_perp) <= 1.0e-12
        end

        # Coulomb collisions with device pools: the operator runs on the host
        # through persistent staging buffers; results must match the host-array run.
        function _coulomb_state(be)
            specs = [Proton(Float64), Alpha(Float64)]
            mk() = create_dense_grid_1d3v(
                be; Nx = 2, Nv = (3, 3, 3), x_bounds = (0.0, 1.0),
                v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), FT = Float64, FTF = Float64
            )
            grid, p1, _, m1 = mk()
            _, p2, _, m2 = mk()
            fl = [allocate_fields_1d(be, 2; FTF = Float64) for _ in specs]
            st = MultiSpeciesState1D(
                specs, [p1, p2], [m1, m2], [f.n for f in fl], [f.ux for f in fl],
                [f.uy for f in fl], [f.uz for f in fl]
            )
            return grid, st
        end
        gcpu, scpu = _coulomb_state(backend_cpu)
        ggpu, sgpu = _coulomb_state(backend_gpu)
        for s in 1:2
            scpu.pools[s].f .= (0.3 / s) .* (1 .+ 0.2 .* sin.(reshape(1:length(scpu.pools[s].f), size(scpu.pools[s].f))))
            copyto!(sgpu.pools[s].f, scpu.pools[s].f)
        end
        cop = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 1.0)
        bas = gll_basis(Val(4), Float64)
        wc, wg = create_coulomb_workspace(scpu), create_coulomb_workspace(sgpu)
        for _ in 1:3
            coulomb_collision_step!(scpu, bas, gcpu, 1.0e-3; op = cop, ws = wc)
            coulomb_collision_step!(sgpu, bas, ggpu, 1.0e-3; op = cop, ws = wg)
        end
        sync_backend(backend_gpu)
        @test sgpu.pools[1].f isa CUDA.CuArray
        @test rel(sgpu.pools[1].f, scpu.pools[1].f) <= 1.0e-12
        @test rel(sgpu.pools[2].f, scpu.pools[2].f) <= 1.0e-12

        # Phase 2B GPU additions (all executed under CUDA.allowscalar(false))

        # 1. Ghost exchange pack / unpack on 2D and 3D device pools (direct_gpu = false & true)
        for dim in (2, 3), direct_gpu in (false, true)
            nbr = dim == 2 ? (1, 1, 1, 1) : (1, 1, 1, 1, 1, 1)
            mk_gpool(be) = dim == 2 ?
                create_dense_grid_2d3v(be; Nx = 3, Ny = 3, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb, FT = Float64, FTF = Float64, P = 3, Pv = 3)[2] :
                create_dense_grid_3d3v(be; Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π), v_bounds = vb, FT = Float64, FTF = Float64, P = 3, Pv = 3)[2]
            pc = mk_gpool(backend_cpu)
            pg = mk_gpool(backend_gpu)
            pc.f .= 0.1 .* (1 .+ 0.2 .* sin.(reshape(1:length(pc.f), size(pc.f))))
            copyto!(pg.f, pc.f)
            ge_c = create_ghost_exchange(pc; nbr = nbr)
            ge_g = create_ghost_exchange(pg; nbr = nbr, gpu_aware_mpi = direct_gpu)
            pack_ghost_elements!(ge_c, pc)
            pack_ghost_elements!(ge_g, pg)
            for dir in 1:(2 * dim)
                if direct_gpu
                    @test ge_g.dev_send[dir] !== nothing
                    @test rel(ge_g.dev_send[dir], ge_c.send[dir]) <= 1.0e-12
                    copyto!(ge_g.dev_recv[dir], ge_g.dev_send[dir])
                else
                    @test rel(ge_g.send[dir], ge_c.send[dir]) <= 1.0e-12
                    copyto!(ge_g.recv[dir], ge_g.send[dir])
                end
                copyto!(ge_c.recv[dir], ge_c.send[dir])
            end
            unpack_ghost_elements!(pg, ge_g)
            unpack_ghost_elements!(pc, ge_c)
            sync_backend(backend_gpu)
            @test rel(pg.f_bc[1], pc.f_bc[1]) <= 1.0e-12
        end

        # 2. 1D/2D/3D Poisson & Quasineutral solvers
        # 1D
        g1c, _, f1c, _ = create_dense_grid_1d3v(backend_cpu; Nx = 4, Nv = 2, x_bounds = (0.0, 2π), v_bounds = vb, FT = Float64, FTF = Float64, P = 4, Pv = 4)
        g1g, _, f1g, _ = create_dense_grid_1d3v(backend_gpu; Nx = 4, Nv = 2, x_bounds = (0.0, 2π), v_bounds = vb, FT = Float64, FTF = Float64, P = 4, Pv = 4)
        bas4 = gll_basis(Val(4), Float64)
        n1_h = [1.0 + 0.3 * sin((ix - 1) * g1c.dx + 0.5 * (bas4.ξ[ax] + 1) * g1c.dx) for ax in 1:4, ix in 1:4]
        copyto!(f1c.n, n1_h); copyto!(f1g.n, n1_h)
        copyto!(f1c.ux, 0.2 .* sin.(n1_h)); copyto!(f1g.ux, f1c.ux)
        copyto!(f1c.Bz, 1.0 .+ 0.2 .* cos.(n1_h)); copyto!(f1g.Bz, f1c.Bz)
        solve_poisson_1d!(f1c.Ex, f1c.n, g1c.dx, bas4)
        solve_poisson_1d!(f1g.Ex, f1g.n, g1g.dx, bas4)
        @test rel(f1g.Ex, f1c.Ex) <= 1.0e-12
        solve_quasineutral_1d!(f1c, bas4, g1c; Te = 0.25, electron_mass = 0.01, nu_en = 2.0)
        solve_quasineutral_1d!(f1g, bas4, g1g; Te = 0.25, electron_mass = 0.01, nu_en = 2.0)
        @test rel(f1g.Ex, f1c.Ex) <= 1.0e-11

        # 2D & 3D Poisson + Quasineutral
        g2c, _, f2c, _ = create_dense_grid_2d3v(backend_cpu; Nx = 3, Ny = 3, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb, FT = Float64, FTF = Float64, P = 4, Pv = 4)
        g2g, _, f2g, _ = create_dense_grid_2d3v(backend_gpu; Nx = 3, Ny = 3, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb, FT = Float64, FTF = Float64, P = 4, Pv = 4)
        f2c.n .= 1.0 .+ 0.25 .* sin.(reshape(1:length(f2c.n), size(f2c.n)))
        f2c.ux .= 0.15 .* cos.(reshape(1:length(f2c.ux), size(f2c.ux)))
        f2c.Bz .= 1.0 .+ 0.2 .* sin.(reshape(1:length(f2c.Bz), size(f2c.Bz)))
        for nm in (:n, :ux, :uy, :Bx, :By, :Bz)
            copyto!(getproperty(f2g, nm), getproperty(f2c, nm))
        end
        ps2 = PoissonSolver2D(f2c, g2c, bas4)
        qs2 = QuasineutralSolver2D(f2c, g2c, bas4)
        solve_poisson_2d!(f2c, ps2, bas4, g2c); solve_poisson_2d!(f2g, ps2, bas4, g2g)
        @test rel(f2g.Ex, f2c.Ex) <= 1.0e-12
        @test rel(f2g.Ey, f2c.Ey) <= 1.0e-12
        solve_quasineutral_2d!(f2c, qs2, bas4, g2c; Te = 0.25, electron_mass = 0.01, nu_en = 2.0)
        solve_quasineutral_2d!(f2g, qs2, bas4, g2g; Te = 0.25, electron_mass = 0.01, nu_en = 2.0)
        @test rel(f2g.Ex, f2c.Ex) <= 1.0e-10
        @test rel(f2g.Ey, f2c.Ey) <= 1.0e-10

        g3c, _, f3c, _ = create_dense_grid_3d3v(backend_cpu; Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π), v_bounds = vb, FT = Float64, FTF = Float64, P = 4, Pv = 4)
        g3g, _, f3g, _ = create_dense_grid_3d3v(backend_gpu; Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π), v_bounds = vb, FT = Float64, FTF = Float64, P = 4, Pv = 4)
        f3c.n .= 1.0 .+ 0.25 .* sin.(reshape(1:length(f3c.n), size(f3c.n)))
        f3c.ux .= 0.15 .* cos.(reshape(1:length(f3c.ux), size(f3c.ux)))
        f3c.Bz .= 1.0 .+ 0.2 .* sin.(reshape(1:length(f3c.Bz), size(f3c.Bz)))
        for nm in (:n, :ux, :uy, :uz, :Bx, :By, :Bz)
            copyto!(getproperty(f3g, nm), getproperty(f3c, nm))
        end
        ps3 = PoissonSolver3D(f3c, g3c, bas4)
        qs3 = QuasineutralSolver3D(f3c, g3c, bas4)
        solve_poisson_3d!(f3c, ps3, bas4, g3c); solve_poisson_3d!(f3g, ps3, bas4, g3g)
        @test rel(f3g.Ex, f3c.Ex) <= 1.0e-12
        @test rel(f3g.Ez, f3c.Ez) <= 1.0e-12
        solve_quasineutral_3d!(f3c, qs3, bas4, g3c; Te = 0.25, electron_mass = 0.01, nu_en = 2.0)
        solve_quasineutral_3d!(f3g, qs3, bas4, g3g; Te = 0.25, electron_mass = 0.01, nu_en = 2.0)
        @test rel(f3g.Ex, f3c.Ex) <= 1.0e-10
        @test rel(f3g.Ez, f3c.Ez) <= 1.0e-10

        # 3. :implicit_midpoint Maxwell field solver
        sim_imc = Simulation(backend_cpu; dim = 2, Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb, field_solver = :implicit_midpoint)
        sim_img = Simulation(backend_gpu; dim = 2, Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb, field_solver = :implicit_midpoint)
        sim_imc.pool.f .= 0.2 .+ 0.05 .* sin.(reshape(1:length(sim_imc.pool.f), size(sim_imc.pool.f)))
        sim_imc.fields.By .= 0.3
        copyto!(sim_img.pool.f, sim_imc.pool.f)
        copyto!(sim_img.fields.By, sim_imc.fields.By)
        for _ in 1:2
            step!(sim_imc; dt = 1.0e-3, Te = 0.3)
            step!(sim_img; dt = 1.0e-3, Te = 0.3)
        end
        sync_backend(backend_gpu)
        @test rel(sim_img.pool.f, sim_imc.pool.f) <= 1.0e-12
        @test rel(sim_img.fields.By, sim_imc.fields.By) <= 1.0e-12

        # 4. NeutralBGK (relax + ETD2RK via :quasineutral step) & IonSources (ExosphereProfile + closure)
        bgk_op = BGKCollisionOperator(; nu = 5.0, Tn = 0.4, un = (0.1, -0.1, 0.0))
        sim_bgkc = Simulation(backend_cpu; dim = 2, Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb, stepper = :quasineutral, Te = 0.25, electron_mass = 0.01, nu_en = 2.0, collisions = bgk_op)
        sim_bgkg = Simulation(backend_gpu; dim = 2, Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb, stepper = :quasineutral, Te = 0.25, electron_mass = 0.01, nu_en = 2.0, collisions = bgk_op)
        sim_bgkc.pool.f .= 0.25 .* (1 .+ 0.15 .* cos.(reshape(1:length(sim_bgkc.pool.f), size(sim_bgkc.pool.f))))
        copyto!(sim_bgkg.pool.f, sim_bgkc.pool.f)
        bgk_collision_step!(sim_bgkc.pool, sim_bgkc.basis, sim_bgkc.grid, sim_bgkc.mgr, 1.0e-3; op = bgk_op)
        bgk_collision_step!(sim_bgkg.pool, sim_bgkg.basis, sim_bgkg.grid, sim_bgkg.mgr, 1.0e-3; op = bgk_op)
        @test rel(sim_bgkg.pool.f, sim_bgkc.pool.f) <= 1.0e-12
        step!(sim_bgkc; dt = 1.0e-3)
        step!(sim_bgkg; dt = 1.0e-3)
        sync_backend(backend_gpu)
        @test rel(sim_bgkg.pool.f, sim_bgkc.pool.f) <= 1.0e-10

        exo = exosphere_profile(; n0 = 1.5, r0 = 1.0, H = 0.8)
        for src in (
            IonNeutralSource(; photoionization_rate = exo, charge_exchange_rate = 0.5, Tn = 0.5, un = (0.1, 0.0, 0.0)),
            IonNeutralSource(; photoionization_rate = (x, y) -> 0.2 + 0.05 * cos(x) * sin(y), charge_exchange_rate = 0.3, Tn = 0.5, un = (0.0, 0.1, 0.0)),
        )
            sc = Simulation(backend_cpu; dim = 2, Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb)
            sg = Simulation(backend_gpu; dim = 2, Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb)
            sc.pool.f .= 0.2 .* (1 .+ 0.1 .* sin.(reshape(1:length(sc.pool.f), size(sc.pool.f))))
            copyto!(sg.pool.f, sc.pool.f)
            ion_source_step!(sc.pool, sc.basis, sc.grid, sc.mgr, 1.0e-3; source = src)
            ion_source_step!(sg.pool, sg.basis, sg.grid, sg.mgr, 1.0e-3; source = src)
            sync_backend(backend_gpu)
            @test rel(sg.pool.f, sc.pool.f) <= 1.0e-12
        end

        # 5. Diagnostics (mass, momentum, energy partition, Casimir) on device
        sim_dc = Simulation(backend_cpu; dim = 2, Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb)
        sim_dg = Simulation(backend_gpu; dim = 2, Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb)
        sim_dc.pool.f .= 0.2 .* (1 .+ 0.25 .* sin.(reshape(1:length(sim_dc.pool.f), size(sim_dc.pool.f)))) .+ 0.05 .* collect(reshape(1:length(sim_dc.pool.f), size(sim_dc.pool.f))) ./ length(sim_dc.pool.f)
        copyto!(sim_dg.pool.f, sim_dc.pool.f)
        compute_moments_2d!(sim_dc.fields, sim_dc.pool, sim_dc.basis, sim_dc.grid, sim_dc.mgr.n_active)
        compute_moments_2d!(sim_dg.fields, sim_dg.pool, sim_dg.basis, sim_dg.grid, sim_dg.mgr.n_active)
        @test isapprox(compute_total_mass(sim_dg; from_kinetic = true), compute_total_mass(sim_dc; from_kinetic = true); rtol = 1.0e-12)
        @test isapprox(collect(compute_total_momentum(sim_dg; from_kinetic = true)), collect(compute_total_momentum(sim_dc; from_kinetic = true)); rtol = 1.0e-12, atol = 1.0e-12)
        @test isapprox(collect(compute_energy_partition(sim_dg)), collect(compute_energy_partition(sim_dc)); rtol = 1.0e-12)
        @test isapprox(collect(compute_casimir_invariants(sim_dg)), collect(compute_casimir_invariants(sim_dc)); rtol = 1.0e-12)

        # 6. Reflecting obstacles (:thermal & :specular) in 2D and 3D (continuous VDF so specular interface lookup is single-valued)
        for pbc in (:thermal, :specular)
            obs2 = CylindricalObstacle(; center = (0.0, 0.0, 0.0), radius = 0.75, particle_bc = pbc, surface_temp = 1.0)
            s2c = Simulation(backend_cpu; dim = 2, Nx = 3, Ny = 3, Nv = 3, x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), v_bounds = vb, P = 3, Pv = 3)
            s2g = Simulation(backend_gpu; dim = 2, Nx = 3, Ny = 3, Nv = 3, x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), v_bounds = vb, P = 3, Pv = 3)
            for blk in 1:s2c.mgr.n_active
                ivx, ivy, ivz = s2c.pool.block_coords[3, blk], s2c.pool.block_coords[4, blk], s2c.pool.block_coords[5, blk]
                for δ in 1:3, γ in 1:3, β in 1:3
                    vx = s2c.grid.vmin[1] + s2c.grid.dv[1] * ((ivx - 1) + 0.5 * (s2c.basis.ξ[β] + 1))
                    vy = s2c.grid.vmin[2] + s2c.grid.dv[2] * ((ivy - 1) + 0.5 * (s2c.basis.ξ[γ] + 1))
                    vz = s2c.grid.vmin[3] + s2c.grid.dv[3] * ((ivz - 1) + 0.5 * (s2c.basis.ξ[δ] + 1))
                    s2c.pool.f[β, γ, δ, :, :, blk] .= exp(-((vx - 0.3)^2 + (vy + 0.2)^2 + vz^2))
                end
            end
            copyto!(s2g.pool.f, s2c.pool.f)
            apply_obstacle_particles_2d!(s2c.pool, obs2, s2c.grid, s2c.basis, s2c.mgr.n_active)
            apply_obstacle_particles_2d!(s2g.pool, obs2, s2g.grid, s2g.basis, s2g.mgr.n_active)
            sync_backend(backend_gpu)
            @test rel(s2g.pool.f, s2c.pool.f) <= 1.0e-12

            obs3 = SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 0.75, particle_bc = pbc, surface_temp = 1.0)
            s3c = Simulation(backend_cpu; dim = 3, Nx = 3, Ny = 3, Nz = 3, Nv = 3, x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), z_bounds = (-2.0, 2.0), v_bounds = vb, P = 3, Pv = 3)
            s3g = Simulation(backend_gpu; dim = 3, Nx = 3, Ny = 3, Nz = 3, Nv = 3, x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), z_bounds = (-2.0, 2.0), v_bounds = vb, P = 3, Pv = 3)
            s3c.pool.f .= 0.2 .* (1 .+ 0.1 .* sin.(reshape(1:length(s3c.pool.f), size(s3c.pool.f))))
            copyto!(s3g.pool.f, s3c.pool.f)
            apply_obstacle_particles_3d!(s3c.pool, obs3, s3c.grid, s3c.basis, s3c.mgr.n_active)
            apply_obstacle_particles_3d!(s3g.pool, obs3, s3g.grid, s3g.basis, s3g.mgr.n_active)
            sync_backend(backend_gpu)
            @test rel(s3g.pool.f, s3c.pool.f) <= 1.0e-12
        end

        # 7. Dougherty collisions (conservative = true & false) in 2D and 3D
        for cons in (false, true)
            dop = DoughertyCollisionOperator(; nu = 0.25, conservative = cons)
            dc2 = Simulation(backend_cpu; dim = 2, Nx = 2, Ny = 2, Nv = 3, x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), v_bounds = vb, P = 3, Pv = 3)
            dg2 = Simulation(backend_gpu; dim = 2, Nx = 2, Ny = 2, Nv = 3, x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), v_bounds = vb, P = 3, Pv = 3)
            dc2.pool.f .= 0.3 .* (1 .+ 0.2 .* sin.(reshape(1:length(dc2.pool.f), size(dc2.pool.f))))
            copyto!(dg2.pool.f, dc2.pool.f)
            dougherty_collision_step!(dc2.pool, dc2.basis, dc2.grid, dc2.mgr, 1.0e-3; op = dop)
            dougherty_collision_step!(dg2.pool, dg2.basis, dg2.grid, dg2.mgr, 1.0e-3; op = dop)
            sync_backend(backend_gpu)
            @test rel(dg2.pool.f, dc2.pool.f) <= 1.0e-12
        end

        # 8. Float32 end-to-end coupled hybrid step parity (2D & 3D)
        for dim in (2, 3)
            kw32 = dim == 2 ? (; Nx = 3, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π)) :
                (; Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π))
            vb32 = ((-2.0f0, 2.0f0), (-2.0f0, 2.0f0), (-2.0f0, 2.0f0))
            c32 = Simulation(backend_cpu; dim, kw32..., v_bounds = vb32, FT = Float32, FTF = Float32)
            g32 = Simulation(backend_gpu; dim, kw32..., v_bounds = vb32, FT = Float32, FTF = Float32)
            c32.pool.f .= 0.5f0 .* (1.0f0 .+ 0.1f0 .* sin.(Float32.(reshape(1:length(c32.pool.f), size(c32.pool.f)))))
            c32.fields.By .= 0.1f0
            copyto!(g32.pool.f, c32.pool.f)
            copyto!(g32.fields.By, c32.fields.By)
            for _ in 1:3
                step!(c32; dt = 1.0f-3, Te = 0.5f0)
                step!(g32; dt = 1.0f-3, Te = 0.5f0)
            end
            sync_backend(backend_gpu)
            @test rel(g32.pool.f, c32.pool.f) <= 1.0e-5
            @test rel(g32.fields.By, c32.fields.By) <= 1.0e-5
        end

        # 9. Mixed-precision (FT = Float32, FTF = Float64) end-to-end coupled hybrid step parity (2D & 3D)
        for dim in (2, 3)
            kw32 = dim == 2 ? (; Nx = 3, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π)) :
                (; Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π))
            vb32 = ((-2.0f0, 2.0f0), (-2.0f0, 2.0f0), (-2.0f0, 2.0f0))
            cmix = Simulation(backend_cpu; dim, kw32..., v_bounds = vb32, FT = Float32, FTF = Float64)
            gmix = Simulation(backend_gpu; dim, kw32..., v_bounds = vb32, FT = Float32, FTF = Float64)
            @test eltype(gmix.pool.f) === Float32
            @test eltype(gmix.fields.By) === Float64
            cmix.pool.f .= 0.5f0 .* (1.0f0 .+ 0.1f0 .* sin.(Float32.(reshape(1:length(cmix.pool.f), size(cmix.pool.f)))))
            cmix.fields.By .= 0.1
            copyto!(gmix.pool.f, cmix.pool.f)
            copyto!(gmix.fields.By, cmix.fields.By)
            for _ in 1:3
                step!(cmix; dt = 1.0f-3, Te = 0.5f0)
                step!(gmix; dt = 1.0f-3, Te = 0.5f0)
            end
            sync_backend(backend_gpu)
            @test rel(gmix.pool.f, cmix.pool.f) <= 1.0e-5
            @test rel(gmix.fields.By, cmix.fields.By) <= 1.0e-5
        end
    return nothing
end

@testset "CUDA Backend Services" begin
    if _CUDA_MOD === nothing
        @test_skip "CUDA.jl unavailable or no functional device"
    else
        Base.invokelatest(_run_boltz_cuda_tests, _CUDA_MOD)
    end
end

using Test
using VlasovDG
using KernelAbstractions

# ==============================================================================
# CUDA backend equivalence (Phase 11, Milestone 42)
#
# Skipped unless CUDA.jl is installed *and* a functional device is present, so
# the CPU-only CI matrix stays green.
# ==============================================================================

function _cuda_available()
    Base.find_package("CUDA") === nothing && return false
    try
        @eval import CUDA
        return CUDA.functional()
    catch err
        @warn "CUDA.jl is present but could not be loaded; skipping device tests" exception = err
        return false
    end
end

cuda_available = _cuda_available()

@testset "CUDA Backend Services" begin
    if !cuda_available
        @test_skip "CUDA.jl unavailable or no functional device"
    else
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
            # Qualified: CUDA.jl 6 also exports `device_synchronize`, so the bare name is
            # ambiguous once both packages are loaded.
            VlasovDG.device_synchronize(backend_gpu)

            rhs_cpu = Array(sim_c.pool.rhs)
            rhs_gpu = Array(sim_g.pool.rhs)
            denom = max(maximum(abs.(rhs_cpu)), eps(Float64))
            @test maximum(abs.(rhs_gpu .- rhs_cpu)) / denom <= 1.0e-12

            # Coupled hybrid step on the device (M72): field solvers, Ohm's law and the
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
                VlasovDG.device_synchronize(backend_gpu)
                @test rel(g.pool.f, c.pool.f) <= 1.0e-12
                @test rel(g.fields.By, c.fields.By) <= 1.0e-12
                # Ex comes from gradients of the small By and pe; the device moment
                # reductions sum in a nondeterministic order, so it varies between runs
                # (measured 2e-13 … 1.01e-12 over repeats, with f and By at 1e-15).
                @test rel(g.fields.Ex, c.fields.Ex) <= 5.0e-12
            end

            # Domain boundaries and immersed obstacles on the device (M72): open
            # domains with inflow/outflow/wall faces and a body, CPU vs device.
            inflow = InflowBoundary(; n0 = 1.0, u0 = (1.0, 0.0, 0.0), T0 = 0.3, B1_ext = (0.0, 0.4, 0.0))
            cases = (
                (2, (; Nx = 6, Ny = 4, Nv = 2, x_bounds = (-3.0, 3.0), y_bounds = (-2.0, 2.0)),
                    DomainBoundaries2D(; x_min = inflow, x_max = OutflowBoundary(), y_min = OutflowBoundary(), y_max = OutflowBoundary()),
                    SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 0.8)),
                (3, (; Nx = 3, Ny = 3, Nz = 3, Nv = 2, x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0), z_bounds = (-3.0, 3.0)),
                    DomainBoundaries3D(; x_min = inflow, x_max = OutflowBoundary(), y_min = ConductingWallBoundary(),
                        y_max = ConductingWallBoundary(), z_min = OutflowBoundary(), z_max = OutflowBoundary()),
                    EllipsoidalObstacle(; center = (0.0, 0.0, 0.0), semi_axes = (1.0, 0.8, 0.9), field_bc = :dielectric)),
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
                VlasovDG.device_synchronize(backend_gpu)
                @test rel(g.pool.f, c.pool.f) <= 1.0e-12
                @test rel(g.fields.By, c.fields.By) <= 1.0e-12
                @test rel(g.fields.n, c.fields.n) <= 1.0e-12
            end

            # IMEX implicit velocity stage (M73/M74).  The device solves each local system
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
                VlasovDG.device_synchronize(backend_gpu)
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
                for dt in (1.0e-3, 2.0e-2, 2.0e-2)       # includes a stage step where the old
                    st!(c.pool, c.fields, c.basis, c.grid, c.mgr; dt, Te = 0.3)   # 3-sweep host
                    st!(g.pool, g.fields, g.basis, g.grid, g.mgr; dt, Te = 0.3)   # default was 2e-6 off
                end
                VlasovDG.device_synchronize(backend_gpu)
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
                VlasovDG.device_synchronize(backend_gpu)
                @test rel(g.pool.f, c.pool.f) <= 1.0e-12
                @test rel(g.fields.By, c.fields.By) <= 1.0e-12
                em === :cgl && @test rel(g.fields.Pe_perp, c.fields.Pe_perp) <= 1.0e-12
            end

            # Coulomb collisions with device pools (M74): the operator runs on the host
            # through persistent staging buffers; results must match the host-array run.
            function _coulomb_state(be)
                specs = [Proton(Float64), Alpha(Float64)]
                mk() = create_dense_grid_1d3v(be; Nx = 2, Nv = (3, 3, 3), x_bounds = (0.0, 1.0),
                    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), FT = Float64, FTF = Float64)
                grid, p1, _, m1 = mk()
                _, p2, _, m2 = mk()
                fl = [allocate_fields_1d(be, 2; FTF = Float64) for _ in specs]
                st = MultiSpeciesState1D(specs, [p1, p2], [m1, m2], [f.n for f in fl], [f.ux for f in fl],
                    [f.uy for f in fl], [f.uz for f in fl])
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
            VlasovDG.device_synchronize(backend_gpu)
            @test sgpu.pools[1].f isa CUDA.CuArray
            @test rel(sgpu.pools[1].f, scpu.pools[1].f) <= 1.0e-12
            @test rel(sgpu.pools[2].f, scpu.pools[2].f) <= 1.0e-12
    end
end

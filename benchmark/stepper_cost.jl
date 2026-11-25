# ==============================================================================
# Time to solution of SSP-RK3 vs low-storage SSP-RK2
#
#   julia --project=. benchmark/stepper_cost.jl
#
# The 1.27x "speedup" once published for :lowstorage_rk2 compared wall time per
# *step*.  RK2 takes two stages per step and RK3 three, so per step RK2 is
# naturally cheaper; what matters is the cost of reaching a given simulated time
# at each stepper's own stability limit.  This script measures:
#
#   1. c_max  the largest stable CFL number (bisection on `c_cfl` of
#             compute_vlasov_dt; stable = sum(f²) grows < 1 % in 1000 steps),
#             pure Vlasov, fixed fields, 1D3V periodic in x and v, P = 3, 4, 5;
#   2. t_step wall time per `step!` of the coupled hybrid step at P = 4
#             (median of 20, after 3 warm-up steps), 1D3V and 2D3V;
#   3. time to solution = t_step / dt_max, reported relative to RK3.
#
# Thread count and machine are printed with the results; record them with any
# published number.
# ==============================================================================

using LingXiaoBoltz
using KernelAbstractions
using Random
using Printf
using Statistics: median

const V3 = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))

function _cfl_sim(P)
    sim = Simulation(
        CPU(); dim = 1, Nx = 6, Nv = 2, x_bounds = (0.0, 1.0), v_bounds = V3,
        P = P, periodic_x = true, periodic_v = true
    )
    sim.pool.f .= 1 .+ 0.1 .* rand(Xoshiro(1), size(sim.pool.f)...)
    sim.fields.Ex .= 0.5
    sim.fields.By .= 0.3
    sim.fields.Bz .= -0.2
    return sim
end

function _stable(P, step!, c; nsteps = 1000)
    s = _cfl_sim(P)
    dt = compute_vlasov_dt(s.grid, s.fields, s.basis; c_cfl = c)
    e0 = sum(abs2, s.pool.f)
    for _ in 1:nsteps
        step!(s.pool, s.fields, s.basis, s.grid, s.mgr; dt = dt, use_limiter = false)
        isfinite(s.pool.f[1]) || return false
    end
    return sum(abs2, s.pool.f) < 1.01 * e0
end

"Largest stable `c_cfl` by bisection on [0.05, 8]."
function c_max(P, step!)
    lo, hi = 0.05, 8.0
    _stable(P, step!, lo) || return 0.0
    for _ in 1:12
        m = (lo + hi) / 2
        _stable(P, step!, m) ? (lo = m) : (hi = m)
    end
    return lo
end

function t_step(dim, stepper)
    sim = dim == 1 ?
        Simulation(CPU(); dim = 1, Nx = 8, Nv = 4, x_bounds = (0.0, 1.0), v_bounds = V3, stepper = stepper) :
        Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = 4, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            v_bounds = V3, stepper = stepper
        )
    sim.pool.f .= 0.1
    for _ in 1:3
        step!(sim; dt = 1.0e-4)
    end
    return median([@elapsed(step!(sim; dt = 1.0e-4)) for _ in 1:20])
end

println("Julia ", VERSION, ", threads = ", Threads.nthreads(), ", ", Sys.CPU_NAME, ", ", Sys.KERNEL)
println("\n1. Largest stable CFL (pure Vlasov, 1D3V)")
cmax = Dict{Tuple{Int, Symbol}, Float64}()
for P in (3, 4, 5)
    c3 = c_max(P, ssp_rk3_vlasov_step!)
    c2 = c_max(P, ssp_rk2_lowstorage_vlasov_step!)
    cmax[(P, :ssprk3)], cmax[(P, :lowstorage_rk2)] = c3, c2
    @printf("  P = %d   c_max RK3 = %.3f   RK2 = %.3f   ratio = %.3f\n", P, c3, c2, c2 / c3)
end

println("\n2./3. Coupled hybrid step at P = 4: wall time per step and time to solution")
for dim in (1, 2)
    t3, t2 = t_step(dim, :ssprk3), t_step(dim, :lowstorage_rk2)
    r = cmax[(4, :ssprk3)] / cmax[(4, :lowstorage_rk2)]          # dt_RK3 / dt_RK2
    @printf(
        "  %dD3V   ms/step RK3 = %.2f   RK2 = %.2f   per-step ratio RK2/RK3 = %.2f   time-to-solution ratio = %.2f\n",
        dim, 1.0e3 * t3, 1.0e3 * t2, t2 / t3, (t2 / t3) * r
    )
end

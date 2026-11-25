# ==============================================================================
# Native CPU kernels vs the KernelAbstractions CPU backend
#
#   julia --project=. benchmark/cpu_kernels.jl            # 1 thread
#   julia -t 8 --project=. benchmark/cpu_kernels.jl       # 8 threads
#
# Host arrays dispatch to the element-loop kernels in src/KernelsVlasovCPU.jl;
# `LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = true` (or LINGXIAODG_KA_CPU=1 at load)
# selects the KernelAbstractions kernels instead.  Reports, with random data, the
# fused stage update at P = 3, 4, 5 (bitwise check included), the moment reduction,
# and one coupled `step!` at P = 4, on a 4×4×(4,4,4) 2D3V grid, a 3³×(3,3,3) 3D3V
# grid and a 32×(4,4,4) 1D3V grid.
# ==============================================================================

using LingXiaoBoltz
using KernelAbstractions
using Random
using Printf
using Statistics: median

const K = LingXiaoBoltz.KernelsVlasovCPU
const V3 = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))

function sim2d(P)
    sim = Simulation(CPU(); dim = 2, Nx = 4, Ny = 4, Nv = 4, P = P, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = V3)
    rng = Xoshiro(1)
    sim.pool.f .= 1 .+ 0.1 .* rand(rng, size(sim.pool.f)...)
    sim.pool.f0 .= 1 .+ 0.1 .* rand(rng, size(sim.pool.f)...)
    for a in (sim.fields.Ex, sim.fields.Ey, sim.fields.Ez, sim.fields.Bx, sim.fields.By, sim.fields.Bz)
        a .= 0.4 .* (rand(rng, size(a)...) .- 0.5)
    end
    return sim
end

function timed(f; reps = 15)
    for _ in 1:3
        f()
    end
    return median([@elapsed(f()) for _ in 1:reps])
end

with_ka(f, force) = (
    K._FORCE_KA_CPU[] = force; try
        f()
    finally
        K._FORCE_KA_CPU[] = false
    end
)

println("Julia ", VERSION, ", threads = ", Threads.nthreads(), ", ", Sys.CPU_NAME, ", ", Sys.KERNEL)
println("\nFused 2D3V stage update, 4×4×(4,4,4) blocks")
for P in (3, 4, 5)
    s = sim2d(P)
    p, n = s.pool, size(s.pool.f, 6)
    out_ka, out_nat = similar(p.f), similar(p.f)
    run(dest) = vlasov_dg_stage_update_2d!(dest, p.f, p.f0, 0.75, 0.25, 0.0025, p, s.fields, s.basis, s.grid, n)
    t_ka = with_ka(() -> timed(() -> run(out_ka)), true)
    t_nat = with_ka(() -> timed(() -> run(out_nat)), false)
    @printf(
        "  P = %d   KA %7.2f ms   native %6.2f ms   %.1fx   bitwise = %s   (%.1f ns/DOF native)\n",
        P, 1.0e3t_ka, 1.0e3t_nat, t_ka / t_nat, out_ka == out_nat, 1.0e9t_nat / length(p.f)
    )
end

println("\nMoment reduction")
for P in (3, 4, 5)
    s = sim2d(P)
    m() = compute_moments_2d!(s.fields, s.pool, s.basis, s.grid, size(s.pool.f, 6))
    t_ka = with_ka(() -> timed(m), true)
    t_nat = with_ka(() -> timed(m), false)
    @printf("  P = %d   KA %6.2f ms   native %5.2f ms   %.1fx\n", P, 1.0e3t_ka, 1.0e3t_nat, t_ka / t_nat)
end

println("\nCoupled hybrid step!, P = 4")
for stepper in (:ssprk3, :lowstorage_rk2)
    s = Simulation(CPU(); dim = 2, Nx = 4, Ny = 4, Nv = 4, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = V3, stepper = stepper)
    s.pool.f .= 0.1
    st() = step!(s; dt = 1.0e-4)
    t_ka = with_ka(() -> timed(st), true)
    t_nat = with_ka(() -> timed(st), false)
    @printf("  %-15s KA %6.1f ms   native %5.1f ms   %.1fx\n", stepper, 1.0e3t_ka, 1.0e3t_nat, t_ka / t_nat)
end

function sim3d(P)
    sim = Simulation(
        CPU(); dim = 3, Nx = 3, Ny = 3, Nz = 3, Nv = 3, P = P,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = V3
    )
    rng = Xoshiro(1)
    sim.pool.f .= 1 .+ 0.1 .* rand(rng, size(sim.pool.f)...)
    sim.pool.f0 .= 1 .+ 0.1 .* rand(rng, size(sim.pool.f)...)
    for a in (sim.fields.Ex, sim.fields.Ey, sim.fields.Ez, sim.fields.Bx, sim.fields.By, sim.fields.Bz)
        a .= 0.4 .* (rand(rng, size(a)...) .- 0.5)
    end
    return sim
end

println("\nFused 3D3V stage update, 3³×(3,3,3) blocks")
for P in (3, 4, 5)
    s = sim3d(P)
    p, n = s.pool, size(s.pool.f, 7)
    out_ka, out_nat = similar(p.f), similar(p.f)
    run(dest) = vlasov_dg_stage_update_3d!(dest, p.f, p.f0, 0.75, 0.25, 0.0025, p, s.fields, s.basis, s.grid, n)
    t_ka = with_ka(() -> timed(() -> run(out_ka); reps = 7), true)
    t_nat = with_ka(() -> timed(() -> run(out_nat); reps = 7), false)
    @printf(
        "  P = %d   KA %7.1f ms   native %6.1f ms   %.1fx   bitwise = %s   (%.1f ns/DOF native)\n",
        P, 1.0e3t_ka, 1.0e3t_nat, t_ka / t_nat, out_ka == out_nat, 1.0e9t_nat / length(p.f)
    )
end

println("\n3D3V moment reduction")
for P in (3, 4, 5)
    s = sim3d(P)
    m() = compute_moments_3d!(s.fields, s.pool, s.basis, s.grid, size(s.pool.f, 7))
    t_ka = with_ka(() -> timed(m; reps = 7), true)
    t_nat = with_ka(() -> timed(m; reps = 7), false)
    @printf("  P = %d   KA %6.1f ms   native %5.1f ms   %.1fx\n", P, 1.0e3t_ka, 1.0e3t_nat, t_ka / t_nat)
end

println("\nCoupled 3D3V hybrid step!, P = 4, 3³×(3,3,3)")
for stepper in (:ssprk3, :lowstorage_rk2)
    s = Simulation(
        CPU(); dim = 3, Nx = 3, Ny = 3, Nz = 3, Nv = 3, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
        z_bounds = (0.0, 1.0), v_bounds = V3, stepper = stepper
    )
    s.pool.f .= 0.1
    st() = step!(s; dt = 1.0e-4)
    t_ka = with_ka(() -> timed(st; reps = 5), true)
    t_nat = with_ka(() -> timed(st; reps = 5), false)
    @printf("  %-15s KA %7.1f ms   native %6.1f ms   %.1fx\n", stepper, 1.0e3t_ka, 1.0e3t_nat, t_ka / t_nat)
end

function sim1d(P; stepper = :ssprk3)
    sim = Simulation(CPU(); dim = 1, Nx = 32, Nv = 4, P = P, x_bounds = (0.0, 1.0), v_bounds = V3, stepper = stepper)
    rng = Xoshiro(1)
    sim.pool.f .= 1 .+ 0.1 .* rand(rng, size(sim.pool.f)...)
    sim.pool.f0 .= 1 .+ 0.1 .* rand(rng, size(sim.pool.f)...)
    for a in (sim.fields.Ex, sim.fields.Ey, sim.fields.Ez, sim.fields.By, sim.fields.Bz)
        a .= 0.4 .* (rand(rng, size(a)...) .- 0.5)
    end
    return sim
end

println("\nFused 1D3V stage update, 32×(4,4,4) blocks")
for P in (3, 4, 5)
    s = sim1d(P)
    p, n = s.pool, size(s.pool.f, 5)
    out_ka, out_nat = similar(p.f), similar(p.f)
    run(dest) = vlasov_dg_stage_update!(dest, p.f, p.f0, 0.75, 0.25, 0.0025, p, s.fields, s.basis, s.grid, n)
    t_ka = with_ka(() -> timed(() -> run(out_ka)), true)
    t_nat = with_ka(() -> timed(() -> run(out_nat)), false)
    @printf(
        "  P = %d   KA %6.2f ms   native %5.2f ms   %.1fx   bitwise = %s   (%.1f ns/DOF native)\n",
        P, 1.0e3t_ka, 1.0e3t_nat, t_ka / t_nat, out_ka == out_nat, 1.0e9t_nat / length(p.f)
    )
end

println("\nCoupled 1D3V hybrid step!, P = 4, 32×(4,4,4)")
for stepper in (:ssprk3, :lowstorage_rk2)
    s = sim1d(4; stepper)
    s.pool.f .= 0.1
    st() = step!(s; dt = 1.0e-4)
    t_ka = with_ka(() -> timed(st), true)
    t_nat = with_ka(() -> timed(st), false)
    @printf("  %-15s KA %6.1f ms   native %5.1f ms   %.1fx\n", stepper, 1.0e3t_ka, 1.0e3t_nat, t_ka / t_nat)
end

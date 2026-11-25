# ==============================================================================
# CUDA device vs CPU agreement and timing
#
#   julia --project=test/gpu benchmark/gpu_kernels.jl
#
# Needs a functional CUDA device and an environment with CUDA.jl, which pins
# KernelAbstractions to 0.9 (test/gpu/Project.toml).  For every kernel that runs
# on the device — the fused stage update, the moment reduction and the positivity
# limiter, in 1D3V/2D3V/3D3V at P = 3, 4, 5 — it compares the device result with
# the CPU result on random data and reports the relative error; then it times the
# fused stage update on the device against the native CPU path (1 thread).
#
# Finally it times one coupled hybrid `step!` (P = 4) on the device against the native
# CPU path.  Domain boundaries (`bcs`), obstacles and the :cgl/:inertial closures are
# still host-only and raise an ArgumentError with device arrays.
# ==============================================================================
using CUDA
using KernelAbstractions
using LingXiaoBoltz
using Random
using Printf

println("Julia ", VERSION, ", KernelAbstractions ", pkgversion(KernelAbstractions), ", CUDA.jl ", pkgversion(CUDA), ", ", CUDA.name(CUDA.device()))
const V = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
relerr(a, b) = maximum(abs.(Array(a) .- Array(b))) / max(maximum(abs.(Array(b))), eps())
mk(backend, dim, P) = dim == 1 ? Simulation(backend; dim = 1, Nx = 4, Nv = (2, 3, 2), P = P, x_bounds = (0.0, 1.0), v_bounds = V, Bx = 0.7) :
    dim == 2 ? Simulation(backend; dim = 2, Nx = 3, Ny = 2, Nv = 2, P = P, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = V) :
    Simulation(backend; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = 2, P = P, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = V)
fieldnames_(dim) = dim == 1 ? (:Ex, :Ey, :Ez, :By, :Bz) : (:Ex, :Ey, :Ez, :Bx, :By, :Bz)
function pair(dim, P; seed = 1)
    c, g = mk(CPU(), dim, P), mk(CUDABackend(), dim, P)
    rng = Xoshiro(seed)
    c.pool.f .= 1 .+ 0.1 .* rand(rng, size(c.pool.f)...); c.pool.f0 .= 1 .+ 0.1 .* rand(rng, size(c.pool.f)...)
    for nm in fieldnames_(dim)
        a = getfield(c.fields, nm); a .= 0.4 .* (rand(rng, size(a)...) .- 0.5)
    end
    copyto!(g.pool.f, c.pool.f); copyto!(g.pool.f0, c.pool.f0)
    for nm in fieldnames_(dim)
        copyto!(getfield(g.fields, nm), getfield(c.fields, nm))
    end
    return c, g
end
nb(s) = size(s.pool.f, ndims(s.pool.f))
upd(dim) = dim == 1 ? vlasov_dg_stage_update! : dim == 2 ? vlasov_dg_stage_update_2d! : vlasov_dg_stage_update_3d!
mom(dim) = dim == 1 ? compute_moments! : dim == 2 ? compute_moments_2d! : compute_moments_3d!
lim(dim) = dim == 1 ? zhang_shu_limiter! : dim == 2 ? zhang_shu_limiter_2d! : zhang_shu_limiter_3d!
worst = 0.0
report(name, e) = (global worst = max(worst, e); @printf("  %-34s rel err %.2e  %s\n", name, e, e <= 1.0e-12 ? "ok" : "FAIL"))
for dim in (1, 2, 3), P in (3, 4, 5)
    println("$(dim)D3V, P = $P")
    c, g = pair(dim, P)
    dc, dg = similar(c.pool.f), similar(g.pool.f)
    upd(dim)(dc, c.pool.f, c.pool.f0, 0.75, 0.25, 0.0025, c.pool, c.fields, c.basis, c.grid, nb(c))
    upd(dim)(dg, g.pool.f, g.pool.f0, 0.75, 0.25, 0.0025, g.pool, g.fields, g.basis, g.grid, nb(g)); CUDA.synchronize()
    report("fused stage update", relerr(dg, dc))
    mom(dim)(c.fields, c.pool, c.basis, c.grid, nb(c)); mom(dim)(g.fields, g.pool, g.basis, g.grid, nb(g)); CUDA.synchronize()
    report("moments (n, ux)", max(relerr(g.fields.n, c.fields.n), relerr(g.fields.ux, c.fields.ux)))
    fc = copy(c.pool.f); fc .-= 0.95 .* (rand(Xoshiro(3), size(fc)...) .< 0.05); fg = CuArray(fc)
    lim(dim)(fc, c.basis, nb(c)); lim(dim)(fg, g.basis, nb(g)); CUDA.synchronize()
    report("limiter", relerr(fg, fc))
end
@printf("\nworst relative error over all checks: %.2e\n", worst)

# Timing: GPU vs native CPU (1 thread) fused stage update at P = 4.
println()
for (dim, sz) in ((2, (8, 8, 4)), (3, (4, 4, 4, 3)))
    c = dim == 2 ? Simulation(CPU(); dim = 2, Nx = sz[1], Ny = sz[2], Nv = sz[3], x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = V) :
        Simulation(CPU(); dim = 3, Nx = sz[1], Ny = sz[2], Nz = sz[3], Nv = sz[4], x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = V)
    g = dim == 2 ? Simulation(CUDABackend(); dim = 2, Nx = sz[1], Ny = sz[2], Nv = sz[3], x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = V) :
        Simulation(CUDABackend(); dim = 3, Nx = sz[1], Ny = sz[2], Nz = sz[3], Nv = sz[4], x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = V)
    c.pool.f .= 1.0; c.pool.f0 .= 1.0; copyto!(g.pool.f, c.pool.f); copyto!(g.pool.f0, c.pool.f0)
    dc, dg = similar(c.pool.f), similar(g.pool.f)
    runc() = upd(dim)(dc, c.pool.f, c.pool.f0, 0.75, 0.25, 0.0025, c.pool, c.fields, c.basis, c.grid, nb(c))
    rung() = (upd(dim)(dg, g.pool.f, g.pool.f0, 0.75, 0.25, 0.0025, g.pool, g.fields, g.basis, g.grid, nb(g)); CUDA.synchronize())
    for _ in 1:3
        runc(); rung()
    end
    tc = minimum([@elapsed(runc()) for _ in 1:5]); tg = minimum([@elapsed(rung()) for _ in 1:20])
    @printf(
        "%dD3V fused stage, %d blocks (%.1f M DOF): native CPU %.2f ms   RTX 5070 %.3f ms   %.0fx\n",
        dim, nb(c), length(c.pool.f) / 1.0e6, 1.0e3tc, 1.0e3tg, tc / tg
    )
end

# Coupled hybrid step!, P = 4: device vs native CPU (1 thread).
println()
using Statistics: median
for (dim, kw) in (
        (2, (; Nx = 8, Ny = 8, Nv = 4, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0))),
        (3, (; Nx = 4, Ny = 4, Nz = 4, Nv = 3, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0))),
    )
    for st in (:ssprk3, :lowstorage_rk2)
        c = Simulation(CPU(); dim, kw..., v_bounds = V, stepper = st)
        g = Simulation(CUDABackend(); dim, kw..., v_bounds = V, stepper = st)
        c.pool.f .= 0.1; g.pool.f .= 0.1
        sc() = step!(c; dt = 1.0e-4)
        sg() = (step!(g; dt = 1.0e-4); CUDA.synchronize())
        for _ in 1:3
            sc(); sg()
        end
        tc = median([@elapsed(sc()) for _ in 1:5]); tg = median([@elapsed(sg()) for _ in 1:15])
        @printf(
            "%dD3V coupled step! %-15s %.2f M DOF: native CPU %7.1f ms   RTX 5070 %6.2f ms   %.0fx\n",
            dim, st, length(c.pool.f) / 1.0e6, 1.0e3tc, 1.0e3tg, tc / tg
        )
    end
end

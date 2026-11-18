# LingXiaoDG.jl Demonstration: CGL (double-adiabatic) electron closure
#
# Physics: a static, non-uniform magnetic field B = (B0, B1 cos(2πx/L), 0) in 2D with
# uniform parallel/perpendicular electron pressures (P_par, P_perp). Because |B|
# varies with x, the tensor divergence produces the *mirror force*
#
#     b · (∇·P_e) = ∂_s P_par - (P_par - P_perp) b · ∇ln B
#
# and this example computes the relative error of the discrete operator against the
# analytic right-hand side. The error must shrink under refinement; the test suite
# gates it at 2 % (measured: 0.67 % at N = 16, 0.084 % at N = 32).
#
# Run:   julia --project examples/demo_electron_cgl.jl
# Smoke: LINGXIAODG_EXAMPLE_STEPS=2 julia --project examples/demo_electron_cgl.jl

using LingXiaoDG
using KernelAbstractions

include(joinpath(@__DIR__, "example_utils.jl"))

"""
    mirror_force_profile(N; P = 4, B0 = 1.0, B1 = 0.4, L = 1.0, Ppar = 1.0, Pperp = 0.5)

Evaluate the spatial profile of the discrete parallel CGL mirror force `b·(∇·P_e)` and
the exact analytic mirror force `- (P_par - P_perp) b·∇ln B` on an `N × 1` spatial grid,
along with the magnetic field magnitude `|B(x)|/B0` and relative L² error.
"""
function mirror_force_profile(N; P::Integer = 4, B0 = 1.0, B1 = 0.4, L = 1.0,
                              Ppar = 1.0, Pperp = 0.5)
    sim = Simulation(
        CPU();
        dim = 2, Nx = N, Ny = 1, Nv = (2, 2, 2),
        x_bounds = (0.0, L), y_bounds = (0.0, 1.0),
        electron_model = :cgl, P = P
    )
    fields, basis, grid = sim.fields, sim.basis, sim.grid
    FT = eltype(fields.Bx)
    P_nodes = length(basis.ξ)
    k = FT(2π / L)

    fill!(fields.Bx, FT(B0))
    fill!(fields.n, FT(1))
    fill!(fields.ux, zero(FT))
    fill!(fields.uy, zero(FT))
    fill!(fields.uz, zero(FT))
    fill!(fields.Pe_par, FT(Ppar))
    fill!(fields.Pe_perp, FT(Pperp))

    Ny = size(fields.Bx, 4)
    ξ = basis.ξ
    for iy in 1:Ny, ix in 1:N, ay in 1:P_nodes, ax in 1:P_nodes
        x = grid.xmin + grid.dx * (FT(ix - 1) + (ξ[ax] + 1) * FT(0.5))
        fields.By[ax, ay, ix, iy] = FT(B1) * cos(k * x)
        fields.Bz[ax, ay, ix, iy] = zero(FT)
    end

    Ppx = similar(fields.Bx)
    Ppy = similar(fields.Bx)
    Ppz = similar(fields.Bx)
    cgl_pressure_divergence_2d!(Ppx, Ppy, Ppz, fields, basis, grid.dx_inv, grid.dy_inv;
                                periodic = true, work = sim.work)

    xs = Float64[]
    Bmags = Float64[]
    nums = Float64[]
    refs = Float64[]
    num_sq = 0.0
    ref_sq = 0.0
    for iy in 1:Ny, ix in 1:N, ay in 1:P_nodes, ax in 1:P_nodes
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
        if iy == 1 && ay == 1
            push!(xs, Float64(x))
            push!(Bmags, Float64(Bmag / B0))
            push!(nums, Float64(num))
            push!(refs, Float64(ref))
        end
    end
    return (; x = xs, Bmag = Bmags, num = nums, ref = refs, rel_err = sqrt(num_sq / ref_sq))
end

"""
    mirror_force_relative_error(N; P = 4, B0 = 1.0, B1 = 0.4, L = 1.0, Ppar = 1.0, Pperp = 0.5)

Relative L² error of the discrete parallel force `b·(∇·P_e)` against the analytic
mirror force on an `N × 1` spatial grid.
"""
function mirror_force_relative_error(N; kwargs...)
    return mirror_force_profile(N; kwargs...).rel_err
end

function main()
    print_header("CGL electron closure: mirror force, refinement study")
    println("b·(∇·P_e) is compared with ∂_s P_par − (P_par − P_∥⊥) b·∇ln B")

    # In smoke mode a single resolution is enough to prove the code path works.
    resolutions = smoke_mode() ? (16,) : (16, 32, 64)
    errors = Float64[]
    println()
    println(rpad("N", 6), rpad("relative error", 18), "ratio to previous")
    for (i, N) in enumerate(resolutions)
        err = mirror_force_relative_error(N)
        push!(errors, err)
        ratio = i == 1 ? "—" : string(round(errors[i-1] / err; digits = 2), "×")
        println(rpad(N, 6), rpad(round(err; sigdigits = 3), 18), ratio)
    end

    if length(errors) > 1
        println()
        println("Error decreases under refinement, which is the property that matters:")
        println("a wrong tensor divergence would give an O(1) residual.")
        @assert errors[end] < errors[1] "mirror-force error did not decrease under refinement"
    end
    @assert errors[1] < 0.02 "mirror-force error exceeds the 2 % gate at the coarsest resolution"
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

using Test
using VlasovDG

# ==============================================================================
# Curvilinear degree criterion (Phase 12, Milestone 50)
#
# The GCL identity  D_xi (J a^xi) + D_eta (J a^eta) = 0  is a property of the
# *mapping*, not of the polynomial degree: a metric assembly that is correct must
# satisfy it to machine precision at every P.  A residual that grows with the degree
# (or an out-of-bounds access) means the assembly still carries literal-4 node counts.
#
# PINNED TO P = 4.  `verify_gcl_metric_invariants_2d/3d` are typed `basis::GLLBasis4`,
# so P != 4 is a MethodError today.  Extending this loop to (3, 4, 5) IS the
# acceptance criterion for the parametrisation — do not loosen the 1e-12 bound to
# make a degree pass, since a wrong node count gives an O(1) residual, not a
# slightly larger one.
#
# Note on the numbers: `compute_curvilinear_metric_2d(map, 4, 4, basis)` takes
# ELEMENT counts in x and y, not node counts.  Those stay literal at every degree.
# ==============================================================================

@testset "Curvilinear GCL invariants (P = $P)" for P in (4,)
    basis = gll_basis(Val(P), Float64)

    # Polar annulus — the analytic case named in the plan.
    map_polar = AnnularSectorMapping2D(
        r_min = 1.0,
        r_max = 4.0,
        theta_min = 0.0,
        theta_max = 0.5π
    )
    metric = compute_curvilinear_metric_2d(map_polar, 4, 4, basis)
    res_x, res_y = verify_gcl_metric_invariants_2d(metric, basis)
    @test max(res_x, res_y) <= 1.0e-12
end

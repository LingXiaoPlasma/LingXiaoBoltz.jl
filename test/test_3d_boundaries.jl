using Test
using KernelAbstractions
using StaticArrays
using LingXiaoBoltz

# ==============================================================================
# Six-face 3D domain boundaries and distribution-function ghosts
#
# Every face of a 3D3V domain accepts PeriodicBoundary / InflowBoundary /
# OutflowBoundary / ConductingWallBoundary.  The checks below pin down:
#   1. field pinning on all six faces (inflow, outflow, conducting wall);
#   2. the ghost planes `f_bc_{x,y,z}_{left,right}`: outflow trace, inflow
#      Maxwellian normalisation and incoming/outgoing split, specular reflection;
#   3. the fixed execution order outer ghosts -> obstacle mask;
#   4. end-to-end stepping with mixed six-face conditions.
# ==============================================================================

const BC_BASIS = gll_basis4(Float64)
const P3 = 4

function bc_grid(; Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), vmax = 4.0)
    return create_dense_grid_3d3v(
        CPU();
        Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
        x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        FT = Float64, FTF = Float64,
        periodic_x = false, periodic_y = false, periodic_z = false
    )
end

"""Velocity coordinates of node `(β, γ, δ)` inside block `b`."""
function node_velocity(grid, coords, b, β, γ, δ)
    ξ = BC_BASIS.ξ
    ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
    vx = grid.vmin[1] + grid.dv[1] * (Float64(ivx - 1) + (ξ[β] + 1) * 0.5)
    vy = grid.vmin[2] + grid.dv[2] * (Float64(ivy - 1) + (ξ[γ] + 1) * 0.5)
    vz = grid.vmin[3] + grid.dv[3] * (Float64(ivz - 1) + (ξ[δ] + 1) * 0.5)
    return vx, vy, vz
end

@testset "3D boundaries: field pinning on six faces" begin
    grid, pool, fields, mgr = bc_grid()
    bcs = DomainBoundaries3D(
        x_min = InflowBoundary(n0 = 1.5, u0 = (0.7, 0.1, -0.2), T0 = 0.4, B1_ext = (0.1, 0.2, 0.3)),
        x_max = OutflowBoundary(),
        y_min = InflowBoundary(n0 = 1.1, u0 = (0.1, 0.6, 0.0), T0 = 0.3, B1_ext = (0.4, -0.1, 0.2)),
        y_max = ConductingWallBoundary(),
        z_min = OutflowBoundary(),
        z_max = ConductingWallBoundary()
    )

    fields.Bx .= 5.0
    fields.By .= 6.0
    fields.Bz .= 7.0
    fields.Ex .= 1.0
    fields.Ey .= 2.0
    fields.Ez .= 3.0
    fields.psi .= 4.0

    apply_domain_boundaries_3d!(fields, pool, BC_BASIS, grid, bcs, mgr.n_active)

    # x_min inflow, probed on a node that belongs to no other face: B = B1_ext and the
    # tangential electric field is -u0 x B1 (the normal component is left untouched).
    b1 = (0.1, 0.2, 0.3)
    u0 = (0.7, 0.1, -0.2)
    @test fields.Bx[1, 2, 2, 1, 1, 1] ≈ b1[1]
    @test fields.By[1, 2, 2, 1, 1, 1] ≈ b1[2]
    @test fields.Bz[1, 2, 2, 1, 1, 1] ≈ b1[3]
    @test fields.Ey[1, 2, 2, 1, 1, 1] ≈ -(u0[3] * b1[1] - u0[1] * b1[3])
    @test fields.Ez[1, 2, 2, 1, 1, 1] ≈ -(u0[1] * b1[2] - u0[2] * b1[1])
    @test fields.Ex[1, 2, 2, 1, 1, 1] ≈ 1.0

    # x_max outflow: zero-gradient copy of the adjacent interior node.
    @test fields.Bx[P3, 2, 2, 2, 1, 1] ≈ 5.0
    @test fields.By[P3, 2, 2, 2, 1, 1] ≈ 6.0
    @test fields.psi[P3, 2, 2, 2, 1, 1] ≈ 4.0

    # y_min inflow, probed away from the x and z faces.
    b1y = (0.4, -0.1, 0.2)
    u0y = (0.1, 0.6, 0.0)
    @test fields.Bx[2, 1, 2, 1, 1, 1] ≈ b1y[1]
    @test fields.By[2, 1, 2, 1, 1, 1] ≈ b1y[2]
    @test fields.Bz[2, 1, 2, 1, 1, 1] ≈ b1y[3]
    @test fields.Ex[2, 1, 2, 1, 1, 1] ≈ -(u0y[2] * b1y[3] - u0y[3] * b1y[2])
    @test fields.Ez[2, 1, 2, 1, 1, 1] ≈ -(u0y[1] * b1y[2] - u0y[2] * b1y[1])

    # y_max conducting wall: normal B zeroed, tangential E zeroed, tangential B copied.
    @test fields.By[2, P3, 2, 1, 2, 1] == 0.0
    @test fields.Bx[2, P3, 2, 1, 2, 1] ≈ 5.0
    @test fields.Ex[2, P3, 2, 1, 2, 1] == 0.0
    @test fields.Ez[2, P3, 2, 1, 2, 1] == 0.0

    # z_max conducting wall.
    @test fields.Bz[2, 2, P3, 1, 1, 2] == 0.0
    @test fields.Ex[2, 2, P3, 1, 1, 2] == 0.0
    @test fields.Ey[2, 2, P3, 1, 1, 2] == 0.0

    # z_min outflow keeps the tangential components of the adjacent interior node.
    @test fields.Bz[2, 2, 1, 1, 1, 1] ≈ 7.0
end

@testset "3D boundaries: outflow ghost planes" begin
    grid, pool, fields, mgr = bc_grid(Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2))
    coords = Array(pool.block_coords)

    bcs = DomainBoundaries3D(
        x_min = OutflowBoundary(), x_max = OutflowBoundary(),
        y_min = OutflowBoundary(), y_max = OutflowBoundary(),
        z_min = OutflowBoundary(), z_max = OutflowBoundary()
    )
    for b in 1:mgr.n_active, az in 1:P3, ay in 1:P3, ax in 1:P3
        for δ in 1:P3, γ in 1:P3, β in 1:P3
            vx, vy, vz = node_velocity(grid, coords, b, β, γ, δ)
            pool.f[β, γ, δ, ax, ay, az, b] = exp(-(vx^2 + vy^2 + vz^2)) + 0.1
        end
    end

    apply_domain_boundaries_3d!(fields, pool, BC_BASIS, grid, bcs, mgr.n_active)

    checked = 0
    xr_ok = true
    yr_ok = true
    zr_ok = true
    for b in 1:mgr.n_active
        ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
        if ix == 2
            slot_xr = -Int(pool.neighbors[1, b])
            xr_ok &= @view(pool.f_bc_x_right[:, :, :, :, :, slot_xr]) == @view(pool.f[:, :, :, P3, :, :, b])
            checked += 1
        end
        if iy == 2
            slot_yr = -Int(pool.neighbors[3, b])
            yr_ok &= @view(pool.f_bc_y_right[:, :, :, :, :, slot_yr]) == @view(pool.f[:, :, :, :, P3, :, b])
        end
        if iz == 2
            slot_zr = -Int(pool.neighbors[5, b])
            zr_ok &= @view(pool.f_bc_z_right[:, :, :, :, :, slot_zr]) == @view(pool.f[:, :, :, :, :, P3, b])
        end
    end
    @test checked > 0
    @test xr_ok && yr_ok && zr_ok

    # Periodic faces leave their ghost buffers untouched.
    fill!(pool.f_bc_x_left, -1.0)
    bcs_per = DomainBoundaries3D(
        x_min = PeriodicBoundary(), x_max = OutflowBoundary(),
        y_min = PeriodicBoundary(), y_max = PeriodicBoundary(),
        z_min = PeriodicBoundary(), z_max = PeriodicBoundary()
    )
    apply_domain_boundaries_3d!(fields, pool, BC_BASIS, grid, bcs_per, mgr.n_active)
    @test all(pool.f_bc_x_left .== -1.0)
end

@testset "3D boundaries: inflow ghost plane" begin
    grid, pool, fields, mgr = bc_grid(Nx = 1, Ny = 1, Nz = 1, Nv = (3, 3, 3), vmax = 5.0)
    coords = Array(pool.block_coords)

    n0 = 1.4
    u0 = (0.0, -0.2, 0.1)   # no drift through the x face, so the split is exactly half
    T0 = 0.35
    bcs = DomainBoundaries3D(
        x_min = InflowBoundary(n0 = n0, u0 = u0, T0 = T0, B1_ext = (0.0, 0.0, 0.1))
    )
    apply_domain_boundaries_3d!(fields, pool, BC_BASIS, grid, bcs, mgr.n_active)

    w = BC_BASIS.w
    vol = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8
    # The ghost state is spatially uniform, so one transverse node plane carries the full
    # velocity-space integral.
    total = 0.0
    ratio_ref = nothing
    max_rel_err = 0.0
    zero_ok = true
    for b in 1:mgr.n_active
        for δ in 1:P3, γ in 1:P3, β in 1:P3
            vx, vy, vz = node_velocity(grid, coords, b, β, γ, δ)
            g = pool.f_bc_x_left[β, γ, δ, 1, 1, b]
            if vx > 0.0
                d2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                maxwell = exp(-d2 / (2 * T0))
                # The quadrature normalisation is one single constant over all nodes.
                if ratio_ref === nothing
                    ratio_ref = g / maxwell
                else
                    max_rel_err = max(max_rel_err, abs(g / maxwell - ratio_ref) / abs(ratio_ref))
                end
                total += w[β] * w[γ] * w[δ] * g
            else
                zero_ok &= (g == 0.0)
            end
        end
    end
    @test ratio_ref !== nothing
    @test max_rel_err < 1.0e-12
    @test zero_ok
    # The 1D/2D convention normalises the *full* Maxwellian to n0 and then injects only
    # its incoming half, so the mass carried by the ghost state is n0 / 2 for a stationary
    # normal drift.  3D keeps that convention (see `_inflow_norm`).
    @test total * vol ≈ 0.5 * n0 rtol = 1.0e-12
    @test all(isfinite, pool.f_bc_x_left)

    # The high-side inflow face selects the opposite half of velocity space.
    grid2, pool2, fields2, mgr2 = bc_grid(Nx = 1, Ny = 1, Nz = 1, Nv = (3, 3, 3))
    coords2 = Array(pool2.block_coords)
    bcs2 = DomainBoundaries3D(
        y_max = InflowBoundary(n0 = 0.8, u0 = (0.0, -0.5, 0.0), T0 = 0.3)
    )
    apply_domain_boundaries_3d!(fields2, pool2, BC_BASIS, grid2, bcs2, mgr2.n_active)
    inflow2_ok = true
    for b in 1:mgr2.n_active
        for δ in 1:P3, γ in 1:P3, β in 1:P3
            vy = node_velocity(grid2, coords2, b, β, γ, δ)[2]
            plane = @view pool2.f_bc_y_right[β, γ, δ, :, :, b]
            inflow2_ok &= vy < 0.0 ? all(>(0.0), plane) : all(==(0.0), plane)
        end
    end
    @test inflow2_ok
end

@testset "3D boundaries: conducting-wall specular ghost" begin
    grid, pool, fields, mgr = bc_grid(Nx = 2, Ny = 1, Nz = 1, Nv = (4, 2, 2), vmax = 4.0)
    coords = Array(pool.block_coords)

    # A quadratic in vx is reproduced exactly by the 4-node GLL interpolation used for the
    # mirror lookup, so the ghost state can be compared against the analytic reflection.
    poly(vx, vy, vz) = 1.5 + 0.4 * vx + 0.25 * vx^2 + 0.1 * vy^2 + 0.05 * vz^2
    for b in 1:mgr.n_active, az in 1:P3, ay in 1:P3, ax in 1:P3
        for δ in 1:P3, γ in 1:P3, β in 1:P3
            vx, vy, vz = node_velocity(grid, coords, b, β, γ, δ)
            pool.f[β, γ, δ, ax, ay, az, b] = poly(vx, vy, vz)
        end
    end

    bcs = DomainBoundaries3D(x_min = ConductingWallBoundary(), x_max = ConductingWallBoundary())
    apply_domain_boundaries_3d!(fields, pool, BC_BASIS, grid, bcs, mgr.n_active)

    max_mirror_err = 0.0
    outflow_eq_ok = true
    for b in 1:mgr.n_active
        ix = coords[1, b]
        for az in 1:P3, ay in 1:P3, δ in 1:P3, γ in 1:P3, β in 1:P3
            vx, vy, vz = node_velocity(grid, coords, b, β, γ, δ)
            if ix == 2 && vx < 0.0
                slot_xr = -Int(pool.neighbors[1, b])
                max_mirror_err = max(max_mirror_err, abs(pool.f_bc_x_right[β, γ, δ, ay, az, slot_xr] - poly(-vx, vy, vz)))
            elseif ix == 2
                slot_xr = -Int(pool.neighbors[1, b])
                outflow_eq_ok &= (pool.f_bc_x_right[β, γ, δ, ay, az, slot_xr] == pool.f[β, γ, δ, P3, ay, az, b])
            end
            if ix == 1 && vx > 0.0
                slot_xl = -Int(pool.neighbors[2, b])
                max_mirror_err = max(max_mirror_err, abs(pool.f_bc_x_left[β, γ, δ, ay, az, slot_xl] - poly(-vx, vy, vz)))
            elseif ix == 1
                slot_xl = -Int(pool.neighbors[2, b])
                outflow_eq_ok &= (pool.f_bc_x_left[β, γ, δ, ay, az, slot_xl] == pool.f[β, γ, δ, 1, ay, az, b])
            end
        end
    end
    @test max_mirror_err < 1.0e-10
    @test outflow_eq_ok
    @test all(pool.f_bc_x_left .>= 0.0)
    @test all(pool.f_bc_x_right .>= 0.0)

    # The y and z walls reflect their own normal velocity component.
    grid3, pool3, fields3, mgr3 = bc_grid(Nx = 1, Ny = 2, Nz = 2, Nv = (2, 4, 4))
    coords3 = Array(pool3.block_coords)
    f3(vx, vy, vz) = 1.5 + 0.4 * vy + 0.25 * vy^2 + 0.1 * vz^2 + 0.05 * vx^2 + 0.15 * vz * vx
    for b in 1:mgr3.n_active, az in 1:P3, ay in 1:P3, ax in 1:P3
        for δ in 1:P3, γ in 1:P3, β in 1:P3
            vx, vy, vz = node_velocity(grid3, coords3, b, β, γ, δ)
            pool3.f[β, γ, δ, ax, ay, az, b] = f3(vx, vy, vz)
        end
    end
    bcs3 = DomainBoundaries3D(y_min = ConductingWallBoundary(), z_max = ConductingWallBoundary())
    apply_domain_boundaries_3d!(fields3, pool3, BC_BASIS, grid3, bcs3, mgr3.n_active)
    max_yz_err = 0.0
    for b in 1:mgr3.n_active
        iy, iz = coords3[2, b], coords3[3, b]
        for az in 1:P3, ax in 1:P3, ay in 1:P3, δ in 1:P3, γ in 1:P3, β in 1:P3
            vx, vy, vz = node_velocity(grid3, coords3, b, β, γ, δ)
            if iy == 1 && vy > 0.0
                slot_yl = -Int(pool3.neighbors[4, b])
                max_yz_err = max(max_yz_err, abs(pool3.f_bc_y_left[β, γ, δ, ax, az, slot_yl] - f3(vx, -vy, vz)))
            end
            if iz == 2 && vz < 0.0
                slot_zr = -Int(pool3.neighbors[5, b])
                max_yz_err = max(max_yz_err, abs(pool3.f_bc_z_right[β, γ, δ, ax, ay, slot_zr] - f3(vx, vy, -vz)))
            end
        end
    end
    @test max_yz_err < 1.0e-10
end

@testset "3D boundaries: order outer ghosts then obstacle mask" begin
    grid, pool, fields, mgr = bc_grid(Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2))
    radius = 1.5
    obs = SphericalObstacle(center = (1.0, 1.0, 1.0), radius = radius, particle_bc = :absorbing)
    bcs = DomainBoundaries3D(x_min = InflowBoundary(n0 = 1.0, u0 = (0.5, 0.0, 0.0), T0 = 0.3))

    pool.f .= 0.7
    apply_domain_boundaries_3d!(fields, pool, BC_BASIS, grid, bcs, mgr.n_active)
    apply_obstacle_particles_3d!(pool, obs, grid, BC_BASIS, mgr.n_active)

    coords = Array(pool.block_coords)
    ξ = BC_BASIS.ξ
    masked = 0
    masked_zero_ok = true
    for b in 1:mgr.n_active, az in 1:P3, ay in 1:P3, ax in 1:P3
        x = grid.xmin + (coords[1, b] - 1) * grid.dx + 0.5 * (ξ[ax] + 1) * grid.dx
        y = grid.ymin + (coords[2, b] - 1) * grid.dy + 0.5 * (ξ[ay] + 1) * grid.dy
        z = grid.zmin + (coords[3, b] - 1) * grid.dz + 0.5 * (ξ[az] + 1) * grid.dz
        if (x - 1)^2 + (y - 1)^2 + (z - 1)^2 < radius^2
            masked_zero_ok &= all(iszero, @view(pool.f[:, :, :, ax, ay, az, b]))
            masked += 1
        end
    end
    @test masked > 0
    @test masked_zero_ok
    # The mask runs after the outer ghosts, so a pinned field face survives.
    @test fields.Bx[1, 1, 1, 1, 1, 1] == 0.0
end

@testset "3D boundaries: stepper integration with mixed faces" begin
    sim = Simulation(
        CPU();
        dim = 3,
        Nx = 3, Ny = 2, Nz = 2, Nv = (2, 2, 2),
        x_bounds = (0.0, 3.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
        v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
        periodic_x = false, periodic_y = false, periodic_z = false
    )
    grid, pool, fields, mgr = sim.grid, sim.pool, sim.fields, sim.mgr

    bcs = DomainBoundaries3D(
        x_min = InflowBoundary(n0 = 1.0, u0 = (0.8, 0.0, 0.0), T0 = 0.25, B1_ext = (0.0, 0.0, 0.1)),
        x_max = OutflowBoundary(),
        y_min = OutflowBoundary(),
        y_max = ConductingWallBoundary(),
        z_min = OutflowBoundary(),
        z_max = ConductingWallBoundary()
    )

    pool.f .= 0.05
    mass0 = sum(pool.f)
    for _ in 1:3
        dt = step!(sim; dt = 0.002, bcs = bcs)
        @test dt > 0.0
    end
    @test sim.step == 3
    @test all(isfinite, pool.f)
    @test all(pool.f .>= -1.0e-12)
    @test 0.5 * mass0 < sum(pool.f) < 3.0 * mass0

    # The ghosts are refreshed on every step: outflow faces carry the interior trace.
    coords = Array(pool.block_coords)
    xr_count = 0
    xr_ok = true
    yl_count = 0
    yl_ok = true
    for b in 1:mgr.n_active
        if coords[1, b] == 3
            slot_xr = -Int(pool.neighbors[1, b])
            xr_count += 1
            xr_ok &= maximum(abs, @view(pool.f_bc_x_right[:, :, :, :, :, slot_xr])) > 0.0
        end
        if coords[2, b] == 1
            slot_yl = -Int(pool.neighbors[4, b])
            yl_count += 1
            yl_ok &= maximum(abs, @view(pool.f_bc_y_left[:, :, :, :, :, slot_yl])) > 0.0
        end
    end
    @test xr_count > 0 && xr_ok
    @test yl_count > 0 && yl_ok
end

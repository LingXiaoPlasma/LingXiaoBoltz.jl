using Test
using KernelAbstractions
using LingXiaoBoltz

@inline _pv_x(vx) = 1.0 + 0.3 * sin(vx + 0.2)
@inline _dpv_x(vx) = 0.3 * cos(vx + 0.2)
@inline _pv_y(vy) = 1.0 + 0.25 * cos(vy - 0.3)
@inline _dpv_y(vy) = -0.25 * sin(vy - 0.3)
@inline _pv_z(vz) = 1.0 + 0.2 * sin(vz + 0.4)
@inline _dpv_z(vz) = 0.2 * cos(vz + 0.4)
@inline _aniso_v_trig(vx, vy, vz) = _pv_x(vx) * _pv_y(vy) * _pv_z(vz)

@inline function _vlasov_exact_rhs_factor(vx, vy, vz, dg_dx, dg_dy, dg_dz, g, qm, ex, ey, ez, bx, by, bz)
    ax = qm * (ex + vy * bz - vz * by)
    ay = qm * (ey + vz * bx - vx * bz)
    az = qm * (ez + vx * by - vy * bx)
    px, py, pz = _pv_x(vx), _pv_y(vy), _pv_z(vz)
    M = px * py * pz
    v_dot_grad_g = vx * dg_dx + vy * dg_dy + vz * dg_dz
    a_dot_gradv_M = ax * _dpv_x(vx) * py * pz + ay * px * _dpv_y(vy) * pz + az * px * py * _dpv_z(vz)
    return -v_dot_grad_g * M - g * a_dot_gradv_M
end

function _manufactured_1d3v_err(backend, Nx::Int, nv::Int)
    basis = gll_basis4(Float64)
    vb = ((-π, π), (-π, π), (-π, π))
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = Nx, Nv = (nv, nv, nv),
        x_bounds = (0.0, 2π), v_bounds = vb,
        FT = Float64, FTF = Float64, Bx = 0.7,
        periodic_x = true, periodic_v = true
    )
    coords = Array(pool.block_coords)
    ξ = basis.ξ
    w = basis.w
    rhs_exact = similar(pool.f)
    dx = grid.dx
    wv = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8

    for ix in 1:Nx, α in 1:4
        x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[α] + 1) * dx
        fields.Ex[α, ix] = 0.25 * cos(x + 0.2)
        fields.Ey[α, ix] = -0.2 * sin(x - 0.1)
        fields.Ez[α, ix] = 0.18 * cos(x - 0.5)
        fields.By[α, ix] = 0.3 * sin(x + 0.3)
        fields.Bz[α, ix] = -0.35 * cos(x + 0.1)
    end

    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[α] + 1) * dx
            g = 1.0 + 0.3 * sin(x + 0.4)
            dg_dx = 0.3 * cos(x + 0.4)
            ex = fields.Ex[α, ix]; ey = fields.Ey[α, ix]; ez = fields.Ez[α, ix]
            by = fields.By[α, ix]; bz = fields.Bz[α, ix]; bx = grid.Bx
            for δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                pool.f[β, γ, δ, α, b] = g * _aniso_v_trig(vx, vy, vz)
                rhs_exact[β, γ, δ, α, b] = _vlasov_exact_rhs_factor(
                    vx, vy, vz, dg_dx, 0.0, 0.0, g, grid.qm, ex, ey, ez, bx, by, bz
                )
            end
        end
    end

    vlasov_dg_rhs!(pool, fields, basis, grid, mgr.n_active)
    KernelAbstractions.synchronize(backend)

    num2, den2 = 0.0, 0.0
    for b in 1:mgr.n_active, α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
        wt = w[β] * w[γ] * w[δ] * wv * w[α] * (0.5 * dx)
        num2 += wt * (pool.rhs[β, γ, δ, α, b] - rhs_exact[β, γ, δ, α, b])^2
        den2 += wt * rhs_exact[β, γ, δ, α, b]^2
    end

    f_base = 0.5 .* pool.f .+ 0.1
    dest = similar(pool.f)
    c_base, c_src, c_dt = 0.3, 0.7, 1.0e-3
    vlasov_dg_stage_update!(
        dest, pool.f, f_base, c_base, c_src, c_dt,
        pool, fields, basis, grid, mgr.n_active
    )
    rhs_from_stage = (dest .- (c_base .* f_base .+ c_src .* pool.f)) ./ c_dt
    stage_diff = maximum(abs, rhs_from_stage .- pool.rhs)
    return sqrt(num2 / den2), stage_diff
end

function _fill_manufactured_2d!(
        f, rhs_exact, Ex, Ey, Ez, Bx, By, Bz, coords, ξ,
        xmin, ymin, dx, dy, vmin, dv, qm, n_active, Nxy
    )
    @inbounds for iy in 1:Nxy, ix in 1:Nxy, ay in 1:4, ax in 1:4
        x = xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1) * dx
        y = ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1) * dy
        Ex[ax, ay, ix, iy] = 0.22 * cos(x + 0.3 * y)
        Ey[ax, ay, ix, iy] = -0.18 * sin(x - y + 0.2)
        Ez[ax, ay, ix, iy] = 0.25 * cos(y - 0.4)
        Bx[ax, ay, ix, iy] = 0.55 + 0.15 * sin(y + 0.2)
        By[ax, ay, ix, iy] = -0.35 * cos(x - 0.3)
        Bz[ax, ay, ix, iy] = 0.4 * sin(x + y - 0.1)
    end
    @inbounds for b in 1:n_active
        ix, iy = coords[1, b], coords[2, b]
        ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
        for ay in 1:4, ax in 1:4
            x = xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1) * dx
            y = ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1) * dy
            g = 1.0 + 0.25 * sin(x + 0.3) * cos(y - 0.4) + 0.15 * cos(x + y - 0.2)
            dg_dx = 0.25 * cos(x + 0.3) * cos(y - 0.4) - 0.15 * sin(x + y - 0.2)
            dg_dy = -0.25 * sin(x + 0.3) * sin(y - 0.4) - 0.15 * sin(x + y - 0.2)
            ex = Ex[ax, ay, ix, iy]; ey = Ey[ax, ay, ix, iy]; ez = Ez[ax, ay, ix, iy]
            bx = Bx[ax, ay, ix, iy]; by = By[ax, ay, ix, iy]; bz = Bz[ax, ay, ix, iy]
            for δ in 1:4, γ in 1:4, β in 1:4
                vx = vmin[1] + dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                vy = vmin[2] + dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                vz = vmin[3] + dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                f[β, γ, δ, ax, ay, b] = g * _aniso_v_trig(vx, vy, vz)
                rhs_exact[β, γ, δ, ax, ay, b] = _vlasov_exact_rhs_factor(
                    vx, vy, vz, dg_dx, dg_dy, 0.0, g, qm, ex, ey, ez, bx, by, bz
                )
            end
        end
    end
    return nothing
end

function _quad_err_2d(rhs, rhs_exact, w, wv, dx, dy, n_active)
    num2, den2 = 0.0, 0.0
    xy_scale = 0.25 * dx * dy * wv
    @inbounds for b in 1:n_active, ay in 1:4, ax in 1:4
        wxy = w[ax] * w[ay] * xy_scale
        for δ in 1:4, γ in 1:4, β in 1:4
            wt = w[β] * w[γ] * w[δ] * wxy
            re = rhs_exact[β, γ, δ, ax, ay, b]
            num2 += wt * (rhs[β, γ, δ, ax, ay, b] - re)^2
            den2 += wt * re^2
        end
    end
    return sqrt(num2 / den2)
end

function _manufactured_2d3v_err(backend, Nxy::Int, nv::Int)
    basis = gll_basis4(Float64)
    vb = ((-π, π), (-π, π), (-π, π))
    grid, pool, fields, mgr = create_dense_grid_2d3v(
        backend;
        Nx = Nxy, Ny = Nxy, Nv = (nv, nv, nv),
        x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = vb,
        FT = Float64, FTF = Float64,
        periodic_x = true, periodic_y = true, periodic_v = true
    )
    coords = Array(pool.block_coords)
    ξ = basis.ξ
    w = basis.w
    rhs_exact = similar(pool.f)
    dx, dy = grid.dx, grid.dy
    wv = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8

    _fill_manufactured_2d!(
        pool.f, rhs_exact,
        fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz,
        coords, ξ, grid.xmin, grid.ymin, dx, dy, grid.vmin, grid.dv, grid.qm, mgr.n_active, Nxy
    )

    vlasov_dg_rhs_2d!(pool, fields, basis, grid, mgr.n_active)
    KernelAbstractions.synchronize(backend)

    err = _quad_err_2d(pool.rhs, rhs_exact, w, wv, dx, dy, mgr.n_active)

    f_base = 0.4 .* pool.f .+ 0.05
    dest = similar(pool.f)
    c_base, c_src, c_dt = 0.25, 0.75, 1.0e-3
    vlasov_dg_stage_update_2d!(
        dest, pool.f, f_base, c_base, c_src, c_dt,
        pool, fields, basis, grid, mgr.n_active
    )
    rhs_from_stage = (dest .- (c_base .* f_base .+ c_src .* pool.f)) ./ c_dt
    stage_diff = maximum(abs, rhs_from_stage .- pool.rhs)
    return err, stage_diff
end

function _fill_manufactured_3d!(
        f, Ex, Ey, Ez, Bx, By, Bz, coords, ξ,
        xmin, ymin, zmin, dx, dy, dz, vmin, dv, n_active, N
    )
    @inbounds for iz in 1:N, iy in 1:N, ix in 1:N, az in 1:4, ay in 1:4, ax in 1:4
        x = xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1) * dx
        y = ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1) * dy
        z = zmin + (iz - 1) * dz + 0.5 * (ξ[az] + 1) * dz
        Ex[ax, ay, az, ix, iy, iz] = 0.25 * cos(x + 0.2)
        Ey[ax, ay, az, ix, iy, iz] = -0.2 * sin(y - 0.3)
        Ez[ax, ay, az, ix, iy, iz] = 0.22 * cos(z + 0.4)
        Bx[ax, ay, az, ix, iy, iz] = 0.5 + 0.15 * sin(y + z)
        By[ax, ay, az, ix, iy, iz] = -0.35 * cos(x - z)
        Bz[ax, ay, az, ix, iy, iz] = 0.4 * sin(x - y + 0.1)
    end
    @inbounds for b in 1:n_active
        ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        for az in 1:4, ay in 1:4, ax in 1:4
            x = xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1) * dx
            y = ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1) * dy
            z = zmin + (iz - 1) * dz + 0.5 * (ξ[az] + 1) * dz
            g = 1.0 + 0.2 * sin(x + 0.2) + 0.25 * cos(y - 0.3) + 0.18 * sin(z + 0.5)
            for δ in 1:4, γ in 1:4, β in 1:4
                vx = vmin[1] + dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                vy = vmin[2] + dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                vz = vmin[3] + dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                f[β, γ, δ, ax, ay, az, b] = g * _aniso_v_trig(vx, vy, vz)
            end
        end
    end
    return nothing
end

function _quad_err_3d(
        rhs, Ex, Ey, Ez, Bx, By, Bz, coords, ξ, w,
        wv, xmin, ymin, zmin, dx, dy, dz, vmin, dv, qm, n_active
    )
    num2, den2 = 0.0, 0.0
    xyz_scale = 0.125 * dx * dy * dz * wv
    @inbounds for b in 1:n_active
        ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        for az in 1:4, ay in 1:4, ax in 1:4
            x = xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1) * dx
            y = ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1) * dy
            z = zmin + (iz - 1) * dz + 0.5 * (ξ[az] + 1) * dz
            g = 1.0 + 0.2 * sin(x + 0.2) + 0.25 * cos(y - 0.3) + 0.18 * sin(z + 0.5)
            dg_dx = 0.2 * cos(x + 0.2)
            dg_dy = -0.25 * sin(y - 0.3)
            dg_dz = 0.18 * cos(z + 0.5)
            ex = Ex[ax, ay, az, ix, iy, iz]
            ey = Ey[ax, ay, az, ix, iy, iz]
            ez = Ez[ax, ay, az, ix, iy, iz]
            bx = Bx[ax, ay, az, ix, iy, iz]
            by = By[ax, ay, az, ix, iy, iz]
            bz = Bz[ax, ay, az, ix, iy, iz]
            w_xyz = w[ax] * w[ay] * w[az] * xyz_scale
            for δ in 1:4, γ in 1:4, β in 1:4
                vx = vmin[1] + dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                vy = vmin[2] + dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                vz = vmin[3] + dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                exact = _vlasov_exact_rhs_factor(
                    vx, vy, vz, dg_dx, dg_dy, dg_dz, g, qm, ex, ey, ez, bx, by, bz
                )
                wt = w[β] * w[γ] * w[δ] * w_xyz
                num2 += wt * (rhs[β, γ, δ, ax, ay, az, b] - exact)^2
                den2 += wt * exact^2
            end
        end
    end
    return sqrt(num2 / den2)
end

function _manufactured_3d3v_err(backend, N::Int, nv::Int)
    basis = gll_basis4(Float64)
    vb = ((-π, π), (-π, π), (-π, π))
    grid, pool, fields, mgr = create_dense_grid_3d3v(
        backend;
        Nx = N, Ny = N, Nz = N, Nv = (nv, nv, nv),
        x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
        v_bounds = vb, FT = Float64, FTF = Float64,
        periodic_x = true, periodic_y = true, periodic_z = true, periodic_v = true
    )
    coords = Array(pool.block_coords)
    ξ = basis.ξ
    w = basis.w
    dx, dy, dz = grid.dx, grid.dy, grid.dz
    wv = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8

    _fill_manufactured_3d!(
        pool.f,
        fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz,
        coords, ξ, grid.xmin, grid.ymin, grid.zmin, dx, dy, dz,
        grid.vmin, grid.dv, mgr.n_active, N
    )

    vlasov_dg_rhs_3d!(pool, fields, basis, grid, mgr.n_active)
    KernelAbstractions.synchronize(backend)

    err = _quad_err_3d(
        pool.rhs, fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz,
        coords, ξ, w, wv, grid.xmin, grid.ymin, grid.zmin, dx, dy, dz,
        grid.vmin, grid.dv, grid.qm, mgr.n_active
    )

    f_base = 0.6 .* pool.f .+ 0.05
    dest = similar(pool.f)
    c_base, c_src, c_dt = 0.35, 0.65, 1.0e-3
    vlasov_dg_stage_update_3d!(
        dest, pool.f, f_base, c_base, c_src, c_dt,
        pool, fields, basis, grid, mgr.n_active
    )
    rhs_from_stage = (dest .- (c_base .* f_base .+ c_src .* pool.f)) ./ c_dt
    stage_diff = maximum(abs, rhs_from_stage .- pool.rhs)
    return err, stage_diff
end

@testset "Nodal GLL DG Vlasov RHS & Free-Stream" begin
    backend = CPU()

    @testset "Constant f Free-Stream Cancellation (1D / 2D / 3D)" begin
        for FT in (Float64, Float32)
            grid, pool, fields, mgr = create_dense_grid_1d3v(
                backend;
                Nx = 4, Nv = (2, 2, 2),
                x_bounds = (0.0, 4.0),
                v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
                FT = FT, FTF = FT, Bx = 1.5,
                periodic_x = true, periodic_v = true
            )
            basis = gll_basis4(FT)
            pool.f .= FT(2.5)
            dx = grid.dx
            for ix in 1:4, α in 1:4
                x = grid.xmin + (ix - 1) * dx + FT(0.5) * (basis.ξ[α] + one(FT)) * dx
                th = FT(2π) * x / FT(4.0)
                fields.Ex[α, ix] = FT(0.3) * cos(th)
                fields.Ey[α, ix] = FT(-0.7) * sin(th)
                fields.Ez[α, ix] = FT(0.4) * cos(2 * th)
                fields.By[α, ix] = FT(0.8) * sin(th)
                fields.Bz[α, ix] = FT(-1.2) * cos(th)
            end
            vlasov_dg_rhs!(pool, fields, basis, grid, mgr.n_active)
            KernelAbstractions.synchronize(backend)
            tol = FT == Float64 ? 5.0e-14 : 1.0e-5
            @test maximum(abs, pool.rhs) < tol
        end

        grid2, pool2, fields2, mgr2 = create_dense_grid_2d3v(
            backend;
            Nx = 3, Ny = 3, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            periodic_x = true, periodic_y = true, periodic_v = true
        )
        basis4 = gll_basis4(Float64)
        pool2.f .= 2.5
        for iy in 1:3, ix in 1:3, ay in 1:4, ax in 1:4
            x = grid2.xmin + (ix - 1) * grid2.dx + 0.5 * (basis4.ξ[ax] + 1) * grid2.dx
            y = grid2.ymin + (iy - 1) * grid2.dy + 0.5 * (basis4.ξ[ay] + 1) * grid2.dy
            fields2.Bx[ax, ay, ix, iy] = 1.0 + 0.2 * sin(x)
            fields2.By[ax, ay, ix, iy] = 0.5 * cos(y)
            fields2.Bz[ax, ay, ix, iy] = -0.3 * sin(x + y)
            fields2.Ex[ax, ay, ix, iy] = 0.2 * cos(x)
            fields2.Ey[ax, ay, ix, iy] = -0.1 * sin(y)
            fields2.Ez[ax, ay, ix, iy] = 0.4 * cos(x - y)
        end
        vlasov_dg_rhs_2d!(pool2, fields2, basis4, grid2, mgr2.n_active)
        @test maximum(abs, pool2.rhs) < 1.0e-12

        grid3, pool3, fields3, mgr3 = create_dense_grid_3d3v(
            backend;
            Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            periodic_x = true, periodic_y = true, periodic_z = true, periodic_v = true
        )
        pool3.f .= 2.5
        for iz in 1:2, iy in 1:2, ix in 1:2, az in 1:4, ay in 1:4, ax in 1:4
            x = grid3.xmin + (ix - 1) * grid3.dx + 0.5 * (basis4.ξ[ax] + 1) * grid3.dx
            y = grid3.ymin + (iy - 1) * grid3.dy + 0.5 * (basis4.ξ[ay] + 1) * grid3.dy
            z = grid3.zmin + (iz - 1) * grid3.dz + 0.5 * (basis4.ξ[az] + 1) * grid3.dz
            fields3.Bx[ax, ay, az, ix, iy, iz] = 0.8 + 0.2 * sin(y - z)
            fields3.By[ax, ay, az, ix, iy, iz] = -0.4 * cos(x + z)
            fields3.Bz[ax, ay, az, ix, iy, iz] = 0.6 * sin(x + y)
            fields3.Ex[ax, ay, az, ix, iy, iz] = 0.25 * cos(x)
            fields3.Ey[ax, ay, az, ix, iy, iz] = -0.2 * sin(y)
            fields3.Ez[ax, ay, az, ix, iy, iz] = 0.3 * cos(z)
        end
        vlasov_dg_rhs_3d!(pool3, fields3, basis4, grid3, mgr3.n_active)
        @test maximum(abs, pool3.rhs) < 1.0e-12
    end

    @testset "1D3V Manufactured Vlasov RHS & Stage Update" begin
        e1, s1 = _manufactured_1d3v_err(backend, 4, 3)
        e2, s2 = _manufactured_1d3v_err(backend, 8, 6)
        @test e2 < 0.01
        @test log2(e1 / e2) >= 2.7
        @test s1 < 1.0e-12
        @test s2 < 1.0e-12
    end

    @testset "2D3V Manufactured Vlasov RHS & Stage Update" begin
        e1, s1 = _manufactured_2d3v_err(backend, 3, 3)
        e2, s2 = _manufactured_2d3v_err(backend, 6, 6)
        @test e2 < 0.01
        @test log2(e1 / e2) >= 2.7
        @test s1 < 1.0e-12
        @test s2 < 1.0e-12
    end

    @testset "3D3V Manufactured Vlasov RHS & Stage Update" begin
        e3, s3 = _manufactured_3d3v_err(backend, 3, 3)
        @test e3 < 0.06
        @test s3 < 1.0e-12
    end
end

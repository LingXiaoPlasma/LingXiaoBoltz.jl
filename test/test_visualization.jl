using Test
using KernelAbstractions
using LingXiaoBoltz

@testset "Visualization: VTK Ingestion and Fidelity Tests" begin
    backend = CPU()
    FT = Float64

    # -------------------------------------------------------------------------
    # 1. 1D Field Ingestion & Round-Trip Fidelity
    # -------------------------------------------------------------------------
    @testset "1D Field Ingestion" begin
        sim = Simulation(
            backend;
            Nx = 8,
            Nv = (4, 4, 4),
            x_bounds = (0.0, 8.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT,
            Bx = 1.0,
            qm = 1.0,
            cfl = 0.3
        )

        sim.fields.By .= 0.25
        sim.fields.Bz .= -0.15
        sim.fields.Ey .= 0.1
        sim.fields.n .= 1.2
        sim.fields.ux .= 0.5

        vtk_file = tempname()
        out_paths = write_vtk_fields(vtk_file, sim)
        @test isfile(out_paths[1])

        # Ingest using load_vtk_fields
        data = load_vtk_fields(out_paths[1])
        @test haskey(data, :x)
        @test length(data[:x]) == 1 + 3 * 8
        @test data[:x][1] ≈ 0.0 atol = 1.0e-5
        @test data[:x][end] ≈ 8.0 atol = 1.0e-5

        @test haskey(data, "n")
        @test all(data["n"] .≈ 1.2)
        @test haskey(data, "B_y")
        @test all(data["B_y"] .≈ 0.25)
        @test haskey(data, "B_z")
        @test all(data["B_z"] .≈ -0.15)
        @test haskey(data, "E_y")
        @test all(data["E_y"] .≈ 0.1)
        @test haskey(data, "u_x")
        @test all(data["u_x"] .≈ 0.5)

        rm(out_paths[1], force = true)
    end

    # -------------------------------------------------------------------------
    # 2. 2D Field Ingestion & Round-Trip Fidelity
    # -------------------------------------------------------------------------
    @testset "2D Field Ingestion" begin
        Nx, Ny = 8, 6
        dx, dy = 1.0, 1.0
        x_coords = [(i - 0.5) * dx for i in 1:Nx]
        y_coords = [(j - 0.5) * dy for j in 1:Ny]

        n_2d = [1.0 + 0.1 * sin(2π * x / 8.0) * cos(2π * y / 6.0) for x in x_coords, y in y_coords]
        Bx_2d = [0.5 * tanh(y - 3.0) for x in x_coords, y in y_coords]
        By_2d = [0.2 * cos(2π * x / 8.0) for x in x_coords, y in y_coords]
        Bz_2d = [0.1 * sin(2π * x / 8.0) * sin(2π * y / 6.0) for x in x_coords, y in y_coords]
        Jz_2d = [cos(y) for x in x_coords, y in y_coords]

        # Use write_vtk_fields on 2D arrays
        vtk_file = tempname()
        out_paths = write_vtk_fields(
            vtk_file, x_coords, y_coords,
            Dict("n" => n_2d, "B_x" => Bx_2d, "B_y" => By_2d, "B_z" => Bz_2d, "J_z" => Jz_2d)
        )
        @test isfile(out_paths[1])

        # Ingest using load_vtk_fields
        data = load_vtk_fields(out_paths[1])
        @test haskey(data, :x)
        @test haskey(data, :y)
        @test length(data[:x]) == Nx
        @test length(data[:y]) == Ny

        @test size(data["n"]) == (Nx, Ny)
        @test data["n"] ≈ n_2d
        @test data["B_x"] ≈ Bx_2d
        @test data["B_y"] ≈ By_2d
        @test data["B_z"] ≈ Bz_2d
        @test data["J_z"] ≈ Jz_2d

        # Test combined vector reconstruction
        if haskey(data, "B")
            @test size(data["B"]) == (Nx, Ny, 3)
            @test data["B"][:, :, 1] ≈ Bx_2d
            @test data["B"][:, :, 2] ≈ By_2d
            @test data["B"][:, :, 3] ≈ Bz_2d
        end

        rm(out_paths[1], force = true)
    end

    # -------------------------------------------------------------------------
    # 3. 3D Field Ingestion
    # -------------------------------------------------------------------------
    @testset "3D Field Ingestion" begin
        Nx, Ny, Nz = 4, 4, 4
        x = collect(range(-2.0, 2.0, length = Nx))
        y = collect(range(-2.0, 2.0, length = Ny))
        z = collect(range(-2.0, 2.0, length = Nz))

        n_3d = zeros(Nx, Ny, Nz)
        Bmag_3d = zeros(Nx, Ny, Nz)
        for k in 1:Nz, j in 1:Ny, i in 1:Nx
            r = sqrt(x[i]^2 + y[j]^2 + z[k]^2)
            n_3d[i, j, k] = r > 1.0 ? 1.0 : 0.0
            Bmag_3d[i, j, k] = 1.0 / (r^3 + 0.1)
        end

        vtk_file = tempname()
        out_paths = write_vtk_fields(
            vtk_file, x, y, z,
            Dict("n" => n_3d, "B_mag" => Bmag_3d)
        )
        @test isfile(out_paths[1])

        data = load_vtk_fields(out_paths[1])
        @test haskey(data, :x) && haskey(data, :y) && haskey(data, :z)
        @test length(data[:x]) == Nx
        @test length(data[:y]) == Ny
        @test length(data[:z]) == Nz
        @test size(data["n"]) == (Nx, Ny, Nz)
        @test data["n"] ≈ n_3d
        @test data["B_mag"] ≈ Bmag_3d

        rm(out_paths[1], force = true)
    end

    # -------------------------------------------------------------------------
    # 4. 3D Velocity Distribution Function (VDF) Ingestion
    # -------------------------------------------------------------------------
    @testset "3D VDF Ingestion" begin
        sim = Simulation(
            backend;
            Nx = 4,
            Nv = (4, 4, 4),
            x_bounds = (0.0, 4.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT,
            Bx = 1.0,
            qm = 1.0,
            cfl = 0.3
        )

        sim.pool.f .= 0.08
        vtk_vdf_file = tempname()
        out_vdf = write_vtk_vdf(vtk_vdf_file, sim, 1)
        @test isfile(out_vdf[1])

        vdf_data = load_vtk_vdf(out_vdf[1])
        @test haskey(vdf_data, :vx)
        @test haskey(vdf_data, :vy)
        @test haskey(vdf_data, :vz)
        @test length(vdf_data[:vx]) == 1 + 3 * 4
        @test length(vdf_data[:vy]) == 1 + 3 * 4
        @test length(vdf_data[:vz]) == 1 + 3 * 4
        @test haskey(vdf_data, "f")
        @test size(vdf_data["f"]) == (13, 13, 13)
        @test all(vdf_data["f"] .≈ 0.08)

        rm(out_vdf[1], force = true)
    end

    # -------------------------------------------------------------------------
    # 5. Error Handling for Missing Files
    # -------------------------------------------------------------------------
    @testset "Error Handling for Missing Files" begin
        non_existent = joinpath(tempdir(), "non_existent_file_12345.vtr")
        @test_throws SystemError load_vtk_fields(non_existent)
        @test_throws SystemError load_vtk_vdf(non_existent)
    end
end

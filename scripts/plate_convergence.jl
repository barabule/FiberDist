using FiberDist
using GeometryBasics
using StaticArrays
using Statistics
using Printf

function make_plate_mesh(Lx::Float32, Ly::Float32, t::Float32)
    pts = Point3f[
        Point3f(0.0f0, 0.0f0, 0.0f0),
        Point3f(Lx,    0.0f0, 0.0f0),
        Point3f(Lx,    Ly,    0.0f0),
        Point3f(0.0f0, Ly,    0.0f0),
        Point3f(0.0f0, 0.0f0, t),
        Point3f(Lx,    0.0f0, t),
        Point3f(Lx,    Ly,    t),
        Point3f(0.0f0, Ly,    t),
    ]
    tris = TriangleFace{Int}[
        TriangleFace(1, 3, 2), TriangleFace(1, 4, 3), # bottom z=0
        TriangleFace(5, 6, 7), TriangleFace(5, 7, 8), # top z=t
        TriangleFace(1, 2, 6), TriangleFace(1, 6, 5), # front y=0
        TriangleFace(4, 7, 3), TriangleFace(4, 8, 7), # back y=Ly
        TriangleFace(1, 5, 8), TriangleFace(1, 8, 4), # left x=0
        TriangleFace(2, 3, 7), TriangleFace(2, 7, 6), # right x=Lx
    ]
    return GeometryBasics.mesh(pts, tris)
end

function probe_filltime(vd::FiberDist.VoxelData, T::Array{Float32, 3}, pos::SVector{3, Float32})
    ox, oy, oz = Float32.(vd.corner)
    dx, dy, dz = Float32.(vd.voxel_spacing)
    nx, ny, nz = size(vd.grid)
    i = clamp(round(Int, (pos[1] - ox) / dx + 0.5f0), 1, nx)
    j = clamp(round(Int, (pos[2] - oy) / dy + 0.5f0), 1, ny)
    k = clamp(round(Int, (pos[3] - oz) / dz + 0.5f0), 1, nz)
    return T[i, j, k], vd.grid[i, j, k], Float32(vd.thickness[i, j, k])
end

function run_plate_sweep(; Lx=100.0f0, Ly=40.0f0, t=4.0f0, resolutions=[50, 100, 150, 200, 300, 400, 500], fullres=false)
    mesh = make_plate_mesh(Lx, Ly, t)
    md = FiberDist.MeshData(mesh)
    gate_pos = SVector{3, Float32}(0.0f0, Ly / 2.0f0, t / 2.0f0)
    gate = [FiberDist.ValveGate(position = gate_pos, radius = 2.0f0, open_time = 0.0f0)]

    println("\n=== Simple Plate Convergence (Lx=$Lx, Ly=$Ly, t=$t, fullres=$fullres) ===")
    println(@sprintf("%5s | %14s | %8s | %6s | %10s | %10s | %10s | %10s | %8s | %8s | %8s",
        "res", "dims", "dx", "n_gate", "h_min", "h_mean", "h_max", "T_max", "T@25/Tm", "T@50/Tm", "T@75/Tm"))
    println("-"^125)

    for r in resolutions
        vd = FiberDist.VoxelData(md; res=r, fullres=fullres)
        g_vox = FiberDist.gates_to_voxels(gate, vd)
        T = FiberDist.solve_eikonal_fim_ka(vd, gate)

        solid_inds = findall(vd.grid)
        dx = Float64(vd.voxel_spacing[1])
        rsq_vals = [Float64(vd.thickness[idx]) for idx in solid_inds]
        h_vals = 2.0 .* sqrt.(rsq_vals) .* dx

        t_vals = [Float64(T[idx]) for idx in solid_inds if isfinite(T[idx])]
        n_inf = count(idx -> !isfinite(T[idx]), solid_inds)
        t_max = isempty(t_vals) ? NaN : maximum(t_vals)

        t25, _, _ = probe_filltime(vd, T, SVector{3, Float32}(25.0f0, Ly/2, t/2))
        t50, _, _ = probe_filltime(vd, T, SVector{3, Float32}(50.0f0, Ly/2, t/2))
        t75, _, _ = probe_filltime(vd, T, SVector{3, Float32}(75.0f0, Ly/2, t/2))

        dims_str = "$(size(vd.grid,1))x$(size(vd.grid,2))x$(size(vd.grid,3))"
        println(@sprintf("%5d | %14s | %8.4f | %6d | %10.4f | %10.4f | %10.4f | %10.4f | %8.4f | %8.4f | %8.4f (inf=%d)",
            r, dims_str, dx, length(g_vox),
            minimum(h_vals), mean(h_vals), maximum(h_vals),
            t_max, t25 / t_max, t50 / t_max, t75 / t_max, n_inf))
    end
end

run_plate_sweep(fullres=false)
run_plate_sweep(fullres=true)

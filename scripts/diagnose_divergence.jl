using FiberDist
using GeometryBasics
using StaticArrays
using Statistics
using Printf

# 1. Inspect simple plate corner vs interior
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
        TriangleFace(1, 3, 2), TriangleFace(1, 4, 3),
        TriangleFace(5, 6, 7), TriangleFace(5, 7, 8),
        TriangleFace(1, 2, 6), TriangleFace(1, 6, 5),
        TriangleFace(4, 7, 3), TriangleFace(4, 8, 7),
        TriangleFace(1, 5, 8), TriangleFace(1, 8, 4),
        TriangleFace(2, 3, 7), TriangleFace(2, 7, 6),
    ]
    return GeometryBasics.mesh(pts, tris)
end

println("=== Plate: Interior (T@95) vs Global T_max (fullres=true) ===")
mesh = make_plate_mesh(100.0f0, 40.0f0, 4.0f0)
md = FiberDist.MeshData(mesh)
gate = [FiberDist.ValveGate(position = SVector{3, Float32}(0.0f0, 20.0f0, 2.0f0), radius = 2.0f0)]

for r in [50, 100, 150, 200, 300, 400, 500]
    vd = FiberDist.VoxelData(md; res=r, fullres=true)
    T = FiberDist.solve_eikonal_fim_ka(vd, gate)
    ox, oy, oz = Float32.(vd.corner)
    dx = Float32(vd.voxel_spacing[1])
    nx, ny, nz = size(vd.grid)
    i95 = clamp(round(Int, (95.0f0 - ox)/dx + 0.5f0), 1, nx)
    j20 = clamp(round(Int, (20.0f0 - oy)/dx + 0.5f0), 1, ny)
    k2  = clamp(round(Int, (2.0f0  - oz)/dx + 0.5f0), 1, nz)
    t95 = T[i95, j20, k2]

    solid_inds = findall(vd.grid)
    t_vals = [T[idx] for idx in solid_inds if isfinite(T[idx])]
    max_val, max_pos_in_list = findmax(t_vals)
    max_idx = solid_inds[max_pos_in_list]
    println(@sprintf("res=%3d dx=%.4f | T@95=%.4f | T_max=%.4f at %s (h=%.4f)",
        r, dx, t95, max_val, string(Tuple(max_idx)), 2*sqrt(Float64(vd.thickness[max_idx]))*dx))
end

# 2. Inspect default model (plate_with_ribs_2.step)
step_path = joinpath(pkgdir(FiberDist), "assets", "plate_with_ribs_2.step")
init_sizes = FiberDist.estimate_cad_mesh_sizes(step_path; diag_divisor = 100.0)
md_step = FiberDist.load_step_mesh_as_surface(
    step_path;
    target_element_size = init_sizes.target_element_size,
    min_curvature_size = init_sizes.min_curvature_size,
    min_circle_points = 15,
)
init_pos = Point3f(first(md_step.mesh.position))

for fullres in (false, true)
    println("\n=== Default STEP model (plate_with_ribs_2.step), fullres=$fullres ===")
    for r in [100, 200, 300, 400, 500]
        vd = FiberDist.VoxelData(md_step; res=r, fullres=fullres)
        init_r = Float32(vd.voxel_spacing[1])
        gates = [FiberDist.ValveGate(position = init_pos, open_time = 0.0f0, radius = init_r)]
        T = FiberDist.solve_eikonal_fim_ka(vd, gates)
        solid_inds = findall(vd.grid)
        dx = Float64(vd.voxel_spacing[1])
        t_vals = [Float64(T[idx]) for idx in solid_inds if isfinite(T[idx])]
        n_inf = count(idx -> !isfinite(T[idx]), solid_inds)
        rsq_vals = [Float64(vd.thickness[idx]) for idx in solid_inds]
        h_vals = 2.0 .* sqrt.(rsq_vals) .* dx
        println(@sprintf("res=%3d dx=%.4f | h_min=%.4f h_med=%.4f h_max=%.4f | T_p50=%.4f T_p95=%.4f T_max=%.4f (inf=%d/%d)",
            r, dx, minimum(h_vals), median(h_vals), maximum(h_vals),
            quantile(t_vals, 0.50), quantile(t_vals, 0.95), maximum(t_vals), n_inf, length(solid_inds)))
    end
end

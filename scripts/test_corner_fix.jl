using FiberDist
using GeometryBasics
using StaticArrays
using Statistics
using Printf

function make_plate_mesh(Lx::Float32, Ly::Float32, t::Float32)
    pts = Point3f[
        Point3f(0.0f0, 0.0f0, 0.0f0), Point3f(Lx, 0.0f0, 0.0f0),
        Point3f(Lx, Ly, 0.0f0),       Point3f(0.0f0, Ly, 0.0f0),
        Point3f(0.0f0, 0.0f0, t),     Point3f(Lx, 0.0f0, t),
        Point3f(Lx, Ly, t),           Point3f(0.0f0, Ly, t),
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

# Post-H-R corner/edge filter: for voxels not reached by any ridge sphere (or where
# neighbors have larger thickness), propagate ridge values up to L_inf radius `rad`
# (or simply do L_inf propagation in ridge_propagate_thickness).
# Let's test L_inf ridge propagation vs L_2 ridge propagation!
function compute_thickness_linf(grid::BitArray{3})
    nx, ny, nz = size(grid)
    INF_SQ = Int64(nx)^2 + Int64(ny)^2 + Int64(nz)^2 + Int64(1)
    MAX_U16 = Int64(typemax(UInt16))
    r_sq = zeros(UInt16, nx, ny, nz)

    Threads.@threads for k in 1:nz
        f = Vector{Int64}(undef, nx)
        d = Vector{Int64}(undef, nx)
        v = Vector{Int32}(undef, nx)
        z = Vector{Float64}(undef, nx + 1)
        @inbounds for j in 1:ny
            any_solid = false
            for i in 1:nx
                if grid[i, j, k]
                    f[i] = INF_SQ; any_solid = true
                else
                    f[i] = Int64(0)
                end
            end
            any_solid || continue
            FiberDist.edt_1d_parabolic!(f, d, v, z, nx, INF_SQ)
            for i in 1:nx
                r_sq[i, j, k] = UInt16(clamp(d[i], Int64(0), MAX_U16))
            end
        end
    end
    FiberDist._edt_axis_sweep!(r_sq, nothing, 2, 1, Int64(0), INF_SQ)
    FiberDist._edt_axis_sweep!(r_sq, nothing, 3, 1, Int64(0), INF_SQ)

    thick_r_sq = copy(r_sq)
    @inbounds for k in 2:(nz - 1), j in 2:(ny - 1), i in 2:(nx - 1)
        rsq = Int64(r_sq[i, j, k])
        rsq <= 1 && continue
        is_ridge = (rsq >= Int64(r_sq[i-1, j, k]) && rsq >= Int64(r_sq[i+1, j, k])) ||
                   (rsq >= Int64(r_sq[i, j-1, k]) && rsq >= Int64(r_sq[i, j+1, k])) ||
                   (rsq >= Int64(r_sq[i, j, k-1]) && rsq >= Int64(r_sq[i, j, k+1]))
        is_ridge || continue
        rad = ceil(Int, sqrt(Float64(rsq)))
        u_val = UInt16(clamp(rsq, Int64(0), MAX_U16))
        for dk in -rad:rad
            kk = k + dk; (1 <= kk <= nz) || continue
            for dj in -rad:rad
                jj = j + dj; (1 <= jj <= ny) || continue
                for di in -rad:rad
                    ii = i + di; (1 <= ii <= nx) || continue
                    if grid[ii, jj, kk] && u_val > thick_r_sq[ii, jj, kk]
                        thick_r_sq[ii, jj, kk] = u_val
                    end
                end
            end
        end
    end
    return thick_r_sq
end

println("=== Simple Plate with L_inf Ridge Propagation (fullres=true) ===")
mesh = make_plate_mesh(100.0f0, 40.0f0, 4.0f0)
md = FiberDist.MeshData(mesh)
gate = [FiberDist.ValveGate(position = SVector{3, Float32}(0.0f0, 20.0f0, 2.0f0), radius = 2.0f0)]

for r in [50, 100, 150, 200, 300, 400, 500]
    vd_raw = FiberDist.VoxelData(md; res=r, fullres=true)
    thick_linf = compute_thickness_linf(vd_raw.grid)
    vd = FiberDist.VoxelData(vd_raw.grid, thick_linf, vd_raw.voxel_spacing, vd_raw.corner)
    T = FiberDist.solve_eikonal_fim_ka(vd, gate)
    solid_inds = findall(vd.grid)
    dx = Float64(vd.voxel_spacing[1])
    h_vals = [2.0 * sqrt(Float64(vd.thickness[idx])) * dx for idx in solid_inds]
    t_vals = [Float64(T[idx]) for idx in solid_inds if isfinite(T[idx])]
    t_max = maximum(t_vals)
    ox, oy, oz = Float32.(vd.corner)
    nx, ny, nz = size(vd.grid)
    t75 = T[clamp(round(Int,(75-ox)/dx+0.5),1,nx), clamp(round(Int,(20-oy)/dx+0.5),1,ny), clamp(round(Int,(2-oz)/dx+0.5),1,nz)]
    println(@sprintf("res=%3d dx=%.4f | h_min=%.4f h_med=%.4f h_max=%.4f | T_max=%.4f | T@75/Tm=%.4f",
        r, dx, minimum(h_vals), median(h_vals), maximum(h_vals), t_max, t75 / t_max))
end

println("\n=== plate_with_ribs_2.step with L_inf Ridge Propagation (fullres=true) ===")
step_path = joinpath(pkgdir(FiberDist), "assets", "plate_with_ribs_2.step")
init_sizes = FiberDist.estimate_cad_mesh_sizes(step_path; diag_divisor = 100.0)
md_step = FiberDist.load_step_mesh_as_surface(
    step_path;
    target_element_size = init_sizes.target_element_size,
    min_curvature_size = init_sizes.min_curvature_size,
    min_circle_points = 15,
)
init_pos = Point3f(first(md_step.mesh.position))

for r in [100, 200, 300, 400, 500]
    vd_raw = FiberDist.VoxelData(md_step; res=r, fullres=true)
    thick_linf = compute_thickness_linf(vd_raw.grid)
    vd = FiberDist.VoxelData(vd_raw.grid, thick_linf, vd_raw.voxel_spacing, vd_raw.corner)
    init_r = Float32(vd.voxel_spacing[1])
    gates = [FiberDist.ValveGate(position = init_pos, open_time = 0.0f0, radius = init_r)]
    T = FiberDist.solve_eikonal_fim_ka(vd, gates)
    solid_inds = findall(vd.grid)
    dx = Float64(vd.voxel_spacing[1])
    h_vals = [2.0 * sqrt(Float64(vd.thickness[idx])) * dx for idx in solid_inds]
    t_vals = [Float64(T[idx]) for idx in solid_inds if isfinite(T[idx])]
    println(@sprintf("res=%3d dx=%.4f | h_min=%.4f h_med=%.4f h_max=%.4f | T_p50=%.4f T_p95=%.4f T_max=%.4f",
        r, dx, minimum(h_vals), median(h_vals), maximum(h_vals),
        quantile(t_vals, 0.50), quantile(t_vals, 0.95), maximum(t_vals)))
end

using FiberDist
using GeometryBasics
using StaticArrays
using Statistics
using Printf

# Build a revolved thin-walled open-top cylinder / cup (bottle-like):
# Bottom disc: r ∈ [0, R], z ∈ [0, t]
# Side wall:   r ∈ [R - t, R], z ∈ [0, H]
function make_bottle_mesh(; R=25.0f0, H=80.0f0, t=2.5f0, n_seg=96)
    pts = Point3f[]
    tris = TriangleFace{Int}[]
    r_in = R - t

    # Centers for bottom outer (1) and bottom inner (2)
    push!(pts, Point3f(0, 0, 0)) # 1
    push!(pts, Point3f(0, 0, t)) # 2

    # Rings of n_seg vertices:
    # ring 1: outer bottom (z=0, r=R)      -> idx 3 .. 2+n_seg
    # ring 2: outer top    (z=H, r=R)      -> idx 3+n_seg .. 2+2n_seg
    # ring 3: inner top    (z=H, r=r_in)   -> idx 3+2n_seg .. 2+3n_seg
    # ring 4: inner bottom (z=t, r=r_in)   -> idx 3+3n_seg .. 2+4n_seg
    for (r, z) in ((R, 0.0f0), (R, H), (r_in, H), (r_in, t))
        for s in 0:(n_seg - 1)
            θ = Float32(2π * s / n_seg)
            push!(pts, Point3f(r * cos(θ), r * sin(θ), z))
        end
    end

    ring(k, s) = 2 + (k - 1) * n_seg + mod1(s, n_seg)

    for s in 1:n_seg
        s2 = s + 1
        # Bottom outer cap (normal -z)
        push!(tris, TriangleFace(1, ring(1, s2), ring(1, s)))
        # Bottom inner cap (normal +z)
        push!(tris, TriangleFace(2, ring(4, s), ring(4, s2)))

        # Outer wall (normal +r)
        push!(tris, TriangleFace(ring(1, s), ring(1, s2), ring(2, s2)))
        push!(tris, TriangleFace(ring(1, s), ring(2, s2), ring(2, s)))

        # Top rim (normal +z)
        push!(tris, TriangleFace(ring(2, s), ring(2, s2), ring(3, s2)))
        push!(tris, TriangleFace(ring(2, s), ring(3, s2), ring(3, s)))

        # Inner wall (normal -r)
        push!(tris, TriangleFace(ring(3, s), ring(3, s2), ring(4, s2)))
        push!(tris, TriangleFace(ring(3, s), ring(4, s2), ring(4, s)))
    end

    return GeometryBasics.mesh(pts, tris)
end

mesh = make_bottle_mesh(R=25.0f0, H=80.0f0, t=3.0f0, n_seg=128)
md = FiberDist.MeshData(mesh)
gate = [FiberDist.ValveGate(position = SVector{3, Float32}(0, 0, 1.5f0), radius = 2.0f0)]

for res in [100, 200]
    vd = FiberDist.VoxelData(md; res=res)
    T = FiberDist.solve_eikonal_fim_ka(vd, gate)
    ox, oy, oz = Float32.(vd.corner)
    dx = Float32(vd.voxel_spacing[1])
    nx, ny, nz = size(vd.grid)

    println("\n=== Bottle (R=25, H=80, t=3.0), res=$res, dx=$(round(dx, digits=4)) ===")
    for z_probe in [20.0f0, 50.0f0, 75.0f0]
        k = clamp(round(Int, (z_probe - oz)/dx + 0.5f0), 1, nz)
        ts = Float64[]
        hs = Float64[]
        for deg in 0:15:75
            θ = deg * π / 180
            # sample across r in [22.0, 25.0] to find solid wall center
            best_t = NaN; best_h = NaN
            for r_test in 23.0:0.2:24.0
                px = Float32(r_test * cos(θ))
                py = Float32(r_test * sin(θ))
                i = clamp(round(Int, (px - ox)/dx + 0.5f0), 1, nx)
                j = clamp(round(Int, (py - oy)/dx + 0.5f0), 1, ny)
                if vd.grid[i, j, k] && isfinite(T[i, j, k])
                    best_t = Float64(T[i, j, k])
                    best_h = 2 * sqrt(Float64(vd.thickness[i, j, k])) * dx
                    break
                end
            end
            push!(ts, best_t); push!(hs, best_h)
        end
        println(@sprintf("z=%.0f | θ=0..75° T: %s | h: %s",
            z_probe,
            join([@sprintf("%.3f", v) for v in ts], " "),
            join([@sprintf("%.2f", v) for v in hs], " ")))
    end
end

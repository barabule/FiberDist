using FiberDist
using Raycore
using GeometryBasics
using StaticArrays
using Printf

include("test_bottle_anisotropy.jl")

@inline function _godunov_dist(tx::Float32, ty::Float32, tz::Float32)::Float32
    t1, t2, t3 = tx, ty, tz
    if t1 > t2; t1, t2 = t2, t1; end
    if t2 > t3; t2, t3 = t3, t2; end
    if t1 > t2; t1, t2 = t2, t1; end
    isfinite(t1) || return Inf32
    d1 = t1 + 1.0f0
    d1 <= t2 && return d1
    s2 = t1 + t2
    disc2 = 2.0f0 - (t1 - t2)^2
    if disc2 >= 0.0f0
        d2 = 0.5f0 * (s2 + sqrt(disc2))
        d2 <= t3 && return d2
    end
    s3 = s2 + t3
    disc3 = s3 * s3 - 3.0f0 * (t1*t1 + t2*t2 + t3*t3 - 1.0f0)
    if disc3 >= 0.0f0
        return (s3 + sqrt(disc3)) / 3.0f0
    end
    return d1
end

function compute_subvoxel_thickness_f32(grid::BitArray{3}, bvh, corner, dx::Float32)
    nx, ny, nz = size(grid)
    ox, oy, oz = Float32(corner[1]), Float32(corner[2]), Float32(corner[3])
    D = fill(Inf32, nx, ny, nz)
    is_boundary = falses(nx, ny, nz)

    # 1. Identify boundary-shell solid voxels and compute sub-voxel surface distance via 6 axis rays
    dirs = (
        SVector{3, Float32}( 1,  0,  0), SVector{3, Float32}(-1,  0,  0),
        SVector{3, Float32}( 0,  1,  0), SVector{3, Float32}( 0, -1,  0),
        SVector{3, Float32}( 0,  0,  1), SVector{3, Float32}( 0,  0, -1),
    )
    max_probe = 1.5f0 * dx

    Threads.@threads for k in 2:(nz - 1)
        @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
            grid[i, j, k] || continue
            on_bnd = !(grid[i-1, j, k] && grid[i+1, j, k] &&
                       grid[i, j-1, k] && grid[i, j+1, k] &&
                       grid[i, j, k-1] && grid[i, j, k+1])
            on_bnd || continue
            is_boundary[i, j, k] = true

            orig = Point3f(ox + (i - 0.5f0) * dx, oy + (j - 0.5f0) * dx, oz + (k - 0.5f0) * dx)
            inv_d2 = 0.0f0
            for axis in 1:3
                d_min = Inf32
                for sgn in 0:1
                    ray = Raycore.Ray(o = orig, d = dirs[2*(axis-1) + sgn + 1])
                    hit, _, dist, _, _ = Raycore.closest_hit(bvh, ray)
                    if hit && Float32(dist) < d_min
                        d_min = Float32(dist)
                    end
                end
                if d_min < max_probe
                    d_vox = max(0.05f0, d_min / dx)
                    inv_d2 += 1.0f0 / (d_vox * d_vox)
                end
            end
            D[i, j, k] = inv_d2 > 0.0f0 ? (1.0f0 / sqrt(inv_d2)) : 0.5f0
        end
    end

    # 2. Fast Sweeping (4 alternating diagonal sweeps) for |∇D| = 1 inside solid
    sweeps = (
        (2:(nx-1), 2:(ny-1), 2:(nz-1)),
        ((nx-1):-1:2, (ny-1):-1:2, (nz-1):-1:2),
        (2:(nx-1), (ny-1):-1:2, 2:(nz-1)),
        ((nx-1):-1:2, 2:(ny-1), (nz-1):-1:2),
    )
    for (ir, jr, kr) in sweeps
        @inbounds for k in kr, j in jr, i in ir
            (grid[i, j, k] && !is_boundary[i, j, k]) || continue
            tx = min(grid[i-1, j, k] ? D[i-1, j, k] : Inf32, grid[i+1, j, k] ? D[i+1, j, k] : Inf32)
            ty = min(grid[i, j-1, k] ? D[i, j-1, k] : Inf32, grid[i, j+1, k] ? D[i, j+1, k] : Inf32)
            tz = min(grid[i, j, k-1] ? D[i, j, k-1] : Inf32, grid[i, j, k+1] ? D[i, j, k+1] : Inf32)
            d_new = _godunov_dist(tx, ty, tz)
            if d_new < D[i, j, k]
                D[i, j, k] = d_new
            end
        end
    end

    r_sq = zeros(Float32, nx, ny, nz)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        if grid[i, j, k] && isfinite(D[i, j, k])
            r_sq[i, j, k] = D[i, j, k]^2
        end
    end
    return r_sq
end

# Test on bottle at res=200
t0 = time()
vd = FiberDist.VoxelData(md; res=200)
dt_orig = time() - t0

t0 = time()
r_sq_sub = compute_subvoxel_thickness_f32(vd.grid, md.tlas, vd.corner, Float32(vd.voxel_spacing[1]))
dt_sub = time() - t0

# Simple ridge propagation in Float32 for test
thick_sub = copy(r_sq_sub)
nx, ny, nz = size(vd.grid)
@inbounds for k in 2:(nz-1), j in 2:(ny-1), i in 2:(nx-1)
    rsq = r_sq_sub[i, j, k]
    rsq <= 0.25f0 && continue
    is_ridge = (rsq >= r_sq_sub[i-1,j,k] && rsq >= r_sq_sub[i+1,j,k]) ||
               (rsq >= r_sq_sub[i,j-1,k] && rsq >= r_sq_sub[i,j+1,k]) ||
               (rsq >= r_sq_sub[i,j,k-1] && rsq >= r_sq_sub[i,j,k+1])
    is_ridge || continue
    rad = ceil(Int, sqrt(rsq))
    for kk in max(1,k-rad):min(nz,k+rad), jj in max(1,j-rad):min(ny,j+rad), ii in max(1,i-rad):min(nx,i+rad)
        if vd.grid[ii,jj,kk] && rsq > thick_sub[ii,jj,kk]
            thick_sub[ii,jj,kk] = rsq
        end
    end
end

ox, oy, oz = Float32.(vd.corner)
dx = Float32(vd.voxel_spacing[1])
k = clamp(round(Int, (50.0f0 - oz)/dx + 0.5f0), 1, nz)
println(@sprintf("\n=== Sub-voxel EDT on Bottle (res=200, dt_sub=%.3fs) ===", dt_sub))
for deg in 0:15:75
    θ = deg * π / 180
    for r_test in 23.0:0.2:24.0
        px = Float32(r_test * cos(θ)); py = Float32(r_test * sin(θ))
        i = clamp(round(Int, (px - ox)/dx + 0.5f0), 1, nx)
        j = clamp(round(Int, (py - oy)/dx + 0.5f0), 1, ny)
        if vd.grid[i, j, k]
            h_old = 2 * sqrt(Float64(vd.thickness[i, j, k])) * dx
            h_new = 2 * sqrt(Float64(thick_sub[i, j, k])) * dx
            println(@sprintf("θ=%2d°: h_old=%.3f -> h_subvoxel=%.3f", deg, h_old, h_new))
            break
        end
    end
end

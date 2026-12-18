



"""
    VoxelData(meshdata; fullres=true, res=100)

Voxelizes a Raycore acceleration structure (`meshdata.tlas`, `meshdata.mesh`) into a
3D `BitArray` using multi-threaded Z-axis ray-casting parity (even/odd rule).

Guarantees:
- At least 1 full layer of exterior air voxels (`false`) surrounding the geometry on all 6 sides
  (required so the 3D EDT detects all exterior mold walls accurately).
- Even grid dimensions `(res_x, res_y, res_z)` so 2× half-resolution thickness indexing
  aligns cleanly with zero boundary remainder.
"""
function VoxelData(
    meshdata::MeshData;
    fullres::Bool = true,
    res::Integer = 100
)
    bvh, mesh = meshdata.tlas, meshdata.mesh

    # 1. Compute bounding box and infer floating-point type from mesh coordinates
    bbox = GeometryBasics.Rect3(mesh)
    min_bound, max_bound = extrema(bbox)
    T = float(eltype(min_bound))

    orig_span = max_bound - min_bound
    max_span  = maximum(orig_span)
    @assert max_span > zero(T) "Degenerate mesh bounding box with zero span."

    # Interior resolution across longest axis; +2 adds 1 air voxel on each side
    n_interior = max(2, Int(res))
    dx = max_span / T(n_interior)
    dy = dx
    dz = dx

    # Raw voxel counts including 1-voxel air margin on each side (+2 total per axis)
    raw_nx = max(4, ceil(Int, orig_span[1] / dx) + 2)
    raw_ny = max(4, ceil(Int, orig_span[2] / dy) + 2)
    raw_nz = max(4, ceil(Int, orig_span[3] / dz) + 2)

    # Round every axis up to an even integer so 2× half-res thickness aligns cleanly
    res_x = raw_nx + isodd(raw_nx)
    res_y = raw_ny + isodd(raw_ny)
    res_z = raw_nz + isodd(raw_nz)

    # Center the mesh inside the padded grid so all 6 outer faces have ≥ 1 air voxel
    grid_span = SVector{3, T}(T(res_x) * dx, T(res_y) * dy, T(res_z) * dz)
    mesh_mid  = (min_bound + max_bound) * T(0.5)
    corner    = mesh_mid - grid_span * T(0.5)

    # Use byte-addressable Array{Bool, 3} during multi-threaded writes (100% race-free),
    # then pack into BitArray{3} in a single vectorized pass
    dense_grid = zeros(Bool, res_x, res_y, res_z)
    z_start    = corner[3] - dz
    ray_dir    = SVector{3, T}(zero(T), zero(T), one(T))
    eps_step   = dz * T(1e-3)
    dedup_tol  = dz * T(1e-2)

    @info "Voxelizing mesh into $(res_x)×$(res_y)×$(res_z) BitArray grid (dx=$(round(dx; sigdigits=4)))..."
    # 3 small, non-axis-aligned sub-voxel offsets inside the voxel footprint.
    # Avoids landing on CAD-aligned triangle edges and breaks edge-crack ties.
    ray_offsets = (
        (dx * T(0.137), dy * T(0.271)),
        (dx * T(-0.293), dy * T(0.119)),
        (dx * T(0.156), dy * T(-0.341)),
    )

    Threads.@threads for j in 1:res_y
        hits       = T[]
        clean_hits = T[]
        votes      = zeros(UInt8, res_z)
        y_base     = corner[2] + (T(j) - T(0.5)) * dy

        for i in 1:res_x
            x_base = corner[1] + (T(i) - T(0.5)) * dx
            fill!(votes, UInt8(0))

            for (ox, oy) in ray_offsets
                x = x_base + ox
                y = y_base + oy
                empty!(hits)

                curr_z = z_start
                while true
                    ray = Raycore.Ray(o = Point3{T}(x, y, curr_z), d = ray_dir)
                    hit_found, _, distance, _, _ = Raycore.closest_hit(bvh, ray)
                    hit_found || break

                    z_hit = curr_z + T(distance)
                    push!(hits, z_hit)
                    curr_z = z_hit + eps_step
                end

                if length(hits) >= 2
                    sort!(hits)
                    empty!(clean_hits)
                    push!(clean_hits, hits[1])
                    for h_idx in 2:length(hits)
                        if (hits[h_idx] - clean_hits[end]) > dedup_tol
                            push!(clean_hits, hits[h_idx])
                        end
                    end

                    n_clean = length(clean_hits)
                    for m in 1:2:(n_clean - 1)
                        k_min = clamp(ceil(Int,  (clean_hits[m]     - corner[3]) / dz + T(0.5)), 2, res_z - 1)
                        k_max = clamp(floor(Int, (clean_hits[m + 1] - corner[3]) / dz + T(0.5)), 2, res_z - 1)
                        @inbounds for k in k_min:k_max
                            votes[k] += UInt8(1)
                        end
                    end
                end
            end

            @inbounds for k in 2:(res_z - 1)
                if votes[k] >= UInt8(2)
                    dense_grid[i, j, k] = true
                end
            end
        end
    end


    grid = BitArray(dense_grid)
    voxel_spacing = (dx, dy, dz)

    thickness = fullres ? compute_subvoxel_thickness_f32(grid, bvh, corner, Float32(dx)) : compute_halfres_thickness(grid)
    return VoxelData(grid, thickness, voxel_spacing, corner)
end



"""
    edt_1d_parabolic!(f, d, v, z, n, inf_sq)

Felzenszwalb-Huttenlocher 1D exact squared Euclidean distance transform in-place.
Uses `Int64` 1D scratch buffers so `d[q] = diff^2 + f[v[k]]` can never overflow.
"""
edt_1d_parabolic!(
    f::Vector{Int64},
    d::Vector{Int64},
    v::Vector{Int32},
    z::Vector{Float64},
    n::Int,
    inf_sq::Int64
) = edt_1d_parabolic_strided!(f, d, v, z, n, 1, inf_sq)

function _edt_axis_sweep!(
    r_sq::Array{UInt16, 3},
    mask,
    axis::Int,
    stride::Int,
    min_val::Int64,
    inf_sq::Int64
)
    nx, ny, nz = size(r_sq)
    max_u16 = Int64(typemax(UInt16))
    n_line  = axis == 2 ? ny : nz
    n_outer = axis == 2 ? nz : ny

    Threads.@threads for outer in 1:n_outer
        f = Vector{Int64}(undef, n_line)
        d = Vector{Int64}(undef, n_line)
        v = Vector{Int32}(undef, n_line)
        z = Vector{Float64}(undef, n_line + 1)

        @inbounds for i in 1:nx
            any_solid = false
            for m in 1:n_line
                j, k = axis == 2 ? (m, outer) : (outer, m)
                is_solid = mask === nothing ? (r_sq[i, j, k] > UInt16(0)) : mask[i, j, k]
                if is_solid
                    val = Int64(r_sq[i, j, k])
                    f[m] = val == max_u16 ? inf_sq : val
                    any_solid = true
                else
                    f[m] = Int64(0)
                end
            end
            any_solid || continue

            edt_1d_parabolic_strided!(f, d, v, z, n_line, stride, inf_sq)
            for m in 1:n_line
                j, k = axis == 2 ? (m, outer) : (outer, m)
                if mask === nothing || mask[i, j, k]
                    r_sq[i, j, k] = UInt16(clamp(d[m], min_val, max_u16))
                end
            end
        end
    end
end

@inline function _ridge_clamp_val(v::UInt16, min_val::Int64, max_u16::Int64)::UInt16
    return UInt16(clamp(Int64(v), min_val, max_u16))
end
@inline function _ridge_clamp_val(v::Float32, min_val::Int64, ::Int64)::Float32
    return max(v, Float32(min_val))
end

function _ridge_1d_pass!(
    line_val::Vector{T},
    line_act::Vector{Bool},
    line_mask::Vector{Bool},
    dq_val::Vector{T},
    dq_end::Vector{Int},
    n::Int,
    inv_stride::Float64,
    min_val::Int64,
    max_u16::Int64,
    min_ridge::T
) where {T<:Union{UInt16, Float32}}
    # Forward pass
    head = 1
    tail = 0
    @inbounds for i in 1:n
        if !line_mask[i]
            head = 1
            tail = 0
            continue
        end
        while head <= tail && dq_end[head] < i
            head += 1
        end
        if line_act[i]
            v = line_val[i]
            if v > min_ridge
                u_val = _ridge_clamp_val(v, min_val, max_u16)
                rad = ceil(Int, sqrt(Float64(v)) * inv_stride)
                end_i = i + rad
                while head <= tail && dq_val[tail] <= u_val
                    tail -= 1
                end
                tail += 1
                dq_val[tail] = u_val
                dq_end[tail] = end_i
            end
        end
        if head <= tail && dq_val[head] > line_val[i]
            line_val[i] = dq_val[head]
            line_act[i] = true
        end
    end

    # Backward pass
    head = 1
    tail = 0
    @inbounds for i in n:-1:1
        if !line_mask[i]
            head = 1
            tail = 0
            continue
        end
        while head <= tail && dq_end[head] > i
            head += 1
        end
        if line_act[i]
            v = line_val[i]
            if v > min_ridge
                u_val = _ridge_clamp_val(v, min_val, max_u16)
                rad = ceil(Int, sqrt(Float64(v)) * inv_stride)
                end_i = i - rad
                while head <= tail && dq_val[tail] <= u_val
                    tail -= 1
                end
                tail += 1
                dq_val[tail] = u_val
                dq_end[tail] = end_i
            end
        end
        if head <= tail && dq_val[head] > line_val[i]
            line_val[i] = dq_val[head]
            line_act[i] = true
        end
    end
end

function _ridge_propagate_thickness!(
    r_sq::Array{T, 3},
    mask,
    stride::Int,
    min_val::Int64
) where {T<:Union{UInt16, Float32}}
    nx, ny, nz = size(r_sq)
    max_u16 = Int64(typemax(UInt16))
    inv_stride = 1.0 / Float64(stride)
    min_ridge = T === UInt16 ? UInt16(1) : Float32(0.25)
    thick_r_sq = copy(r_sq)
    active = falses(nx, ny, nz)

    # Identify ridge voxels (local maxima along at least one axis)
    Threads.@threads for k in 2:(nz - 1)
        @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
            rsq = r_sq[i, j, k]
            rsq <= min_ridge && continue
            is_ridge = (rsq >= r_sq[i-1, j, k] && rsq >= r_sq[i+1, j, k]) ||
                       (rsq >= r_sq[i, j-1, k] && rsq >= r_sq[i, j+1, k]) ||
                       (rsq >= r_sq[i, j, k-1] && rsq >= r_sq[i, j, k+1])
            if is_ridge
                active[i, j, k] = true
            end
        end
    end

    # Separable 3-pass O(N) L∞ ridge propagation (bounded by `mask` to never cross air)
    # Pass 1: X-axis
    Threads.@threads for k in 1:nz
        lv = Vector{T}(undef, nx)
        la = Vector{Bool}(undef, nx)
        lm = Vector{Bool}(undef, nx)
        dqv = Vector{T}(undef, nx)
        dqe = Vector{Int}(undef, nx)
        @inbounds for j in 1:ny
            any_act = false
            for i in 1:nx
                lv[i] = thick_r_sq[i, j, k]
                a = active[i, j, k]
                la[i] = a
                lm[i] = mask[i, j, k]
                any_act |= a
            end
            any_act || continue
            _ridge_1d_pass!(lv, la, lm, dqv, dqe, nx, inv_stride, min_val, max_u16, min_ridge)
            for i in 1:nx
                thick_r_sq[i, j, k] = lv[i]
                active[i, j, k] = la[i]
            end
        end
    end

    # Pass 2: Y-axis
    Threads.@threads for k in 1:nz
        lv = Vector{T}(undef, ny)
        la = Vector{Bool}(undef, ny)
        lm = Vector{Bool}(undef, ny)
        dqv = Vector{T}(undef, ny)
        dqe = Vector{Int}(undef, ny)
        @inbounds for i in 1:nx
            any_act = false
            for j in 1:ny
                lv[j] = thick_r_sq[i, j, k]
                a = active[i, j, k]
                la[j] = a
                lm[j] = mask[i, j, k]
                any_act |= a
            end
            any_act || continue
            _ridge_1d_pass!(lv, la, lm, dqv, dqe, ny, inv_stride, min_val, max_u16, min_ridge)
            for j in 1:ny
                thick_r_sq[i, j, k] = lv[j]
                active[i, j, k] = la[j]
            end
        end
    end

    # Pass 3: Z-axis
    Threads.@threads for j in 1:ny
        lv = Vector{T}(undef, nz)
        la = Vector{Bool}(undef, nz)
        lm = Vector{Bool}(undef, nz)
        dqv = Vector{T}(undef, nz)
        dqe = Vector{Int}(undef, nz)
        @inbounds for i in 1:nx
            any_act = false
            for k in 1:nz
                lv[k] = thick_r_sq[i, j, k]
                a = active[i, j, k]
                la[k] = a
                lm[k] = mask[i, j, k]
                any_act |= a
            end
            any_act || continue
            _ridge_1d_pass!(lv, la, lm, dqv, dqe, nz, inv_stride, min_val, max_u16, min_ridge)
            for k in 1:nz
                thick_r_sq[i, j, k] = lv[k]
            end
        end
    end

    # Post-ridge cleanup: promote isolated r_sq <= 2 staircasing/tip voxels from 3×3×3 solid neighbors
    # (2 passes, zero full-grid copy, race-free via per-thread update lists)
    thr_updates = [Tuple{Int, T}[] for _ in 1:Threads.maxthreadid()]
    cleanup_thresh = T(2)
    for _ in 1:2
        foreach(empty!, thr_updates)
        Threads.@threads for k in 1:nz
            tid = Threads.threadid()
            local_upd = thr_updates[tid]
            k_lo, k_hi = max(1, k - 1), min(nz, k + 1)
            @inbounds for j in 1:ny
                j_lo, j_hi = max(1, j - 1), min(ny, j + 1)
                for i in 1:nx
                    mask[i, j, k] || continue
                    cur = thick_r_sq[i, j, k]
                    cur > cleanup_thresh && continue

                    best = cur
                    i_lo, i_hi = max(1, i - 1), min(nx, i + 1)
                    for kk in k_lo:k_hi, jj in j_lo:j_hi, ii in i_lo:i_hi
                        if mask[ii, jj, kk]
                            v = thick_r_sq[ii, jj, kk]
                            v > best && (best = v)
                        end
                    end
                    if best > cur
                        lin = i + (j - 1) * nx + (k - 1) * nx * ny
                        push!(local_upd, (lin, best))
                    end
                end
            end
        end
        any_upd = false
        @inbounds for local_upd in thr_updates
            isempty(local_upd) && continue
            any_upd = true
            for (lin, v) in local_upd
                thick_r_sq[lin] = v
            end
        end
        any_upd || break
    end

    return thick_r_sq
end

@inline function _godunov_dist_unit(tx::Float32, ty::Float32, tz::Float32)::Float32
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
    disc3 = s3 * s3 - 3.0f0 * (t1 * t1 + t2 * t2 + t3 * t3 - 1.0f0)
    if disc3 >= 0.0f0
        return (s3 + sqrt(disc3)) / 3.0f0
    end
    return d1
end

"""
    compute_subvoxel_thickness_f32(voxel_grid, bvh, corner, dx::Float32) -> Array{Float32, 3}

Computes sub-voxel squared inscribed-sphere local thickness in `Float32` voxel units:
1. Probes 6 axis rays from each boundary-shell solid voxel against `bvh` to recover the
   continuous tangent-plane surface distance `1 / sqrt(∑ 1/d_axis²)`.
2. Propagates `|∇D| = 1` inward via 4 alternating 3D Godunov Fast Sweeping passes.
3. Applies `_ridge_propagate_thickness!` (`O(N)` separable `L∞` ridge propagation + cleanup).
"""
function compute_subvoxel_thickness_f32(
    voxel_grid::BitArray{3},
    bvh,
    corner,
    dx::Float32
)
    nx, ny, nz = size(voxel_grid)
    ox, oy, oz = Float32(corner[1]), Float32(corner[2]), Float32(corner[3])
    D = fill(Inf32, nx, ny, nz)
    is_boundary = falses(nx, ny, nz)

    dirs = (
        SVector{3, Float32}( 1,  0,  0), SVector{3, Float32}(-1,  0,  0),
        SVector{3, Float32}( 0,  1,  0), SVector{3, Float32}( 0, -1,  0),
        SVector{3, Float32}( 0,  0,  1), SVector{3, Float32}( 0,  0, -1),
    )
    max_probe = 2.0f0 * dx

    Threads.@threads for k in 2:(nz - 1)
        @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
            voxel_grid[i, j, k] || continue
            on_bnd = !(voxel_grid[i-1, j, k] && voxel_grid[i+1, j, k] &&
                       voxel_grid[i, j-1, k] && voxel_grid[i, j+1, k] &&
                       voxel_grid[i, j, k-1] && voxel_grid[i, j, k+1])
            on_bnd || continue
            is_boundary[i, j, k] = true

            orig = Point3f(ox + (i - 0.5f0) * dx, oy + (j - 0.5f0) * dx, oz + (k - 0.5f0) * dx)
            inv_d2 = 0.0f0
            for axis in 1:3
                d_min = Inf32
                for sgn in 0:1
                    ray = Raycore.Ray(o = orig, d = dirs[2 * (axis - 1) + sgn + 1])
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

    sweeps = (
        (2:(nx - 1), 2:(ny - 1), 2:(nz - 1)),
        ((nx - 1):-1:2, (ny - 1):-1:2, (nz - 1):-1:2),
        (2:(nx - 1), (ny - 1):-1:2, 2:(nz - 1)),
        ((nx - 1):-1:2, 2:(ny - 1), (nz - 1):-1:2),
    )
    for (ir, jr, kr) in sweeps
        @inbounds for k in kr, j in jr, i in ir
            (voxel_grid[i, j, k] && !is_boundary[i, j, k]) || continue
            tx = min(voxel_grid[i-1, j, k] ? D[i-1, j, k] : Inf32, voxel_grid[i+1, j, k] ? D[i+1, j, k] : Inf32)
            ty = min(voxel_grid[i, j-1, k] ? D[i, j-1, k] : Inf32, voxel_grid[i, j+1, k] ? D[i, j+1, k] : Inf32)
            tz = min(voxel_grid[i, j, k-1] ? D[i, j, k-1] : Inf32, voxel_grid[i, j, k+1] ? D[i, j, k+1] : Inf32)
            d_new = _godunov_dist_unit(tx, ty, tz)
            if d_new < D[i, j, k]
                D[i, j, k] = d_new
            end
        end
    end

    r_sq = zeros(Float32, nx, ny, nz)
    Threads.@threads for k in 2:(nz - 1)
        @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
            (voxel_grid[i, j, k] && isfinite(D[i, j, k])) || continue
            d_self = D[i, j, k]
            r_eff = d_self
            # Recover sub-voxel midplane half-thickness when the medial axis lies between voxel centers
            for (ni, nj, nk) in ((i-1,j,k), (i+1,j,k), (i,j-1,k), (i,j+1,k), (i,j,k-1), (i,j,k+1))
                if voxel_grid[ni, nj, nk] && isfinite(D[ni, nj, nk])
                    d_nb = D[ni, nj, nk]
                    if d_self >= d_nb
                        r_cand = 0.5f0 * (d_self + d_nb + 1.0f0)
                        r_cand > r_eff && (r_eff = r_cand)
                    end
                end
            end
            r_sq[i, j, k] = r_eff * r_eff
        end
    end

    return _ridge_propagate_thickness!(r_sq, voxel_grid, 1, Int64(0))
end

"""
    compute_squared_thickness_u16(voxel_grid)

Computes the exact 3D Euclidean Distance Transform and Hildebrand–Rüegsegger
inscribed-sphere local thickness directly in squared voxel units (`UInt16`),
skipping empty 1D rows/columns/pillars in all three EDT passes and discarding
the temporary boundary distance buffer upon completion.
"""
function compute_squared_thickness_u16(voxel_grid)
    nx, ny, nz = size(voxel_grid)
    INF_SQ = Int64(nx)^2 + Int64(ny)^2 + Int64(nz)^2 + Int64(1)
    MAX_U16 = Int64(typemax(UInt16))

    r_sq = zeros(UInt16, nx, ny, nz)

    # Pass 1: Transform along X (per Y-Z row, multi-threaded, skipping empty rows)
    Threads.@threads for k in 1:nz
        f = Vector{Int64}(undef, nx)
        d = Vector{Int64}(undef, nx)
        v = Vector{Int32}(undef, nx)
        z = Vector{Float64}(undef, nx + 1)

        @inbounds for j in 1:ny
            any_solid = false
            for i in 1:nx
                if voxel_grid[i, j, k]
                    f[i] = INF_SQ
                    any_solid = true
                else
                    f[i] = Int64(0)
                end
            end
            any_solid || continue

            edt_1d_parabolic!(f, d, v, z, nx, INF_SQ)
            for i in 1:nx
                r_sq[i, j, k] = UInt16(clamp(d[i], Int64(0), MAX_U16))
            end
        end
    end

    # Passes 2 & 3: Transform along Y and Z
    _edt_axis_sweep!(r_sq, nothing, 2, 1, Int64(0), INF_SQ)
    _edt_axis_sweep!(r_sq, nothing, 3, 1, Int64(0), INF_SQ)

    # Inscribed-Sphere Local Thickness (Hildebrand–Rüegsegger) in pure integer squared units
    return _ridge_propagate_thickness!(r_sq, voxel_grid, 1, Int64(0))
end



"""
    edt_1d_parabolic_strided!(f, d, v, z, n, stride::Int, inf_val::Int64)

1D Felzenszwalb–Huttenlocher parabolic EDT where adjacent array elements are separated
by `stride` fine-voxel units (so squared distance between index `p` and `q` is `(stride * (p - q))²`).
"""
function edt_1d_parabolic_strided!(
    f::Vector{Int64},
    d::Vector{Int64},
    v::Vector{Int32},
    z::Vector{Float64},
    n::Int,
    stride::Int,
    inf_val::Int64
)
    has_boundary = false
    @inbounds for q in 1:n
        if f[q] < inf_val
            has_boundary = true
            break
        end
    end
    if !has_boundary
        @inbounds for q in 1:n
            d[q] = inf_val
        end
        return nothing
    end

    s2 = Int64(stride) * Int64(stride)
    inv_2s2 = 1.0 / (2.0 * Float64(s2))

    k = 1
    @inbounds begin
        v[1] = Int32(1)
        z[1] = -Inf
        z[2] = Inf

        for q in 2:n
            fq = f[q]
            fq >= inf_val && continue

            vk = Int(v[k])
            s = ((fq + s2 * Int64(q) * Int64(q)) - (f[vk] + s2 * Int64(vk) * Int64(vk))) * inv_2s2 / Float64(q - vk)
            while s <= z[k]
                k -= 1
                vk = Int(v[k])
                s = ((fq + s2 * Int64(q) * Int64(q)) - (f[vk] + s2 * Int64(vk) * Int64(vk))) * inv_2s2 / Float64(q - vk)
            end
            k += 1
            v[k] = Int32(q)
            z[k] = s
            z[k + 1] = Inf
        end

        k = 1
        for q in 1:n
            while z[k + 1] < Float64(q)
                k += 1
            end
            vk = Int(v[k])
            diff = Int64(q - vk)
            d[q] = s2 * diff * diff + f[vk]
        end
    end
    return nothing
end

function compute_halfres_thickness(grid::BitArray{3})
    full_dims = size(grid)
    fnx, fny, fnz = full_dims
    cnx, cny, cnz = cld(fnx, 2), cld(fny, 2), cld(fnz, 2)

    INF_SQ  = Int64(fnx)^2 + Int64(fny)^2 + Int64(fnz)^2 + Int64(1)
    MAX_U16 = Int64(typemax(UInt16))

    r_sq        = zeros(UInt16, cnx, cny, cnz)
    coarse_mask = falses(cnx, cny, cnz)

    # Pass 1: Full-resolution X-EDT, strided into coarse (cnx, cny, cnz)
    # A coarse 2x2x2 block is interior-solid iff > 4 of its 8 fine voxels are solid
    # (so a 1-voxel exterior air margin in grid remains an air boundary in coarse_mask)
    Threads.@threads for ck in 1:cnz
        f = Vector{Int64}(undef, fnx)
        d = Vector{Int64}(undef, fnx)
        v = Vector{Int32}(undef, fnx)
        z = Vector{Float64}(undef, fnx + 1)

        k0, k1 = 2ck - 1, min(2ck, fnz)
        @inbounds for cj in 1:cny
            j0, j1 = 2cj - 1, min(2cj, fny)

            for ci in 1:cnx
                i0, i1 = 2ci - 1, min(2ci, fnx)
                solid_cnt = 0
                for fk in k0:k1, fj in j0:j1, fi in i0:i1
                    solid_cnt += Int(grid[fi, fj, fk])
                end
                is_solid = solid_cnt > 4
                coarse_mask[ci, cj, ck] = is_solid
                r_sq[ci, cj, ck] = is_solid ? typemax(UInt16) : UInt16(0)
            end

            for fk in k0:k1, fj in j0:j1
                any_solid = false
                for fi in 1:fnx
                    if grid[fi, fj, fk]
                        f[fi] = INF_SQ
                        any_solid = true
                    else
                        f[fi] = Int64(0)
                    end
                end
                any_solid || continue

                edt_1d_parabolic_strided!(f, d, v, z, fnx, 1, INF_SQ)

                for ci in 1:cnx
                    coarse_mask[ci, cj, ck] || continue
                    i0, i1 = 2ci - 1, min(2ci, fnx)

                    s0 = grid[i0, fj, fk]
                    s1 = (i1 > i0) && grid[i1, fj, fk]
                    (s0 || s1) || continue

                    d_x = (s0 && s1) ? max(d[i0], d[i1]) :
                          s0         ? d[i0] : d[i1]

                    u_x = UInt16(clamp(max(d_x, Int64(1)), Int64(1), MAX_U16))
                    if u_x < r_sq[ci, cj, ck]
                        r_sq[ci, cj, ck] = u_x
                    end
                end
            end
        end
    end

    # Passes 2 & 3: Y- and Z-axes on coarse grid with stride = 2 (in fine squared-voxel units)
    _edt_axis_sweep!(r_sq, coarse_mask, 2, 2, Int64(1), INF_SQ)
    _edt_axis_sweep!(r_sq, coarse_mask, 3, 2, Int64(1), INF_SQ)

    # 4. Hildebrand–Rüegsegger ridge propagation (each coarse step = 2 fine voxels)
    thick_coarse = _ridge_propagate_thickness!(r_sq, coarse_mask, 2, Int64(1))
    return HalfResThickness(thick_coarse, full_dims)
end



@inline function _voxel_dist_sq(
    i::Int, j::Int, k::Int,
    px::T, py::T, pz::T,
    ox::T, oy::T, oz::T,
    dx::T, dy::T, dz::T
) where {T}
    vx = ox + (T(i) - T(0.5)) * dx
    vy = oy + (T(j) - T(0.5)) * dy
    vz = oz + (T(k) - T(0.5)) * dz
    return (vx - px)^2 + (vy - py)^2 + (vz - pz)^2
end

function _nearest_solid_in_bounds(
    grid::BitArray{3},
    px::T, py::T, pz::T,
    ox::T, oy::T, oz::T,
    dx::T, dy::T, dz::T,
    i_rng::UnitRange{Int}, j_rng::UnitRange{Int}, k_rng::UnitRange{Int},
    best_d2::T, best_idx::CartesianIndex{3};
    shell_center::Union{Nothing, Tuple{Int, Int, Int, Int}} = nothing
) where {T}
    @inbounds for k in k_rng, j in j_rng, i in i_rng
        if shell_center !== nothing
            i0, j0, k0, r = shell_center
            (abs(i - i0) == r || abs(j - j0) == r || abs(k - k0) == r) || continue
        end
        grid[i, j, k] || continue
        d2 = _voxel_dist_sq(i, j, k, px, py, pz, ox, oy, oz, dx, dy, dz)
        if d2 < best_d2
            best_d2 = d2
            best_idx = CartesianIndex(i, j, k)
        end
    end
    return best_d2, best_idx
end

@inline function _dda_axis_init(p_c::T, o_c::T, d_c::T, rd_c::T, idx::Int) where {T}
    step = rd_c > zero(T) ? 1 : (rd_c < zero(T) ? -1 : 0)
    t_delta = step != 0 ? abs(d_c / rd_c) : T(Inf)
    t_max = step > 0 ? ((o_c + T(idx) * d_c) - p_c) / rd_c :
            step < 0 ? ((o_c + T(idx - 1) * d_c) - p_c) / rd_c : T(Inf)
    return step, t_delta, t_max
end

# Locate nearest interior solid voxel to each gate coordinate via O(1) direct index
# lookup followed by an expanding spherical/cubic shell search
function find_nearest_interior_voxel(pos, voxeldata::VoxelData{T}) where T
    ox, oy, oz = voxeldata.corner
    voxel_grid = voxeldata.grid
    dx, dy, dz = voxeldata.voxel_spacing
    nx, ny, nz = size(voxel_grid)
    px, py, pz = T(pos[1]), T(pos[2]), T(pos[3])

    # Direct index mapping (voxel centers sit at origin + (idx - 0.5) * spacing)
    i0 = clamp(round(Int, (px - ox) / dx + T(0.5)), 1, nx)
    j0 = clamp(round(Int, (py - oy) / dy + T(0.5)), 1, ny)
    k0 = clamp(round(Int, (pz - oz) / dz + T(0.5)), 1, nz)

    # Fast-path: target voxel itself is inside the solid
    @inbounds if voxel_grid[i0, j0, k0]
        return CartesianIndex(i0, j0, k0)
    end

    # Expand outward in concentric shells r = 1, 2, ... up to a local search radius
    max_shell = min(max(nx, ny, nz), 32)
    best_idx = CartesianIndex(i0, j0, k0)
    best_dist_sq = T(Inf)

    for r in 1:max_shell
        best_dist_sq, best_idx = _nearest_solid_in_bounds(
            voxel_grid, px, py, pz, ox, oy, oz, dx, dy, dz,
            max(1, i0 - r):min(nx, i0 + r),
            max(1, j0 - r):min(ny, j0 + r),
            max(1, k0 - r):min(nz, k0 + r),
            best_dist_sq, best_idx;
            shell_center = (i0, j0, k0, r)
        )

        # Once we find at least one hit in shell r, check one more shell (r + 1) to guarantee
        # true Euclidean closest match across corners/anisotropic spacings, then return
        if isfinite(best_dist_sq)
            r_next = r + 1
            if r_next <= max_shell
                best_dist_sq, best_idx = _nearest_solid_in_bounds(
                    voxel_grid, px, py, pz, ox, oy, oz, dx, dy, dz,
                    max(1, i0 - r_next):min(nx, i0 + r_next),
                    max(1, j0 - r_next):min(ny, j0 + r_next),
                    max(1, k0 - r_next):min(nz, k0 + r_next),
                    best_dist_sq, best_idx;
                    shell_center = (i0, j0, k0, r_next)
                )
            end
            return best_idx
        end
    end

    # Fallback full-grid scan only if gate was placed > 32 voxels away from any solid
    _, best_idx = _nearest_solid_in_bounds(
        voxel_grid, px, py, pz, ox, oy, oz, dx, dy, dz,
        1:nx, 1:ny, 1:nz, best_dist_sq, best_idx
    )
    return best_idx
end


# # Physical wall thickness h at voxel (i, j, k):
# @inline get_thickness(thick_r_sq::Array{UInt16, 3}, i, j, k, dx::T) where {T<:AbstractFloat} =
#     T(2) * sqrt(T(thick_r_sq[i, j, k])) * dx

# # Bonus: Eikonal Hele-Shaw speed F = h² needs NO sqrt() at all!
# # Since h = 2 * sqrt(r_sq) * dx,  h² = 4 * r_sq * dx²
# @inline get_hele_shaw_speed(thick_r_sq::Array{UInt16, 3}, i, j, k, dx::T) where {T<:AbstractFloat} =
#     T(4) * T(thick_r_sq[i, j, k]) * (dx * dx)




"""
    find_closest_interior_voxel(ray, meshdata, voxeldata; max_march_dist=nothing)

1. Casts `ray` against `meshdata.tlas` to find the closest surface hit point `p_hit`.
2. Traverses `voxeldata.grid` along `ray.d` from `p_hit` inward using exact 3D DDA
   voxel stepping until it enters the first interior solid voxel (`true`).

Returns `(; voxel_idx::CartesianIndex{3}, hit_point::SVector{3, T}, hit_found::Bool)`
or `nothing` if the ray misses the mesh or passes through without hitting a solid voxel.
"""
function find_closest_interior_voxel(
    ray::Raycore.AbstractRay,
    meshdata::MeshData,
    voxeldata::VoxelData;
    max_march_dist::Union{Nothing, Real} = nothing
)
    bvh  = meshdata.tlas
    grid = voxeldata.grid

    
    spacing = voxeldata.voxel_spacing
    corner  = voxeldata.corner

    T = float(promote_type(eltype(ray.o), eltype(ray.d), eltype(spacing), eltype(corner)))
    nx, ny, nz = size(grid)

    dx, dy, dz = T(spacing[1]), T(spacing[2]), T(spacing[3])
    ox, oy, oz = T(corner[1]),  T(corner[2]),  T(corner[3])

    # 1. Raycast against the surface BVH to find the surface entry point
    hit_found, _, dist, _, _ = Raycore.closest_hit(bvh, ray)
    hit_found || return nothing

    ro = SVector{3, T}(ray.o)
    rd = normalize(SVector{3, T}(ray.d))
    p_hit = ro + rd * T(dist)

    # Maximum distance to march inside the voxel grid (defaults to grid diagonal)
    max_dist = isnothing(max_march_dist) ?
        sqrt((nx * dx)^2 + (ny * dy)^2 + (nz * dz)^2) : T(max_march_dist)

    # 2. Initialize 3D DDA traversal at `p_hit`
    # Voxel (i, j, k) occupies [ox + (i-1)*dx, ox + i*dx] × ...
    gx = (p_hit[1] - ox) / dx
    gy = (p_hit[2] - oy) / dy
    gz = (p_hit[3] - oz) / dz

    i = clamp(floor(Int, gx) + 1, 1, nx)
    j = clamp(floor(Int, gy) + 1, 1, ny)
    k = clamp(floor(Int, gz) + 1, 1, nz)

    # Fast-path: `p_hit` already falls directly inside an interior voxel
    @inbounds if grid[i, j, k]
        return (; voxel_idx = CartesianIndex(i, j, k), hit_point = p_hit, hit_found = true)
    end

    # Step directions (+1 or -1), parametric t increments, and first boundary distances
    step_x, t_delta_x, t_max_x = _dda_axis_init(p_hit[1], ox, dx, rd[1], i)
    step_y, t_delta_y, t_max_y = _dda_axis_init(p_hit[2], oy, dy, rd[2], j)
    step_z, t_delta_z, t_max_z = _dda_axis_init(p_hit[3], oz, dz, rd[3], k)

    # 3. Walk voxel-by-voxel along `rd` until entering the first `true` voxel
    t_curr = zero(T)
    @inbounds while t_curr <= max_dist
        if t_max_x < t_max_y
            if t_max_x < t_max_z
                t_curr = t_max_x
                i += step_x
                t_max_x += t_delta_x
            else
                t_curr = t_max_z
                k += step_z
                t_max_z += t_delta_z
            end
        else
            if t_max_y < t_max_z
                t_curr = t_max_y
                j += step_y
                t_max_y += t_delta_y
            else
                t_curr = t_max_z
                k += step_z
                t_max_z += t_delta_z
            end
        end

        (1 <= i <= nx && 1 <= j <= ny && 1 <= k <= nz) || break

        if grid[i, j, k]
            return (; voxel_idx = CartesianIndex(i, j, k), hit_point = p_hit, hit_found = true)
        end
    end

    # 4. Grazing-ray fallback: if the ray skimmed a thin edge/corner without entering a voxel center,
    #    check the 3×3×3 neighborhood around the initial surface hit voxel
    i0 = clamp(floor(Int, gx) + 1, 1, nx)
    j0 = clamp(floor(Int, gy) + 1, 1, ny)
    k0 = clamp(floor(Int, gz) + 1, 1, nz)
    best_d2, best_idx = _nearest_solid_in_bounds(
        grid, p_hit[1], p_hit[2], p_hit[3], ox, oy, oz, dx, dy, dz,
        max(1, i0 - 1):min(nx, i0 + 1),
        max(1, j0 - 1):min(ny, j0 + 1),
        max(1, k0 - 1):min(nz, k0 + 1),
        T(Inf), CartesianIndex(i0, j0, k0)
    )

    return isfinite(best_d2) ?
        (; voxel_idx = best_idx, hit_point = p_hit, hit_found = true) :
        nothing
end





# Helper to extract world coordinates of all `true` voxels in any BitArray{3} mask
function mask_points(mask::BitArray{3}, spacing, corner)
    pts = Point3f[]
    for idx in findall(mask)
        i, j, k = Tuple(idx)
        push!(pts, Point3f(
            corner[1] + (i - 0.5f0) * spacing[1],
            corner[2] + (j - 0.5f0) * spacing[2],
            corner[3] + (k - 0.5f0) * spacing[3]
        ))
    end
    return pts
end


"""
    gates_to_voxels(
        gates::AbstractVector{ValveGate},
        voxeldata;
        fallback_search_radius_vox::Int = 3
    ) -> Vector{CartesianIndex{3}}

Maps a vector of `ValveGate`s onto active interior solid voxels in `voxeldata.grid`.
- Collects all solid voxels within `gate.radius` of `gate.position`.
- If `gate.radius == 0` or no solid voxel lies strictly within `gate.radius` (e.g., when
  picking directly on a surface triangle), snaps to the nearest solid voxel within
  `fallback_search_radius_vox`.
"""
function gates_to_voxels(
    gates::AbstractVector{ValveGate},
    voxeldata::VoxelData;
    fallback_search_radius_vox::Int = 3
)
    grid = voxeldata.grid
    nx, ny, nz = size(grid)

    spacing_raw = voxeldata.voxel_spacing
    corner_raw  = voxeldata.corner

    dx, dy, dz = Float32(spacing_raw[1]), Float32(spacing_raw[2]), Float32(spacing_raw[3])
    ox, oy, oz = Float32(corner_raw[1]),  Float32(corner_raw[2]),  Float32(corner_raw[3])

    gate_voxels = CartesianIndex{3}[]
    seen = Set{CartesianIndex{3}}()

    for gate in gates
        gx, gy, gz = gate.position[1], gate.position[2], gate.position[3]

        # Continuous voxel index corresponding to voxel centers at ox + (i - 0.5) * dx
        fi = (gx - ox) / dx + 0.5f0
        fj = (gy - oy) / dy + 0.5f0
        fk = (gz - oz) / dz + 0.5f0

        found_any = false
        r = max(gate.radius, 0.0f0)
        r2 = r * r

        if r > 0.0f0
            rx_vox = ceil(Int, r / dx) + 1
            ry_vox = ceil(Int, r / dy) + 1
            rz_vox = ceil(Int, r / dz) + 1

            ic, jc, kc = round(Int, fi), round(Int, fj), round(Int, fk)
            i_lo, i_hi = max(1, ic - rx_vox), min(nx, ic + rx_vox)
            j_lo, j_hi = max(1, jc - ry_vox), min(ny, jc + ry_vox)
            k_lo, k_hi = max(1, kc - rz_vox), min(nz, kc + rz_vox)

            @inbounds for k in k_lo:k_hi, j in j_lo:j_hi, i in i_lo:i_hi
                grid[i, j, k] || continue
                d2 = _voxel_dist_sq(i, j, k, gx, gy, gz, ox, oy, oz, dx, dy, dz)

                if d2 <= r2
                    c = CartesianIndex(i, j, k)
                    if !(c in seen)
                        push!(seen, c)
                        push!(gate_voxels, c)
                    end
                    found_any = true
                end
            end
        end

        # Fallback: snap to nearest solid voxel (handles radius == 0 or surface-picked points)
        if !found_any
            ic = clamp(round(Int, fi), 1, nx)
            jc = clamp(round(Int, fj), 1, ny)
            kc = clamp(round(Int, fk), 1, nz)

            best_d2 = Inf32
            best_c = CartesianIndex(0, 0, 0)

            for rad in 0:fallback_search_radius_vox
                best_d2, best_c = _nearest_solid_in_bounds(
                    grid, gx, gy, gz, ox, oy, oz, dx, dy, dz,
                    max(1, ic - rad):min(nx, ic + rad),
                    max(1, jc - rad):min(ny, jc + rad),
                    max(1, kc - rad):min(nz, kc + rad),
                    best_d2, best_c
                )
                isfinite(best_d2) && break
            end

            if isfinite(best_d2) && !(best_c in seen)
                push!(seen, best_c)
                push!(gate_voxels, best_c)
            end
        end
    end

    return gate_voxels
end




"""
    get_a33(a11, a22)

Reconstructs the 6th symmetric Fiber Orientation Tensor component `a33` from the
unit-trace identity `a11 + a22 + a33 = 1`, clamped at zero against `Float32` round-off.
"""
@inline get_a33(a11::T, a22::T) where {T<:AbstractFloat} = max(zero(T), one(T) - a11 - a22)





@inline function voxel_gradient_at(
    i::Int, j::Int, k::Int,
    fill_time::AbstractArray{T1, 3},
    grid::AbstractArray{Bool, 3},
    dx::T, dy::T, dz::T
) where {T1<:Real, T<:AbstractFloat}
    nx, ny, nz = size(grid)
    @inbounds begin
        (grid[i, j, k] && isfinite(fill_time[i, j, k])) || return zero(SVector{3, T})
        tc = T(fill_time[i, j, k])

        xm = i > 1  && grid[i-1, j, k] && isfinite(fill_time[i-1, j, k])
        xp = i < nx && grid[i+1, j, k] && isfinite(fill_time[i+1, j, k])
        gx = (xm && xp) ? (T(fill_time[i+1, j, k]) - T(fill_time[i-1, j, k])) / (T(2) * dx) :
             xp         ? (T(fill_time[i+1, j, k]) - tc) / dx :
             xm         ? (tc - T(fill_time[i-1, j, k])) / dx : zero(T)

        ym = j > 1  && grid[i, j-1, k] && isfinite(fill_time[i, j-1, k])
        yp = j < ny && grid[i, j+1, k] && isfinite(fill_time[i, j+1, k])
        gy = (ym && yp) ? (T(fill_time[i, j+1, k]) - T(fill_time[i, j-1, k])) / (T(2) * dy) :
             yp         ? (T(fill_time[i, j+1, k]) - tc) / dy :
             ym         ? (tc - T(fill_time[i, j-1, k])) / dy : zero(T)

        zm = k > 1  && grid[i, j, k-1] && isfinite(fill_time[i, j, k-1])
        zp = k < nz && grid[i, j, k+1] && isfinite(fill_time[i, j, k+1])
        gz = (zm && zp) ? (T(fill_time[i, j, k+1]) - T(fill_time[i, j, k-1])) / (T(2) * dz) :
             zp         ? (T(fill_time[i, j, k+1]) - tc) / dz :
             zm         ? (tc - T(fill_time[i, j, k-1])) / dz : zero(T)

        g = SVector{3, T}(gx, gy, gz)
        gn = norm(g)
        return gn > T(1e-9) ? (g / gn) : zero(SVector{3, T})
    end
end

"""
    project_voxel_to_mesh_triangles(
    meshdata::MeshData,
    voxeldata::VoxelData,
    fill_time::AbstractArray{T1, 3};
    inward_offset_vox::Real = 0.75,
    weld_dot_thresh::Real = -0.3,
    meld_dot_thresh::Real = 0.4,
    div_thresh::Real = 0.05
) where {T1<:Real}

Multi-threaded projection of Eikonal `fill_time`, tangent-projected unit flow directions `e1`,
local physical wall thickness `h`, in-plane flow divergence `div_u`, and surface defect masks
(`weld_lines`, `meld_lines`, `air_traps`, `diverging_flow`) onto every triangle of `meshdata.mesh`.
Computes 3D gradients on the fly at triangle neighborhoods with zero full-grid vector allocations.
"""
function project_voxel_to_mesh_triangles(
    meshdata::MeshData,
    voxeldata::VoxelData,
    fill_time::AbstractArray{T1, 3};
    inward_offset_vox::Real = 0.75,
    weld_dot_thresh::Real = -0.3,
    meld_dot_thresh::Real = 0.4,
    div_thresh::Real = 0.05
) where {T1<:Real}

    mesh   = meshdata.mesh
    adj = meshdata.adj
    pts    = mesh.position
    tris   = mesh.faces
    n_tris = length(tris)

    grid        = voxeldata.grid
    spacing_raw = voxeldata.voxel_spacing
    corner_raw  = voxeldata.corner
    thick_r_sq  = voxeldata.thickness

    T = float(promote_type(T1, eltype(spacing_raw), eltype(corner_raw)))
    nx, ny, nz  = size(grid)
    dx, dy, dz  = T(spacing_raw[1]), T(spacing_raw[2]), T(spacing_raw[3])
    ox, oy, oz  = T(corner_raw[1]),  T(corner_raw[2]),  T(corner_raw[3])
    dx_mean     = (dx + dy + dz) / T(3)
    offset_dist = T(inward_offset_vox) * dx_mean

    tri_centroids = Vector{SVector{3, T}}(undef, n_tris)
    tri_normals   = Vector{SVector{3, T}}(undef, n_tris)
    tri_time      = Vector{T}(undef, n_tris)
    tri_flow_dir  = Vector{SVector{3, T}}(undef, n_tris)
    tri_thickness = Vector{T}(undef, n_tris)

    # Pass 1 (Parallel): Project fill_time, flow_dir, and thickness onto each triangle
    Threads.@threads for idx in 1:n_tris
        @inbounds begin
            i1, i2, i3 = tris[idx]
            p1 = SVector{3, T}(pts[i1])
            p2 = SVector{3, T}(pts[i2])
            p3 = SVector{3, T}(pts[i3])

            c = (p1 + p2 + p3) / T(3)
            n_raw = cross(p2 - p1, p3 - p1)
            n_norm = norm(n_raw)
            n_hat = n_norm > T(1e-12) ? (n_raw / n_norm) : SVector{3, T}(0, 0, 1)

            tri_centroids[idx] = c
            tri_normals[idx]   = n_hat

            # Sample slightly inside the wall along -n_hat to capture midplane-representative flow
            p_in = c - offset_dist * n_hat
            fx = (p_in[1] - ox) / dx + T(0.5)
            fy = (p_in[2] - oy) / dy + T(0.5)
            fz = (p_in[3] - oz) / dz + T(0.5)

            i0 = clamp(floor(Int, fx), 1, nx - 1)
            j0 = clamp(floor(Int, fy), 1, ny - 1)
            k0 = clamp(floor(Int, fz), 1, nz - 1)

            tx = clamp(fx - T(i0), zero(T), one(T))
            ty = clamp(fy - T(j0), zero(T), one(T))
            tz = clamp(fz - T(k0), zero(T), one(T))

            wx0, wx1 = one(T) - tx, tx
            wy0, wy1 = one(T) - ty, ty
            wz0, wz1 = one(T) - tz, tz

            t_acc   = zero(T)
            u_acc   = zero(SVector{3, T})
            rsq_acc = zero(T)
            w_acc   = zero(T)

            for dk in 0:1, dj in 0:1, di in 0:1
                ii, jj, kk = i0 + di, j0 + dj, k0 + dk
                (grid[ii, jj, kk] && isfinite(fill_time[ii, jj, kk])) || continue
                w = (di == 0 ? wx0 : wx1) * (dj == 0 ? wy0 : wy1) * (dk == 0 ? wz0 : wz1)
                t_acc   += w * T(fill_time[ii, jj, kk])
                u_acc   += w * voxel_gradient_at(ii, jj, kk, fill_time, grid, dx, dy, dz)
                rsq_acc += w * T(thick_r_sq[ii, jj, kk])
                w_acc   += w
            end

            if w_acc > T(1e-7)
                t_val   = t_acc / w_acc
                u_raw   = u_acc / w_acc
                rsq_val = rsq_acc / w_acc
            else
                # Nearest-interior fallback within 4 voxels
                ic = clamp(round(Int, fx), 1, nx)
                jc = clamp(round(Int, fy), 1, ny)
                kc = clamp(round(Int, fz), 1, nz)
                best_d2 = T(Inf)
                t_val   = T(Inf)
                u_raw   = zero(SVector{3, T})
                rsq_val = zero(T)

                for r in 1:4
                    for kk in max(1, kc - r):min(nz, kc + r),
                        jj in max(1, jc - r):min(ny, jc + r),
                        ii in max(1, ic - r):min(nx, ic + r)
                        (grid[ii, jj, kk] && isfinite(fill_time[ii, jj, kk])) || continue
                        vx = ox + (T(ii) - T(0.5)) * dx
                        vy = oy + (T(jj) - T(0.5)) * dy
                        vz = oz + (T(kk) - T(0.5)) * dz
                        d2 = (vx - p_in[1])^2 + (vy - p_in[2])^2 + (vz - p_in[3])^2
                        if d2 < best_d2
                            best_d2 = d2
                            t_val   = T(fill_time[ii, jj, kk])
                            u_raw   = voxel_gradient_at(ii, jj, kk, fill_time, grid, dx, dy, dz)
                            rsq_val = T(thick_r_sq[ii, jj, kk])
                        end
                    end
                    isfinite(best_d2) && break
                end
            end

            tri_time[idx]      = t_val
            tri_thickness[idx] = T(2) * sqrt(max(rsq_val, zero(T))) * dx_mean

            u_tan = u_raw - dot(u_raw, n_hat) * n_hat
            tri_flow_dir[idx] = norm(u_tan) > T(1e-6) ? normalize(u_tan) : zero(SVector{3, T})
        end
    end

    refine_wall_thickness_raycast!(tri_thickness, meshdata,tri_centroids, tri_normals, dx)

    # Pass 2 (Parallel): Surface divergence and defect masks using lock-free CSR adjacency
    tri_div        = zeros(T, n_tris)
    weld_vec       = Vector{Bool}(undef, n_tris)
    meld_vec       = Vector{Bool}(undef, n_tris)
    trap_vec       = Vector{Bool}(undef, n_tris)
    div_vec        = Vector{Bool}(undef, n_tris)

    w_thresh = T(weld_dot_thresh)
    m_thresh = T(meld_dot_thresh)
    d_thresh = T(div_thresh)

    Threads.@threads for idx in 1:n_tris
        @inbounds begin
            tc    = tri_time[idx]
            u_c   = tri_flow_dir[idx]
            c_c   = tri_centroids[idx]
            has_u = isfinite(tc) && norm(u_c) > T(1e-6)

            nbrs         = tri_neighbors(adj, idx)
            min_dot      = one(T)
            is_local_max = !isempty(nbrs)
            div_acc      = zero(T)
            n_nbrs       = 0

            for nbr_i32 in nbrs
                nbr = Int(nbr_i32)
                tn  = tri_time[nbr]
                isfinite(tn) || continue
                if tn > tc
                    is_local_max = false
                end

                u_n = tri_flow_dir[nbr]
                if has_u && norm(u_n) > T(1e-6)
                    d_un = dot(u_c, u_n)
                    if d_un < min_dot
                        min_dot = d_un
                    end

                    dc   = tri_centroids[nbr] - c_c
                    dist = norm(dc)
                    if dist > T(1e-8)
                        div_acc += dot(u_n - u_c, dc / dist) / dist
                        n_nbrs += 1
                    end
                end
            end

            trap_vec[idx] = has_u && is_local_max && tc > zero(T)
            is_weld       = has_u && (min_dot < w_thresh)
            weld_vec[idx] = is_weld
            meld_vec[idx] = has_u && !is_weld && (min_dot < m_thresh)

            if n_nbrs > 0
                d_val        = div_acc / T(n_nbrs)
                tri_div[idx] = d_val
                div_vec[idx] = has_u && (d_val > d_thresh)
            else
                div_vec[idx] = false
            end
        end
    end

    masks = (;
        weld_lines     = BitVector(weld_vec),
        meld_lines     = BitVector(meld_vec),
        air_traps      = BitVector(trap_vec),
        diverging_flow = BitVector(div_vec)
    )

    return (;
        centroids  = tri_centroids,
        normals    = tri_normals,
        fill_time  = tri_time,
        flow_dir   = tri_flow_dir,
        thickness  = tri_thickness,
        divergence = tri_div,
        masks
    )
end



"""
    refine_wall_thickness_raycast!(
        thickness::AbstractVector{Float32},
        md::MeshData,
        centroids::AbstractVector{<:AbstractVector{<:Real}},
        normals::AbstractVector{<:AbstractVector{<:Real}},
        dx::Float32;
        voxel_margin::Float32 = 2.0f0,
        min_opposing_dot::Float32 = -0.65f0,
        smooth_iters::Int = 2,
    )

Refines voxel-derived triangle wall thicknesses `thickness` by casting inward rays
along `-normals[i]` against `md.tlas` within `[0.25 * h_vox, h_vox + voxel_margin * dx]`.
Rejects fillet/rib/grazing hits via opposing-normal gating and smoothly propagates
wall thickness into unhit fillet/junction triangles over `md.adj` (CSR adjacency).
"""
function refine_wall_thickness_raycast!(
    thickness::AbstractVector{Float32},
    md::MeshData,
    centroids::AbstractVector{<:AbstractVector{<:Real}},
    normals::AbstractVector{<:AbstractVector{<:Real}},
    dx::Float32;
    voxel_margin::Float32 = 2.0f0,
    min_opposing_dot::Float32 = -0.65f0,
    smooth_iters::Int = 2,
)
    n_tris = length(thickness)
    n_tris == 0 && return thickness

    eps_origin = max(1f-3 * dx, 1f-5)
    ray_confirmed = falses(n_tris)

    @inbounds for i in 1:n_tris
        h_vox = thickness[i]
        (isfinite(h_vox) && h_vox > 0.0f0) || continue

        n_i = SVector{3, Float32}(normals[i])
        n_len = norm(n_i)
        n_len > 1f-6 || continue
        n_hat = n_i / n_len

        c_i = SVector{3, Float32}(centroids[i])
        ray_dir = -n_hat
        ray_org = c_i + eps_origin * ray_dir

        d_min = max(0.25f0 * h_vox, 0.4f0 * dx)
        d_max = h_vox + voxel_margin * dx

        ray = Raycore.Ray(o = Point3f(ray_org), d = ray_dir)
        hit_found, prim, dist, _, _ = Raycore.closest_hit(md.tlas, ray)
        hit_found || continue

        d_total = Float32(dist) + eps_origin
        (d_min <= d_total <= d_max) || continue

        hit_tri = Int(prim.metadata)
        (1 <= hit_tri <= n_tris && hit_tri != i) || continue

        n_hit = SVector{3, Float32}(normals[hit_tri])
        nh_len = norm(n_hit)
        nh_len > 1f-6 || continue
        n_hit_hat = n_hit / nh_len

        # Reject grazing hits, fillet diagonals, and rib sidewalls
        opp_dot = dot(n_hat, n_hit_hat)
        opp_dot <= min_opposing_dot || continue

        # Draft-angle correction: converts slanted chord `d_total` to perpendicular wall thickness
        cos_half = clamp(0.5f0 * (1.0f0 - opp_dot), 0.5f0, 1.0f0)
        thickness[i] = d_total * cos_half
        ray_confirmed[i] = true
    end

    # Propagate exact thickness smoothly into unconfirmed fillet / rib-root triangles
    # using CSR `md.adj` (`offsets`, `neighbors`) while holding ray-confirmed walls fixed.
    offsets   = md.adj.offsets
    neighbors = md.adj.neighbors
    if smooth_iters > 0 && length(offsets) >= n_tris + 1
        buf = copy(thickness)
        for _ in 1:smooth_iters
            @inbounds for i in 1:n_tris
                ray_confirmed[i] && continue
                sum_h = 0.0f0
                w_sum = 0.0f0
                for ptr in offsets[i]:(offsets[i + 1] - Int32(1))
                    nb = Int(neighbors[ptr])
                    h_nb = thickness[nb]
                    (isfinite(h_nb) && h_nb > 0.0f0) || continue
                    w = ray_confirmed[nb] ? 2.0f0 : 1.0f0
                    sum_h += w * h_nb
                    w_sum += w
                end
                if w_sum > 0.0f0
                    buf[i] = sum_h / w_sum
                end
            end
            thickness .= buf
        end
    end

    return nothing
end


"""
    compute_triangle_layered_fot(
    tri_fields;
    n_layers::Int = 10,
    mat::FiberMaterialParams = FiberMaterialParams{eltype(tri_fields.divergence)}(),
    thicknesses::Union{Nothing, AbstractVector} = nothing
)::LayeredFOT
    

Multi-threaded computation of the 5 independent components `(a11, a22, a12, a13, a23)`
of the symmetric Fiber Orientation Tensor across `n_layers` through-thickness stations
from the midplane core (`ζ = 0`) to the mold wall skin (`ζ = 1`).
Use `get_a33(a11, a22)` to reconstruct `a33 = max(0, 1 - a11 - a22)`.

Returns:
- `zeta`: Vector of normalized layer depths `ζ ∈ [0, 1]` (length `n_layers`)
- `layers`: NamedTuple of `(n_tris × n_layers)` matrices `(a11, a22, a12, a13, a23)`
- `shell_avg`: NamedTuple of thickness-integrated `(n_tris,)` vectors `(a11, a22, a12, a13, a23)`
"""
function compute_triangle_layered_fot(
    tri_fields;
    n_layers::Int = 10,
    mat::FiberMaterialParams = FiberMaterialParams{eltype(tri_fields.divergence)}(),
    thicknesses::Union{Nothing, AbstractVector} = nothing
)::LayeredFOT
    flow_dirs = tri_fields.flow_dir
    normals   = tri_fields.normals
    divs      = tri_fields.divergence
    welds     = tri_fields.masks.weld_lines

    T = eltype(divs)
    m = FiberMaterialParams{T}(
        T(mat.s_flow), T(mat.s_trans), T(mat.c_flow_plug), T(mat.c_flow_div),
        T(mat.c_norm), T(mat.core_exponent), T(mat.skin_drop), T(mat.div_scale),
        T(mat.max_shear_tilt), T(mat.weld_flow)
    )

    n_tris = length(flow_dirs)
    @assert n_layers >= 1 "n_layers must be >= 1"

    zeta      = T[T(l - 0.5) / T(n_layers) for l in 1:n_layers]
    layers    = Matrix{FOT5{T}}(undef, n_layers, n_tris)
    shell_avg = Vector{FOT5{T}}(undef, n_tris)

    s_norm    = max(zero(T), one(T) - m.s_flow - m.s_trans)
    h_ref     = thicknesses === nothing ? one(T) : T(sum(thicknesses) / max(n_tris, 1))
    inv_L     = inv(T(n_layers))
    iso_fot   = FOT5{T}(T(1)/T(3), T(1)/T(3), zero(T), zero(T), zero(T))

    Threads.@threads for idx in 1:n_tris
        @inbounds begin
            e1 = flow_dirs[idx]
            e3 = normals[idx]

            if norm(e1) < T(1e-6)
                for l in 1:n_layers
                    layers[l, idx] = iso_fot
                end
                shell_avg[idx] = iso_fot
                continue
            end

            e2      = normalize(cross(e3, e1))
            is_weld = welds[idx]
            div_u   = divs[idx]

            h_ratio = thicknesses === nothing ? one(T) : clamp(T(thicknesses[idx]) / max(h_ref, T(1e-4)), T(0.5), T(2.0))
            p_eff   = m.core_exponent * sqrt(h_ratio)

            α_div   = T(0.5) * (one(T) + tanh(div_u * m.div_scale))
            c_flow  = (one(T) - α_div) * m.c_flow_plug + α_div * m.c_flow_div
            c_norm  = m.c_norm
            c_trans = max(zero(T), one(T) - c_flow - c_norm)

            acc = zero(FOT5{T})
            for l in 1:n_layers
                ζ = zeta[l]

                if is_weld
                    λ_flow  = m.weld_flow
                    λ_norm  = c_norm
                    λ_trans = max(zero(T), one(T) - λ_flow - λ_norm)
                    λ_13    = zero(T)
                else
                    w_shear    = ζ^p_eff
                    w_fountain = max(zero(T), (ζ - T(0.85)) / T(0.15))^2
                    drop       = m.skin_drop * w_fountain

                    λ_flow  = (one(T) - w_shear) * c_flow  + w_shear * m.s_flow  - drop
                    λ_trans = (one(T) - w_shear) * c_trans + w_shear * m.s_trans + T(0.75) * drop
                    λ_norm  = (one(T) - w_shear) * c_norm  + w_shear * s_norm    + T(0.25) * drop
                    λ_13    = m.max_shear_tilt * T(4) * ζ * (one(T) - ζ) * w_shear
                end

                a11 = λ_flow * e1[1]^2 + λ_trans * e2[1]^2 + λ_norm * e3[1]^2 + T(2) * λ_13 * e1[1] * e3[1]
                a22 = λ_flow * e1[2]^2 + λ_trans * e2[2]^2 + λ_norm * e3[2]^2 + T(2) * λ_13 * e1[2] * e3[2]
                a12 = λ_flow * e1[1]*e1[2] + λ_trans * e2[1]*e2[2] + λ_norm * e3[1]*e3[2] + λ_13 * (e1[1]*e3[2] + e3[1]*e1[2])
                a13 = λ_flow * e1[1]*e1[3] + λ_trans * e2[1]*e2[3] + λ_norm * e3[1]*e3[3] + λ_13 * (e1[1]*e3[3] + e3[1]*e1[3])
                a23 = λ_flow * e1[2]*e1[3] + λ_trans * e2[2]*e2[3] + λ_norm * e3[2]*e3[3] + λ_13 * (e1[2]*e3[3] + e3[2]*e3[3])

                f_l = FOT5{T}(a11, a22, a12, a13, a23)
                layers[l, idx] = f_l
                acc += f_l
            end
            shell_avg[idx] = acc * inv_L
        end
    end

    return LayeredFOT{T}(zeta, layers, shell_avg)
end

"""
    project_fot_to_vertices(itp::AngleWeightInterpolator{T}, tri_fot::LayeredFOT{T}) -> LayeredFOT{T}

Interpolates per-triangle `LayeredFOT` onto mesh vertices using the precomputed
tip-angle sparse matrix `itp.W` (`n_verts × n_tris`).
"""
function project_fot_to_vertices(itp::AngleWeightInterpolator{T}, tri_fot::LayeredFOT{T})::LayeredFOT{T} where {T}
    n_verts  = size(itp.W, 1)
    n_layers = nlayers(tri_fot)
    
    sz_itp = size(itp.W) # n tris x n_verts
    sz_tri_fot = size(tri_fot.layers) # nlayers x ntris
    # n_layers x ntris * ntris x nverts = n_layers x nverts
    @assert sz_itp[2] == sz_tri_fot[2] "Inconsistent size: itp: $(sz_itp), tri_fot: $(sz_tri_fot)"

    vert_layers = Matrix{FOT5{T}}(undef, n_layers, n_verts)
    # Right-multiplying `(n_layers × n_tris) * W'` keeps vertex columns contiguous
    mul!(vert_layers, tri_fot.layers, transpose(itp.W))

    vert_avg = itp.W * tri_fot.shell_avg
    return LayeredFOT{T}(copy(tri_fot.zeta), vert_layers, vert_avg)
end


"""
    compute_triangle_layered_fot!(
        dest::LayeredFOT{T},
        tri_fields;
        mat::FiberMaterialParams = FiberMaterialParams{T}(),
        thicknesses::Union{Nothing, AbstractVector} = nothing
    ) -> LayeredFOT{T}

Zero-allocation in-place update of `dest` (`(n_layers × n_tris)`).
Requires `size(dest.layers) == (length(dest.zeta), length(tri_fields.flow_dir))`.
"""
function compute_triangle_layered_fot!(
    dest::LayeredFOT{T},
    tri_fields;
    mat::FiberMaterialParams = FiberMaterialParams{T}(),
    thicknesses::Union{Nothing, AbstractVector} = nothing
)::LayeredFOT{T} where {T<:AbstractFloat}
    flow_dirs = tri_fields.flow_dir
    normals   = tri_fields.normals
    divs      = tri_fields.divergence
    welds     = tri_fields.masks.weld_lines

    n_layers = nlayers(dest)
    n_tris   = length(flow_dirs)
    @assert size(dest.layers) == (n_layers, n_tris) "LayeredFOT size mismatch: expected ($n_layers, $n_tris), got $(size(dest.layers))"
    @assert length(dest.shell_avg) == n_tris

    m = FiberMaterialParams{T}(
        T(mat.s_flow), T(mat.s_trans), T(mat.c_flow_plug), T(mat.c_flow_div),
        T(mat.c_norm), T(mat.core_exponent), T(mat.skin_drop), T(mat.div_scale),
        T(mat.max_shear_tilt), T(mat.weld_flow)
    )

    zeta      = dest.zeta
    layers    = dest.layers
    shell_avg = dest.shell_avg

    @inbounds for l in 1:n_layers
        zeta[l] = T(l - 0.5) / T(n_layers)
    end

    s_norm  = max(zero(T), one(T) - m.s_flow - m.s_trans)
    h_ref   = thicknesses === nothing ? one(T) : T(sum(thicknesses) / max(n_tris, 1))
    inv_L   = inv(T(n_layers))
    iso_fot = FOT5{T}(T(1)/T(3), T(1)/T(3), zero(T), zero(T), zero(T))

    Threads.@threads for idx in 1:n_tris
        @inbounds begin
            e1 = flow_dirs[idx]
            e3 = normals[idx]

            if norm(e1) < T(1e-6)
                for l in 1:n_layers
                    layers[l, idx] = iso_fot
                end
                shell_avg[idx] = iso_fot
                continue
            end

            e2      = normalize(cross(e3, e1))
            is_weld = welds[idx]
            div_u   = divs[idx]

            h_ratio = thicknesses === nothing ? one(T) : clamp(T(thicknesses[idx]) / max(h_ref, T(1e-4)), T(0.5), T(2.0))
            p_eff   = m.core_exponent * sqrt(h_ratio)

            α_div   = T(0.5) * (one(T) + tanh(div_u * m.div_scale))
            c_flow  = (one(T) - α_div) * m.c_flow_plug + α_div * m.c_flow_div
            c_norm  = m.c_norm
            c_trans = max(zero(T), one(T) - c_flow - c_norm)

            acc = zero(FOT5{T})
            for l in 1:n_layers
                ζ = zeta[l]

                if is_weld
                    λ_flow  = m.weld_flow
                    λ_norm  = c_norm
                    λ_trans = max(zero(T), one(T) - λ_flow - λ_norm)
                    λ_13    = zero(T)
                else
                    w_shear    = ζ^p_eff
                    w_fountain = max(zero(T), (ζ - T(0.85)) / T(0.15))^2
                    drop       = m.skin_drop * w_fountain

                    λ_flow  = (one(T) - w_shear) * c_flow  + w_shear * m.s_flow  - drop
                    λ_trans = (one(T) - w_shear) * c_trans + w_shear * m.s_trans + T(0.75) * drop
                    λ_norm  = (one(T) - w_shear) * c_norm  + w_shear * s_norm    + T(0.25) * drop
                    λ_13    = m.max_shear_tilt * T(4) * ζ * (one(T) - ζ) * w_shear
                end

                a11 = λ_flow * e1[1]^2 + λ_trans * e2[1]^2 + λ_norm * e3[1]^2 + T(2) * λ_13 * e1[1] * e3[1]
                a22 = λ_flow * e1[2]^2 + λ_trans * e2[2]^2 + λ_norm * e3[2]^2 + T(2) * λ_13 * e1[2] * e3[2]
                a12 = λ_flow * e1[1]*e1[2] + λ_trans * e2[1]*e2[2] + λ_norm * e3[1]*e3[2] + λ_13 * (e1[1]*e3[2] + e3[1]*e1[2])
                a13 = λ_flow * e1[1]*e1[3] + λ_trans * e2[1]*e2[3] + λ_norm * e3[1]*e3[3] + λ_13 * (e1[1]*e3[3] + e3[1]*e1[3])
                a23 = λ_flow * e1[2]*e1[3] + λ_trans * e2[2]*e2[3] + λ_norm * e3[2]*e3[3] + λ_13 * (e1[2]*e3[3] + e3[2]*e3[3])

                f_l = FOT5{T}(a11, a22, a12, a13, a23)
                layers[l, idx] = f_l
                acc += f_l
            end
            shell_avg[idx] = acc * inv_L
        end
    end

    return dest
end

"""
    project_fot_to_vertices!(
        dest::LayeredFOT{T},
        itp::AngleWeightInterpolator{T},
        tri_fot::LayeredFOT{T}
    ) -> LayeredFOT{T}

Zero-allocation in-place sparse face-to-vertex projection of `tri_fot` into `dest`.
"""
function project_fot_to_vertices!(
    dest::LayeredFOT{T},
    itp::AngleWeightInterpolator{T},
    tri_fot::LayeredFOT{T}
)::LayeredFOT{T} where {T}
    n_verts  = size(itp.W, 1)
    n_layers = nlayers(tri_fot)
    @assert size(dest.layers) == (n_layers, n_verts)
    @assert length(dest.shell_avg) == n_verts

    copyto!(dest.zeta, tri_fot.zeta)
    mul!(dest.layers, tri_fot.layers, transpose(itp.W))
    mul!(dest.shell_avg, itp.W, tri_fot.shell_avg)
    return dest
end
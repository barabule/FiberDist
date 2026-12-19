# =============================================================================
# 2.5D Coupled Dual-Skin Heat Method Eikonal Solver (Geodesics in Heat)
# =============================================================================

struct HeatSolverCache{F1<:Factorization{Float64}, F2<:Factorization{Float64}}
    heat_factor::F1
    poisson_factor::F2
    mass::Vector{Float64}
    partner_v::Vector{Int32}
    dt_gap::Vector{Float32}
    inv_F::Vector{Float64}
    tri_normals::Vector{SVector{3, Float64}}
end

function build_heat_cache(md::MeshData, sdata::SurfaceFlowData)::HeatSolverCache
    coords = GeometryBasics.coordinates(md.mesh)
    faces  = GeometryBasics.faces(md.mesh)
    n_verts = length(coords)
    n_tris  = length(faces)

    vcsr = _build_vertex_tri_csr(faces, n_verts)
    partner_v, dt_gap = _build_vertex_partners(coords, faces, vcsr, sdata)

    mass = zeros(Float64, n_verts)
    inv_F = Vector{Float64}(undef, n_tris)
    tri_normals = Vector{SVector{3, Float64}}(undef, n_tris)

    # Assemble unweighted cotangent Laplacian L_c and F²-weighted L_F
    est_nnz = 9 * n_tris + 2 * n_verts
    rows_c = Vector{Int}(undef, 0); sizehint!(rows_c, est_nnz)
    cols_c = Vector{Int}(undef, 0); sizehint!(cols_c, est_nnz)
    vals_c = Vector{Float64}(undef, 0); sizehint!(vals_c, est_nnz)
    vals_F = Vector{Float64}(undef, 0); sizehint!(vals_F, est_nnz)

    F2_sum = 0.0
    @inbounds for ti in 1:n_tris
        f = faces[ti]
        i1 = convert(Int, f[1])
        i2 = convert(Int, f[2])
        i3 = convert(Int, f[3])

        p1 = SVector{3, Float64}(coords[i1])
        p2 = SVector{3, Float64}(coords[i2])
        p3 = SVector{3, Float64}(coords[i3])

        e12 = p2 - p1
        e23 = p3 - p2
        e31 = p1 - p3

        cr = cross(e12, -e31)
        dbl_area = norm(cr)
        tri_normals[ti] = dbl_area > 1e-12 ? (cr / dbl_area) : SVector{3, Float64}(0.0, 0.0, 1.0)

        h = max(Float64(sdata.thickness[ti]), 1e-4)
        F = h * h
        inv_F[ti] = 1.0 / F
        F2 = F * F
        F2_sum += F2

        dbl_area > 1e-14 || continue
        area = 0.5 * dbl_area
        mass[i1] += area / 3.0
        mass[i2] += area / 3.0
        mass[i3] += area / 3.0

        # Exact cotangents for Poisson stiffness L_c; non-negative clamped for heat L_F
        c23 = 0.5 * dot(e12, -e31) / dbl_area
        c31 = 0.5 * dot(e23, -e12) / dbl_area
        c12 = 0.5 * dot(e31, -e23) / dbl_area

        for (a, b, wc) in ((i2, i3, c23), (i3, i1, c31), (i1, i2, c12))
            abs(wc) > 0.0 || continue
            wF = max(0.0, wc) * F2
            push!(rows_c, a); push!(cols_c, b); push!(vals_c, -wc); push!(vals_F, -wF)
            push!(rows_c, b); push!(cols_c, a); push!(vals_c, -wc); push!(vals_F, -wF)
            push!(rows_c, a); push!(cols_c, a); push!(vals_c,  wc); push!(vals_F,  wF)
            push!(rows_c, b); push!(cols_c, b); push!(vals_c,  wc); push!(vals_F,  wF)
        end
    end

    mean_F2 = n_tris > 0 ? max(F2_sum / n_tris, 1e-12) : 1.0
    char_dx = max(Float64(sdata.char_dx), 1e-4)
    bbox = GeometryBasics.Rect3(md.mesh)
    min_b, max_b = extrema(bbox)
    bbox_diag = max(Float64(norm(max_b - min_b)), char_dx)
    # Ensure heat reaches across the entire part without Float64 underflow
    dt_heat = max(8.0 * char_dx * char_dx, 0.015 * bbox_diag * bbox_diag) / mean_F2

    # Opposite-skin coupling penalty edges (keeps both matrices SPD)
    k_c = 10.0
    k_F = 10.0 * mean_F2
    @inbounds for v in 1:n_verts
        vp = Int(partner_v[v])
        (vp > v) || continue
        push!(rows_c, v);  push!(cols_c, vp); push!(vals_c, -k_c); push!(vals_F, -k_F)
        push!(rows_c, vp); push!(cols_c, v);  push!(vals_c, -k_c); push!(vals_F, -k_F)
        push!(rows_c, v);  push!(cols_c, v);  push!(vals_c,  k_c); push!(vals_F,  k_F)
        push!(rows_c, vp); push!(cols_c, vp); push!(vals_c,  k_c); push!(vals_F,  k_F)
    end

    L_c = sparse(rows_c, cols_c, vals_c, n_verts, n_verts)
    L_F = sparse(rows_c, cols_c, vals_F, n_verts, n_verts)

    mean_m = n_verts > 0 ? max(sum(mass) / n_verts, 1e-12) : 1.0
    @inbounds for v in 1:n_verts
        mass[v] = max(mass[v], 1e-6 * mean_m)
    end

    A_heat = spdiagm(0 => mass) + dt_heat * L_F
    A_pois = L_c + spdiagm(0 => fill(1e-8, n_verts))

    heat_factor    = cholesky(Symmetric(A_heat))
    poisson_factor = cholesky(Symmetric(A_pois))

    return HeatSolverCache(heat_factor, poisson_factor, mass, partner_v, dt_gap, inv_F, tri_normals)
end

function get_heat_cache(md::MeshData, sdata::SurfaceFlowData)::HeatSolverCache
    c = sdata.heat_cache[]
    if c isa HeatSolverCache
        return c
    end
    c = build_heat_cache(md, sdata)
    sdata.heat_cache[] = c
    return c
end

function _collect_gate_groups(
    coords::AbstractVector,
    partner_v::Vector{Int32},
    gates::AbstractVector{ValveGate},
)
    n_verts = length(coords)
    groups = Dict{Float32, Vector{Int}}()

    for g in gates
        gp = SVector{3, Float32}(g.position)
        r2 = Float32(g.radius)^2
        t0 = Float32(g.open_time)
        verts = get!(Vector{Int}, groups, t0)
        found = false

        if r2 > 0.0f0
            @inbounds for v in 1:n_verts
                if sum(abs2, SVector{3, Float32}(coords[v]) - gp) <= r2
                    push!(verts, v)
                    vp = Int(partner_v[v])
                    vp > 0 && push!(verts, vp)
                    found = true
                end
            end
        end

        if !found && n_verts > 0
            best_v = 1
            best_d2 = Inf32
            @inbounds for v in 1:n_verts
                d2 = sum(abs2, SVector{3, Float32}(coords[v]) - gp)
                if d2 < best_d2
                    best_d2 = d2
                    best_v = v
                end
            end
            push!(verts, best_v)
            vp = Int(partner_v[best_v])
            vp > 0 && push!(verts, vp)
        end
    end

    return groups
end

"""
    solve_eikonal_surface_heat(md::MeshData, sdata::SurfaceFlowData,
                               gates::AbstractVector{ValveGate}) -> Vector{Float32}

Solves the Hele-Shaw Eikonal equation `|∇_S T| = 1 / h²` on `md.mesh` using the
Geodesics-in-Heat method with a one-time Cholesky factorization cached on `sdata`
and opposite-skin `partner_idx` coupling.
"""
function solve_eikonal_surface_heat(
    md::MeshData,
    sdata::SurfaceFlowData,
    gates::AbstractVector{ValveGate},
)::Vector{Float32}
    coords = GeometryBasics.coordinates(md.mesh)
    faces  = GeometryBasics.faces(md.mesh)
    n_verts = length(coords)
    n_tris  = length(faces)

    (n_verts == 0 || n_tris == 0 || isempty(gates)) && return fill(Inf32, n_verts)

    cache = get_heat_cache(md, sdata)
    groups = _collect_gate_groups(coords, cache.partner_v, gates)

    T_out = fill(Inf32, n_verts)
    u0 = zeros(Float64, n_verts)
    b  = zeros(Float64, n_verts)

    for (t0, g_verts) in groups
        isempty(g_verts) && continue
        fill!(u0, 0.0)
        @inbounds for v in g_verts
            u0[v] = 1.0
        end

        # Step 1: Heat diffusion
        u = cache.heat_factor \ u0

        # Step 2 & 3: Normalize -∇u / (F |∇u|) and integrate divergence
        fill!(b, 0.0)
        @inbounds for ti in 1:n_tris
            f = faces[ti]
            i1 = convert(Int, f[1])
            i2 = convert(Int, f[2])
            i3 = convert(Int, f[3])

            p1 = SVector{3, Float64}(coords[i1])
            p2 = SVector{3, Float64}(coords[i2])
            p3 = SVector{3, Float64}(coords[i3])

            u1, u2, u3 = u[i1], u[i2], u[i3]
            n_hat = cache.tri_normals[ti]

            grad_u = (u2 - u1) * cross(p3 - p1, n_hat) + (u3 - u1) * cross(p1 - p2, n_hat)
            gn = norm(grad_u)
            gn > 1e-250 || continue

            X = -(cache.inv_F[ti] / gn) * grad_u

            # Integrated divergence b_k = A_t (∇φ_k ⋅ X) = 0.5 * (n_hat × e_opp_k) ⋅ X
            b[i1] += 0.5 * dot(cross(n_hat, p3 - p2), X)
            b[i2] += 0.5 * dot(cross(n_hat, p1 - p3), X)
            b[i3] += 0.5 * dot(cross(n_hat, p2 - p1), X)
        end

        # Step 4: Poisson solve
        phi = cache.poisson_factor \ b

        phi_min = Inf
        @inbounds for v in g_verts
            phi[v] < phi_min && (phi_min = phi[v])
        end
        isfinite(phi_min) || (phi_min = minimum(phi))

        @inbounds for v in 1:n_verts
            tv = t0 + max(0.0f0, Float32(phi[v] - phi_min))
            tv < T_out[v] && (T_out[v] = tv)
        end
        @inbounds for v in g_verts
            T_out[v] = min(T_out[v], t0)
        end
    end

    return T_out
end

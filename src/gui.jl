# =============================================================================
# 1. Central Application State
# =============================================================================

Base.@kwdef mutable struct AppState
    # Scenes & Main Plots
    fig::Figure                                             # Main application window
    lscene::LScene                                          # 3D viewport scene
    overlay_scene::Scene                                    # 2D HUD scene
    triad_scene::Scene                                      # Orientation triad scene
    mesh_plot::Any = nothing                                # Surface mesh plot
    gate_plot::Any = nothing                                # Valve gate plot

    # Geometry & CAD Import State
    current_filepath::Observable{String}                    # Loaded file path
    is_cad_file::Observable{Bool}                           # CAD format flag
    cad_elem_size::Observable{Float64}                      # Target element size
    cad_min_curv::Observable{Float64}                       # Min curvature size
    cad_circle_pts::Observable{Int}                         # Circle point count
    meshdata::Observable{MeshData}                          # Active surface mesh

    # Voxelization & Solver State
    solver_mode::Observable{Symbol} = Observable(:voxel_3d) # Active solver (:voxel_3d, :surface_2_5d)
    surface_thickness_method::Observable{Symbol} = Observable(:shrinking_ball) # (:shrinking_ball, :tiled_edt)
    surface_coupling_mode::Observable{Symbol} = Observable(:instant) # (:instant, :through_thickness)
    surface_use_heat::Observable{Bool} = Observable(false) # Use Heat Method instead of FIM in 2.5D mode
    res::Observable{Int}                                    # Max axis voxels
    max_voxel_res::Int = 5_000                              # Upper limit of voxel resolution
    voxel_confirmed::Observable{Bool}                       # Solver confirmation flag
    voxeldata::Observable{Any}                              # Voxelized part grid (or nothing in surface mode)
    surface_data::Observable{Any} = Observable{Any}(nothing)# Geometry-only surface solver cache
    char_dx::Observable{Float32}                            # Characteristic mesh/voxel length scale
    gates::Observable{Vector{ValveGate}}                    # Interactive valve gates
    solver_gates::Observable{Vector{ValveGate}}             # Solver-ready gates
    last_stats::Base.RefValue{Any}                          # Cached projection stats
    stats::Observable{Any}                                  # Triangle projection stats
    vertex_itp_f32::Observable{Any}                         # Face-to-vertex interpolator
    fill_time::Observable{Vector{Float32}}                  # Vertex fill time
    t_max::Observable{Float32}                              # Maximum fill time
    color_limits::Observable{Tuple{Float32, Float32}}       # Colormap time range

    # Visualization & Animation State
    n_stops::Int                                            # Timeline animation stops
    fill_step::Observable{Int}                              # Current animation step
    cmap_name::Observable{Symbol}                           # Active colormap name
    base_cmap::Observable{Any}                              # Full color gradient
    mesh_cmap::Observable{Any}                              # Masked fill colormap
    is_playing::Observable{Bool} = Observable(false)        # Animation playback flag

    # Slice Preview State
    slice_axis::Observable{Int}                             # Preview slice axis
    slice_idx::Observable{Int}                              # Active slice index
    slice_max::Observable{Int}                              # Max slice index

    # Diagnostic Overlays State
    show_flow_dirs::Observable{Bool} = Observable(false)    # Flow direction toggle
    show_weld_lines::Observable{Bool} = Observable(false)   # Weld lines toggle
    show_air_traps::Observable{Bool} = Observable(false)    # Air traps toggle
    show_wireframe::Observable{Bool} = Observable(false)    # Mesh wireframe toggle
    show_gates::Observable{Bool} = Observable(true)         # Valve gates visibility toggle
    show_fot_probe::Observable{Bool} = Observable(true)     # FOT sampling probe visibility toggle
    flow_line_half_len::Observable{Float64}                 # Flow segment half-length

    # Material & FOT Reconstruction State
    polymer::Observable{Symbol} = Observable(:pa6)         # polymer matrix (:pa6, :pc etc)
    fiber::Observable{Symbol} = Observable(:gf)            # fiber type (:GF or :CF)
    fiber_wt_fraction::Observable{Float32} = Observable(0.3f0) #Fiber weight fraction
    material_params::Observable{FiberMaterialParams}       # full material parameters
    num_half_thk_layers::Observable{Int} = Observable(9)   # number of layers pe half wall thickness
    tri_fot::Observable{LayeredFOT{Float32}}               # fiber orientation tensors per triangle (num layers x num triangles)
    vertex_fot::Observable{LayeredFOT{Float32}}

    # Interactive Input & FOT Probe State
    hovered_gate::Observable{Int} = Observable(0)
    dragged_gate::Base.RefValue{Int} = Ref(0)
    resizing_gate::Base.RefValue{Bool} = Ref(false)
    resize_start_y::Base.RefValue{Float32} = Ref(0.0f0)
    resize_start_r::Base.RefValue{Float32} = Ref(1.0f0)
    gate_moved::Base.RefValue{Bool} = Ref(false)
    textbox_focused::Base.RefValue{Bool} = Ref(false)

    fot_probe_pos::Observable{Point3f}                      # 3D position on surface
    fot_probe_tri::Observable{Int}                          # Active sampled triangle index
    hovered_fot_probe::Observable{Bool} = Observable(false) # Probe hover state
    dragging_fot_probe::Base.RefValue{Bool} = Ref(false)    # Probe drag active
    fot_probe_plot::Any = nothing
    fot_probe_radius::Observable{Float32} = Observable(1.0f0) #radius of the fot probe sphere

    status_label_text = Observable("Ready")                      # feedback from the app
end

const CAD_EXTS  = Set([".step", ".stp", ".iges", ".igs", ".brep"])
const MESH_EXTS = Set([".stl", ".obj", ".ply", ".off", ".2dm", ".msh"])


# =============================================================================
# 2. Pure Helpers & Geometry Utilities
# =============================================================================

function _set_attr_recursive!(plot::AbstractPlot, attr::Symbol, val)
    if haskey(plot.attributes, attr)
        try
            plot.attributes[attr][] = val
        catch
        end
    end
    for child_plot in plot.plots
        _set_attr_recursive!(child_plot, attr, val)
    end
end

function _set_attr_recursive!(scene::Scene, attr::Symbol, val)
    for p in scene.plots
        _set_attr_recursive!(p, attr, val)
    end
    for child in scene.children
        _set_attr_recursive!(child, attr, val)
    end
end

set_overdraw_recursive!(node) = _set_attr_recursive!(node, :overdraw, true)
set_visible_recursive!(node, vis::Bool) = _set_attr_recursive!(node, :visible, vis)


function set_axis_visible!(ax::Axis, data_plots, vis::Bool)
    for p in data_plots
        p.visible[] = vis
    end
    ax.backgroundcolor[]     = vis ? RGBAf(0.98, 0.98, 0.99, 0.95) : RGBAf(0.0, 0.0, 0.0, 0.0)
    ax.leftspinevisible[]    = vis
    ax.bottomspinevisible[]  = vis
    ax.xgridvisible[]        = vis
    ax.ygridvisible[]        = vis
    ax.xticksvisible[]       = vis
    ax.yticksvisible[]       = vis
    ax.xticklabelsvisible[]  = vis
    ax.yticklabelsvisible[]  = vis
    ax.xlabelvisible[]       = vis
    ax.ylabelvisible[]       = vis
end


function _camera_right_vec(scene::Scene)::Vec3f
    cam_view = cameracontrols(scene)
    return Vec3f(normalize(cross(cam_view.lookat[] - cam_view.eyeposition[], cam_view.upvector[])))
end

function _screen_sphere_radius_px(scene::Scene, pos::Point3f, r::Float32, right_vec::Vec3f)
    p_scr = Point2f(Makie.project(scene, pos))
    p_rad_scr = Point2f(Makie.project(scene, pos + r * right_vec))
    return p_scr, max(norm(p_rad_scr - p_scr), 18.0f0)
end

function find_near_gate(state::AppState, mp)
    gts = state.gates[]
    isempty(gts) && return 0

    scene = state.lscene.scene
    dx = state.char_dx[]
    mouse_px = Point2f(mp[1], mp[2])
    mouse_local = mouse_px - Point2f(scene.viewport[].origin)

    plt, _ = Makie.pick(scene, mouse_px)
    hit_gate_mesh = (plt == state.gate_plot)

    best_idx = 0
    best_dist = Inf32
    right_vec = _camera_right_vec(scene)

    for (idx, g) in enumerate(gts)
        pos = Point3f(g.position)
        r   = max(Float32(g.radius), dx)
        p_scr, r_px = _screen_sphere_radius_px(scene, pos, r, right_vec)
        d_px = norm(mouse_local - p_scr)

        thresh = hit_gate_mesh ? max(r_px * 2.5f0, 45.0f0) : r_px
        if d_px <= thresh && d_px < best_dist
            best_dist = d_px
            best_idx = idx
        end
    end
    return best_idx
end


function _mean_mesh_edge_length(md::MeshData)::Float32
    coords = GeometryBasics.coordinates(md.mesh)
    faces = GeometryBasics.faces(md.mesh)
    isempty(faces) && return 1.0f0

    total = 0.0
    n_edges = 0
    @inbounds for f in faces
        p1, p2, p3 = coords[f[1]], coords[f[2]], coords[f[3]]
        total += norm(p2 - p1) + norm(p3 - p2) + norm(p1 - p3)
        n_edges += 3
    end
    len = n_edges > 0 ? Float32(total / n_edges) : 1.0f0
    return isfinite(len) && len > 1f-6 ? len : 1.0f0
end

function _mesh_bbox_diag(md::MeshData)::Float32
    coords = GeometryBasics.coordinates(md.mesh)
    isempty(coords) && return 1.0f0
    pmin = Vec3f(coords[1])
    pmax = Vec3f(coords[1])
    @inbounds for p in coords
        v = Vec3f(p)
        pmin = min.(pmin, v)
        pmax = max.(pmax, v)
    end
    d = norm(pmax - pmin)
    return isfinite(d) && d > 1f-6 ? d : 1.0f0
end

function _with_computed_gate_delays_core(
    gates::AbstractVector{ValveGate},
    L_char::Float32,
    F_char::Float32;
    r_ref::Float32 = 2.0f0,
    power::Float32 = 2.2f0,
    alpha::Float32 = 0.035f0
    )::Vector{ValveGate}

    isempty(gates) && return ValveGate[]

    t_ref = L_char / max(F_char, 1f-6)

    raw_times = Vector{Float32}(undef, length(gates))
    @inbounds for (i, g) in enumerate(gates)
        r = clamp(Float32(g.radius), GATE_RADIUS_MIN, GATE_RADIUS_MAX)
        ratio = max(r_ref / r, 1.0f0)
        raw_times[i] = alpha * t_ref * (ratio^power - 1.0f0)
    end

    t0 = minimum(raw_times)
    return [
        ValveGate(
            position  = g.position,
            radius    = g.radius,
            open_time = raw_times[i] - t0
        )
        for (i, g) in enumerate(gates)
    ]
end

"""
    with_computed_gate_delays(gates::AbstractVector{ValveGate}, vd::VoxelData;
                              r_ref::Float32 = 2.0f0,
                              power::Float32 = 2.2f0,
                              alpha::Float32 = 0.035f0) -> Vector{ValveGate}

Returns a copy of `gates` with `open_time` populated from each gate's `radius`
and normalized so the earliest gate opens at `t = 0.0f0`.
"""
function with_computed_gate_delays(
    gates::AbstractVector{ValveGate},
    vd::VoxelData;
    r_ref::Float32 = 2.0f0,
    power::Float32 = 2.2f0,
    alpha::Float32 = 0.035f0
    )::Vector{ValveGate}

    isempty(gates) && return ValveGate[]

    nx, ny, nz = size(vd.grid)
    dx, dy, dz = Float32.(vd.voxel_spacing)
    L_char = max(nx * dx, ny * dy, nz * dz)

    dx_mean = (dx + dy + dz) / 3.0f0
    base_h2 = 4.0f0 * dx_mean * dx_mean

    sum_F = 0.0
    count_F = 0
    @inbounds for idx in eachindex(vd.grid)
        if vd.grid[idx]
            rsq = Float32(vd.thickness[idx])
            if rsq > 0.0f0
                sum_F += Float64(base_h2 * rsq)
                count_F += 1
            end
        end
    end

    F_char = count_F > 0 ? Float32(sum_F / count_F) : base_h2
    return _with_computed_gate_delays_core(gates, L_char, F_char; r_ref, power, alpha)
end

function with_computed_gate_delays(
    gates::AbstractVector{ValveGate},
    mode::Symbol,
    md::MeshData,
    vd,
    surface_data;
    r_ref::Float32 = 2.0f0,
    power::Float32 = 2.2f0,
    alpha::Float32 = 0.035f0
    )::Vector{ValveGate}

    isempty(gates) && return ValveGate[]

    if mode === :voxel_3d && vd !== nothing
        return with_computed_gate_delays(gates, vd; r_ref, power, alpha)
    end

    L_char = _mesh_bbox_diag(md)
    F_char = if surface_data !== nothing && hasproperty(surface_data, :thickness)
        thk = surface_data.thickness
        isempty(thk) ? (2.0f0 * _mean_mesh_edge_length(md))^2 :
            Float32(sum(abs2, thk) / length(thk))
    else
        (2.0f0 * _mean_mesh_edge_length(md))^2
    end
    return _with_computed_gate_delays_core(gates, L_char, F_char; r_ref, power, alpha)
end

function compute_gate_delays(state::AppState, gates::AbstractVector{ValveGate} = state.gates[])
    return with_computed_gate_delays(
        gates,
        state.solver_mode[],
        state.meshdata[],
        state.voxeldata[],
        state.surface_data[],
    )
end

"""
    run_flow_solver(mode::Symbol, md::MeshData, vd, surface_data, gates::AbstractVector{ValveGate})

Dispatches the flow-front Eikonal solve and surface stats extraction according to `mode`.
"""
function run_flow_solver(
    mode::Symbol,
    md::MeshData,
    vd,
    surface_data,
    gts::AbstractVector{ValveGate};
    use_heat::Bool = false,
)
    if mode === :voxel_3d
        vd === nothing && error("VoxelData is required for :voxel_3d solver mode")
        sol = solve_eikonal_fim_ka(vd, gts)
        return project_voxel_to_mesh_triangles(md, vd, sol)
    elseif mode === :surface_2_5d
        sdata = surface_data === nothing ? SurfaceFlowData(md) : surface_data
        sol = use_heat ?
            solve_eikonal_surface_heat(md, sdata, gts) :
            solve_eikonal_surface_fim(md, sdata, gts)
        return compute_surface_flow_stats(md, sdata, sol)
    else
        error("Solver mode :$mode is not yet implemented")
    end
end


"""
    pick_surface_hit(state::AppState, mp) -> Union{Nothing, NamedTuple{(:point, :tri_idx), Tuple{Point3f, Int}}}

Casts a ray from screen coordinates `mp` against `state.meshdata[].tlas` and returns
both the exact 3D hit point and the 1-based hit triangle index.
"""
function pick_surface_hit(state::AppState, mp)
    vp = state.lscene.scene.viewport[]
    u = 2.0f0 * (Float32(mp[1]) - Float32(vp.origin[1])) / Float32(vp.widths[1]) - 1.0f0
    v = 2.0f0 * (Float32(mp[2]) - Float32(vp.origin[2])) / Float32(vp.widths[2]) - 1.0f0
    (-1.0f0 <= u <= 1.0f0 && -1.0f0 <= v <= 1.0f0) || return nothing

    inv_pv = inv(state.lscene.scene.camera.projectionview[])
    p_near_h = inv_pv * Vec4f(u, v, -1.0f0, 1.0f0)
    p_far_h  = inv_pv * Vec4f(u, v,  1.0f0, 1.0f0)

    p_near = Point3f(p_near_h[1], p_near_h[2], p_near_h[3]) / p_near_h[4]
    p_far  = Point3f(p_far_h[1],  p_far_h[2],  p_far_h[3])  / p_far_h[4]

    ray_vec = p_far - p_near
    ray_len = norm(ray_vec)
    ray_len > 1f-6 || return nothing

    ray = Raycore.Ray(o = p_near, d = SVector{3, Float32}(ray_vec / ray_len))
    hit_found, prim_idx, distance, _, _ = Raycore.closest_hit(state.meshdata[].tlas, ray)
    hit_found || return nothing

    hit_pt = p_near + Float32(distance) * (ray_vec / ray_len)
    tri_idx = prim_idx.metadata #to get the tri id
    
    return (position = hit_pt, tri_idx = tri_idx)
end

function is_near_fot_probe(state::AppState, mp)::Bool
    (state.voxel_confirmed[] && state.show_fot_probe[]) || return false

    scene = state.lscene.scene
    mouse_px = Point2f(mp[1], mp[2])
    mouse_local = mouse_px - Point2f(scene.viewport[].origin)

    plt, _ = Makie.pick(scene, mouse_px)
    plt == state.fot_probe_plot && return true

    p_scr, r_px = _screen_sphere_radius_px(
        scene, state.fot_probe_pos[], state.fot_probe_radius[], _camera_right_vec(scene)
    )
    return norm(mouse_local - p_scr) <= r_px
end


function compute_probe_radius(md::MeshData; frac::Float32 = 0.015f0)::Float32
    verts = GeometryBasics.coordinates(md.mesh)
    isempty(verts) && return 1.0f0
    bb = GeometryBasics.Rect3f(verts)
    diag = norm(bb.widths)
    return (isfinite(diag) && diag > 0.0f0) ? max(frac * diag, 0.25f0) : 1.0f0
end

# =============================================================================
# 3. State Initialization & Reactive Data Pipeline
# =============================================================================

function init_app_state()::AppState
    fig = Figure(size = (1400, 850))
    rowsize!(fig.layout, 1, Relative(1.0))
    rowgap!(fig.layout, 0)

    lscene = LScene(
        fig[1, 1];
        show_axis = false,
        scenekw = (
            backgroundcolor = RGBf(0.96, 0.96, 0.97),
            clear = true,
        )
    )
    overlay_scene = Scene(fig.scene; clear = false, camera = campixel!)
    triad_vp = lift(lscene.scene.viewport) do vp
        s = clamp(round(Int, 0.13 * vp.widths[2]), 70, 220)
        Rect2i(round(Int, vp.origin[1]) + 14, round(Int, vp.origin[2]) + 14, s, s)
    end
    triad_scene = Scene(fig.scene; clear = false, viewport = triad_vp)

    default_step = joinpath(pkgdir(@__MODULE__), "assets", "plate_with_ribs_2.step")
    current_filepath = Observable(default_step)
    is_cad_file      = Observable(true)

    init_sizes     = estimate_cad_mesh_sizes(default_step; diag_divisor = 100.0)
    cad_elem_size  = Observable(init_sizes.target_element_size)
    cad_min_curv   = Observable(init_sizes.min_curvature_size)
    cad_circle_pts = Observable(15)

    meshdata = Observable{MeshData}(
        load_step_mesh_as_surface(
            default_step;
            target_element_size = cad_elem_size[],
            min_curvature_size = cad_min_curv[],
            min_circle_points = cad_circle_pts[],
        )
    )

    solver_mode = Observable(:voxel_3d)
    surface_thickness_method = Observable(:shrinking_ball)
    surface_coupling_mode = Observable(:instant)
    surface_use_heat = Observable(false)
    res = Observable(100)
    voxel_confirmed = Observable(true)

    voxeldata = map!(Observable{Any}(), meshdata, res, solver_mode) do md, r, mode
        mode === :voxel_3d ? VoxelData(md; res = r) : nothing
    end
    surface_data = map!(
        Observable{Any}(),
        meshdata,
        solver_mode,
        surface_thickness_method,
        surface_coupling_mode,
    ) do md, mode, thk_method, cpl_mode
        mode === :surface_2_5d ?
            SurfaceFlowData(md; thickness_method = thk_method, coupling_mode = cpl_mode) :
            nothing
    end
    char_dx = lift(voxeldata, meshdata, solver_mode) do vd, md, mode
        (mode === :voxel_3d && vd !== nothing) ? Float32(vd.voxel_spacing[1]) : _mean_mesh_edge_length(md)
    end

    init_pos = Point3f(first(meshdata[].mesh.position))
    init_r   = char_dx[]
    gates = Observable([ValveGate(position = init_pos, open_time = 0.0f0, radius = init_r)])
    solver_gates = Observable(with_computed_gate_delays(gates[], solver_mode[], meshdata[], voxeldata[], surface_data[]))

    
    last_stats = Ref{Any}(
        run_flow_solver(
            solver_mode[], meshdata[], voxeldata[], surface_data[], solver_gates[];
            use_heat = surface_use_heat[],
        )
    )


    n_init_tris   = length(last_stats[].centroids)
    init_probe_tri = clamp(cld(n_init_tris, 2), 1, max(n_init_tris, 1))
    init_probe_pos = Point3f(last_stats[].centroids[init_probe_tri])

    fot_probe_tri = Observable(init_probe_tri)
    fot_probe_pos = Observable(init_probe_pos)

    status_label_text = Observable("Ready")
    stats = map!(
        Observable{Any}(),
        solver_mode,
        meshdata,
        voxeldata,
        surface_data,
        solver_gates,
        voxel_confirmed,
        surface_use_heat,
    ) do mode, md, vd, sdata, gts, confirmed, use_heat
        confirmed || return last_stats[]
        t0 = time()
        # set_status!(state, "Solving ..."; flush = true)
        status_label_text[] = "Solving ..."
        res_stats = run_flow_solver(mode, md, vd, sdata, gts; use_heat = use_heat)
        last_stats[] = res_stats
        dt_ms = round(Int, (time() - t0) * 1000)
        status_label_text[] = "Solved flow & projected stats in $(dt_ms) ms"
        return res_stats
    end

    vertex_itp_f32 = map!(md -> AngleWeightInterpolator(md, Float32), Observable{Any}(), meshdata)

    fill_time = lift(vertex_itp_f32, stats, meshdata, voxel_confirmed) do itp, st, md, confirmed
        n_verts = length(md.mesh.position)
        n_faces = length(GeometryBasics.faces(md.mesh))
        if !confirmed || length(st.fill_time) != n_faces
            return zeros(Float32, n_verts)
        end
        ft = itp(zeros(Float32, n_verts), st.fill_time)
        @inbounds for i in eachindex(ft)
            isfinite(ft[i]) || (ft[i] = 0.0f0)
        end
        return ft
    end

    
    # Pre-resize `fill_time.val` BEFORE `mesh_plot` (priority = 0) reacts to `meshdata`
    on(meshdata; priority = 100) do md
        n_verts = length(md.mesh.position)
        if length(fill_time[]) != n_verts
            fill_time.val = zeros(Float32, n_verts)
        end
    end

    fot_probe_radius = lift(md -> compute_probe_radius(md; frac = 0.015f0), meshdata)

    t_max = lift(fill_time) do ft
        m = maximum(ft)
        isfinite(m) && m > 0.0f0 ? m : 1.0f0
    end
    color_limits = @lift((0.0f0, $t_max))

    n_stops = 30
    fill_step = Observable(n_stops)
    cmap_name = Observable(:turbo)
    unfilled_grey = RGBAf(0.78, 0.78, 0.80, 1.0)
    preview_grey  = RGBAf(0.72, 0.74, 0.78, 0.28)

    base_cmap = map!(cname -> cgrad(cname, n_stops, categorical = true), Observable{Any}(), cmap_name)

    mesh_cmap = map!(Observable{Any}(), cmap_name, fill_step, voxel_confirmed) do cname, step, confirmed
        if !confirmed
            return cgrad(fill(preview_grey, n_stops), n_stops, categorical = true)
        end
        full_colors = cgrad(cname, n_stops, categorical = true).colors
        n_filled = clamp(round(Int, (step - 1) / (n_stops - 1) * n_stops), 0, n_stops)
        masked_colors = [i <= n_filled ? full_colors[i] : unfilled_grey for i in 1:n_stops]
        cgrad(masked_colors, n_stops, categorical = true)
    end

    slice_axis = Observable(3)
    slice_idx  = Observable(1)
    slice_max  = lift((vd, ax) -> vd === nothing ? 1 : max(size(vd.grid, ax), 1), voxeldata, slice_axis)

    on(slice_max) do mx
        slice_idx[] = clamp(round(Int, mx / 2), 1, mx)
    end

    polymer = Observable(:pa6)
    fiber_type =Observable(:gf)
    fiber_wt_fraction = Observable(0.3f0)
    mat_params = lift(polymer, fiber_type, fiber_wt_fraction) do pol, ft, fwf
        fiber_material_preset(;polymer = pol, fiber = ft, wt_frac = fwf)
    end

    flow_line_half_len = lift(meshdata) do md
        0.4 * compute_flow_line_len(md)
    end

    num_half_thk_layers = Observable(10)

    
    #preliminary
    tri_fot = Observable(compute_triangle_layered_fot(stats[]; n_layers = num_half_thk_layers[], mat = mat_params[]))
    vertex_fot = Observable(project_fot_to_vertices(vertex_itp_f32[], tri_fot[]))

    

    state = AppState(
        fig                = fig,
        lscene             = lscene,
        overlay_scene      = overlay_scene,
        triad_scene        = triad_scene,
        current_filepath   = current_filepath,
        is_cad_file        = is_cad_file,
        cad_elem_size      = cad_elem_size,
        cad_min_curv       = cad_min_curv,
        cad_circle_pts           = cad_circle_pts,
        meshdata                 = meshdata,
        solver_mode              = solver_mode,
        surface_thickness_method = surface_thickness_method,
        surface_coupling_mode    = surface_coupling_mode,
        surface_use_heat         = surface_use_heat,
        res                      = res,
        voxel_confirmed    = voxel_confirmed,
        voxeldata          = voxeldata,
        surface_data       = surface_data,
        char_dx            = char_dx,
        gates              = gates,
        solver_gates       = solver_gates,
        last_stats         = last_stats,
        stats              = stats,
        vertex_itp_f32     = vertex_itp_f32,
        fill_time          = fill_time,
        t_max              = t_max,
        color_limits       = color_limits,
        n_stops            = n_stops,
        fill_step          = fill_step,
        cmap_name          = cmap_name,
        base_cmap          = base_cmap,
        mesh_cmap          = mesh_cmap,
        slice_axis         = slice_axis,
        slice_idx          = slice_idx,
        slice_max          = slice_max,
        flow_line_half_len = flow_line_half_len,
        polymer            = polymer,
        fiber              = fiber_type,
        fiber_wt_fraction  = fiber_wt_fraction,
        material_params    = mat_params,
        num_half_thk_layers = num_half_thk_layers,
        tri_fot            = tri_fot,
        vertex_fot         = vertex_fot,
        fot_probe_pos      = fot_probe_pos,
        fot_probe_tri      = fot_probe_tri,
        fot_probe_radius   = fot_probe_radius,
        status_label_text  = status_label_text, 
    )

    on(state.meshdata) do md
        c1 = first_triangle_centroid(md)
        r_def = max(state.char_dx[], 1.5f0)
        new_gates = [ValveGate(position = c1, open_time = 0.0f0, radius = r_def)]
        state.dragged_gate[] = 0
        state.gates[] = new_gates
        state.solver_gates[] = compute_gate_delays(state, new_gates)

        faces  = GeometryBasics.faces(md.mesh)
        coords = GeometryBasics.coordinates(md.mesh)
        n_tris_new = length(faces)
        p_idx = clamp(cld(n_tris_new, 2), 1, max(n_tris_new, 1))
        f = faces[p_idx]
        p_mid = (Point3f(coords[f[1]]) + Point3f(coords[f[2]]) + Point3f(coords[f[3]])) / 3.0f0

        state.dragging_fot_probe[] = false
        state.fot_probe_tri[] = p_idx
        state.fot_probe_pos[] = p_mid

        fit_camera_to_mesh!(state.lscene, md)
    end

    on(state.res) do _
        state.solver_mode[] === :voxel_3d || return
        updated = compute_gate_delays(state)
        state.gates[] = updated
        state.solver_gates[] = updated
    end

    add_fot_update_functionality!(state)


    return state
end


function add_fot_update_functionality!(state::AppState)
    function sync_fot!()
        state.voxel_confirmed[] || return

        st  = state.stats[]
        itp = state.vertex_itp_f32[]
        mat = state.material_params[]
        n_l = max(state.num_half_thk_layers[], 1)

        n_tris  = length(st.flow_dir)
        n_verts = size(itp.W, 1)

        # Skip transient intermediate state during mesh reload before `stats` and `vertex_itp_f32` both finish updating
        size(itp.W, 2) == n_tris || return

        tfot = state.tri_fot[]
        if size(tfot.layers) != (n_l, n_tris)
            tfot = compute_triangle_layered_fot(st; n_layers = n_l, mat = mat)
            state.tri_fot.val = tfot
        else
            compute_triangle_layered_fot!(tfot, st; mat = mat)
        end

        vfot = state.vertex_fot[]
        if size(vfot.layers) != (n_l, n_verts)
            vfot = project_fot_to_vertices(itp, tfot)
            state.vertex_fot.val = vfot
        else
            project_fot_to_vertices!(vfot, itp, tfot)
        end

        notify(state.tri_fot)
        notify(state.vertex_fot)
    end

    onany(
        state.stats,
        state.vertex_itp_f32,
        state.material_params,
        state.num_half_thk_layers,
        state.voxel_confirmed,
    ) do _, _, _, _, _
        sync_fot!()
    end

    return nothing
end




# =============================================================================
# 4. 3D Scene, Camera & Overlays
# =============================================================================

"""
    fit_camera_to_mesh!(lscene::LScene, md::MeshData; view_dir = Vec3f(1.0f0, -1.2f0, 0.85f0))

Computes the exact AABB of `md.mesh`, centers `cam.lookat[]` on the geometry's bounding-box
center (even if imported far from `(0, 0, 0)`), and frames the part in an isometric view.
"""
function fit_camera_to_mesh!(
    lscene::LScene,
    md::MeshData;
    view_dir::Vec3f = Vec3f(1.0f0, -1.2f0, 0.85f0)
)
    verts = md.mesh.position
    isempty(verts) && return

    pmin = Point3f(Inf32, Inf32, Inf32)
    pmax = Point3f(-Inf32, -Inf32, -Inf32)
    @inbounds for v in verts
        p = Point3f(v)
        pmin = min.(pmin, p)
        pmax = max.(pmax, p)
    end

    bbox_center = 0.5f0 * (pmin + pmax)
    diag = norm(pmax - pmin)
    radius = max(0.5f0 * diag, 1.0f0)

    cam = cameracontrols(lscene.scene)
    dir = normalize(view_dir)
    dist = 2.2f0 * radius
    eye = bbox_center + dir * dist

    # Temporarily allow centering, update lookat/eye/up, and adjust orthographic zoom scale
    was_centered = cam.settings.center[]
    cam.settings.center[] = true
    update_cam!(lscene.scene, cam, eye, bbox_center, Vec3f(0.0f0, 0.0f0, 1.0f0))
    cam.settings.center[] = was_centered

    # Ensure orthographic projection scale fits the entire bounding sphere
    if hasproperty(cam, :ortho_zoom)
        cam.ortho_zoom[] = 1.15f0 * radius
    end

    # Scale near/far clip planes relative to part size so off-origin parts never clip
    cam.near[] = -10.0f0 * radius
    cam.far[]  =  10.0f0 * radius
    update_cam!(lscene.scene, cam)
end

function configure_cad_camera!(state::AppState)
    lscene = state.lscene
    cam = cameracontrols(lscene.scene)

    cam.settings.projectiontype[] = Makie.Orthographic
    cam.settings.cad[] = true
    cam.settings.zoom_shift_lookat[] = true
    cam.controls.left_key[] = false
    cam.controls.right_key[] = false
    cam.controls.up_key[] = false
    cam.controls.down_key[] = false


    # Keep rotation centered on `cam.lookat[]` (the geometry center or clicked pivot)
    if hasproperty(cam.settings, :rotation_center)
        cam.settings.rotation_center[] = :lookat
    end
    # Prevent unwanted camera roll (keeps Z-up turntable behavior like SolidWorks/Fusion)
    if hasproperty(cam.settings, :fixed_axis)
        cam.settings.fixed_axis[] = true
    end
    if hasproperty(cam.settings, :near_clip)
        cam.settings.near_clip[] = 1e-5
    end

    for prop in (:up_key, :down_key, :left_key, :right_key, :forward_key, :backward_key)
        if hasproperty(cam.settings, prop)
            getproperty(cam.settings, prop)[] = Keyboard.unknown
        end
    end

    # Frame initial geometry around its true bounding-box center
    fit_camera_to_mesh!(lscene, state.meshdata[])

    # Keep near/far planes wide enough during pan/zoom
    on(cam.eyeposition) do _
        verts = state.meshdata[].mesh.position
        isempty(verts) && return
        bb = GeometryBasics.Rect3(verts)
        r = max(0.5f0 * norm(bb.widths), 1.0f0)
        if cam.near[] > -5.0f0 * r
            cam.near[] = -10.0f0 * r
            cam.far[]  =  10.0f0 * r
        end
    end
end

function build_gate_meshes(state::AppState)
    return lift(state.gates, state.stats, state.char_dx, state.hovered_gate) do gts, st, dx, h_idx
        centroids = st.centroids
        normals   = st.normals

        col_normal = RGBAf(1.0, 0.85, 0.0, 0.45)
        col_active = RGBAf(1.0, 0.40, 0.0, 0.80)

        all_pts   = Point3f[]
        all_faces = GeometryBasics.TriangleFace{Int}[]
        all_cols  = RGBAf[]

        for (idx, g) in enumerate(gts)
            pos = Point3f(g.position)
            r = clamp(Float32(g.radius), GATE_RADIUS_MIN, GATE_RADIUS_MAX)
            h   = max(3.0f0 * r, 3.0f0 * dx)

            nearest_idx = argmin([sum(abs2, c - pos) for c in centroids])
            n_dir = Vec3f(normals[nearest_idx])
            n_len = sqrt(sum(abs2, n_dir))
            n_hat = n_len > 1f-6 ? (n_dir / n_len) : Vec3f(0.0f0, 0.0f0, 1.0f0)

            p_base = pos - 0.25f0 * dx * n_hat
            p_tip  = pos + h * n_hat

            cyl = GeometryBasics.Cylinder(p_base, p_tip, r)
            m   = GeometryBasics.triangle_mesh(GeometryBasics.Tesselation(cyl, 32))

            v_offset = length(all_pts)
            m_pts    = GeometryBasics.coordinates(m)
            m_faces  = GeometryBasics.faces(m)
            c_gate   = (idx == h_idx) ? col_active : col_normal

            append!(all_pts, m_pts)
            append!(all_cols, fill(c_gate, length(m_pts)))
            for f in m_faces
                push!(all_faces, GeometryBasics.TriangleFace{Int}(
                    f[1] + v_offset, f[2] + v_offset, f[3] + v_offset
                ))
            end
        end

        if isempty(all_pts)
            m_empty = GeometryBasics.triangle_mesh(GeometryBasics.Tesselation(
                GeometryBasics.Cylinder(Point3f(0), Point3f(0, 0, 1f-4), 1f-4), 8
            ))
            return GeometryBasics.normal_mesh(GeometryBasics.mesh(
                GeometryBasics.coordinates(m_empty),
                GeometryBasics.faces(m_empty);
                color = fill(RGBAf(0, 0, 0, 0), length(GeometryBasics.coordinates(m_empty)))
            ))
        end

        return GeometryBasics.normal_mesh(
            GeometryBasics.mesh(all_pts, all_faces; color = all_cols)
        )
    end
end

function build_voxel_slice_points(state::AppState)
    return lift(state.voxeldata, state.slice_axis, state.slice_idx, state.voxel_confirmed) do vd, ax, idx, confirmed
        pts = Point3f[]
        (confirmed || vd === nothing) && return pts

        grid = vd.grid
        nx, ny, nz = size(grid)
        dx, dy, dz = Float32.(vd.voxel_spacing)
        c0 = Point3f(vd.corner)

        if ax == 1 && 1 <= idx <= nx
            @inbounds for k in 1:nz, j in 1:ny
                grid[idx, j, k] && push!(pts, c0 + Vec3f((idx - 0.5f0) * dx, (j - 0.5f0) * dy, (k - 0.5f0) * dz))
            end
        elseif ax == 2 && 1 <= idx <= ny
            @inbounds for k in 1:nz, i in 1:nx
                grid[i, idx, k] && push!(pts, c0 + Vec3f((i - 0.5f0) * dx, (idx - 0.5f0) * dy, (k - 0.5f0) * dz))
            end
        elseif ax == 3 && 1 <= idx <= nz
            @inbounds for j in 1:ny, i in 1:nx
                grid[i, j, idx] && push!(pts, c0 + Vec3f((i - 0.5f0) * dx, (j - 0.5f0) * dy, (idx - 0.5f0) * dz))
            end
        end
        return pts
    end
end

function setup_3d_scene!(state::AppState)
    lscene = state.lscene

    plain_mesh = lift(state.meshdata) do md
        
        m = md.mesh
        coords = Point3f[Point3f(p) for p in GeometryBasics.coordinates(m)]
        faces  = [
            GeometryBasics.TriangleFace(f[1], f[2], f[3])
            for f in GeometryBasics.faces(m)
        ]
        return GeometryBasics.mesh(coords, faces)
    end

    state.mesh_plot = mesh!(
        lscene,
        plain_mesh;
        color = state.fill_time,
        colorrange = state.color_limits,
        colormap = state.mesh_cmap,
        transparency = @lift(!$(state.voxel_confirmed)),
        shading = true,
    )

    wireframe!(
        lscene,
        plain_mesh;
        color = RGBAf(0.12, 0.12, 0.15, 0.55),
        linewidth = 0.8,
        transparency = true,
        inspectable = false,
        visible = state.show_wireframe,
    )

    scatter!(
        lscene,
        build_voxel_slice_points(state);
        color = RGBf(0.05, 0.05, 0.05),
        markersize = 6.5,
        strokewidth = 0,
        overdraw = true,
        visible = @lift(!$(state.voxel_confirmed)),
    )

    configure_cad_camera!(state)

    state.gate_plot = mesh!(
        lscene,
        build_gate_meshes(state);
        transparency = true,
        shading = true,
        visible = @lift($(state.voxel_confirmed) && $(state.show_gates)),
    )

    setup_fot_probe_3d!(state)

    setup_diagnostic_overlays_3d!(state)
    setup_orientation_triad!(state)
end


function setup_fot_probe_3d!(state::AppState)
    lscene = state.lscene

    probe_pts = @lift([$(state.fot_probe_pos)])
    
    probe_color = @lift(
        $(state.hovered_fot_probe) ? RGBAf(1.0, 0.15, 0.90, 0.96) : RGBAf(0.92, 0.0, 0.72, 0.82)
    )

    state.fot_probe_plot = meshscatter!(
        lscene,
        probe_pts;
        marker = GeometryBasics.Sphere(Point3f(0), 1.0f0),
        markersize = state.fot_probe_radius,
        color = probe_color,
        transparency = true,
        shading = true,
        visible = @lift($(state.voxel_confirmed) && $(state.show_fot_probe)),
    )
end



"""
    build_triad_mesh()

Constructs a colored orientation triad mesh of 3 cylinders and 3 cones
(X = red, Y = green, Z = blue) centered at the origin.
"""
function build_triad_mesh()
    cyl_r = 0.055f0
    cyl_len = 0.72f0
    cone_r = 0.14f0
    cone_len = 0.32f0

    axes_spec = (
        (Vec3f(1.0f0, 0.0f0, 0.0f0), RGBAf(0.88, 0.18, 0.18, 1.0)),
        (Vec3f(0.0f0, 1.0f0, 0.0f0), RGBAf(0.18, 0.72, 0.22, 1.0)),
        (Vec3f(0.0f0, 0.0f0, 1.0f0), RGBAf(0.18, 0.42, 0.90, 1.0)),
    )

    all_pts   = Point3f[]
    all_faces = GeometryBasics.TriangleFace{Int}[]
    all_cols  = RGBAf[]

    for (dir, col) in axes_spec
        p0 = Point3f(-cyl_r * dir)
        p1 = Point3f(cyl_len * dir)
        p2 = Point3f((cyl_len + cone_len) * dir)

        for prim in (
            GeometryBasics.Cylinder(p0, p1, cyl_r),
            GeometryBasics.Cone(p1, p2, cone_r),
        )
            m = GeometryBasics.triangle_mesh(GeometryBasics.Tesselation(prim, 24))
            v_offset = length(all_pts)
            m_pts = GeometryBasics.coordinates(m)
            append!(all_pts, m_pts)
            append!(all_cols, fill(col, length(m_pts)))
            for f in GeometryBasics.faces(m)
                push!(all_faces, GeometryBasics.TriangleFace{Int}(
                    f[1] + v_offset, f[2] + v_offset, f[3] + v_offset
                ))
            end
        end
    end

    return GeometryBasics.normal_mesh(
        GeometryBasics.mesh(all_pts, all_faces; color = all_cols)
    )
end

function setup_orientation_triad!(state::AppState)
    mesh!(
        state.triad_scene,
        build_triad_mesh();
        shading = true,
        depth_shift = -0.97f0,
        inspectable = false,
    )

    cam = cameracontrols(state.lscene.scene)
    triad_cam = state.triad_scene.camera
    proj = Makie.orthographicprojection(Float32, -1.35f0, 1.35f0, -1.35f0, 1.35f0, 0.0f0, 100.0f0)

    function sync_triad_camera!()
        view_vec = Vec3f(cam.eyeposition[] - cam.lookat[])
        v_len = norm(view_vec)
        dir = v_len > 1f-6 ? (view_vec / v_len) : Vec3f(0.0f0, 0.0f0, 1.0f0)
        up_raw = Vec3f(cam.upvector[])
        u_len = norm(up_raw)
        up = u_len > 1f-6 ? (up_raw / u_len) : Vec3f(0.0f0, 1.0f0, 0.0f0)

        eye = 50.0f0 * dir
        view_mat = Makie.lookat(eye, Vec3f(0.0f0, 0.0f0, 0.0f0), up)
        triad_cam.view[] = view_mat
        triad_cam.projection[] = proj
        triad_cam.projectionview[] = proj * view_mat
        triad_cam.eyeposition[] = eye
        triad_cam.upvector[] = up
        triad_cam.view_direction[] = -dir
    end

    onany(cam.eyeposition, cam.lookat, cam.upvector; update = true) do _, _, _
        sync_triad_camera!()
    end
end

function setup_diagnostic_overlays_3d!(state::AppState)
    lscene = state.lscene

    flow_segments = lift(
        state.meshdata,
        state.stats,
        state.vertex_itp_f32,
        state.char_dx,
        state.show_flow_dirs,
    ) do md, st, itp, dx, visible
        visible || return Point3f[]
        return build_surface_streamlines(
            md, st, itp, dx;
            sep_dist = 1.0f0 * dx,
            step_size = 0.45f0 * dx,
            max_steps_per_dir = 160,
            smooth_iters = 3,
        )
    end

    linesegments!(
        lscene,
        flow_segments;
        color = RGBAf(0.08, 0.08, 0.08, 0.85),
        linewidth = 1.2,
        visible = state.show_flow_dirs,
    )

    weld_segments = lift(state.stats, state.char_dx, state.show_weld_lines) do st, dx, visible
        pts = Point3f[]
        visible || return pts

        normal_offset = 0.12f0 * dx
        half_len      = 0.55f0 * dx
        centroids = st.centroids
        normals   = st.normals
        flow_dirs = st.flow_dir
        weld_raw  = st.masks.weld_lines
        weld_inds = weld_raw isa AbstractVector{Bool} ? findall(weld_raw) : weld_raw
        n_tris    = length(centroids)

        @inbounds for i in weld_inds
            (1 <= i <= n_tris) || continue

            n = normals[i]
            u = flow_dirs[i]
            t_seam = cross(n, u)
            t_norm2 = sum(abs2, t_seam)

            if t_norm2 <= 1f-6
                ref = abs(n[1]) < 0.9f0 ? SVector{3, Float32}(1f0, 0f0, 0f0) : SVector{3, Float32}(0f0, 1f0, 0f0)
                t_seam = cross(n, ref)
                t_norm2 = sum(abs2, t_seam)
            end
            t_norm2 > 1f-6 || continue

            p_mid = Point3f(centroids[i] + normal_offset * n)
            step_vec = Vec3f((half_len / sqrt(t_norm2)) * t_seam)
            push!(pts, p_mid - step_vec)
            push!(pts, p_mid + step_vec)
        end
        return pts
    end

    linesegments!(
        lscene,
        weld_segments;
        color = RGBAf(1.0, 0.88, 0.0, 0.95),
        linewidth = 3.5,
        visible = state.show_weld_lines,
    )

    air_trap_pts = lift(state.stats, state.char_dx, state.show_air_traps) do st, dx, visible
        pts = Point3f[]
        visible || return pts

        normal_offset = 0.15f0 * dx
        centroids = st.centroids
        normals   = st.normals
        air_raw   = st.masks.air_traps
        air_inds  = air_raw isa AbstractVector{Bool} ? findall(air_raw) : air_raw
        n_tris    = length(centroids)

        @inbounds for i in air_inds
            (1 <= i <= n_tris) && push!(pts, Point3f(centroids[i] + normal_offset * normals[i]))
        end
        return pts
    end

    air_trap_radius = @lift(0.65f0 * $(state.char_dx))

    meshscatter!(
        lscene,
        air_trap_pts;
        marker = GeometryBasics.Sphere(Point3f(0), 1.0f0),
        markersize = air_trap_radius,
        color = RGBAf(0.95, 0.12, 0.12, 0.55),
        transparency = true,
        shading = true,
        visible = state.show_air_traps,
    )
end


# =============================================================================
# 5. Mouse & Keyboard Interaction Handlers
# =============================================================================
const GATE_RADIUS_MIN = 0.4f0 # 0.8 mm diameter (SFRP pinpoint minimum)
const GATE_RADIUS_MAX = 6.0f0 # 12.0 mm diameter (large structural valve gate)

function is_shift_pressed(fig::Figure)::Bool
    return ispressed(fig, Keyboard.left_shift) || ispressed(fig, Keyboard.right_shift)
end

function register_interaction_handlers!(state::AppState)
    fig = state.fig

    # Gate selection, drag/resize start, and solver trigger on release
    on(events(fig).mousebutton; priority = 10) do event
        state.voxel_confirmed[] || return Consume(false)
        if event.button == Mouse.left
            if event.action == Mouse.press
                mp = events(fig).mouseposition[]
                shift_down = is_shift_pressed(fig)

                # 1. Check FOT sampling probe drag first (unless Shift-resizing a gate)
                if !shift_down && is_near_fot_probe(state, mp)
                    state.dragging_fot_probe[] = true
                    state.hovered_fot_probe[] = true
                    return Consume(true)
                end

                # 2. Check valve gate selection / resize
                g_idx = state.show_gates[] ? find_near_gate(state, mp) : 0
                if g_idx == 0 && shift_down && state.show_gates[] && state.hovered_gate[] > 0
                    g_idx = state.hovered_gate[]
                end

                if 1 <= g_idx <= length(state.gates[])
                    state.dragged_gate[] = g_idx
                    state.hovered_gate[] = g_idx
                    state.gate_moved[] = false

                    if shift_down
                        state.resizing_gate[] = true
                        state.resize_start_y[] = Float32(mp[2])
                        state.resize_start_r[] = Float32(state.gates[][g_idx].radius)
                    else
                        state.resizing_gate[] = false
                    end
                    return Consume(true)
                end
            elseif event.action == Mouse.release
                if state.dragging_fot_probe[]
                    state.dragging_fot_probe[] = false
                    state.hovered_fot_probe[] = is_near_fot_probe(state, events(fig).mouseposition[])
                    return Consume(true)
                end

                if state.dragged_gate[] > 0
                    state.dragged_gate[] = 0
                    state.resizing_gate[] = false
                    state.hovered_gate[] = state.show_gates[] ? find_near_gate(state, events(fig).mouseposition[]) : 0
                    if state.gate_moved[]
                        state.gate_moved[] = false
                        updated = compute_gate_delays(state)
                        state.gates[] = updated
                        state.solver_gates[] = updated
                    end
                    return Consume(true)
                end
            end
        end
        return Consume(false)
    end

    on(events(fig).mouseposition; priority = 10) do mp
        state.voxel_confirmed[] || return Consume(false)

        # Active FOT probe drag over surface triangles
        if state.dragging_fot_probe[] && ispressed(fig, Mouse.left)
            hit = pick_surface_hit(state, mp)
            if hit !== nothing
                state.fot_probe_pos[] = hit.position
                if state.fot_probe_tri[] != hit.tri_idx
                    state.fot_probe_tri[] = hit.tri_idx
                end
            end
            return Consume(true)
        end

        g_drag = state.dragged_gate[]
        if g_drag > 0 && ispressed(fig, Mouse.left) && 1 <= g_drag <= length(state.gates[])
            gts = copy(state.gates[])
            old_g = gts[g_drag]

            if state.resizing_gate[]
                dy_px = Float32(mp[2]) - state.resize_start_y[]
                raw_r = state.resize_start_r[] + 0.025f0 * dy_px
                new_r = clamp(raw_r, GATE_RADIUS_MIN, GATE_RADIUS_MAX)

                if abs(Float32(old_g.radius) - new_r) > 1f-4
                    gts[g_drag] = ValveGate(position = old_g.position, open_time = old_g.open_time, radius = new_r)
                    state.gates[] = gts
                    state.gate_moved[] = true
                end
            else
                new_pos = pick_surface_hit(state, mp)
                if new_pos !== nothing && sum(abs2, Point3f(old_g.position) - new_pos.position) > 1f-6
                    gts[g_drag] = ValveGate(position = new_pos.position, open_time = old_g.open_time, radius = old_g.radius)
                    state.gates[] = gts
                    state.gate_moved[] = true
                end
            end
            return Consume(true)
        else
            new_probe_hover = is_near_fot_probe(state, mp)
            if state.hovered_fot_probe[] != new_probe_hover
                state.hovered_fot_probe[] = new_probe_hover
            end

            new_hover = state.show_gates[] ? find_near_gate(state, mp) : 0
            if state.hovered_gate[] != new_hover
                state.hovered_gate[] = new_hover
            end
            return Consume(false)
        end
    end


# Set orbit pivot to clicked CAD surface point on Right/Middle press (CAD style)
    on(events(fig).mousebutton; priority = 15) do event
        if event.action == Mouse.press && event.button == Mouse.middle
            mp = events(fig).mouseposition[]
            hit_pt = pick_surface_hit(state, mp)
            if hit_pt !== nothing
                cam = cameracontrols(state.lscene.scene)
                offset = cam.eyeposition[] - cam.lookat[]
                cam.lookat[] = hit_pt.position
                cam.eyeposition[] = hit_pt.position + offset
                update_cam!(state.lscene.scene, cam)
            end
        end
        return Consume(false) # Do NOT consume so Makie's orbit drag still starts!
    end


    # Keyboard shortcuts: 'a' to add gate under cursor, 'd' to delete hovered gate
    on(events(state.lscene.scene).keyboardbutton; priority = 20) do event
        (state.voxel_confirmed[] && !state.textbox_focused[]) || return Consume(false)
        event.action == Keyboard.press || return Consume(false)

        if event.key == Keyboard.a
            mp = events(fig).mouseposition[]
            new_pos = pick_surface_hit(state, mp)
            if new_pos !== nothing
                gts = copy(state.gates[])
                default_r = isempty(gts) ? state.char_dx[] : gts[end].radius
                push!(gts, ValveGate(position = new_pos.position, open_time = 0.0f0, radius = default_r))
                state.dragged_gate[] = 0
                updated = compute_gate_delays(state, gts)
                state.gates[] = updated
                state.solver_gates[] = updated
                state.hovered_gate[] = length(gts)
            end
            return Consume(true)
        elseif event.key == Keyboard.d
            gts = state.gates[]
            if length(gts) > 1
                mp = events(fig).mouseposition[]
                target_idx = state.hovered_gate[] > 0 ? state.hovered_gate[] : find_near_gate(state, mp)
                if 1 <= target_idx <= length(gts)
                    new_gts = copy(gts)
                    deleteat!(new_gts, target_idx)
                    state.dragged_gate[] = 0
                    updated = compute_gate_delays(state, new_gts)
                    state.gates[] = updated
                    state.solver_gates[] = updated
                    state.hovered_gate[] = find_near_gate(state, mp)
                end
            end
            return Consume(true)
        elseif event.key == Keyboard.f
            fit_camera_to_mesh!(state.lscene, state.meshdata[])
            return Consume(true)
        end
        return Consume(false)
    end
end
# =============================================================================
# 6. Modular HUD / Overlay Panels
# =============================================================================

function draw_panel_card!(overlay_scene::Scene, rect::Observable{Rect2f}; alpha::Float64 = 0.90)
    poly!(
        overlay_scene,
        rect,
        color = RGBAf(1.0, 1.0, 1.0, alpha),
        strokecolor = RGBAf(0.5, 0.5, 0.5, 0.4),
        strokewidth = 1.0,
        overdraw = true,
    )
end

function track_textbox_focus!(state::AppState, tbs...)
    for tb in tbs
        on(tb.focused) do f
            state.textbox_focused[] = f
        end
    end
end

function set_block_visible!(block, vis::Bool)
    if hasproperty(block, :elements)
        for el in values(block.elements)
            set_visible_recursive!(el, vis)
        end
    end
    if hasproperty(block, :blockscene) && block.blockscene !== nothing
        set_visible_recursive!(block.blockscene, vis)
    end
end

function build_geometry_panel!(state::AppState, left_panel_w::Int)
    sc = state.overlay_scene
    # Compact height (168 px) for discrete mesh files (Element Size + Remesh Mesh),
    # full height (202 px) for CAD files (adds Min Curvature + Remesh CAD)
    geom_panel_h = @lift($(state.is_cad_file) ? 202 : 168)

    geom_card_rect = lift(state.lscene.scene.viewport, geom_panel_h) do vp, h
        x0 = vp.origin[1] + 14
        y0 = vp.origin[2] + vp.widths[2] - h - 14
        Rect2f(x0, y0, left_panel_w, h)
    end
    draw_panel_card!(sc, geom_card_rect; alpha = 0.90)

    text!(
        sc,
        @lift(Point2f($geom_card_rect.origin[1] + 12, $geom_card_rect.origin[2] + $geom_card_rect.widths[2] - 16));
        text = "Geometry", fontsize = 13, font = :bold, color = :gray15,
        align = (:left, :center), overdraw = true,
    )

    btn_load = Button(
        sc;
        bbox = @lift(BBox(
            $geom_card_rect.origin[1] + 12, $geom_card_rect.origin[1] + left_panel_w - 12,
            $geom_card_rect.origin[2] + $geom_card_rect.widths[2] - 54,
            $geom_card_rect.origin[2] + $geom_card_rect.widths[2] - 30
        )),
        label = "Load Geometry...", fontsize = 12, tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(btn_load.blockscene)

    geom_label = lift(state.current_filepath, state.meshdata) do fp, md
        n_v = length(GeometryBasics.coordinates(md.mesh))
        n_f = length(GeometryBasics.faces(md.mesh))
        "$(basename(fp)) (V:$(n_v), F:$(n_f))"
    end

    text!(
        sc,
        @lift(Point2f($geom_card_rect.origin[1] + 12, $geom_card_rect.origin[2] + $geom_card_rect.widths[2] - 67));
        text = geom_label, fontsize = 10, color = :gray35,
        align = (:left, :center), overdraw = true,
    )

    offscreen_bbox = BBox(-2000.0, -1999.0, -2000.0, -1999.0)

    # Row 1: Element Size (always visible for both CAD and discrete surface remeshing)
    text!(
        sc,
        @lift(Point2f($geom_card_rect.origin[1] + 12, $geom_card_rect.origin[2] + $geom_card_rect.widths[2] - 95));
        text = "Element Size:", fontsize = 11, color = :gray20,
        align = (:left, :center), overdraw = true,
    )

    tb_elem_size = Textbox(
        sc;
        bbox = @lift(BBox(
            $geom_card_rect.origin[1] + 105, $geom_card_rect.origin[1] + left_panel_w - 12,
            $geom_card_rect.origin[2] + $geom_card_rect.widths[2] - 108,
            $geom_card_rect.origin[2] + $geom_card_rect.widths[2] - 82
        )),
        stored_string = string(state.cad_elem_size[]),
        displayed_string = string(state.cad_elem_size[]),
        placeholder = "",
        textpadding = (6, 6, 4, 4),
        fontsize = 11, tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(tb_elem_size.blockscene)

    # Row 2: Min Curvature (CAD only)
    text!(
        sc,
        @lift(Point2f($geom_card_rect.origin[1] + 12, $geom_card_rect.origin[2] + $geom_card_rect.widths[2] - 129));
        text = "Min Curvature:", fontsize = 11, color = :gray20,
        align = (:left, :center), visible = state.is_cad_file, overdraw = true,
    )

    tb_min_curv = Textbox(
        sc;
        bbox = lift(geom_card_rect, state.is_cad_file) do r, show_cad
            show_cad || return offscreen_bbox
            BBox(
                r.origin[1] + 105, r.origin[1] + left_panel_w - 12,
                r.origin[2] + r.widths[2] - 142,
                r.origin[2] + r.widths[2] - 116
            )
        end,
        stored_string = string(state.cad_min_curv[]),
        displayed_string = string(state.cad_min_curv[]),
        placeholder = "",
        textpadding = (6, 6, 4, 4),
        fontsize = 11, tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(tb_min_curv.blockscene)

    # Row 3: Remesh CAD (CAD only, left half) & Remesh Mesh (always visible, right half or full width)
    btn_remesh_cad = Button(
        sc;
        bbox = lift(geom_card_rect, state.is_cad_file) do r, show_cad
            show_cad || return offscreen_bbox
            mid_x = r.origin[1] + 0.5 * left_panel_w
            BBox(
                r.origin[1] + 12, mid_x - 3,
                r.origin[2] + 14, r.origin[2] + 42
            )
        end,
        label = "Remesh CAD", fontsize = 11, tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(btn_remesh_cad.blockscene)

    btn_remesh_mesh = Button(
        sc;
        bbox = lift(geom_card_rect, state.is_cad_file) do r, show_cad
            x_left = show_cad ? (r.origin[1] + 0.5 * left_panel_w + 3) : (r.origin[1] + 12)
            BBox(
                x_left, r.origin[1] + left_panel_w - 12,
                r.origin[2] + 14, r.origin[2] + 42
            )
        end,
        label = "Remesh Mesh", fontsize = 11, tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(btn_remesh_mesh.blockscene)

    track_textbox_focus!(state, tb_elem_size, tb_min_curv)

    on(state.is_cad_file; update = true) do show_cad
        for widget in (tb_min_curv, btn_remesh_cad)
            set_block_visible!(widget, show_cad)
        end
    end

    # Sync textboxes if `cad_elem_size` / `cad_min_curv` are updated by Load Project
    for (obs, tb) in ((state.cad_elem_size, tb_elem_size), (state.cad_min_curv, tb_min_curv))
        on(obs) do val
            s = string(val)
            tb.displayed_string[] != s && (tb.displayed_string[] = s)
            tb.stored_string[]    != s && (tb.stored_string[]    = s)
        end
    end

    on(btn_remesh_cad.clicks) do _
        state.is_cad_file[] || return
        
        es = tryparse(Float64, strip(tb_elem_size.stored_string[]))
        mc = tryparse(Float64, strip(tb_min_curv.stored_string[]))
        es !== nothing && es > 0 && (state.cad_elem_size[] = es)
        mc !== nothing && mc > 0 && (state.cad_min_curv[] = mc)

        state.voxel_confirmed[] = false
        set_status!(state, "Remeshing CAD to elem size $es, min curvature size $mc")
        state.meshdata[] = load_step_mesh_as_surface(
            state.current_filepath[];
            target_element_size = state.cad_elem_size[],
            min_curvature_size = state.cad_min_curv[],
            min_circle_points = state.cad_circle_pts[],
        )
        set_status!(state, "Remeshed CAD!")
    end

    on(btn_remesh_mesh.clicks) do _
        es = tryparse(Float64, strip(tb_elem_size.stored_string[]))
        es !== nothing && es > 0 && (state.cad_elem_size[] = es)

        set_status!(state, "Remeshing mesh to elem size $es")
        remeshed_surf = remesh_surface_gmsh(
            state.meshdata[].mesh;
            target_size = state.cad_elem_size[],
        )
        state.voxel_confirmed[] = false
        set_status!(state, "Remeshed mesh!")
        state.meshdata[] = MeshData(remeshed_surf)
    end

    on(btn_load.clicks) do _
        filepath = pick_file()
        (isempty(filepath) || !isfile(filepath)) && return

        ext = lowercase(splitext(filepath)[2])
        if ext in CAD_EXTS
            state.current_filepath[] = filepath
            state.is_cad_file[] = true
            state.voxel_confirmed[] = false
            set_status!(state, "Sizing & meshing $(basename(filepath))...")

            sizes = estimate_cad_mesh_sizes(filepath; diag_divisor = 100.0)
            state.cad_elem_size[] = sizes.target_element_size
            state.cad_min_curv[]  = sizes.min_curvature_size

            state.meshdata[] = load_step_mesh_as_surface(
                filepath;
                target_element_size = state.cad_elem_size[],
                min_curvature_size = state.cad_min_curv[],
                min_circle_points = state.cad_circle_pts[],
            )
            set_status!(state, "CAD file loaded (elem size = $(state.cad_elem_size[]))"; flush = false)

        elseif ext in MESH_EXTS
            state.current_filepath[] = filepath
            state.is_cad_file[] = false
            state.voxel_confirmed[] = false
            set_status!(state, "Loading mesh $(basename(filepath))...")

            md = MeshData(filepath)
            state.cad_elem_size[] = estimate_mesh_target_size(md; diag_divisor = 100.0)
            state.meshdata[]      = md
            set_status!(state, "Mesh file loaded!"; flush = false)
        end
    end

    return geom_card_rect
end



function build_voxel_panel!(state::AppState, geom_card_rect::Observable{Rect2f}, left_panel_w::Int)
    sc = state.overlay_scene
    is_voxel   = @lift($(state.solver_mode) === :voxel_3d)
    is_surface = @lift($(state.solver_mode) === :surface_2_5d)
    vox_panel_h = @lift($(is_voxel) ? 178 : 182)

    vox_card_rect = lift(geom_card_rect, vox_panel_h) do g_rect, h
        Rect2f(g_rect.origin[1], g_rect.origin[2] - h - 12, left_panel_w, h)
    end
    draw_panel_card!(sc, vox_card_rect; alpha = 0.90)

    text!(
        sc,
        @lift(Point2f($vox_card_rect.origin[1] + 12, $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 18));
        text = "Solver", fontsize = 13, font = :bold, color = :gray15,
        align = (:left, :center), overdraw = true,
    )

    # Header row: 3D <-> 2.5D Toggle
    text!(
        sc,
        @lift(Point2f($vox_card_rect.origin[1] + 114, $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 18));
        text = "3D", fontsize = 11,
        font = @lift($(is_voxel) ? :bold : :regular),
        color = @lift($(is_voxel) ? :gray10 : :gray45),
        align = (:right, :center), overdraw = true,
    )

    tgl_solver = Toggle(
        sc;
        bbox = @lift(BBox(
            $vox_card_rect.origin[1] + 120, $vox_card_rect.origin[1] + 158,
            $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 27,
            $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 9
        )),
        active = (state.solver_mode[] === :surface_2_5d),
        tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(tgl_solver.blockscene)

    text!(
        sc,
        @lift(Point2f($vox_card_rect.origin[1] + 164, $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 18));
        text = "2.5D", fontsize = 11,
        font = @lift($(is_surface) ? :bold : :regular),
        color = @lift($(is_surface) ? :gray10 : :gray45),
        align = (:left, :center), overdraw = true,
    )

    on(tgl_solver.active) do act
        target = act ? :surface_2_5d : :voxel_3d
        if state.solver_mode[] !== target
            lbl = act ? "2.5D Surface" : "3D Voxel"
            set_status!(state, "Switching solver to $lbl...")
            state.solver_mode[] = target
        end
    end
    on(state.solver_mode) do m
        target = (m === :surface_2_5d)
        tgl_solver.active[] != target && (tgl_solver.active[] = target)
    end

    offscreen_bbox = BBox(-2000.0, -1999.0, -2000.0, -1999.0)

    # --- 3D Voxel Controls ---
    text!(
        sc,
        @lift(Point2f($vox_card_rect.origin[1] + 12, $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 48));
        text = "Max Voxels:", fontsize = 11, color = :gray20,
        align = (:left, :center), overdraw = true, visible = is_voxel,
    )

    tb_res = Textbox(
        sc;
        bbox = @lift($(is_voxel) ? BBox(
            $vox_card_rect.origin[1] + 95, $vox_card_rect.origin[1] + left_panel_w - 12,
            $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 60,
            $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 36
        ) : offscreen_bbox),
        stored_string = string(state.res[]), placeholder = "100",
        fontsize = 11, tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(tb_res.blockscene)
    track_textbox_focus!(state, tb_res)

    on(tb_res.stored_string) do s
        state.solver_mode[] === :voxel_3d || return
        val = tryparse(Int, strip(s))
        if val !== nothing && 10 <= val <= state.max_voxel_res
            state.voxel_confirmed[] = false
            state.res[] != val && (state.res[] = val)
        end
    end

    voxel_blocks = Any[tb_res]

    btn_w3 = (left_panel_w - 36) / 3
    axis_labels = ("X", "Y", "Z")
    for ax in 1:3
        x_left  = 12 + (ax - 1) * (btn_w3 + 6)
        x_right = ax == 3 ? (left_panel_w - 12) : (x_left + btn_w3)
        lbl_str = axis_labels[ax]

        btn = Button(
            sc;
            bbox = @lift($(is_voxel) ? BBox(
                $vox_card_rect.origin[1] + x_left, $vox_card_rect.origin[1] + x_right,
                $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 94,
                $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 70
            ) : offscreen_bbox),
            label = @lift($(state.slice_axis) == ax ? "[$lbl_str]" : lbl_str),
            fontsize = 11, tellwidth = false, tellheight = false,
        )
        set_overdraw_recursive!(btn.blockscene)
        push!(voxel_blocks, btn)
        on(btn.clicks) do _
            state.voxel_confirmed[] = false
            state.slice_axis[] = ax
        end
    end

    slice_slider = Slider(
        sc;
        bbox = @lift($(is_voxel) ? BBox(
            $vox_card_rect.origin[1] + 12, $vox_card_rect.origin[1] + left_panel_w - 64,
            $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 124,
            $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 102
        ) : offscreen_bbox),
        range = @lift(1:$(state.slice_max)),
        startvalue = state.slice_idx[],
        tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(slice_slider.blockscene)
    push!(voxel_blocks, slice_slider)

    on(slice_slider.value) do val
        state.slice_idx[] = val
    end
    on(state.slice_idx) do val
        slice_slider.value[] != val && set_close_to!(slice_slider, val)
    end

    text!(
        sc,
        @lift(Point2f($vox_card_rect.origin[1] + left_panel_w - 58, $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 113));
        text = @lift("$( $(state.slice_idx) )/$( $(state.slice_max) )"),
        fontsize = 10, color = :gray25, align = (:left, :center), overdraw = true, visible = is_voxel,
    )

    # --- 2.5D Surface FIM Controls (GridLayout + Menus, matching Material/Save panels) ---
    offscreen_surface_bbox = BBox(-2000.0, -2000.0 + (left_panel_w - 24), -2000.0, -1902.0)
    gl_surface = GridLayout(
        bbox = @lift($(is_surface) ? BBox(
            $vox_card_rect.origin[1] + 12,
            $vox_card_rect.origin[1] + left_panel_w - 12,
            $vox_card_rect.origin[2] + 46,
            $vox_card_rect.origin[2] + $vox_card_rect.widths[2] - 34
        ) : offscreen_surface_bbox),
        rowgap = 8,
        colgap = 8,
        alignmode = Inside(),
    )
    gl_surface.parent = state.fig

    thk_options = [
        ("Shrinking Ball", :shrinking_ball),
        ("Tiled EDT",      :tiled_edt),
    ]
    thk_default = state.surface_thickness_method[] === :tiled_edt ? "Tiled EDT" : "Shrinking Ball"

    Label(gl_surface[1, 1], "Thickness:"; fontsize = 11, color = :gray20, halign = :left, tellwidth = true)
    menu_thickness = Menu(
        gl_surface[1, 2];
        options = thk_options,
        default = thk_default,
        direction = :down,
        fontsize = 11,
        textpadding = (6, 6, 4, 4),
        tellwidth = false,
        tellheight = false,
    )

    cpl_options = [
        ("Instant (Δt=0)", :instant),
        ("Through-Wall",   :through_thickness),
    ]
    cpl_default = state.surface_coupling_mode[] === :through_thickness ? "Through-Wall" : "Instant (Δt=0)"

    Label(gl_surface[2, 1], "Coupling:"; fontsize = 11, color = :gray20, halign = :left, tellwidth = true)
    menu_coupling = Menu(
        gl_surface[2, 2];
        options = cpl_options,
        default = cpl_default,
        direction = :down,
        fontsize = 11,
        textpadding = (6, 6, 4, 4),
        tellwidth = false,
        tellheight = false,
    )

    Label(gl_surface[3, 1], "Heat Method:"; fontsize = 11, color = :gray20, halign = :left, tellwidth = true)
    tgl_heat = Toggle(
        gl_surface[3, 2];
        active = state.surface_use_heat[],
        halign = :left,
        tellwidth = false,
        tellheight = false,
    )
    set_overdraw_recursive!(tgl_heat.blockscene)

    on(tgl_heat.active) do act
        state.surface_use_heat[] != act && (state.surface_use_heat[] = act)
    end
    on(state.surface_use_heat) do act
        tgl_heat.active[] != act && (tgl_heat.active[] = act)
    end

    colsize!(gl_surface, 1, Auto())
    colsize!(gl_surface, 2, Relative(0.68))

    for elem in contents(gl_surface)
        elem isa Label && set_overdraw_recursive!(elem.blockscene)
    end
    for m in (menu_thickness, menu_coupling)
        set_overdraw_recursive!(m.blockscene)
        on(m.is_open) do _
            set_overdraw_recursive!(m.blockscene)
        end
    end

    on(menu_thickness.selection) do sel
        sel !== nothing && state.surface_thickness_method[] !== sel && (state.surface_thickness_method[] = sel)
    end
    on(state.surface_thickness_method) do m
        menu_thickness.selection[] !== m && (menu_thickness.selection[] = m)
    end

    on(menu_coupling.selection) do sel
        sel !== nothing && state.surface_coupling_mode[] !== sel && (state.surface_coupling_mode[] = sel)
    end
    on(state.surface_coupling_mode) do m
        menu_coupling.selection[] !== m && (menu_coupling.selection[] = m)
    end

    for blk in voxel_blocks
        set_block_visible!(blk, is_voxel[])
    end
    on(is_voxel) do vis
        for blk in voxel_blocks
            set_block_visible!(blk, vis)
        end
    end

    btn_vox_ok = Button(
        sc;
        bbox = @lift(BBox(
            $vox_card_rect.origin[1] + 12, $vox_card_rect.origin[1] + left_panel_w - 12,
            $vox_card_rect.origin[2] + 12, $vox_card_rect.origin[2] + 38
        )),
        label = @lift($(state.voxel_confirmed) ? "Confirmed ✓" : "OK (Run Solver)"),
        fontsize = 12, tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(btn_vox_ok.blockscene)

    on(btn_vox_ok.clicks) do _
        if state.solver_mode[] === :voxel_3d
            val = tryparse(Int, strip(tb_res.stored_string[]))
            if val !== nothing && 10 <= val <= state.max_voxel_res && state.res[] != val
                state.res[] = val
            end
        end
        state.voxel_confirmed[] = true
    end
    return vox_card_rect
end

function build_colorbar_panel!(state::AppState, card_w::Int)
    sc = state.overlay_scene
    bar_w, bar_h = 16, 260
    menu_h = 26
    card_h = bar_h + menu_h + 34

    cb_card_rect = lift(state.lscene.scene.viewport) do vp
        x0 = vp.origin[1] + vp.widths[1] - card_w - 14
        y0 = vp.origin[2] + vp.widths[2] - card_h - 14
        Rect2f(x0, y0, card_w, card_h)
    end
    draw_panel_card!(sc, cb_card_rect; alpha = 0.85)

    cmap_options = zip(
        ["turbo", "thermal", "actonS", "rainbow", "fastie", "phase", "flag", "spectral"],
        [:turbo, :thermal, :actonS, :gist_rainbow, :fastie, :phase, :flag, :nipy_spectral],
    )
    cmap_menu = Menu(
        sc;
        bbox = @lift(BBox(
            $cb_card_rect.origin[1] + 10, $cb_card_rect.origin[1] + $cb_card_rect.widths[1] - 10,
            $cb_card_rect.origin[2] + $cb_card_rect.widths[2] - 12 - menu_h,
            $cb_card_rect.origin[2] + $cb_card_rect.widths[2] - 12
        )),
        options = cmap_options,
        default = "turbo",
        direction = :down,
        fontsize = 11,
        textpadding = (6, 6, 4, 4),
        tellwidth = false,
        tellheight = false,
    )
    set_overdraw_recursive!(cmap_menu.blockscene)
    on(cmap_menu.is_open) do _
        set_overdraw_recursive!(cmap_menu.blockscene)
    end
    on(cmap_menu.selection) do sel
        sel !== nothing && (state.cmap_name[] = sel)
    end

    cb = Colorbar(
        sc;
        bbox = @lift(BBox(
            $cb_card_rect.origin[1] + 12, $cb_card_rect.origin[1] + $cb_card_rect.widths[1] - 10,
            $cb_card_rect.origin[2] + 12, $cb_card_rect.origin[2] + $cb_card_rect.widths[2] - 22 - menu_h
        )),
        limits = state.color_limits,
        colormap = state.base_cmap,
        width = bar_w, height = bar_h,
        halign = :left, valign = :center,
        label = "Fill Time",
        tickformat = "{:.3f}",
        ticklabelsize = 12, labelsize = 13,
        labelpadding = 6, ticklabelpad = 6, tickalign = 0,
        tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(cb.blockscene)
    on(state.color_limits) do _
        set_overdraw_recursive!(cb.blockscene)
    end

    return cb_card_rect
end

function build_timeline_panel!(state::AppState)
    sc = state.overlay_scene
    slider_card_h = 54

    slider_card_rect = lift(state.lscene.scene.viewport) do vp
        w = clamp(vp.widths[1] * 0.52, 340.0, 680.0)
        x0 = vp.origin[1] + (vp.widths[1] - w) * 0.5
        y0 = vp.origin[2] + 16
        Rect2f(x0, y0, w, slider_card_h)
    end
    draw_panel_card!(sc, slider_card_rect; alpha = 0.88)

    play_btn = Button(
        sc;
        bbox = @lift(BBox(
            $slider_card_rect.origin[1] + 12, $slider_card_rect.origin[1] + 46,
            $slider_card_rect.origin[2] + 11, $slider_card_rect.origin[2] + $slider_card_rect.widths[2] - 11
        )),
        label = @lift($(state.is_playing) ? "||" : "▶"),
        fontsize = 13, tellwidth = false, tellheight = false,
    )

    fill_slider = Slider(
        sc;
        bbox = @lift(BBox(
            $slider_card_rect.origin[1] + 56, $slider_card_rect.origin[1] + $slider_card_rect.widths[1] - 165,
            $slider_card_rect.origin[2] + 11, $slider_card_rect.origin[2] + $slider_card_rect.widths[2] - 11
        )),
        range = 1:state.n_stops,
        startvalue = state.n_stops,
        tellwidth = false, tellheight = false,
    )
    set_overdraw_recursive!(play_btn.blockscene)
    set_overdraw_recursive!(fill_slider.blockscene)

    on(fill_slider.value) do val
        state.fill_step[] = val
    end

    time_label_str = lift(state.fill_step, state.t_max) do step, tmax
        frac = (step - 1) / (state.n_stops - 1)
        t_cur = frac * tmax
        pct = round(Int, frac * 100)
        "$(round(t_cur; digits=3)) / $(round(tmax; digits=3)) ($(pct)%)"
    end

    text!(
        sc,
        @lift(Point2f(
            $slider_card_rect.origin[1] + $slider_card_rect.widths[1] - 155,
            $slider_card_rect.origin[2] + $slider_card_rect.widths[2] * 0.5
        ));
        text = time_label_str, fontsize = 12, color = :gray20,
        align = (:left, :center), overdraw = true,
    )

    on(play_btn.clicks) do _
        state.is_playing[] = !state.is_playing[]
        if state.is_playing[]
            @async begin
                while state.is_playing[] && isopen(state.fig.scene)
                    sleep(0.06)
                    state.is_playing[] || break
                    cur = fill_slider.value[]
                    if cur < state.n_stops
                        set_close_to!(fill_slider, cur + 1)
                    else
                        sleep(0.35)
                        state.is_playing[] || break
                        set_close_to!(fill_slider, 1)
                    end
                end
            end
        end
    end
end


function build_overlays_panel!(state::AppState, cb_card_rect::Observable{Rect2f}, card_w::Int)
    sc = state.overlay_scene
    panel_w = card_w
    panel_h = 206

    panel_card_rect = lift(state.lscene.scene.viewport, cb_card_rect) do vp, cb_rect
        x0 = vp.origin[1] + vp.widths[1] - panel_w - 14
        y0 = cb_rect.origin[2] - panel_h - 12
        Rect2f(x0, y0, panel_w, panel_h)
    end
    draw_panel_card!(sc, panel_card_rect; alpha = 0.88)

    text!(
        sc,
        @lift(Point2f($panel_card_rect.origin[1] + 12, $panel_card_rect.origin[2] + $panel_card_rect.widths[2] - 18));
        text = "Overlays", fontsize = 13, font = :bold, color = :gray15,
        align = (:left, :center), overdraw = true,
    )

    items = (
        ("Flow Direction", state.show_flow_dirs),
        ("Weld Lines",     state.show_weld_lines),
        ("Air Traps",      state.show_air_traps),
        ("Wireframe",      state.show_wireframe),
        ("Gates",          state.show_gates),
        ("FOT Probe",      state.show_fot_probe),
    )

    for (idx, (label_txt, obs)) in enumerate(items)
        y_top = 34 + (idx - 1) * 28
        y_bot = y_top + 18
        y_mid = 0.5 * (y_top + y_bot)

        chk = Checkbox(
            sc;
            bbox = @lift(BBox(
                $panel_card_rect.origin[1] + 12, $panel_card_rect.origin[1] + 30,
                $panel_card_rect.origin[2] + $panel_card_rect.widths[2] - y_bot,
                $panel_card_rect.origin[2] + $panel_card_rect.widths[2] - y_top
            )),
            checked = obs[], tellwidth = false, tellheight = false,
        )
        on(chk.checked) do val
            obs[] = val
        end
        set_overdraw_recursive!(chk.blockscene)

        text!(
            sc,
            @lift(Point2f($panel_card_rect.origin[1] + 36, $panel_card_rect.origin[2] + $panel_card_rect.widths[2] - y_mid));
            text = label_txt, fontsize = 12, color = :gray20,
            align = (:left, :center), overdraw = true,
        )
    end

    return panel_card_rect
end


"""
    build_fot_profile_panel!(state::AppState, overlays_card_rect::Observable{Rect2f})

Creates a ~2:1 (310 by 155 px) HUD card directly beneath the Overlays card showing
the mirrored through-thickness diagonal FOT components (`a11`, `a22`, `a33`) from
`-h/2` (wall) -> `0` (core) -> `+h/2` (wall) at the sampled triangle's wall thickness.
"""
function build_fot_profile_panel!(state::AppState, overlays_card_rect::Observable{Rect2f})
    sc = state.overlay_scene
    card_w = 340
    card_h = div(card_w, 2) # 2:1 width:height

    card_rect = lift(state.lscene.scene.viewport, overlays_card_rect) do vp, ov_rect
        x0 = vp.origin[1] + vp.widths[1] - card_w - 14
        y0 = ov_rect.origin[2] - card_h - 12
        Rect2f(x0, y0, card_w, card_h)
    end

    poly!(
        sc,
        card_rect;
        color = RGBAf(1.0, 1.0, 1.0, 0.90),
        strokecolor = RGBAf(0.5, 0.5, 0.5, 0.4),
        strokewidth = 1.0,
        overdraw = true,
        visible = state.show_fot_probe,
    )

    # Read local wall thickness `h` directly from `state.stats[].thickness[face_id]`
    profile_data = lift(state.tri_fot, state.fot_probe_tri, state.stats) do tfot, tri_idx, st
        n_tris = nitems(tfot)
        idx = clamp(tri_idx, 1, max(n_tris, 1))
        n_l = nlayers(tfot)

        h_raw = (idx <= length(st.thickness)) ? Float32(st.thickness[idx]) : 0.0f0
        h_mm = (isfinite(h_raw) && h_raw > 0.0f0) ? h_raw : 0.1f0
        half_h = 0.5f0 * h_mm

        # `tfot.zeta` runs from core (0) to wall (1); mirror across 0 -> [-half_h, +half_h]
        zeta = tfot.zeta
        n_full = 2 * n_l
        z_coords = Vector{Float32}(undef, n_full)
        a11_vals = Vector{Float32}(undef, n_full)
        a22_vals = Vector{Float32}(undef, n_full)
        a33_vals = Vector{Float32}(undef, n_full)

        @inbounds for l in 1:n_l
            # Lower half: wall (-half_h) -> core (0)
            src_low = n_l - l + 1
            f_low = tfot[src_low, idx]
            z_coords[l] = -zeta[src_low] * half_h
            a11_vals[l] = get_a11(f_low)
            a22_vals[l] = get_a22(f_low)
            a33_vals[l] = get_a33(f_low)

            # Upper half: core (0) -> wall (+half_h)
            dst_high = n_l + l
            f_high = tfot[l, idx]
            z_coords[dst_high] = zeta[l] * half_h
            a11_vals[dst_high] = get_a11(f_high)
            a22_vals[dst_high] = get_a22(f_high)
            a33_vals[dst_high] = get_a33(f_high)
        end

        return (
            tri_idx = idx,
            h_mm    = h_mm,
            half_h  = half_h,
            z       = z_coords,
            a11     = a11_vals,
            a22     = a22_vals,
            a33     = a33_vals,
        )
    end

    title_str = @lift("FOT Profile  (Tri #$( $(profile_data).tri_idx ), h = $(round($(profile_data).h_mm; digits=2)) mm)")
    text!(
        sc,
        @lift(Point2f($card_rect.origin[1] + 10, $card_rect.origin[2] + $card_rect.widths[2] - 13));
        text = title_str, fontsize = 11, font = :bold, color = :gray15,
        align = (:left, :center), overdraw = true, visible = state.show_fot_probe,
    )

    # Inline color legend in header right
    text!(
        sc,
        @lift(Point2f($card_rect.origin[1] + $card_rect.widths[1] - 10, $card_rect.origin[2] + $card_rect.widths[2] - 13));
        text = "— a11  — a22  — a33", fontsize = 10, color = :gray30,
        align = (:right, :center), overdraw = true, visible = state.show_fot_probe,
    )

    ax = Axis(
        state.fig;
        bbox = @lift(BBox(
            $card_rect.origin[1] + 34,
            $card_rect.origin[1] + $card_rect.widths[1] - 10,
            $card_rect.origin[2] + 24,
            $card_rect.origin[2] + $card_rect.widths[2] - 24
        )),
        backgroundcolor = RGBAf(0.98, 0.98, 0.99, 0.95),
        xlabel = "z [mm] (Wall → Core → Wall)",
        ylabel = "aᵢᵢ",
        xlabelsize = 9,
        ylabelsize = 10,
        xticklabelsize = 8,
        yticklabelsize = 8,
        xlabelpadding = 2,
        ylabelpadding = 3,
        yticks = [0.0f0, 0.5f0, 1.0f0],
        xgridvisible = true,
        ygridvisible = true,
        topspinevisible = false,
        rightspinevisible = false,
    )

    on(profile_data; update = true) do d
        hh = max(d.half_h, 0.05f0)
        xlims!(ax, -hh, hh)
        ylims!(ax, -0.02f0, 1.02f0)
    end

    p_core = vlines!(ax, [0.0f0]; color = RGBAf(0.4, 0.4, 0.45, 0.45), linestyle = :dash, linewidth = 1.0)

    p_a11 = lines!(ax, @lift($(profile_data).z), @lift($(profile_data).a11); color = RGBf(0.85, 0.20, 0.20), linewidth = 1.8)
    p_a22 = lines!(ax, @lift($(profile_data).z), @lift($(profile_data).a22); color = RGBf(0.16, 0.62, 0.28), linewidth = 1.8)
    p_a33 = lines!(ax, @lift($(profile_data).z), @lift($(profile_data).a33); color = RGBf(0.18, 0.42, 0.88), linewidth = 1.8)

    data_plots = (p_core, p_a11, p_a22, p_a33)
    for p in data_plots
        set_overdraw_recursive!(p)
    end
    set_overdraw_recursive!(ax.blockscene)

    on(state.show_fot_probe; update = true) do vis
        set_axis_visible!(ax, data_plots, vis)
    end

    return card_rect
end



function build_material_selector!(state::AppState)
    panel_size = Vec2f(540, 42)
    top_margin = 40f0
    sc = state.overlay_scene

    mat_selector_panel = lift(state.lscene.scene.viewport) do vp
        o = vp.origin
        w = vp.widths
        origin = Point2f(o[1] + (w[1] - panel_size[1]) / 2, o[2] + w[2] - panel_size[2] - top_margin)
        Rect2f(origin, panel_size)
    end
    draw_panel_card!(sc, mat_selector_panel; alpha = 0.90)

    # Connect `gl.parent = state.fig` so GridPositions resolve to `state.fig.scene`
    gl = GridLayout(
        bbox = @lift(BBox(
            $mat_selector_panel.origin[1] + 12,
            $mat_selector_panel.origin[1] + $mat_selector_panel.widths[1] - 12,
            $mat_selector_panel.origin[2] + 6,
            $mat_selector_panel.origin[2] + $mat_selector_panel.widths[2] - 6
        )),
        colgap = 8,
        alignmode = Inside(),
    )
    gl.parent = state.fig

    # polymer_matrix_options = collect(zip(
    #     ["PC", "ABS", "PA6", "PA66", "PP", "PMMA", "PET", "PEEK", "PBT", "PPS"],
    #     [:pc,  :abs,  :pa6,  :pa66,  :pp,  :pmma,  :pet,  :peek,  :pbt,  :pps],
    # ))
    polymer_matrix_options = [(v[1], k) for (k, v) in DB_POLYMER]


    fiber_type_options = collect(zip(
        ["GF", "CF"],
        [:gf,  :cf],
    ))

    wt_fraction_options = collect(zip(
        ["$i %" for i in 5:5:65],
        collect(0.05f0:0.05f0:0.65f0),
    ))

    Label(gl[1, 1], "Matrix:"; fontsize = 11, color = :gray20, halign = :right, tellwidth = true)
    menu_matrix = Menu(
        gl[1, 2];
        options = polymer_matrix_options,
        default = "PA6",
        direction = :down,
        fontsize = 11,
        textpadding = (6, 6, 4, 4),
    )

    Label(gl[1, 3], "Fiber:"; fontsize = 11, color = :gray20, halign = :right, tellwidth = true)
    menu_fiber_type = Menu(
        gl[1, 4];
        options = fiber_type_options,
        default = "GF",
        direction = :down,
        fontsize = 11,
        textpadding = (6, 6, 4, 4),
    )

    Label(gl[1, 5], "Wt %:"; fontsize = 11, color = :gray20, halign = :right, tellwidth = true)
    menu_wt_fraction = Menu(
        gl[1, 6];
        options = wt_fraction_options,
        default = "30 %",
        direction = :down,
        fontsize = 11,
        textpadding = (6, 6, 4, 4),
    )

    colsize!(gl, 1, Auto())
    colsize!(gl, 2, Relative(0.28))
    colsize!(gl, 3, Auto())
    colsize!(gl, 4, Relative(0.20))
    colsize!(gl, 5, Auto())
    colsize!(gl, 6, Relative(0.24))

    for m in (menu_matrix, menu_fiber_type, menu_wt_fraction)
        set_overdraw_recursive!(m.blockscene)
        on(m.is_open) do _
            set_overdraw_recursive!(m.blockscene)
        end
    end

    for elem in contents(gl)
        elem isa Label && set_overdraw_recursive!(elem.blockscene)
    end

    on(menu_matrix.selection) do sel
        sel !== nothing && (state.polymer[] = sel)
    end
    on(menu_fiber_type.selection) do sel
        sel !== nothing && (state.fiber[] = sel)
    end
    on(menu_wt_fraction.selection) do sel
        sel !== nothing && (state.fiber_wt_fraction[] = sel)
    end

    return mat_selector_panel
end

### STATUS LABEL


function build_status_label!(state::AppState) 
    sc = state.overlay_scene
    panel_size = Vec2f(800, 22)
    top_margin = 14f0
    sc = state.overlay_scene

    status_label_card = lift(state.lscene.scene.viewport) do vp
        o = vp.origin
        w = vp.widths
        origin = Point2f(o[1] + (w[1] - panel_size[1]) / 2, o[2] + w[2] - panel_size[2] - top_margin)
        Rect2f(origin, panel_size)
    end
    draw_panel_card!(sc, status_label_card; alpha = 0.90)
    text_margin = 16
    
    
    text!(
        sc,
        @lift(Point2f($status_label_card.origin[1] + div($status_label_card.widths[1],2), 
                      $status_label_card.origin[2] + div($status_label_card.widths[2], 2)));
            text = state.status_label_text, 
                    fontsize = 13, 
                    space = :pixel,
                    font = :italic, 
                    color = :gray15,
                    align = (:center, :center), 
                    overdraw = true,
        )

end


"""
    set_status!(state::AppState, msg::AbstractString; flush::Bool = true)

Updates the top status bar immediately and, when `flush = true` on the main thread,
forces GLMakie to render one frame so the message appears before blocking work starts.
"""
function set_status!(state::AppState, msg::AbstractString; flush::Bool = true)
    state.status_label_text[] = String(msg)
    if flush && current_task() === Base.roottask
        screen = Makie.getscreen(state.fig.scene)
        if screen !== nothing
            try
                Makie.render_frame(screen)
            catch
            end
        end
        yield()
    end
    return nothing
end



###SAVE & LOAD

function build_save_load_panel!(state::AppState, voxpanel::Observable{Rect2f})
    sc = state.overlay_scene
    panel_w = 240
    panel_h = 80
    margin = 14
    
    card_rect = lift(voxpanel) do vp
        x0 = vp.origin[1]
        y0 = vp.origin[2] - margin - panel_h
        Rect2f(x0, y0, panel_w, panel_h)
    end
    draw_panel_card!(sc, card_rect; alpha = 0.90)

    gl = GridLayout(
        bbox = @lift(BBox(
            $card_rect.origin[1] + 10,
            $card_rect.origin[1] + $card_rect.widths[1] - 10,
            $card_rect.origin[2] + 8,
            $card_rect.origin[2] + $card_rect.widths[2] - 8
        )),
        colgap = 6,
        alignmode = Inside(),
    )
    gl.parent = state.fig

    btn_save   = Button(gl[1, 1]; label = "Save",   fontsize = 11, tellwidth = false, tellheight = false)
    btn_load   = Button(gl[1, 2]; label = "Load",   fontsize = 11, tellwidth = false, tellheight = false)
    btn_export = Button(gl[2, 1]; label = "Export", fontsize = 11, tellwidth = false, tellheight = false)


    opts_menu_export = zip(
        ["Paraview VTU", "Text CSV"],
        [:vtu, :csv],
    ) |> collect

    menu_export_format = Menu(gl[2,2]; options = opts_menu_export, 
                                        default = "Paraview VTU",
                                        direction = :down,
                                        fontsize = 11,
                                        textpadding = (6,6,4,4),
                                        tellwidth = false,
                                        tellheight = false,
                                        )


    for btn in (btn_save, btn_load, btn_export)
        set_overdraw_recursive!(btn.blockscene)
    end

    on(btn_save.clicks) do _
        filepath = save_file(; filterlist = "jld2")
        isempty(filepath) && return
        @info "filepath in btn $filepath" # this usually has the extension already...
        hasextension = endswith.(lowercase(filepath), (".jld", ".jld2")) |> any
        if !hasextension
            filepath *= ".jld2"
        end
        

        try
            fn = save_project_dict(filepath, project_to_dict(state))
            @info fn
        catch err
            @warn "Failed to save project file" filepath exception = (err, catch_backtrace())
        end
    end

    on(btn_load.clicks) do _
        filepath = pick_file(; filterlist = "jld, jld2")
        (isempty(filepath) || !isfile(filepath)) && return
        set_status!(state, "Loading from $filepath"; flush = true)
        try
            raw_dict = load_project_dict(filepath)
            proj = dict_to_project(raw_dict)
            apply_project_to_state!(state, proj)
        catch err
            @warn "Failed to load project file" filepath exception = (err, catch_backtrace())
        end
    end

    export_specs = Dict(
        :vtu      => (filter = "vtu",  ext = ".vtu", fn = export_surface_vtu,      label = "VTU file"),
        :csv      => (filter = "csv",  ext = ".csv", fn = export_surface_csv,      label = "CSV"),
        :moldflow => (filter = ".udm", ext = nothing, fn = export_surface_moldflow, label = "Moldflow"),
    )

    on(btn_export.clicks) do _
        format = menu_export_format.selection[]
        spec = get(export_specs, format, nothing)
        spec === nothing && return

        set_status!(state, "Exporting $(uppercase(string(format)))...")
        filepath = save_file(; filterlist = spec.filter)
        isempty(filepath) && return

        if spec.ext !== nothing && lowercase(splitext(filepath)[2]) != spec.ext
            filepath *= spec.ext
        end

        try
            spec.fn(filepath, state)
        catch err
            @warn "Failed to export $(spec.label)" filepath exception = (err, catch_backtrace())
        end
        set_status!(state, "Exported to $(basename(filepath))"; flush = false)
    end
    
    return card_rect
end

"""
    apply_project_to_state!(state::AppState, proj::NamedTuple)

Hydrates `state` from a deserialized project `NamedTuple` (from `dict_to_project`)
in a coordinated sequence so voxelization, Eikonal solve, and FOT layers update once.
"""
function apply_project_to_state!(state::AppState, proj::NamedTuple)
    # 1. Pause solver & FOT triggers while swapping geometry and settings
    state.voxel_confirmed[]  = false
    state.dragged_gate[]     = 0
    state.hovered_gate[]     = 0

    state.current_filepath[] = proj.current_filepath
    state.is_cad_file[]      = proj.is_cad_file
    state.cad_elem_size[]    = proj.cad_elem_size
    state.cad_min_curv[]     = proj.cad_min_curv
    state.cad_circle_pts[]   = proj.cad_circle_pts

    # 2. Set `solver_mode.val` and `res.val` silently before `meshdata[]` so domain data computes once
    if hasproperty(proj, :solver_mode)
        state.solver_mode.val = proj.solver_mode
    end
    state.res.val    = proj.res
    state.meshdata[] = proj.meshdata
    notify(state.solver_mode)
    notify(state.res)

    # 3. Override the default single gate created by `on(state.meshdata)`
    restored_gates = isempty(proj.gates) ? state.gates[] : proj.gates
    state.gates[]        = restored_gates
    state.solver_gates[] = compute_gate_delays(state, restored_gates)

    # 4. Restore material & layer settings, then trigger solver + FOT reconstruction
    state.polymer[]             = proj.polymer
    state.fiber[]               = proj.fiber
    state.fiber_wt_fraction[]   = proj.fiber_wt_fraction
    state.num_half_thk_layers[] = proj.num_half_thk_layers

    state.voxel_confirmed[] = true
    return state
end



function build_hud!(state::AppState)
    left_panel_w = 260
    cb_card_w    = 140

    geom_rect = build_geometry_panel!(state, left_panel_w)
    vox_panel_rect = build_voxel_panel!(state, geom_rect, left_panel_w)

    cb_rect       = build_colorbar_panel!(state, cb_card_w)
    overlays_rect = build_overlays_panel!(state, cb_rect, cb_card_w)
    build_fot_profile_panel!(state, overlays_rect)

    build_timeline_panel!(state)
    build_material_selector!(state)
    build_save_load_panel!(state, vox_panel_rect)
    build_status_label!(state)
end


# =============================================================================
# 7. Entry Point
# =============================================================================

function main()
    state = init_app_state()
    setup_3d_scene!(state)
    register_interaction_handlers!(state)
    build_hud!(state)
    return state.fig
end
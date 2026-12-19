# Codebase Impact Analysis: Adding a 2.5D Coupled Dual-Skin FIM Solver Option

This document outlines the changes required across `FiberDist` to support switching between the existing **3D Voxel FIM** solver ([`src/solve_eikonal_parallel.jl`](../src/solve_eikonal_parallel.jl)) and the **2.5D Coupled Dual-Skin Surface FIM** solver proposed in [`docs/fim_approach.md`](fim_approach.md), including GUI adaptation and save-format updates.

---

## 1. High-Level Pipeline Comparison

| Stage | Current (`:voxel_3d`) | Proposed (`:surface_2_5d`) |
|---|---|---|
| **1. Geometry Import** | `MeshData(mesh, tlas, adj)` | Unchanged (`MeshData` already provides `tlas` and `adj`) |
| **2. Domain / Thickness Precompute** | `VoxelData(md; res)` allocates full 3D `BitArray` + `UInt16` thickness | Geometry-only `SurfaceFlowData`: local wall thickness $h$ (Tiled Local Voxel EDT or Shrinking Ball) + opposite-skin `partner_idx` |
| **3. Gate Seeding & Delays** | `gates_to_voxels(gates, vd)` + `with_computed_gate_delays(gates, vd)` | Map `ValveGate`s to surface triangles/vertices (+ `partner_idx`) + surface-based `with_computed_gate_delays` |
| **4. Eikonal Solve** | `solve_eikonal_fim_ka(vd, gts)` on 3D voxel grid | Kimmel–Sethian surface FIM on `md.mesh` / `md.adj` with `partner_idx` coupling jump |
| **5. Surface Projection & Defects** | `project_voxel_to_mesh_triangles(md, vd, sol)` + `compute_voxel_defects(vd, sol)` | Direct surface gradient $\nabla_S T$, divergence, and surface-mesh weld-line / air-trap detection |
| **6. FOT & Export** | `compute_triangle_layered_fot(stats)` → `viz.jl` / `exporter.jl` | **Unchanged** (consumes the same `stats` NamedTuple contract) |

---

## 2. File-by-File Impact Breakdown

### 2.1 [`src/typedefs.jl`](../src/typedefs.jl) & [`src/FiberDist.jl`](../src/FiberDist.jl)

* **Solver mode & options**: Define solver mode identifiers (e.g., `:voxel_3d` and `:surface_2_5d`), thickness estimation method (`:tiled_edt` vs `:shrinking_ball`), and coupling gap mode (`:instant` $\Delta t_{\text{gap}} = 0$ vs `:through_thickness` $\Delta t_{\text{gap}} = h / F$).
* **New surface-solver data struct** (e.g., `SurfaceFlowData{T}`):
  * `thickness::Vector{Float32}` — per-triangle (or per-vertex) local wall thickness $h$.
  * `partner_idx::Vector{Int32}` — opposite-skin triangle/vertex index (`0` for uncoupled free edges/fillets).
  * `char_dx::Float32` — characteristic surface element size (e.g., mean triangle edge length), needed by downstream UI/overlay scaling where `vd.voxel_spacing[1]` is currently used.
* **Module wiring (`src/FiberDist.jl`)**: `include(...)` the new surface thickness/coupling and surface FIM solver file(s) alongside `voxelize.jl` and `solve_eikonal_parallel.jl`.

---

### 2.2 [`src/voxelize.jl`](../src/voxelize.jl) & New Thickness/Coupling Module

* **3D mode**: `VoxelData(md; fullres, res)` and `compute_squared_thickness_u16` remain intact for `:voxel_3d`.
* **2.5D mode**:
  * **Option A (Tiled Local Voxel EDT)** can reuse `voxelize.jl`'s existing `compute_squared_thickness_u16` on occupied bounding-box tiles with a halo $\ge h_{\max}$, sampling $h$ onto surface elements and discarding each tile immediately.
  * **Option B (Shrinking Ball)** queries `md.tlas` (`Raycore`) or a `KDTree` of surface points to compute inscribed-sphere thickness $h = 2r$ and contact point $\mathbf{q}$ with zero voxel allocation.
  * **Opposite-skin coupling (`partner_idx`)**: Built once per geometry with normal-angle ($\mathbf{n}_i \cdot \mathbf{n}_j < -\cos\theta_{\max}$) and distance guards.
  * **Crucial requirement**: In `:surface_2_5d` mode, full-part `VoxelData` must **not** be allocated on mesh load, otherwise the memory/scalability benefits for large thin-walled parts (e.g., $1000\text{ mm}$ parts with $0.8\text{ mm}$ ribs) are lost.

---

### 2.3 [`src/solve_eikonal_parallel.jl`](../src/solve_eikonal_parallel.jl) & New Surface FIM Solver

* `solve_eikonal_fim_ka` remains the `:voxel_3d` solver.
* Add a surface FIM entry point (e.g., `solve_eikonal_surface_fim(md::MeshData, sdata::SurfaceFlowData, gates::AbstractVector{ValveGate}; ...)`):
  * **Gate seeding**: Replace `gates_to_voxels(gates, voxeldata)` with surface gate seeding—collecting triangles/vertices within `gate.radius` (or nearest element when `radius == 0`), plus seeding their `partner_idx` counterparts so both skins initiate together.
  * **Active-list / parallel FIM loop**: Kimmel–Sethian local triangle Eikonal update over `md.adj` with $F = h^2$, plus the opposite-skin relaxation step $T_i = \min(T_i, T_{\text{partner}[i]} + \Delta t_{\text{gap}})$.
  * **Fast gate re-solves**: `SurfaceFlowData` is geometry-only; gate moves/adds/resizes only reset `T` and re-run the surface FIM.

---

### 2.4 [`src/tangent_projection.jl`](../src/tangent_projection.jl)

* Currently `project_voxel_to_mesh_triangles(md, vd, sol)` both projects 3D voxel data onto triangles and computes `flow_dir`, `divergence`, and `masks` (`weld_lines`, `meld_lines`, `air_traps`, `diverging_flow`).
* **Surface-solver `stats` builder**: Add a companion function (e.g., `compute_surface_flow_stats(md, sdata, T_surface; ...)`):
  * Compute per-triangle tangential gradient $\nabla_S T$ and `flow_dir` directly from the surface FIM solution `T_surface`.
  * Compute `divergence` and `meld_lines` / `diverging_flow` over `md.adj` using the same logic as Pass 2 of `project_voxel_to_mesh_triangles`.
  * **Surface defect detection (replacing `compute_voxel_defects`)**: Currently `weld_lines` and `air_traps` are computed on the 3D voxel grid by `compute_voxel_defects(vd, fill_time)` and projected to faces via `_project_voxel_list_to_faces`. In `:surface_2_5d` mode, weld lines and air traps must be detected directly on the surface mesh (e.g., opposing `flow_dir` across `md.adj` edges for weld lines, and local maxima of `fill_time` across `md.adj` for air traps).
  * **Preserve `stats` schema**: Return the same NamedTuple fields (`centroids`, `normals`, `fill_time`, `flow_dir`, `thickness`, `divergence`, `masks = (; weld_lines, meld_lines, air_traps, diverging_flow)`). Downstream `compute_triangle_layered_fot` and `project_fot_to_vertices` require **no changes**.

---

### 2.5 [`src/gui.jl`](../src/gui.jl) (Largest Coupling Surface)

Beyond adding UI controls, `state.voxeldata` and `vd.voxel_spacing[1]` are currently used in many places unrelated to voxelization:

1. **`AppState` (lines 5–84)**:
   * Add `solver_mode::Observable{Symbol}` (`:voxel_3d` or `:surface_2_5d`), plus 2.5D parameters (e.g., thickness method, coupling mode, tile/detail resolution).
   * Change `voxeldata` to allow `Union{Nothing, VoxelData}` (or compute lazily only when `solver_mode[] === :voxel_3d`).
   * Add `surface_data::Observable{Any}` (holding `Union{Nothing, SurfaceFlowData}`) and a unified `char_dx::Observable{Float32}` (set to `vd.voxel_spacing[1]` in `:voxel_3d` mode, or `sdata.char_dx` / mean edge length in `:surface_2_5d` mode).

2. **Decouple `vd.voxel_spacing[1]` across UI & overlays**:
   Replace direct reads of `state.voxeldata[].voxel_spacing[1]` with `char_dx` in:
   * `find_near_gate(state, mp)` (line 153) — gate picking radius.
   * `init_app_state()` (line 348) & `register_interaction_handlers!` (lines 503, 1202) — default `ValveGate` radius.
   * `build_gate_meshes(state)` (lines 687–710) — gate cylinder height/base offset.
   * `setup_diagnostic_overlays_3d!(state)` (lines 945–1045) — `build_surface_streamlines` spacing (`sep_dist`, `step_size`), `weld_segments` (`normal_offset`, `half_len`), and `air_trap_pts` / `air_trap_radius`.
   * `with_computed_gate_delays` (lines 189–237): Add a method dispatching on `(gates, md, sdata::SurfaceFlowData)` (or `char_dx` + `thickness`) so cascade gate `open_time` does not require `vd.grid` and `vd.thickness`.

3. **Reactive Solver & Slice Observables (`init_app_state!`, lines 340–454)**:
   * `voxeldata` map: skip computation (return `nothing`) when `solver_mode[] === :surface_2_5d`.
   * `surface_data` map: compute `SurfaceFlowData` when `solver_mode[] === :surface_2_5d` (depends on `meshdata` and 2.5D thickness settings, **not** `solver_gates`).
   * `stats` map: react to `solver_mode`, `meshdata`, `voxeldata`, `surface_data`, `solver_gates`, and `voxel_confirmed`, dispatching to either the 3D voxel pipeline or the 2.5D surface pipeline.
   * `slice_max` (line 431) & `build_voxel_slice_points` (lines 746–771): guard for `vd === nothing` (return `1` and `Point3f[]`).

4. **HUD / Solver Panel (`build_voxel_panel!`, lines 1482–1597, & `build_hud!`, lines 2256–2271)**:
   * Rename/adapt `build_voxel_panel!` into a **Solver** panel with a mode selector (`3D Voxel` vs `2.5D Surface`).
   * Dynamically show/enable mode-specific controls:
     * `:voxel_3d`: `Max Voxels` (`res`), `X / Y / Z` slice axis buttons, `slice_slider`, and `OK (Run Solver)`.
     * `:surface_2_5d`: hide/disable voxel slice controls; expose 2.5D options (thickness method `Tiled EDT` / `Shrinking Ball`, coupling mode `Instant` / `Through-Thickness`, and `OK (Run Solver)`).
   * Adjust `vox_panel_h` and `build_save_load_panel!` anchoring (`vox_panel_rect`) in `build_hud!` if the panel grows taller.

---

### 2.6 [`src/savefile.jl`](../src/savefile.jl) & Project Loading

* **Schema bump (`schema_version => 2`)**:
  * In `project_to_dict(src)` (lines 30–68): serialize `"solver_mode"` (`:voxel_3d` or `:surface_2_5d`) and 2.5D configuration fields (e.g., `"surface_thickness_method"`, `"surface_coupling_mode"`).
  * Optionally serialize precomputed `"surface_thickness"` (`Vector{Float32}`) and `"surface_partner_idx"` (`Vector{Int32}`) when in `:surface_2_5d` mode so large parts reload without re-running thickness/coupling estimation.
  * In `dict_to_project(data)` (lines 76–111): support both `schema_version == 1` (defaulting `solver_mode = :voxel_3d` and default 2.5D options for backward compatibility) and `schema_version == 2`.
* **`apply_project_to_state!(state, proj)` (`src/gui.jl`, lines 2222–2252)**:
  * Restore `solver_mode` (and 2.5D settings) **before** updating `meshdata[]` and setting `voxel_confirmed[] = true`, ensuring a saved `:surface_2_5d` project does not trigger a 3D `VoxelData` build during load.

---

### 2.7 [`src/exporter.jl`](../src/exporter.jl) & [`src/viz.jl`](../src/viz.jl)

* **`src/exporter.jl`** (`export_surface_vtu`, `export_surface_csv`, `export_surface_moldflow`):
  * Reads `meshdata`, `stats`, `tri_fot`, `vertex_fot`, `gates`, `fill_time`, and material/layer fields—none of the exporters touch `voxeldata`.
  * **Impact**: No structural changes needed as long as the 2.5D solver populates the `stats` NamedTuple contract. Optionally include `solver_mode` in VTU/CSV metadata.
* **`src/viz.jl`**:
  * `AngleWeightInterpolator`, `build_surface_streamlines`, and `compute_flow_line_len` are already purely surface-mesh based and require no changes once `gui.jl` passes `char_dx` instead of `vd.voxel_spacing[1]`.

---

### 2.8 [`test/testset_import.jl`](../test/testset_import.jl) & [`test/benchmark_test.jl`](../test/benchmark_test.jl)

* Add tests in `test/testset_import.jl` for:
  * Save/load backward compatibility (`schema_version == 1` → `:voxel_3d`) and `schema_version == 2` round-trip with `:surface_2_5d`.
  * `AppState` mode switching (`:voxel_3d` ↔ `:surface_2_5d`) verifying `voxeldata[] === nothing` (no 3D grid allocation) in `:surface_2_5d` mode.
  * Surface FIM accuracy (e.g., isotropy on revolved parts, top/bottom + rib coupling) and `stats` compatibility with `compute_triangle_layered_fot` and `exporter.jl`.

---

## 3. Recommended Implementation Sequence

1. **Decouple `char_dx` and make `voxeldata` optional in `gui.jl`** (eliminates hidden 3D-grid assumptions in overlays, gate picking, and gate delays).
2. **Add `SurfaceFlowData` & `solver_mode` in `typedefs.jl`** and implement the 2.5D thickness/coupling + surface FIM + surface `stats` builder.
3. **Wire `solver_mode` into `init_app_state!` and `build_voxel_panel!`** in `gui.jl`.
4. **Update `savefile.jl` (`schema_version => 2`) and `apply_project_to_state!`** with v1 backward compatibility.
5. **Add round-trip save/load, mode-switch, and solver validation tests** in `test/testset_import.jl`.

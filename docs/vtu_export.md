# FiberDist Surface VTU Export Specification

This specification defines the `FiberDist`-specific fields, tensor layouts, and physical conventions written by [`export_surface_vtu`](../src/exporter.jl) to a standard VTK XML UnstructuredGrid (`.vtu`) file, for use when implementing an importer. Generic `.vtu` XML structure, compression, and array-encoding details follow standard VTK conventions.

---

## 1. Mesh & Units

* **Cells**: Surface triangle mesh composed exclusively of `VTK_TRIANGLE` (type `5`) cells (`n_tris` cells, `n_verts` points).
* **Spatial units**: Vertex coordinates and `Thickness` are in the imported CAD/mesh coordinate units (typically millimeters).
* **Time units**: `FillTime` is a relative Eikonal arrival time starting at `0.0` at the earliest gate (not absolute seconds unless calibrated externally).

---

## 2. Global Metadata (`VTKFieldData`)

All fields are optional and written when available on the exported state:

| Array Name | VTK Type | Length | Description |
|---|---|---|---|
| `Zeta` | `Float32` | `n_layers` | Normalized half-thickness depth stations $\zeta \in [0, 1]$ (`0` = core/midplane, `1` = mold wall/skin). |
| `NumHalfThicknessLayers` | `Int32` | `1` | Number of half-thickness layers (`n_layers == length(Zeta)`). |
| `Polymer` | `String` | `1` | Polymer matrix identifier (e.g., `"pa6"`, `"pa66"`, `"pp"`, `"peek"`). |
| `Fiber` | `String` | `1` | Reinforcement fiber type (`"gf"` for glass fiber, `"cf"` for carbon fiber). |
| `FiberWtFraction` | `Float32` | `1` | Fiber weight fraction in `[0.0, 0.65]`. |

---

## 3. Fiber Orientation Tensor (FOT) Convention

* **Coordinate frame**: Symmetric 2nd-order orientation tensor $A_{ij} = \langle p_i p_j \rangle$ in **global 3D Cartesian coordinates**, normalized so $\operatorname{tr}(A) = a_{11} + a_{22} + a_{33} \approx 1$.
* **6-Component Packing Order**: Every 6-component FOT vector is packed in the exact order:
  $$\bigl(a_{11},\; a_{22},\; a_{33},\; a_{12},\; a_{23},\; a_{13}\bigr)$$
* **Half-Thickness Symmetry**: Only the `n_layers` half-thickness stations (`Zeta` from core `0` to skin `1`) are stored. Full-thickness profiles are symmetric across the midplane ($\zeta = 0$), with shear-tilt off-diagonals ($a_{13}, a_{23}$ in local flow coordinates) antisymmetric if mirrored across the full wall.
* **Array Names** (written to `VTKCellData` for `tri_fot`, and to `VTKPointData` for `vertex_fot`):

| Array Name | VTK Type | Components | Description |
|---|---|---|---|
| `FOT_ShellAvg` | `Float32` | `6` | Thickness-averaged FOT per face or vertex. |
| `FOT_Layer_01` … `FOT_Layer_NN` | `Float32` | `6` | Per-layer FOT for layer $l \in [1, \text{n\_layers}]$ (2-digit zero-padded index; optional via `include_per_layer_arrays`). |
| `FOT_Layered` | `Float32` | `6 * n_layers` | All layers packed contiguously per item: components `6*(l-1) + (1..6)` hold `(a11, a22, a33, a12, a23, a13)` for layer `l` (optional via `include_packed_layered`). |

---

## 4. Per-Face Fields (`VTKCellData`, `n_tris` items)

| Array Name | VTK Type | Components | Description |
|---|---|---|---|
| `FillTime` | `Float32` | `1` | Melt-front arrival time on each triangle. |
| `FlowDirection` | `Float32` | `3` | Unit tangential flow direction $\hat{\mathbf{u}}$ (`(0, 0, 0)` where undefined). |
| `Normals` | `Float32` | `3` | Outward unit triangle normal $\hat{\mathbf{n}}$. |
| `Divergence` | `Float32` | `1` | Local surface flow divergence $\nabla_S \cdot \hat{\mathbf{u}}$. |
| `Thickness` | `Float32` | `1` | Local full wall thickness $h$ in mesh units. |
| `WeldLines` | `UInt8` | `1` | Binary mask (`1` = weld line face, `0` = otherwise). |
| `AirTraps` | `UInt8` | `1` | Binary mask (`1` = air trap face, `0` = otherwise). |

---

## 5. Per-Vertex Fields (`VTKPointData`, `n_verts` items)

| Array Name | VTK Type | Components | Description |
|---|---|---|---|
| `FOT_ShellAvg`, `FOT_Layer_01`…`NN`, `FOT_Layered` | `Float32` | `6` / `6 * n_layers` | Angle-weighted face-to-vertex interpolated FOT fields (same packing as `VTKCellData`). |
| `FillTime` | `Float32` | `1` | Angle-weighted face-to-vertex interpolated arrival time. |
| `FlowDirection` | `Float32` | `3` | Angle-weighted face-to-vertex interpolated and re-normalized unit flow direction. |
| `WeldLines` | `UInt8` | `1` | Binary mask (`1` = nearest vertex to a marked `WeldLines` face centroid, `0` = otherwise). |
| `AirTraps` | `UInt8` | `1` | Binary mask (`1` = nearest vertex to a marked `AirTraps` face centroid, `0` = otherwise). |

---

## 6. Importer Guidelines

1. **Optional arrays**: Every array above is omitted if its source field is absent at export time. Look up arrays by name rather than assuming fixed indices.
2. **Reading layered FOT**: Prefer `FOT_Layered` (`6 * n_layers` components) when present; fall back to `FOT_Layer_01` … `FOT_Layer_NN` (discovering `n_layers` from `NumHalfThicknessLayers` or `length(Zeta)`), and finally `FOT_ShellAvg` if only shell-averaged data was exported.
3. **Unpacking `FOT_Layered`**: For item `i` and 1-based layer `l`, slice `FOT_Layered[6*(l-1) + 1 : 6*l]` as `(a11, a22, a33, a12, a23, a13)`.

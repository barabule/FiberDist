Architecture Plan: Hybrid Surface-Mesh FIM Solver

1. Problem Statement & Key Requirements

The current Cartesian voxel-based Eikonal (FIM) solver suffers from directional grid bias (e.g., 4-fold wavy contours on revolved thin-walled parts due to integer thickness quantization amplified by $F \propto h^2$) and does not scale to extreme thin-walled geometries.

Target Requirements

Physics Accuracy: Good approximation of Hele-Shaw mold filling (variable speed $F \propto h^2$).

Interactivity: Very fast re-solves on the same geometry when moving/adding gate positions.

Scalability: Handle large, thin-walled parts (extreme target: $1000\text{ mm}$ wide, $2\text{ mm}$ nominal wall, $0.8\text{ mm}$ ribs — a $1{,}250:1$ aspect ratio).

Memory Efficiency: Low peak RAM footprint (avoiding 250M+ voxel grids).

Robustness: Handle arbitrary 3D CAD geometries without fragile mid-surface extraction, while properly filling thin plates and ribs.

2. Proposed Architecture: Coupled Dual-Skin Surface FIM

Instead of solving the Eikonal equation on a 3D voxel grid or attempting automatic mid-surface extraction, we solve directly on the imported closed surface triangle mesh (2.5D Dual-Domain style) augmented with:

Robust local wall thickness $h$ (free of single-ray T-junction spikes).

Opposite-skin coupling links (partner_idx) so top and bottom faces of thin walls and ribs advance together as a single melt front.

3. Component 1: Robust Thickness Estimation

Single -normal ray casting fails at T-junctions (shooting straight down the height of a rib instead of across the base wall). Two volumetric/inscribed-sphere alternatives solve this without allocating a full 1 m voxel grid:

Option A: Tiled / Chunked Local Voxel EDT (Lowest Friction)

Reuse the existing VoxelData and Hildebrand–Rüegsegger compute_squared_thickness_u16 EDT pipeline on demand:

Partition the part bounding box into overlapping 3D tiles (e.g., $20\text{–}50\text{ mm}$ cubes with a halo margin $\ge h_{\max}$, e.g., $5\text{–}10\text{ mm}$).

Skip empty tiles that contain no surface triangles.

For each occupied tile:

Voxelize locally at fine resolution (e.g., $\Delta x = 0.15\text{–}0.20\text{ mm}$ to resolve $0.8\text{ mm}$ ribs).

Run compute_squared_thickness_u16.

Sample thick_r_sq onto the surface vertices/triangles inside the tile's core region.

Immediately discard the tile's voxel array.

Benefit: Peak memory stays small and constant regardless of overall part size.

Option B: Shrinking Ball Algorithm (Zero Voxels)

Compute the exact maximal inscribed sphere tangent to each surface point $\mathbf{p}$ with inward normal $\mathbf{n}$:

Initialize center $\mathbf{c} = \mathbf{p} + r \mathbf{n}$ with a large initial radius $r$.

Find the closest surface point $\mathbf{q}$ to $\mathbf{c}$ using KDTree or Raycore BVH.

Update radius so the sphere remains tangent to $\mathbf{p}$ and touches $\mathbf{q}$:

$$
r_{\text{new}} = \frac{\|\mathbf{q} - \mathbf{p}\|^2}{2\,(\mathbf{q} - \mathbf{p}) \cdot \mathbf{n}}
$$

Iterate 4–6 times until convergence. Local thickness is $h = 2r$, and $\mathbf{q}$ naturally identifies the opposite wall point.

4. Component 2: Opposite-Skin Coupling (partner_idx)

To prevent melt from having to wrap around the outer perimeter of a thin plate or missing the opposite face of a rib:

For each surface element $i$, store partner_idx[i] pointing to the opposite wall face/vertex (identified via the shrinking-ball contact point $\mathbf{q}$ or an inward match test where normals are roughly anti-parallel, leaving free edges/fillets uncoupled).

FIM Update Rule: During each active-list iteration, in addition to the local triangle Kimmel–Sethian upwind update, apply a through-thickness jump:

$$
T_i = \min\!\left(T_i,\; T_{\text{partner}[i]} + \Delta t_{\text{gap}}\right)
$$

where $\Delta t_{\text{gap}} = 0$ for pure Hele-Shaw thin shells, or $\Delta t_{\text{gap}} = h / F$ to include a small through-thickness delay near gates.

Behavior:

On a $2\text{ mm}$ plate, placing a gate on the top skin immediately activates the bottom skin beneath it; both fronts advance together.

At a $0.8\text{ mm}$ rib T-junction, melt flows into both coupled faces of the rib simultaneously while the main wall continues uninterrupted.

5. Component 3: Fast Gate Re-Solves

Because thickness $h$, mesh adjacency, and partner_idx are all geometry-only, they are computed once at import:

Per gate change: Only reset the arrival-time vector $T$, seed the gate vertex/triangle(s) (and their partner_idx), and re-run the surface FIM.

Future acceleration option: For instant interactive gate dragging, the same surface mesh + $h^2$-weighted cotangent Laplacian supports the Heat Method (one-time Cholesky factorization, followed by sub-100 ms back-substitutions per gate move).

6. Phased Implementation Roadmap

Phase 1 — Surface FIM Solver (No Coupling Yet)

Implement Kimmel–Sethian local triangle Eikonal update on md.adj with uniform speed ($F = 1$).

Validate on the revolved bottle: confirm circular, axis-independent contour lines free of 4-fold bias.

Phase 2 — Robust Local Thickness Field

Prototype Option A (Tiled Local Voxel EDT) and/or Option B (Shrinking Ball) and compare runtime, memory, and accuracy on a plate with $0.8\text{ mm}$ ribs.

Map thickness $h$ to surface triangles and feed $F = h^2$ into the surface FIM.

Apply light surface smoothing to $h$ across T-junctions if needed.

Phase 3 — Opposite-Skin Coupling (partner_idx)

Build the opposite-face matcher with normal-angle and distance guards.

Add the partner_idx relaxation step to the surface FIM loop.

Validate synchronized top/bottom filling on a thin plate and rib T-junctions.

Phase 4 — Scale & GUI Integration

Benchmark peak RAM and re-solve time on a large ($1\text{ m}$) ribbed test geometry.

Wire into the existing set_status! pipeline and downstream post-processing (surface streamlines, weld/air-trap detection, Moldflow .udm/.xml export).

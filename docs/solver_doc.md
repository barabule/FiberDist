# Eikonal Flow Solver Documentation

`FiberDist` models polymer melt front propagation during injection molding by solving a 3D anisotropic-spacing **Eikonal equation** on the interior voxel grid of the part geometry. The solver computes the arrival (fill) time $T(\mathbf{x})$ from one or more injection gates using a parallel **Fast Iterative Method (FIM)** implemented in [`src/solve_eikonal_parallel.jl`](../src/solve_eikonal_parallel.jl).

---

## 1. Mathematical Formulation

### 1.1 Hele-Shaw Eikonal Model

Under the generalized Hele-Shaw approximation for thin-walled cavities (Hieber & Shen, 1980), the pressure-driven flow conductance scales with the square of the local cavity thickness $h(\mathbf{x})$. `FiberDist` approximates the melt front arrival time $T(\mathbf{x})$ as the viscosity solution of the static Eikonal equation:

$$
|\nabla T(\mathbf{x})| = \frac{1}{F(\mathbf{x})}, \qquad \mathbf{x} \in \Omega_{\text{solid}}
$$

with Dirichlet boundary conditions at the gate voxels:

$$
T(\mathbf{x}) = 0, \qquad \mathbf{x} \in \Omega_{\text{gate}}
$$

and homogeneous Neumann (wall) boundary conditions on exterior air voxels ($\Omega \setminus \Omega_{\text{solid}}$), which are excluded from upwind stencils.

### 1.2 Local Speed Field $F(\mathbf{x})$

The local wall thickness is precomputed in [`src/voxelize.jl`](../src/voxelize.jl) as squared inscribed-sphere radius `thick_r_sq` ($r^2$ in voxel units) using:
1. A 3D exact Euclidean Distance Transform (EDT) via separable 1D parabolic lower-envelope sweeps (Felzenszwalb & Huttenlocher, 2012).
2. Hildebrand–Rüegsegger inscribed-sphere ridge propagation (Hildebrand & Rüegsegger, 1997).

Because $h = 2 \sqrt{r_{\text{sq}}} \, \Delta x_{\text{mean}}$, the Hele-Shaw speed $F = h^2$ requires no square root:

$$
F(\mathbf{x}) = 4 \, r_{\text{sq}}(\mathbf{x}) \, \Delta x_{\text{mean}}^2 = \mathrm{base\_h2} \cdot r_{\text{sq}}(\mathbf{x}), \qquad \Delta x_{\text{mean}} = \frac{\Delta x + \Delta y + \Delta z}{3}
$$

The solver precomputes or evaluates $F^{-2} = (\mathrm{base\_h2} \cdot r_{\text{sq}})^{-2}$ directly in the upwind quadratic stencil.

---

## 2. Numerical Discretization: 3D Godunov Upwind Stencil

Spatial derivatives are discretized with a monotone, first-order **Godunov upwind finite-difference scheme** (Rouy & Tourin, 1992; Zhao, 2005), implemented in `_godunov_solve` and called by `godunov_upwind_3d` (Cartesian 3D indexing) and `godunov_upwind_3d_linear` (flat CPU indexing).

At voxel $(i, j, k)$ with grid spacings $(\Delta x, \Delta y, \Delta z)$ and weights $w_x = \Delta x^{-2}$, $w_y = \Delta y^{-2}$, $w_z = \Delta z^{-2}$:

1. **Upwind neighbor selection:**
   $$t_x = \min(T_{i-1,j,k}, T_{i+1,j,k}), \quad t_y = \min(T_{i,j-1,k}, T_{i,j+1,k}), \quad t_z = \min(T_{i,j,k-1}, T_{i,j,k+1})$$
   Out-of-bounds or air neighbors have $T = \infty$.

2. **Dimensional sorting:**
   The pairs $(t_x, w_x), (t_y, w_y), (t_z, w_z)$ are sorted in ascending order of arrival time such that $t_1 \le t_2 \le t_3$. If $t_1 = \infty$, the voxel returns $\infty$.

3. **Causal 1D → 2D → 3D quadratic update:**
   - **1D update:**
     $$t_{\text{sol}} = t_1 + \sqrt{\frac{F^{-2}}{w_1}}$$
     If $t_{\text{sol}} \le t_2$, return $t_{\text{sol}}$.
   - **2D update:** Solve $w_1 (t - t_1)^2 + w_2 (t - t_2)^2 = F^{-2}$ for the larger root $t_{\text{sol},2}$. If the discriminant is non-negative and $t_{\text{sol},2} \le t_3$, return $t_{\text{sol},2}$.
   - **3D update:** Solve $w_1 (t - t_1)^2 + w_2 (t - t_2)^2 + w_3 (t - t_3)^2 = F^{-2}$ for the larger root $t_{\text{sol},3}$ and return it if the discriminant is non-negative; otherwise fall back to $t_{\text{sol}}$.

---

## 3. Parallel Fast Iterative Method (FIM) Architecture

Unlike the Fast Marching Method (FMM), which requires a global priority queue (min-heap) and is inherently sequential, the **Fast Iterative Method (FIM)** (Jeong & Whitaker, 2008) maintains an active front of unconverged voxels that are updated concurrently without global sorting.

`solve_eikonal_fim_ka` dispatches to one of two implementations based on `backend = KernelAbstractions.get_backend(thick_r_sq)`:

### 3.1 Multi-Threaded CPU Solver (`_solve_eikonal_fim_cpu`)

When `backend isa CPU`, the solver runs a specialized, cache-friendly **Red–Black block-skipping FIM**:

1. **Precomputation & Checkerboard Partitioning:**
   - Solid voxels with $r_{\text{sq}} > 0$ (excluding gate voxels) are partitioned by parity of $(i + j + k)$ into `red_idx` and `black_idx` flat index lists and grouped into contiguous blocks of `block_size = 256` voxels.
   - `inv_F2_arr` is precomputed once for all active solid voxels.
   - Initial active flags (`red_active`, `black_active`) are enabled only for blocks immediately adjacent to gate voxels.

2. **Red–Black Block-Skipping Sweeps (`_fim_color_sweep!`):**
   - Each iteration performs a static-scheduled `Threads.@threads` sweep over active Red blocks, followed by active Black blocks.
   - Because Red and Black voxels are 6-neighbor-independent, updates within each color sweep are race-free.
   - Whenever a voxel improves ($t_{\text{new}} < t_{\text{old}}$), any 6-connected opposite-color neighbor with $T_{\text{nbr}} > t_{\text{new}}$ wakes its corresponding block (`other_active[blk] = 0x01`).
   - A block remains active only if at least one voxel in the block changed by more than `tol`.

3. **Termination:**
   The loop terminates when `maximum(thread_max_diff) <= tol` or `max_iters` is reached.

### 3.2 Portable GPU / Accelerator Solver (`KernelAbstractions.jl`)

For GPU backends (e.g., `CUDABackend()`, `MetalBackend()`, `ROCBackend()`), `solve_eikonal_fim_ka` executes a two-kernel ping-pong FIM loop with configurable `workgroupsize = (8, 8, 4)`:

1. **`fim_update_kernel!`:**
   - Evaluates `godunov_upwind_3d` on all active solid voxels (`active_cur[i, j, k] != 0x00`), writing updated times to `T_next`.
   - Retains voxels with $|t_{\text{old}} - t_{\text{new}}| > \text{tol}$ in `active_next` and sets `changed_flag[1] = 0x01`.

2. **`fim_activate_neighbors_kernel!`:**
   - Synchronizes `T_cur[i, j, k] = T_next[i, j, k]` across solid voxels.
   - For any inactive solid voxel adjacent to an active voxel in `active_cur`, evaluates `godunov_upwind_3d`; if `t_cand + tol < t_self`, updates `T_cur`, marks the voxel active in `active_next`, and sets `changed_flag[1] = 0x01`.

3. **Buffer Swap & Convergence:**
   - Synchronizes the device, checks `changed`, copies `T_cur` to `T_next`, and swaps `act_cur` and `act_nxt`.

Both full-resolution (`Array{UInt16, 3}`) and half-resolution (`HalfResThickness`, adapted via `Adapt.adapt_structure`) thickness fields are supported on CPU and GPU backends.

---

## 4. Gate Seeding & API Reference

Gate locations (`ValveGate`) are mapped to solid interior voxels via `gates_to_voxels(gates, voxeldata)` in [`src/voxelize.jl`](../src/voxelize.jl), which collects all solid voxels within `gate.radius` or snaps to the nearest solid voxel when `radius == 0`.

### Primary Entry Points

```julia
solve_eikonal_fim_ka(
    voxeldata::VoxelData,
    gates::AbstractVector{ValveGate};
    kwargs...
)

solve_eikonal_fim_ka(
    voxel_grid::AbstractArray{Bool, 3},
    thick_r_sq::AbstractArray{UInt16, 3},
    gate_voxels::AbstractVector{CartesianIndex{3}},
    voxel_spacing::NTuple{3, Real};
    backend = KernelAbstractions.get_backend(thick_r_sq),
    tol::Float32 = 1f-5,
    max_iters::Int = 10_000,
    workgroupsize = (8, 8, 4)
) -> AbstractArray{Float32, 3}
```

| Parameter | Description | Default |
|---|---|---|
| `voxel_grid` | 3D boolean interior solid mask | — |
| `thick_r_sq` | Squared inscribed-sphere radius in voxel units (`Array{UInt16, 3}` or `HalfResThickness`) | — |
| `gate_voxels` | Seed voxel coordinates ($T = 0$) | — |
| `voxel_spacing` | Physical voxel dimensions $(\Delta x, \Delta y, \Delta z)$ | — |
| `backend` | `KernelAbstractions` execution backend (`CPU()`, `CUDABackend()`, etc.) | Inferred from `thick_r_sq` |
| `tol` | Convergence tolerance on arrival-time updates | `1f-5` |
| `max_iters` | Maximum FIM iterations (`2_000` default in `_solve_eikonal_fim_cpu`) | `10_000` |
| `workgroupsize` | Device kernel workgroup dimensions (GPU backends) | `(8, 8, 4)` |

---

## 5. 2.5D Coupled Dual-Skin Heat Method (`src/solve_heat.jl`)

As an alternative to the 3D Cartesian voxel solver, `FiberDist` provides a **2.5D Coupled Dual-Skin Heat Method** solver (`:surface_2_5d` mode) based on *Geodesics in Heat* (Crane et al., 2013), implemented in [`src/solve_heat.jl`](../src/solve_heat.jl) and [`src/voxelize.jl`](../src/voxelize.jl). It solves directly on the closed surface triangle mesh without allocating a 3D voxel grid.

### 5.1 Geometry Precomputation (`SurfaceFlowData`)

Computed once per mesh in `SurfaceFlowData(md::MeshData)` ([`src/voxelize.jl`](../src/voxelize.jl)):

1. **Shrinking Ball Wall Thickness (`thickness`)**: For each triangle centroid $\mathbf{p}_i$ with inward normal $\mathbf{n}_{\text{in}} = -\mathbf{n}_i$, an initial inward ray against `md.tlas` is refined iteratively using a `KDTree` + exact point-to-triangle closest point $\mathbf{q}$:
   $$r_{\text{new}} = \frac{\|\mathbf{q} - \mathbf{p}_i\|^2}{2\,(\mathbf{q} - \mathbf{p}_i) \cdot \mathbf{n}_{\text{in}}}, \qquad h_i = 2 r$$
2. **Opposite-Skin Coupling (`partner_idx`)**: Links each surface triangle $i$ to its opposing-wall partner triangle $j$ (guarded by opposing-normal and distance thresholds, leaving free edges and fillets uncoupled at `0`). Mapped to vertex partners `partner_v` in `_build_vertex_partners`.

### 5.2 Three-Step Heat Method Formulation

For local Hele-Shaw speed $F_t = h_t^2$:

1. **Heat Diffusion:** Solve the symmetric positive definite (SPD) backward-Euler system:
   $$(M + \Delta t_{\text{heat}}\, L_F)\, u = u_0$$
   where $M$ is the lumped vertex area matrix, $L_F$ is the $F_t^2$-weighted cotangent Laplacian (using non-negative clamped half-cotangents to guarantee an M-matrix and positive heat diffusion), augmented with symmetric opposite-skin coupling penalty edges between $v$ and `partner_v[v]`. The time step is scaled to the part's bounding-box diagonal:
   $$\Delta t_{\text{heat}} = \frac{\max\!\left(8\,\mathrm{char\_dx}^2,\; 0.015\,\mathrm{bbox\_diag}^2\right)}{\overline{F^2}}$$
   ensuring heat reaches across large parts without `Float64` underflow.
2. **Speed-Scaled Vector Field:** On each triangle $t$, normalize the diffused temperature gradient and scale by inverse speed:
   $$X_t = -\frac{1}{F_t}\,\frac{\nabla_t u}{\|\nabla_t u\|}$$
3. **Poisson Reconstruction:** Solve for arrival time $\phi$ using the exact (unclamped) cotangent stiffness $L_c$ with opposite-skin coupling edges and integrated divergence $b_i = \frac{1}{2}\sum_{t \ni i} (\mathbf{n}_t \times \mathbf{e}_{\text{opp}, i}) \cdot X_t$:
   $$(L_c + 10^{-8} I)\, \phi = b$$
   followed by shifting $\phi$ so the gate minimum is $0$ (plus `g.open_time` for cascade gates).

### 5.3 Cholesky Caching & Spherical Gate Seeding

- **One-Time Factorization (`HeatSolverCache`)**: Both `heat_factor = cholesky(Symmetric(A_heat))` and `poisson_factor = cholesky(Symmetric(A_pois))` are computed lazily once per geometry and cached in `sdata.heat_cache`. Subsequent gate moves, additions, or resizes only perform two sparse Cholesky back-substitutions per `open_time` group.
- **Spherical Ball Gate Seeding (`_collect_gate_groups`)**: Each `ValveGate` seeds all vertices (and their `partner_v` opposite-skin counterparts) within `r_seed = max(g.radius, h_gate, 1.5 * char_dx)`, eliminating single-vertex point singularities and producing smooth, spherical contours near the gate.
- **Surface Stats (`compute_surface_flow_stats`)**: Extracts per-triangle `fill_time`, exact tangential `flow_dir` ($\nabla_S T / \|\nabla_S T\|$), `divergence`, converging `weld_lines`, `meld_lines`, and local-maxima `air_traps` matching the downstream FOT and export contract.

```julia
solve_eikonal_surface_heat(
    md::MeshData,
    sdata::SurfaceFlowData,
    gates::AbstractVector{ValveGate}
) -> Vector{Float32}
```

---

## 6. Comparison: 3D Voxel FIM vs. 2.5D Surface Heat Method

| Aspect | 3D Voxel FIM (`:voxel_3d`) | 2.5D Surface Heat Method (`:surface_2_5d`) |
|---|---|---|
| **Domain Representation** | 3D Cartesian interior voxel grid (`VoxelData`) | Closed surface triangle mesh + `partner_idx` (`SurfaceFlowData`) |
| **Memory Footprint** | $O(N_x N_y N_z)$ — grows rapidly on large, thin-walled parts | $O(N_{\text{verts}})$ — low, independent of part aspect ratio |
| **Thin Ribs & High Aspect Ratios** | Limited by voxel size $\Delta x$; thin ribs can quantize or disconnect | Resolves arbitrary thin walls/ribs via Shrinking Ball $h$ without 3D grid resolution limits |
| **Grid Anisotropy** | Can exhibit 4-fold Cartesian axis bias on revolved/curved thin walls | Mesh-intrinsic cotangent operators; isotropic on good surface meshes |
| **Gate Re-Solve Speed** | Re-runs parallel 3D FIM sweeps per gate edit | **Fastest** — reuses cached Cholesky factors (two back-substitutions per gate group) |
| **Volumetric & Gate Accuracy** | Models true 3D interior flow around thick bosses, intersections, and gate entry | Approximates thin-shell Hele-Shaw flow; diffuses across sharp $h^2$ jumps and smooths near thick 3D junctions |
| **Cascade Valve Gates (`open_time > 0`)** | Native single solve with time-ordered Dirichlet seeds | Requires one pair of back-substitutions per distinct `open_time` group and elementwise `min` |
| **GPU Acceleration** | Supported via `KernelAbstractions.jl` (`CUDABackend`, etc.) | CPU sparse Cholesky (`SuiteSparse` / `CHOLMOD`) |

### When to Use Each
- **Use 3D Voxel FIM (`3D`)** for thick, chunky, or multi-junction 3D parts where through-thickness volumetric flow around bosses/gates matters and the voxel grid fits comfortably in RAM.
- **Use 2.5D Heat Method (`2.5D`)** for large, thin-walled, or finely ribbed parts (where a 3D voxel grid would be too coarse or too memory-intensive), or when rapid interactive gate placement/dragging is the priority.

---

## 7. References

1. **Jeong, W.-K., & Whitaker, R. T. (2008).** *A Fast Iterative Method for Eikonal Equations.* SIAM Journal on Scientific Computing, 30(5), 2512–2534. DOI: [10.1137/060670298](https://doi.org/10.1137/060670298)
2. **Rouy, E., & Tourin, A. (1992).** *A Viscosity Solutions Approach to Shape-From-Shading.* SIAM Journal on Numerical Analysis, 29(3), 867–884. DOI: [10.1137/0729053](https://doi.org/10.1137/0729053)
3. **Zhao, H. (2005).** *A Fast Sweeping Method for Eikonal Equations.* Mathematics of Computation, 74(250), 603–627.
4. **Hieber, C. A., & Shen, S. F. (1980).** *A finite-element/finite-difference simulation of the injection-molding filling process.* Journal of Non-Newtonian Fluid Mechanics, 7(1), 1–32.
5. **Felzenszwalb, P. F., & Huttenlocher, D. P. (2012).** *Distance Transforms of Sampled Functions.* Theory of Computing, 8(19), 415–428.
6. **Hildebrand, T., & Rüegsegger, P. (1997).** *A new method for the model-independent assessment of thickness in three-dimensional images.* Journal of Microscopy, 185(1), 67–75.
7. **Crane, K., Weischedel, C., & Wardetzky, M. (2013).** *Geodesics in Heat: A New Approach to Computing Distance Based on Heat Flow.* ACM Transactions on Graphics (TOG), 32(5), 152:1–152:11. DOI: [10.1145/2516971.2516977](https://doi.org/10.1145/2516971.2516977)

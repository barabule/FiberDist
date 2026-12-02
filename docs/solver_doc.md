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

## 5. References

1. **Jeong, W.-K., & Whitaker, R. T. (2008).** *A Fast Iterative Method for Eikonal Equations.* SIAM Journal on Scientific Computing, 30(5), 2512–2534. DOI: [10.1137/060670298](https://doi.org/10.1137/060670298)
2. **Rouy, E., & Tourin, A. (1992).** *A Viscosity Solutions Approach to Shape-From-Shading.* SIAM Journal on Numerical Analysis, 29(3), 867–884. DOI: [10.1137/0729053](https://doi.org/10.1137/0729053)
3. **Zhao, H. (2005).** *A Fast Sweeping Method for Eikonal Equations.* Mathematics of Computation, 74(250), 603–627.
4. **Hieber, C. A., & Shen, S. F. (1980).** *A finite-element/finite-difference simulation of the injection-molding filling process.* Journal of Non-Newtonian Fluid Mechanics, 7(1), 1–32.
5. **Felzenszwalb, P. F., & Huttenlocher, D. P. (2012).** *Distance Transforms of Sampled Functions.* Theory of Computing, 8(19), 415–428.
6. **Hildebrand, T., & Rüegsegger, P. (1997).** *A new method for the model-independent assessment of thickness in three-dimensional images.* Journal of Microscopy, 185(1), 67–75.

# DGTD Nanowire SPP

High-order nodal **discontinuous Galerkin time-domain** (DGTD) solver for
Maxwell's equations with **Drude** dispersive media, used to simulate the
excitation of **surface plasmon polaritons** (SPPs) on a silver nanowire by a
swift electron in an aloof (non-penetrating) trajectory — the
electron-energy-loss spectroscopy (EELS) configuration.

Reproduces the numerical experiment of

> W. Zhao *et al.*, *Time-domain study of surface plasmon polariton propagation
> in silver nanowires*, **Phys. Rev. B 113**, 085425 (2026).
> [doi:10.1103/gpqj-4v29](https://doi.org/10.1103/gpqj-4v29)

Runs on CUDA via CuPy, with an automatic NumPy fallback.

---

## Physics

| quantity | value |
|---|---|
| wire | silver, radius **15 nm**, total length **1.2 µm** (cylinder 1170 nm + hemispherical caps) |
| permittivity | Drude, ħω_p = 9.17 eV, ħγ = 21 meV, ε_∞ = 1 |
| electron | v = 0.4c (≈47 keV), impact parameter b = 5 nm, x₀ = 0.36 µm (configurable via `--x0`, `--y0`, `--v`) |
| source | Gaussian charge, σ_e = 5 nm, **scattered-field** formulation; starts 15 fs (1.8 µm) away, faded in over 5 fs |
| basis | nodal DG with **Warburton Warp-and-Blend nodes**, polynomial order p = 3 (4 supported via `--order 4`) |
| geometry | **order-2 curved isoparametric Tet10** on the nanowire surface (exact quadrature operators), straight affine Tet4 in bulk vacuum/PML |
| integrator | 5-stage low-storage Runge–Kutta (Carpenter–Kennedy), strict CFL (`--clip-pct 0`) |
| flux & BC | upwind vacuum flux + **3D CFS-UPML** absorbing layer + **Silver–Müller** outgoing outer wall |

The grid carries only the **induced (scattered)** field. The electron's
analytic incident field never enters the grid; it drives the Drude
polarisation current inside the metal, which is the physically correct
coupling and keeps the vacuum background at exactly zero.

Materials are assigned **element-wise** from the mesh's `silver` physical
group. This matters: a per-node material mask puts a discontinuity *inside*
elements, which a nodal basis cannot represent, and radiates spurious current
from the metal surface.

The electron starts 10 fs (1.2 µm) before closest approach and its field is
faded in smoothly over the first 5 fs. An abrupt start with the electron
240 nm away (the earlier default) kicks the whole wire at about 10⁻³ of the
real excitation, which is as bright as the radiated wavefronts on the
paper's colour scale. Some field on the wire before the electron arrives is
physical: the approaching charge polarises the wire (the paper's movie
shows it from about −13 fs).

---

## Install

```bash
conda env create -f environment.yml
conda activate dgtd
pip install -e .
```

`environment.yml` installs CuPy and a matching CUDA runtime from conda-forge,
so a system CUDA module is usually unnecessary. Set `cuda-version` to match
your driver (`nvidia-smi`, top right). Without CuPy everything still runs on
the CPU, just slower.

## Quick start

```bash
python scripts/check_setup.py          # verify imports, GPU, mesh
python scripts/make_mesh.py            # build paper_mesh.msh (needs gmsh)
python scripts/validate_run.py         # short run + automatic physics checks
bash   scripts/run.sh                  # full 200 fs single-trajectory run
python -m dgtd.postprocess out_DIR     # frames, physical EELS (eV^-1), space-time maps

# Multi-trajectory x0 scan (reproduces Paper Figs. 2h-i and 3g-k):
python scripts/run_scan.py paper_mesh.msh --outdir scan_out
python -m dgtd.analysis scan_out
```

`validate_run.py` exits non-zero unless the field is finite, bounded, peaks
at closest approach, does not grow afterwards, starts quietly and stays
localised on the wire. It also compares the run with the paper's movie: the
spacing of the radiated wavefronts (0.104 µm in the movie) and the speed of
the plasmon front along the wire (about 0.5c). Run it before a long job.

## Mesh resolution

The electron passes 5 nm from the wire, close enough to excite its
high-frequency surface plasmon (near ħω_p/√2 = 6.5 eV), which radiates. The
concentric wavefronts in the paper's movie are spaced 0.104 µm in |E|, a
wavelength of about 208 nm (≈ 6 eV). At p = 3 an element must be at most
about λ/2.5 to carry such a wave across the domain, so `make_mesh.py` sets
50 nm elements throughout the physical vacuum (`--vacuum-size`). The old
150 nm target gave roughly one element per wavelength, which keeps about a
quarter of the amplitude after 750 nm and scrambles the phase. The finer
vacuum adds about two thirds more elements but does not change the time step,
which is set by the small elements at the wire. Expect about 6–7 GB of GPU
memory at fp64.

## Choosing the run length

Two timescales set the useful window:

* **Plasmon field ring-down.** The Drude damping rate ħγ = 21 meV is the
  *energy* decay rate, so the electric field amplitude decays as exp(−γt/2)
  with 1/e lifetime 2ħ/γ ≈ **63 fs** (≈40–53 fs including radiative cap
  losses, corresponding to the 25–35 meV FWHM in SI Fig. S5d). Truncating
  at 80 fs leaves ~20% of the field still ringing.
* **Spectral resolution.** Resolving the 25–35 meV peak widths cleanly
  without heavy window tapering requires **T ≈ 200 fs** (matching Zhao
  *et al.* SI Sec. S7.C and `Movie_DGTD.mp4`, which runs from −14.5 fs to
  +184.4 fs). With the default 15 fs lead-in that is `TOTAL_FS=200`.

Predicted mode energies for this geometry (fundamental n = 0 branch):

| j | λ_SPP (nm) | E_j (eV) |
|---|---|---|
| 8 | 300 | 2.08 |
| 9 | 267 | 2.27 |
| 10 | 240 | 2.45 |
| 11 | 218 | 2.62 |
| 12 | 200 | 2.78 |

## Reading the output

* `frames/` — |E_ind| on the plane y = 0, drawn like the paper's movie:
  log₁₀|E_ind| in V/nm on a fixed range of −6 to −3.5, time measured from
  closest approach. The near field of the wire saturates on purpose so that
  the much weaker radiation is visible. `--scale relative` normalises to the
  run peak instead. The snapshots are the DG polynomials evaluated on a 4 nm
  grid (`--plane-dh`), not an interpolation between mesh nodes.
* `wire_spacetime.png` — |E| on a line beside the wire vs time, the analogue of
  the paper's Fig. 2(f). **This is the cut that shows SPP propagation**:
  diagonal streaks at ≈ 0.5c, bending back at the end caps.
* `eels_spacetime.png` — signed E_z^ind(z, t) along the electron trajectory
  with the electron line z = vt (Paper Fig. 2e / SI Fig. S8a).
* `electron_field.png` — E_z^ind(z_e(t), t) acting on the moving electron
  with the return-time marker t₁ + t₂ (Paper Eq. 8 / SI Fig. S8b–c).
* `eels_spectrum.png` — physical Γ_EELS(E) in **eV⁻¹** from 0.05 to 7.5 eV
  (covering j = 1 near 0.3 eV through the higher-order azimuthal modes below
  ħω_p/√2 = 6.48 eV). It is a loss probability, so it must be **non-negative**;
  a symmetric negative swing means the coupling efficiency has been
  phase-rotated (usually a time-origin error).
* `scan_out/fig2h_*.png`, `fig2i_*.png`, `fig3g_*.png`–`fig3k_*.png` —
  multi-trajectory scan maps produced by `python -m dgtd.analysis scan_out`.

## Tests

```bash
pytest -q
```

Regression tests covering the reference element (orthonormality,
polynomial exactness, mass/volume, the **discrete divergence theorem**),
geometric factors against an analytic affine map, face-node coincidence, and
the **operator spectrum**. The spectral test is the important one: it asserts
max Re(λ) ≤ 0, and it is what originally exposed a flux sign error that passed
both flux-consistency and single-sample energy checks while still injecting
energy. Further tests check that point evaluation reproduces polynomials
exactly anywhere inside an element, and the electron's Gaussian-charge field
and fade-in.

## Performance (HPC / RTX Workstation)

| lever | effect |
|---|---|
| fused CuPy kernels + batched cuBLAS GEMMs (`kernels.py`) | cuts ~290 launches/stage to ~10 with zero per-stage allocations and contiguous `[metal \| phys-vac \| PML]` slices |
| `--fp32` / `FP32=1 bash scripts/run.sh` | ~10–20× speedup on RTX Ampere/Ada GPUs (FP64 runs at 1/64 rate on RTX A5000); halves VRAM (~3 GB) |
| `run_scan.py --fp32 --parallel 2` | overlaps multiple trajectories on a 24 GB GPU |
| multi-core CPU | Gmsh `--threads 0` (all cores), parallel `cKDTree.query(..., workers=-1)`, parallel `postprocess.py --workers 0` frame rendering |
| `REC_EVERY = 20` | avoids a GPU→CPU sync every step |
| mesh optimisation | `Laplace2D` before 3D generation + `Mesh.OptimizeThreshold` + repeated Netgen passes |

The explicit timestep is set by the **smallest** element (`--clip-pct 0` by
default for strict stability), so mesh quality translates directly into
wall-clock time. `make_mesh.py` reports the achieved insphere statistics; for
5 nm near-wire elements (equilateral bound 1.02 nm), aim for a minimum above
~0.65 nm.

## Layout

```
src/dgtd/
  dg_nodal3d.py   reference tetrahedron: Jacobi basis, Vandermonde, mass, LIFT
  dg_geom.py      geometric factors, unit-normal surface Jacobians, tet orientation
  dg_connect.py   vectorised face-node connectivity (vmapM / vmapP)
  curved.py       order-2 isoparametric Tet10 quadrature operators (Dx/Dy/Dz, face-quad LIFT)
  pml.py          3D CFS-UPML absorbing layer (faces, edges, corners)
  kernels.py      batched-GEMM + fused CuPy ElementwiseKernel engine, contiguous reordering
  sampling.py     multi-threaded point location and exact evaluation of the DG solution
  source.py       electron incident field (Gaussian charge, FP32/FP64-safe) and fade-in
  solver.py       time integration, Drude ADE, CFS-UPML, Silver–Müller BC, probes
  postprocess.py  parallel single-run frames, physical EELS (eV⁻¹), space-time maps
  analysis.py     analytical cylinder dispersion, return/round-trip times, Fig. 2h-i & 3g-k
scripts/          mesh generation, validation, multi-x0 scan, setup check, run wrappers
tests/            regression tests
```

## Licence

MIT — see [LICENSE](LICENSE).

## Citing

If this code contributes to published work, please cite the paper above for
the physics, and note the numerical method follows

> K. Busch, M. König, J. Niegemann, *Discontinuous Galerkin methods in
> nanophotonics*, Laser & Photonics Reviews **5**, 773 (2011).

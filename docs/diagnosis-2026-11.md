# Why the frames did not match the paper's movie (November 2026)

Comparison of our frames with the reference movie (Zhao et al., PRB 113,
085425, Movie_DGTD.mp4) and tests on the production mesh. Version 0.2.0
addresses items 1 to 5 and part of 6.

The plasmon itself was already right: in the +2.5 fs frame the left-moving
packet had reached x ≈ 0, i.e. 360 nm in 2.5 fs ≈ 0.48c, as in the paper.

## 1. Snapshots were drawn by interpolating between sparse nodes

Snapshots used the mesh nodes within 5 nm of y = 0 and filled the gaps by
linear interpolation. Far from the wire those nodes are sparse, and the
interpolation draws polygons that are not in the field. Panel A of
`diagnostic_slice_and_mesh.png` shows a perfect analytic test field pushed
through that pipeline: it reproduces the blotches seen in the frames.

**Fix:** `sampling.py` evaluates each element's polynomial at the points of
a regular 4 nm grid on the plane.

## 2. The vacuum mesh was too coarse for the radiated waves

The reference movie's wavefronts are spaced 0.104 µm in |E| (measured along
four rays in the 1.3 fs and 2.5 fs frames), a wavelength of about 208 nm
(≈ 6 eV, near the surface-plasmon limit ħω_p/√2 = 6.5 eV). Our vacuum
elements had 210–230 nm longest edges, about one element per wavelength.

1-D Bloch analysis of upwind nodal DG at p = 3:

| elements per λ | amplitude after 750 nm (λ = 220 nm) | phase error per λ |
|---|---|---|
| 1.0 | 0.24 | 0.33 rad |
| 1.5 | 0.85 | 0.029 rad |
| 2.0 | 0.97 | 0.004 rad |
| 2.5 | 0.99 | 0.0007 rad |

**Fix:** `make_mesh.py --vacuum-size 50` (default). Measured: 262,858
tetrahedra instead of 158,600, median longest edge 78 nm (2.7 elements per
208 nm), unchanged minimum insphere radius, so the time step is the same.

## 3. The source was switched on abruptly

The electron started 2 fs (240 nm) before closest approach with its field
applied at full strength. Spectral content of the resulting step, relative
to the true excitation at the nearest surface point:

| start | 1 eV | 2.5 eV | 4 eV | 6 eV |
|---|---|---|---|---|
| −2 fs, abrupt (old) | 3.7e-3 | 1.6e-3 | 9.9e-4 | 6.8e-4 |
| −6 fs, 3 fs ramp | 5.0e-4 | 3.7e-5 | 9.6e-6 | 2.0e-6 |
| −10 fs, 5 fs ramp (new default) | 5.4e-5 | 5.2e-6 | 1.2e-6 | 3.2e-7 |

The old kick reached the whole wire and sat at about 10^-4.5 V/nm, as
bright as the radiated wavefronts on the paper's colour scale.

**Fix:** `source.py`; defaults `--t-center 10 --ramp-fs 5`.

## 4. Different colour-scale convention

The paper's movie shows log10 |E_ind| in V/nm on a fixed range of −6 to
−3.5, saturating the near field (≈10^-1.3 V/nm) by about two decades to
expose the radiation. Our frames were in arbitrary units, normalised to the
run peak, with the floor raised above the noise from items 1–3.

**Fix:** `postprocess.py --scale absolute` (default); the solver's field
unit is e/(4π ε0 nm²) = 1.44 V/nm.

## 5. Probes read the wrong points

The trajectory (EELS) and wire-axis probes read vertex 0 of the element
with the nearest centroid: a median 122 nm (maximum 239 nm) off the
trajectory, 5 nm (maximum 61 nm) off the wire-axis line.

**Fix:** both probes use the same exact point evaluation as item 1.

## 6. Smaller items

* Electron charge: the paper uses a Gaussian; the Plummer regularisation
  used before is about 17% weaker at the wire surface. **Fixed**
  (`--source plummer` keeps the old form).
* The incident field was evaluated at the start of each time step for all
  five Runge–Kutta stages. **Fixed** (each stage uses its own time).
* Straight-sided elements make the wire 1.8% thinner (effective radius
  14.73 nm, metal volume −3.6%), shifting the resonance energies by a few
  tens of meV. **Open:** curved (isoparametric) boundary elements.

"""
pml.py — 3D Complex-Frequency-Shifted Uniaxial PML (CFS-UPML) for nodal DGTD.

Follows the uniaxial PML formulation used in Busch, König & Niegemann,
Laser Photonics Rev. 5, 773 (2011) (Ref. [33] of Zhao et al., PRB 113, 085425),
augmented with a small complex-frequency shift alpha > 0 (Roden & Gedney 2000)
so that evanescent/static fields from the swift electron are absorbed without
late-time DC secular drift.

Why UPML in DGTD:
  The UPML tensor S = diag(s_y s_z / s_x, s_z s_x / s_y, s_x s_y / s_z) acts
  identically on E and H (matched impedance to vacuum at ALL incidence angles
  and frequencies). Therefore the DG curl operator and vacuum upwind numerical
  flux remain 100% unmodified everywhere — including across the physical/PML
  interface — and only local element-wise auxiliary ODEs are evaluated on the
  PML elements.

Equations (for each field component u in {Hx, Hy, Hz, Ex, Ey, Ez}, with
s_j(p) = 1 + sigma_j / (p + alpha), p = d/dt, normal stretching sigma_1 and
transverse stretchings sigma_2, sigma_3):

    p (s_2 s_3 / s_1) u = R_u          (R_u = Maxwell curl + upwind flux)

Exact pole-free auxiliary system (zero division by sigma, all eigenvalues <= 0
in slabs, edges, and corners):

    w         = u - phi
    d(phi)/dt = sigma_1 u - (alpha + sigma_1) phi
    d(psi)/dt = w - alpha psi
    d(chi)/dt = psi - alpha chi
    du/dt     = R_u - [ (sigma_2 + sigma_3 - sigma_1) u
                      + (alpha + sigma_1 - sigma_2 - sigma_3) phi
                      + (sigma_2 sigma_3 - alpha (sigma_2 + sigma_3)) psi
                      - alpha sigma_2 sigma_3 chi ]

Auxiliary arrays are allocated ONLY on PML elements (sigma_x + sigma_y +
sigma_z > 0), keeping memory and compute overhead small.
"""
import numpy as np


def build_pml_profiles(x, y, z, hx, hy, hz, pml_nm, sigma_max=0.09, grade=3):
    """
    Build per-axis polynomial-graded PML conductivity profiles (nm^-1).

    For thickness d_PML = 300 nm and cubic grading (grade = 3),
    sigma_max = 0.09 nm^-1 gives theoretical normal-incidence round-trip
    reflection exp(-2 * sigma_max * d_PML / (grade + 1)) = exp(-13.5) ~ 1.4e-6
    while keeping discrete jumps across PML elements smooth.

    Returns (sx, sy, sz, pml_elems) where sx, sy, sz have shape (K, Np) and
    pml_elems is a boolean mask of shape (K,).
    """
    if pml_nm <= 0 or sigma_max <= 0:
        z0 = np.zeros_like(x)
        return z0, z0.copy(), z0.copy(), np.zeros(x.shape[0], dtype=bool)
    dx = np.maximum(0.0, np.abs(x) - (hx - pml_nm)) / pml_nm
    dy = np.maximum(0.0, np.abs(y) - (hy - pml_nm)) / pml_nm
    dz = np.maximum(0.0, np.abs(z) - (hz - pml_nm)) / pml_nm
    sx = sigma_max * (dx ** grade)
    sy = sigma_max * (dy ** grade)
    sz = sigma_max * (dz ** grade)
    pml_elems = np.any((sx + sy + sz) > 0.0, axis=1)
    return sx, sy, sz, pml_elems


class CFSUPML:
    """
    3D CFS-UPML operator acting only on PML elements.

    Works with either NumPy (CPU) or CuPy (GPU) via the `xp` module argument.
    """

    def __init__(self, sx, sy, sz, pml_elems, alpha=5e-4, xp=np, dtype=None):
        self.xp = xp
        self.dtype = dtype if dtype is not None else xp.float64
        self.pml_elems_np = np.asarray(pml_elems, dtype=bool)
        self.n_elems = int(self.pml_elems_np.sum())
        self.Np = int(sx.shape[1])
        self.alpha = float(alpha)
        self.pml_idx = xp.asarray(np.where(self.pml_elems_np)[0])

        def dev(a):
            return xp.asarray(a, dtype=self.dtype)

        s_all = (sx[self.pml_elems_np],
                 sy[self.pml_elems_np],
                 sz[self.pml_elems_np])
        a = self.alpha

        # Precompute coefficients for the 3 component axes (x, y, z)
        self.coeffs = []
        for ax in range(3):
            s1 = s_all[ax]
            s2 = s_all[(ax + 1) % 3]
            s3 = s_all[(ax + 2) % 3]
            self.coeffs.append(dict(
                s1=dev(s1),
                a_s1=dev(a + s1),
                c_u=dev(s2 + s3 - s1),
                c_phi=dev(a + s1 - s2 - s3),
                c_psi=dev(s2 * s3 - a * (s2 + s3)),
                c_chi=dev(a * s2 * s3),
            ))

    @property
    def n_aux(self):
        """Number of auxiliary arrays: 3 (phi, psi, chi) x 6 field components."""
        return 18

    def allocate_aux(self):
        """Return list of 18 zero-initialized auxiliary arrays on device."""
        return [self.xp.zeros((self.n_elems, self.Np), dtype=self.dtype)
                for _ in range(self.n_aux)]

    def apply(self, fields_6, rhs_6, aux_18):
        """
        Apply CFS-UPML damping to the 6 field RHS arrays (in place on PML
        elements) and return the 18 auxiliary RHS arrays.

        fields_6 : sequence of 6 (K, Np) arrays (Hx, Hy, Hz, Ex, Ey, Ez)
        rhs_6    : list of 6 (K, Np) RHS arrays (modified in place on PML elems)
        aux_18   : sequence of 18 (K_pml, Np) auxiliary arrays
        """
        if self.n_elems == 0:
            return [self.xp.zeros_like(a) for a in aux_18]

        idx = self.pml_idx
        a = self.alpha
        d_aux = [None] * self.n_aux

        for c in range(6):
            co = self.coeffs[c % 3]
            u = fields_6[c][idx]
            phi = aux_18[3 * c]
            psi = aux_18[3 * c + 1]
            chi = aux_18[3 * c + 2]

            w = u - phi
            d_aux[3 * c]     = co['s1'] * u - co['a_s1'] * phi
            d_aux[3 * c + 1] = w - a * psi
            d_aux[3 * c + 2] = psi - a * chi

            rhs_6[c][idx] -= (co['c_u'] * u + co['c_phi'] * phi
                              + co['c_psi'] * psi - co['c_chi'] * chi)

        return d_aux

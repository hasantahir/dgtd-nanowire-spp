"""
Tests for the 3D CFS-UPML absorbing boundary layer (pml.py).

Verifies:
  * exact algebraic transfer function R_u / u == p * (s_2 * s_3 / s_1)
  * coupled 3D DGTD + CFS-UPML + Silver-Müller eigenvalue stability across
    slabs, edges, and corners (max Re(eig) <= 0)
  * end-to-end RK4 time integration with Drude metal + Gaussian source +
    CFS-UPML + Silver-Müller decays cleanly with zero blow-up or DC drift
"""
import numpy as np

from dgtd import build_reference_full, geometric_factors, normals_surface, orient_tets
from dgtd.dg_connect import build_face_connectivity
from dgtd.pml import CFSUPML, build_pml_profiles
from dgtd.solver import RK4A, RK4B, RK4C, build_nodes_highorder, make_rhs
from dgtd.source import make_incident_field


def _cube_mesh(n=2, size=80.0):
    g = np.linspace(-size / 2, size / 2, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    VX = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k
    paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for p in paths:
                    c = [i, j, k]; vs = [idx(*c)]
                    for ax in p:
                        c[ax] += 1; vs.append(idx(*c))
                    tets.append(vs)
    EToV, _ = orient_tets(VX, np.array(tets, dtype=np.int64))
    return VX, EToV


def test_cfs_upml_transfer_function_exact():
    """Verify exact transfer function R_u / u == p * (s2 * s3 / s1) in slabs, edges, corners."""
    rng = np.random.default_rng(123)
    for _ in range(30):
        s1, s2, s3 = rng.uniform(0.0, 0.2, 3)
        a = rng.uniform(1e-4, 0.05)
        p = -1j * rng.uniform(1e-4, 0.5)
        S1 = 1.0 + s1 / (p + a)
        S2 = 1.0 + s2 / (p + a)
        S3 = 1.0 + s3 / (p + a)
        exact = p * (S2 * S3) / S1

        phi = s1 / (p + a + s1)
        w = 1.0 - phi
        psi = w / (p + a)
        chi = psi / (p + a)
        Ru = (p + (s2 + s3 - s1)
              + (a + s1 - s2 - s3) * phi
              + (s2 * s3 - a * (s2 + s3)) * psi
              - a * s2 * s3 * chi)
        assert abs(Ru - exact) < 1e-13


def test_coupled_dgtd_cfs_upml_eigenvalues_stable():
    """
    Assemble the full coupled semidiscrete operator (6 EM fields + 18 CFS-UPML
    aux fields on PML elements) on a 6-tet cube with active x, y, and z PML
    stretching (faces, edges, AND corners) + Silver-Müller BC, and assert
    max Re(lambda) <= 0.
    """
    N = 1
    VX, EToV = _cube_mesh(n=1, size=60.0)       # 6 tets covering [-30, 30]^3
    ref = build_reference_full(N)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    K = len(EToV)

    x, y, z = build_nodes_highorder(VX, EToV, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, J = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, sJ, Fscale, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vmapM, vmapP, _, _ = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vmapM == vmapP)

    sig_x, sig_y, sig_z, pml_elems = build_pml_profiles(
        x, y, z, 30.0, 30.0, 30.0, pml_nm=15.0, sigma_max=0.08, grade=2)
    assert pml_elems.any()
    pml = CFSUPML(sig_x, sig_y, sig_z, pml_elems, alpha=1e-3, xp=np)

    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fscale,
              vmapM=vmapM.ravel(), vmapP=vmapP.ravel(), mapB=mapB,
              K=K, Np=Np, Nfp=Nfp)
    phys = dict(metal_elems=np.zeros(K, dtype=bool), wp2=0.0, gamma=0.0,
                bc="silver-muller", pml=pml, sigma=None, E_inc=None, xp=np)
    rhs = make_rhs(op, phys)

    n_em = 6 * K * Np
    n_aux = pml.n_aux * pml.n_elems * Np
    n_tot = n_em + n_aux
    zeros = np.zeros((K, Np))

    def unpack(v):
        em = [v[i * K * Np:(i + 1) * K * Np].reshape(K, Np) for i in range(6)]
        aux = [v[n_em + i * pml.n_elems * Np:n_em + (i + 1) * pml.n_elems * Np].reshape(pml.n_elems, Np)
               for i in range(pml.n_aux)]
        return em, aux

    A = np.zeros((n_tot, n_tot))
    for j in range(n_tot):
        e = np.zeros(n_tot); e[j] = 1.0
        em, aux = unpack(e)
        d_em, d_aux = rhs(em[0], em[1], em[2], em[3], em[4], em[5],
                          zeros, zeros, zeros, 0.0, pml_aux=aux)
        A[:, j] = np.concatenate([a.ravel() for a in d_em[:6]]
                                 + [a.ravel() for a in d_aux])

    ev = np.linalg.eigvals(A)
    max_re = ev.real.max()
    rho = np.abs(ev).max()
    assert max_re < 1e-10 * rho, (
        f"coupled DGTD + CFS-UPML operator unstable: max Re(eig) = {max_re:.3e} "
        f"(rho = {rho:.3e})"
    )


def test_rk4_drude_cfs_upml_time_integration_decays():
    """Run 300 RK4 steps of Drude scatterer + Gaussian source + CFS-UPML + Silver-Müller."""
    N = 2
    VX, EToV = _cube_mesh(n=3, size=120.0)      # 3x3x3 cubes on [-60, 60]^3; center cube is [-20, 20]^3
    ref = build_reference_full(N)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    K = len(EToV)

    x, y, z = build_nodes_highorder(VX, EToV, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, J = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, sJ, Fscale, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vmapM, vmapP, _, _ = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vmapM == vmapP)

    # Outer 30 nm is PML (|coord| > 30); center cube [-20, 20]^3 is Drude metal
    sig_x, sig_y, sig_z, pml_elems = build_pml_profiles(
        x, y, z, 60.0, 60.0, 60.0, pml_nm=30.0, sigma_max=0.09, grade=3)
    cen = VX[EToV].mean(axis=1)
    metal = (~pml_elems) & (np.max(np.abs(cen), axis=1) < 20.0)
    assert metal.any() and pml_elems.any()
    assert not np.any(metal & pml_elems)

    pml = CFSUPML(sig_x, sig_y, sig_z, pml_elems, alpha=5e-4, xp=np)
    E_inc = make_incident_field(
        x[metal], y[metal], z[metal], v=0.4, x0=0.0, y0=25.0, sigma=5.0,
        q=-1.0, t_center=40.0, ramp_len=20.0, profile="gaussian", xp=np)

    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fscale,
              vmapM=vmapM.ravel(), vmapP=vmapP.ravel(), mapB=mapB,
              K=K, Np=Np, Nfp=Nfp)
    phys = dict(metal_elems=metal, wp2=0.01, gamma=0.03, bc="silver-muller",
                pml=pml, sigma=None, E_inc=E_inc, xp=np)
    rhs = make_rhs(op, phys)

    F = [np.zeros((K, Np)) for _ in range(9)]
    res = [np.zeros((K, Np)) for _ in range(9)]
    P = pml.allocate_aux()
    res_P = pml.allocate_aux()

    dt = 0.6
    peaks = []
    for step in range(400):
        tsim = step * dt
        for i in range(5):
            rh, dP = rhs(*F, tsim + RK4C[i] * dt, pml_aux=P)
            for q in range(len(P)):
                res_P[q] = RK4A[i] * res_P[q] + dt * dP[q]
                P[q] += RK4B[i] * res_P[q]
            for q in range(9):
                res[q] = RK4A[i] * res[q] + dt * rh[q]
                F[q] += RK4B[i] * res[q]
        peaks.append(float(np.max(np.abs(F[5]))))

    peaks = np.array(peaks)
    assert np.all(np.isfinite(peaks))
    assert peaks.max() > 0
    # After the electron passes (t_center=40 -> step ~67), field must ring down cleanly
    assert peaks[-1] < 0.25 * peaks.max()

"""
curved.py — Order-2 isoparametric (Gmsh Tet10, element type 11) curved-element
operators for high-order nodal DGTD.

Only elements touching the curved silver nanowire surface (~5-10% of the mesh)
need curved operators; the remaining 90-95% interior elements remain straight-
sided affine tetrahedra and run on the fast batched-GEMM path.

Mathematical guarantee (Hesthaven & Warburton 2008, Ch. 10.4):
  Using Duffy Gauss-Jacobi volume and face quadrature of order Q = N + 2
  (exact up to degree 2N + 3):
    * Curved mass matrix M_k (integrand degree 2N + 3) is integrated EXACTLY.
    * Curved stiffness matrices S_{x,y,z,k} (degree 2N + 1) are EXACT.
    * Curved central face-flux integral (degree 2N + 2) is EXACT and
      independent of local face orientation, guaranteeing discrete conservation
      and energy stability (max Re(lambda) <= 0) across arbitrarily curved
      interior faces and curved-to-straight interfaces.
"""
import numpy as np

from .dg_nodal3d import (
    _FACE_NORMALS,
    _FACE_VERTS,
    grad_vandermonde3d,
    tet_quadrature,
    tri_quadrature,
    vandermonde3d,
)

# Gmsh Tet10 (element type 11) mid-edge node ordering (nodes 4..9),
# verified directly against gmsh.model.mesh.getElementProperties(11):
#   node 4: (0,1), node 5: (1,2), node 6: (0,2),
#   node 7: (0,3), node 8: (2,3), node 9: (1,3).
TET10_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))


def orient_tet10(VX, EToV10):
    """
    Ensure every Tet10 has strictly positive signed vertex volume.
    Swapping vertices (2 <-> 3) requires swapping mid-edge nodes (5 <-> 9)
    and (6 <-> 7) so quadratic edge geometry stays attached to the right edges.
    """
    v = VX[EToV10[:, :4]]
    vol6 = np.einsum('ij,ij->i', np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]),
                     v[:, 3] - v[:, 0])
    if np.any(vol6 == 0.0):
        raise ValueError(f"mesh contains {(vol6 == 0.0).sum()} degenerate (zero-volume) Tet10s")
    neg = vol6 < 0.0
    if np.any(neg):
        EToV10 = np.array(EToV10, copy=True)
        for a, b in ((2, 3), (5, 9), (6, 7)):
            EToV10[neg, a], EToV10[neg, b] = EToV10[neg, b].copy(), EToV10[neg, a].copy()
    return EToV10, int(neg.sum())


def detect_curved_tets(VX, EToV10, tol=1e-6):
    """
    Return boolean mask (K,) flagging Tet10 elements whose mid-edge nodes
    deviate from the straight-edge midpoints by more than `tol`.
    """
    X10 = VX[EToV10]                                    # (K, 10, 3)
    dev = np.zeros(len(EToV10), dtype=float)
    for k, (a, b) in enumerate(TET10_EDGES, start=4):
        d = np.linalg.norm(X10[:, k] - 0.5 * (X10[:, a] + X10[:, b]), axis=1)
        dev = np.maximum(dev, d)
    return dev > tol, dev


def tet10_basis_grad(r, s, t):
    """
    Evaluate the 10 quadratic Lagrange shape functions and their reference
    gradients on the reference tetrahedron (-1,-1,-1)..(-1,-1,1).

    Returns
    -------
    phi  : (M, 10)
    dphi : (M, 10, 3)  derivatives w.r.t. (r, s, t)
    """
    r = np.asarray(r, dtype=float)
    s = np.asarray(s, dtype=float)
    t = np.asarray(t, dtype=float)
    l0 = -0.5 * (1.0 + r + s + t)
    l1 =  0.5 * (1.0 + r)
    l2 =  0.5 * (1.0 + s)
    l3 =  0.5 * (1.0 + t)
    L = np.stack([l0, l1, l2, l3], axis=1)              # (M, 4)
    dl = np.array([
        [-0.5, -0.5, -0.5],
        [ 0.5,  0.0,  0.0],
        [ 0.0,  0.5,  0.0],
        [ 0.0,  0.0,  0.5],
    ])
    M = len(r)
    phi = np.empty((M, 10), dtype=float)
    dphi = np.empty((M, 10, 3), dtype=float)
    for i in range(4):
        phi[:, i] = L[:, i] * (2.0 * L[:, i] - 1.0)
        dphi[:, i, :] = (4.0 * L[:, i] - 1.0)[:, None] * dl[i][None, :]
    for k, (a, b) in enumerate(TET10_EDGES, start=4):
        phi[:, k] = 4.0 * L[:, a] * L[:, b]
        dphi[:, k, :] = 4.0 * (L[:, b][:, None] * dl[a][None, :]
                               + L[:, a][:, None] * dl[b][None, :])
    return phi, dphi


def build_nodes_tet10(VX, EToV10, ref, chunk=50000):
    """
    Evaluate high-order nodal coordinates (x, y, z) of shape (K, Np) using the
    exact quadratic Tet10 isoparametric mapping (reduces identically to affine
    for straight-sided Tet10 elements).
    """
    phi_n, _ = tet10_basis_grad(ref['r'], ref['s'], ref['t'])   # (Np, 10)
    K = len(EToV10)
    Np = ref['Np']
    x = np.empty((K, Np), dtype=float)
    y = np.empty((K, Np), dtype=float)
    z = np.empty((K, Np), dtype=float)
    for start in range(0, K, chunk):
        sl = slice(start, min(start + chunk, K))
        X10 = VX[EToV10[sl]]                                    # (B, 10, 3)
        Xn = np.einsum('ni,kij->knj', phi_n, X10)
        x[sl] = Xn[:, :, 0]
        y[sl] = Xn[:, :, 1]
        z[sl] = Xn[:, :, 2]
    return x, y, z


def build_curved_operators(VX, EToV10, curved_idx, ref, quad_order=None, chunk=2000):
    """
    Assemble exact quadrature-based volume differentiation (Dx, Dy, Dz) and
    factored face-quadrature surface lift (Minv, Lq_all, P_face, nx_q, ny_q,
    nz_q, wsJ_q) for the subset of curved elements `curved_idx`.

    Factoring LIFT_q = Minv @ Lq_all^T keeps the shared (4*Nqf, Np) face
    quadrature basis separate from per-element (K_c, Np, Np) inverse mass
    matrices Minv — mathematically identical while cutting GPU memory traffic
    and storage by ~5x at p=3.

    Returns a dictionary of NumPy float64 arrays ready for FastDGTDWorkspace.
    """
    curved_idx = np.asarray(curved_idx, dtype=np.int64)
    K_c = len(curved_idx)
    N = int(ref['N'])
    Np = int(ref['Np'])
    Nfp = int(ref['Nfp'])
    Vinv = ref['Vinv']
    Q = int(quad_order) if quad_order is not None else (N + 2)

    # Volume quadrature & basis tables
    rq, sq, tq, wq = tet_quadrature(Q)
    _, dphi_q = tet10_basis_grad(rq, sq, tq)                    # (Nq, 10, 3)
    Lq = vandermonde3d(N, rq, sq, tq) @ Vinv                    # (Nq, Np)
    Vr, Vs, Vt = grad_vandermonde3d(N, rq, sq, tq)
    Lrq, Lsq, Ltq = Vr @ Vinv, Vs @ Vinv, Vt @ Vinv

    # Face quadrature & interpolation tables (shared across all curved elements)
    uq, vq, wf2 = tri_quadrature(Q)
    Nqf = len(uq)
    P_face = np.zeros((4 * Nqf, 4 * Nfp), dtype=float)
    Lq_all = np.zeros((4 * Nqf, Np), dtype=float)
    dphi_f = []
    wf_list = []
    for f in range(4):
        P0, P1, P2 = _FACE_VERTS[f]
        e1, e2 = P1 - P0, P2 - P0
        area = 0.5 * np.linalg.norm(np.cross(e1, e2))
        wf = wf2 * (area / 2.0)
        rf = P0[None, :] + 0.5 * (1.0 + uq)[:, None] * e1[None, :] + 0.5 * (1.0 + vq)[:, None] * e2[None, :]
        _, dpf = tet10_basis_grad(rf[:, 0], rf[:, 1], rf[:, 2])
        Lf = vandermonde3d(N, rf[:, 0], rf[:, 1], rf[:, 2]) @ Vinv
        idx = ref['fmask'][f]
        P_face[f * Nqf:(f + 1) * Nqf, f * Nfp:(f + 1) * Nfp] = Lf[:, idx]
        Lq_all[f * Nqf:(f + 1) * Nqf, :] = Lf
        dphi_f.append(dpf)
        wf_list.append(wf)

    Dx = np.empty((K_c, Np, Np), dtype=float)
    Dy = np.empty((K_c, Np, Np), dtype=float)
    Dz = np.empty((K_c, Np, Np), dtype=float)
    Minv_all = np.empty((K_c, Np, Np), dtype=float)
    nx_q = np.empty((K_c, 4 * Nqf), dtype=float)
    ny_q = np.empty((K_c, 4 * Nqf), dtype=float)
    nz_q = np.empty((K_c, 4 * Nqf), dtype=float)
    wsJ_q = np.empty((K_c, 4 * Nqf), dtype=float)
    vol_curved = np.empty(K_c, dtype=float)
    J_min = np.inf

    Lq_T = np.ascontiguousarray(Lq.T)                             # (Np, Nq)

    for start in range(0, K_c, chunk):
        sl = slice(start, min(start + chunk, K_c))
        X10 = VX[EToV10[curved_idx[sl]]]                        # (B, 10, 3)

        # Volume Jacobian & cofactors: F[b, q, xyz, rst]
        F = np.einsum('qia,kij->kqja', dphi_q, X10, optimize=True)
        J = np.linalg.det(F)                                    # (B, Nq)
        jmin_sub = float(J.min())
        if jmin_sub <= 0.0:
            raise ValueError(
                f"curved Tet10 has non-positive quadrature Jacobian (min J = {jmin_sub:.3e}); "
                "re-run Gmsh HighOrder optimization or refine the surface mesh"
            )
        J_min = min(J_min, jmin_sub)
        C = J[:, :, None, None] * np.linalg.inv(F).swapaxes(-1, -2)

        wJ = wq[None, :] * J                                    # (B, Nq)
        Mk = np.matmul(Lq_T[None, :, :] * wJ[:, None, :], Lq)   # BLAS GEMM: (B, Np, Np)
        vol_curved[sl] = np.sum(Mk, axis=(1, 2))
        Minv = np.linalg.inv(Mk)

        for axis, out_D in enumerate((Dx, Dy, Dz)):
            c0 = wq[None, :] * C[:, :, axis, 0]
            c1 = wq[None, :] * C[:, :, axis, 1]
            c2 = wq[None, :] * C[:, :, axis, 2]
            S = (np.matmul(Lq_T[None, :, :] * c0[:, None, :], Lrq)
                 + np.matmul(Lq_T[None, :, :] * c1[:, None, :], Lsq)
                 + np.matmul(Lq_T[None, :, :] * c2[:, None, :], Ltq))
            out_D[sl] = np.matmul(Minv, S)

        # Store per-element inverse mass matrix M_k^{-1} (factored lift: M_k^{-1} @ (L_face^T @ fq))
        Minv_all[sl] = Minv

        # Face-quadrature normals and weighted surface Jacobians
        for f in range(4):
            Ff = np.einsum('qia,kij->kqja', dphi_f[f], X10, optimize=True)
            Jf = np.linalg.det(Ff)
            Cf = Jf[:, :, None, None] * np.linalg.inv(Ff).swapaxes(-1, -2)
            nun = np.einsum('kqja,a->kqj', Cf, _FACE_NORMALS[f], optimize=True)
            sJf = np.linalg.norm(nun, axis=2)
            nf = nun / sJf[:, :, None]
            fsl = slice(f * Nqf, (f + 1) * Nqf)
            nx_q[sl, fsl] = nf[:, :, 0]
            ny_q[sl, fsl] = nf[:, :, 1]
            nz_q[sl, fsl] = nf[:, :, 2]
            wsJ_q[sl, fsl] = 0.5 * wf_list[f][None, :] * sJf

    return dict(
        curved_idx=curved_idx,
        Dx=Dx, Dy=Dy, Dz=Dz,
        Minv=Minv_all,
        Lq_all=np.ascontiguousarray(Lq_all),
        P_face=P_face,
        nx_q=nx_q, ny_q=ny_q, nz_q=nz_q, wsJ_q=wsJ_q,
        Nqf=Nqf,
        vol_curved=vol_curved,
        J_min=float(J_min),
    )

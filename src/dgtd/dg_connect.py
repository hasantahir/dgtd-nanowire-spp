"""
dg_connect.py — Stage 2: face-node connectivity (vmapM, vmapP).
For each face node of each element, find the coincident node in the neighboring
element by coordinate matching. Boundary nodes map to themselves (vmapP=vmapM).
Validated by coordinate-gap check in tests/test_operators.py.
"""
import numpy as np


def build_face_connectivity(EToV, x, y, z, fmask, Nfp, tol=1e-6, chunk=50000):
    """
    EToV: (K,4) vertex indices per element (mesh connectivity, 0-indexed).
    x,y,z: (K,Np) physical node coords.
    Returns vmapM, vmapP (flattened global indices into the (K*Np) node list),
    and EToE/EToF element/face adjacency.
    """
    K = EToV.shape[0]
    Np = x.shape[1]

    # --- element-to-element via shared faces (vertex triples) ---
    # tet faces by local vertex (matching reference face ordering used elsewhere)
    # f0 t=-1: verts (0,1,2); f1 s=-1: (0,1,3); f2: (1,2,3); f3 r=-1: (0,2,3)
    face_vtx = np.array([[0,1,2],[0,1,3],[1,2,3],[0,2,3]])
    # build (4K, 3) sorted vertex triples
    triples = np.sort(EToV[:, face_vtx], axis=2).reshape(K*4, 3)
    elem_of = np.repeat(np.arange(K), 4)
    face_of = np.tile(np.arange(4), K)
    order = np.lexsort((triples[:,2],triples[:,1],triples[:,0]))
    ts = triples[order]
    EToE = np.repeat(np.arange(K),4).reshape(K,4).astype(int)
    EToF = np.tile(np.arange(4),K).reshape(K,4).astype(int)
    same = np.all(ts[1:]==ts[:-1], axis=1)
    pr = np.where(same)[0]
    a0,a1 = order[pr], order[pr+1]
    e0,f0 = elem_of[a0],face_of[a0]; e1,f1 = elem_of[a1],face_of[a1]
    EToE[e0,f0]=e1; EToF[e0,f0]=f1
    EToE[e1,f1]=e0; EToF[e1,f1]=f0

    # --- vectorised node-level matching ---
    Nfaces = 4
    fmask_arr = np.asarray(fmask, dtype=np.int64)          # (4, Nfp)
    vmapM = (np.arange(K, dtype=np.int64)[:, None, None] * Np
             + fmask_arr[None, :, :])                      # (K, 4, Nfp)
    vmapP = vmapM.copy()

    int_mask = ~((EToE == np.arange(K)[:, None])
                 & (EToF == np.arange(Nfaces)[None, :]))
    ek, ef = np.where(int_mask)
    ekn = EToE[ek, ef]
    efn = EToF[ek, ef]

    max_d2 = 0.0
    n_int = len(ek)
    for start in range(0, n_int, chunk):
        sl = slice(start, min(start + chunk, n_int))
        k_ = ek[sl]; f_ = ef[sl]; kn_ = ekn[sl]; fn_ = efn[sl]
        idM = fmask_arr[f_]                                # (M, Nfp)
        idP = fmask_arr[fn_]                               # (M, Nfp)
        xM = x[k_[:, None], idM]; yM = y[k_[:, None], idM]; zM = z[k_[:, None], idM]
        xP = x[kn_[:, None], idP]; yP = y[kn_[:, None], idP]; zP = z[kn_[:, None], idP]
        d2 = ((xM[:, :, None] - xP[:, None, :])**2
              + (yM[:, :, None] - yP[:, None, :])**2
              + (zM[:, :, None] - zP[:, None, :])**2)      # (M, Nfp, Nfp)
        j = np.argmin(d2, axis=2)                          # (M, Nfp)
        min_d2 = np.take_along_axis(d2, j[:, :, None], axis=2)[..., 0]
        if min_d2.size:
            max_d2 = max(max_d2, float(min_d2.max()))
        matched_idP = np.take_along_axis(idP, j, axis=1)
        vmapP[k_, f_, :] = kn_[:, None] * Np + matched_idP

    coord_scale = max(1.0, float(np.max(np.abs(x))),
                      float(np.max(np.abs(y))), float(np.max(np.abs(z))))
    if np.sqrt(max_d2) > tol * coord_scale:
        raise ValueError(
            f"face-node connectivity mismatch: max node gap = {np.sqrt(max_d2):.3e} "
            f"(tol * scale = {tol * coord_scale:.3e})"
        )

    return vmapM.reshape(K, Nfaces*Nfp), vmapP.reshape(K, Nfaces*Nfp), EToE, EToF

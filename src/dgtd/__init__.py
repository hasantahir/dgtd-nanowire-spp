"""
dgtd — high-order nodal discontinuous Galerkin time-domain Maxwell solver
with Drude dispersive media, for electron-beam (EELS) excitation of surface
plasmon polaritons on metallic nanowires.
"""
__version__ = "0.4.0"

from .dg_nodal3d import build_reference_full, warp_blend_nodes3d
from .dg_geom import geometric_factors, normals_surface, orient_tets
from .dg_connect import build_face_connectivity
from .curved import build_curved_operators, detect_curved_tets, orient_tet10
from .batched import BatchedDGTDWorkspace
from .lts import LTSDGTDWorkspace, assign_lts_tiers, reorder_elements_lts
from .harmonic import matrix_pencil_poles, short_time_eels_mp

__all__ = [
    "build_reference_full",
    "warp_blend_nodes3d",
    "geometric_factors",
    "normals_surface",
    "orient_tets",
    "build_face_connectivity",
    "build_curved_operators",
    "detect_curved_tets",
    "orient_tet10",
    "BatchedDGTDWorkspace",
    "LTSDGTDWorkspace",
    "assign_lts_tiers",
    "reorder_elements_lts",
    "matrix_pencil_poles",
    "short_time_eels_mp",
]

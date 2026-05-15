"""Utilities to build acceleration-grid data structures."""

import math
from typing import Tuple, List, Optional

# Internal utilities

def cartesian_centroids(xmax, ymax, nx, ny=None, x0=0.0, y0=0.0):
    """
    Return Cartesian coarse-mesh centroid tuples.

    Centroids are ordered left-to-right, bottom-to-top.
    """
    xmax = float(xmax)
    ymax = float(ymax)
    x0 = float(x0)
    y0 = float(y0)
    nx = int(nx)
    ny = nx if ny is None else int(ny)

    if xmax <= 0.0:
        raise ValueError(f"xmax must be positive, got {xmax}")
    if ymax <= 0.0:
        raise ValueError(f"ymax must be positive, got {ymax}")
    if nx <= 0:
        raise ValueError(f"nx must be positive, got {nx}")
    if ny <= 0:
        raise ValueError(f"ny must be positive, got {ny}")

    dx = xmax / nx
    dy = ymax / ny

    return [
        (x0 + (ix + 0.5) * dx, y0 + (iy + 0.5) * dy)
        for iy in range(ny)
        for ix in range(nx)
    ]

def build_cartesian_cmfd_grid_cfg(xmax, ymax, nx, ny=None, *, key="CMFD"):
    """
    Build a Cartesian CMFD grid cfg.

    The output cells are ordered left-to-right, bottom-to-top.  Each vertex
    group is ordered counter-clockwise from bottom-left.
    """
    # Input preparation
    xmax = float(xmax)
    ymax = float(ymax)
    nx = int(nx)
    ny = nx if ny is None else int(ny)

    if xmax <= 0.0:
        raise ValueError(f"xmax must be positive, got {xmax}")
    if ymax <= 0.0:
        raise ValueError(f"ymax must be positive, got {ymax}")
    if nx <= 0:
        raise ValueError(f"nx must be positive, got {nx}")
    if ny <= 0:
        raise ValueError(f"ny must be positive, got {ny}")

    dx = xmax / nx
    dy = ymax / ny
    centroids = cartesian_centroids(xmax, ymax, nx, ny)
    vertices = []

    for iy in range(ny):
        y0 = iy * dy
        y1 = (iy + 1) * dy
        for ix in range(nx):
            x0 = ix * dx
            x1 = (ix + 1) * dx
            vertices.append(
                [
                    (x0, y0),
                    (x1, y0),
                    (x1, y1),
                    (x0, y1),
                ]
            )

    return {key: {"centroids": centroids, "vertices": vertices}}

def build_centered_nested_grid_cfg(xmax, ymax, inner_x, inner_y=None, *, key="HGCMFD"):
    """
    Build a two-mesh Cartesian grid with one inner rectangle centered in the box.

    Mesh 1 is the whole problem. Mesh 2 is centered inside Mesh 1.  Vertices are
    ordered counter-clockwise from bottom-left.
    """
    xmax = float(xmax)
    ymax = float(ymax)
    inner_x = float(inner_x)
    inner_y = inner_x if inner_y is None else float(inner_y)

    if xmax <= 0.0:
        raise ValueError(f"xmax must be positive, got {xmax}")
    if ymax <= 0.0:
        raise ValueError(f"ymax must be positive, got {ymax}")
    if inner_x <= 0.0:
        raise ValueError(f"inner_x must be positive, got {inner_x}")
    if inner_y <= 0.0:
        raise ValueError(f"inner_y must be positive, got {inner_y}")
    if inner_x > xmax:
        raise ValueError(f"inner_x must be <= xmax, got inner_x={inner_x}, xmax={xmax}")
    if inner_y > ymax:
        raise ValueError(f"inner_y must be <= ymax, got inner_y={inner_y}, ymax={ymax}")

    cx = 0.5 * xmax
    cy = 0.5 * ymax
    inner_x0 = cx - 0.5 * inner_x
    inner_x1 = cx + 0.5 * inner_x
    inner_y0 = cy - 0.5 * inner_y
    inner_y1 = cy + 0.5 * inner_y

    return {
        key: {
            "centroids": [(cx, cy), (cx, cy)],
            "vertices": [
                _rect_vertices(0.0, 0.0, xmax, ymax),
                _rect_vertices(inner_x0, inner_y0, inner_x1, inner_y1),
            ],
        }
    }

def build_problem_hgcmfd_grid_cfg(problem_type, xmax, ymax, nx=None, ny=None, *, key="HGCMFD"):
    """
    Build HGCMFD centroids and vertices for the selected problem type.

    Square, Rhomboid, and Octagon use a regular 3x3 inner grid by default.
    Subchannel and Toy_FixedSource use one centered inner mesh by default.
    The outer problem box is always the first mesh.
    """
    problem_type = _normalize_problem_type(problem_type)
    xmax = float(xmax)
    ymax = float(ymax)

    if problem_type in HG_VERTEX_BUILDERS:
        nx = 3 if nx is None else int(nx)
        ny = nx if ny is None else int(ny)
        inner_centroids = _hg_regular_centroids(xmax, ymax, nx, ny)
        vertices = HG_VERTEX_BUILDERS[problem_type](xmax, ymax, inner_centroids)
    elif problem_type in (4, 5):
        inner_centroids = [(0.5 * xmax, 0.5 * ymax)]
        vertices = [
            _rect_vertices(0.0, 0.0, xmax, ymax),
            _centered_rect_vertices(xmax, ymax, xmax / 5.0, ymax / 5.0),
        ]
    else:
        raise ValueError(f"Unsupported problem_type: {problem_type}")

    centroids = [(0.5 * xmax, 0.5 * ymax)] + inner_centroids
    return {key: {"centroids": centroids, "vertices": vertices}}

def _rect_vertices(x0, y0, x1, y1):
    return [
        (x0, y0),
        (x1, y0),
        (x1, y1),
        (x0, y1),
    ]

def _centered_rect_vertices(xmax, ymax, width, height):
    cx = 0.5 * float(xmax)
    cy = 0.5 * float(ymax)
    half_width = 0.5 * float(width)
    half_height = 0.5 * float(height)
    return _rect_vertices(
        cx - half_width,
        cy - half_height,
        cx + half_width,
        cy + half_height,
    )

def _inner_size_from_fourier_p(cfg):
    p = int(cfg["fourier"]["p"])
    nx_lo = int(cfg["mesh_lo"]["nx_lo"])
    ny_lo = int(cfg["mesh_lo"].get("ny_lo", nx_lo))

    if p < 1:
        raise ValueError(f"p must be positive, got {p}")
    if p > nx_lo:
        raise ValueError(f"p must be <= mesh_lo.nx_lo, got p={p}, nx_lo={nx_lo}")
    if p > ny_lo:
        raise ValueError(f"p must be <= mesh_lo.ny_lo, got p={p}, ny_lo={ny_lo}")

    return float(cfg["case"]["xmax"]) * p / nx_lo, float(cfg["case"]["ymax"]) * p / ny_lo

def dist2(p: Tuple[float, float]) -> float:
    return p[0]**2 + p[1]**2

def Coordinates_computer(
    xCyC: Tuple[float, float],
    no_faces: int,
    innr: Optional[float] = None,
    outr: Optional[float] = None,
    rotation: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """
    Return vertices of a regular n-gon centered at xCyC.
    Ordering starts from the vertex closest to the origin (0,0), then CCW.

    Provide either `outr` (circumradius) or `innr` (inradius).
    """
    cx, cy = xCyC

    if no_faces < 3:
        raise ValueError("no_faces must be >= 3")

    if innr is None and outr is None:
        raise ValueError("Provide either innr (inradius) or outr (outer/circumradius).")

    if outr is not None and innr is not None:
        expected_outr = innr / math.cos(math.pi / no_faces)
        
        if abs(outr - expected_outr) > 1e-9:
            raise ValueError("innr and outr are inconsistent for the given no_faces.")

    # Use circumradius R
    if outr is not None:
        R = outr
    else:
        R = innr / math.cos(math.pi / no_faces)  # convert inradius -> circumradius

    if R <= 0:
        raise ValueError("Radius must be positive.")

    theta0 = 0.0 if rotation is None else float(rotation)

    # Generate CCW vertices (starting at theta0)
    verts = []
    for k in range(no_faces):
        ang = theta0 + 2 * math.pi * k / no_faces
        x = cx + R * math.cos(ang)
        y = cy + R * math.sin(ang)
        verts.append((x, y))

    # Start from the vertex closest to the origin; tie-break by smaller atan2
    min_idx = min(
        range(no_faces),
        key=lambda i: (dist2(verts[i]), math.atan2(verts[i][1], verts[i][0]))
    )

    # Rotate list so the closest vertex comes first
    ordered = verts[min_idx:] + verts[:min_idx]
    return ordered

def regular_grid_octagon(xmax, ymax, centroids, no_poly=None, no_faces=8, x0=0.0, y0=0.0, inradius=None):
    
    tilt = math.pi/8
    inradius = _default_hg_inradius(xmax, ymax, 35.0) if inradius is None else float(inradius)
    
    # Box
    coordinates = [
        [
            (x0, y0),
            (x0 + xmax, y0),
            (x0 + xmax, y0 + ymax),
            (x0, y0 + ymax),
        ]
    ]

    for centroid in _selected_centroids(centroids, no_poly):
        coordinates.append(
            Coordinates_computer(xCyC=centroid, no_faces=no_faces, innr=inradius, rotation=tilt)
        )

    return coordinates
    
def regular_grid_rhomboid(xmax, ymax, centroids, no_poly=None, no_faces=4, x0=0.0, y0=0.0, inradius=None):
    
    tilt = 0
    inradius = _default_hg_inradius(xmax, ymax, 28.28) if inradius is None else float(inradius)
    
    # Box
    coordinates = [[(x0, y0), (x0 + xmax, y0), (x0 + xmax, y0 + ymax), (x0, y0 + ymax)]]

    for centroid in _selected_centroids(centroids, no_poly):
        coordinates.append(
            Coordinates_computer(xCyC=centroid, no_faces=no_faces, innr=inradius, rotation=tilt)
        )

    return coordinates

def regular_grid_square(xmax, ymax, centroids, no_poly=None, no_faces=4, x0=0.0, y0=0.0, inradius=None):
    
    tilt = math.pi/4.0
    inradius = _default_hg_inradius(xmax, ymax, 20.0) if inradius is None else float(inradius)
    
    # Box
    coordinates = [[(x0, y0), (x0 + xmax, y0), (x0 + xmax, y0 + ymax), (x0, y0 + ymax)]]

    for centroid in _selected_centroids(centroids, no_poly):
        coordinates.append(
            Coordinates_computer(xCyC=centroid, no_faces=no_faces, innr=inradius, rotation=tilt)
        )

    return coordinates

def regular_grid_centroids(problem_type, xmax, ymax, nx, ny, no_poly=None, x0=0.0, y0=0.0):
    centroids = cartesian_centroids(xmax, ymax, nx, ny, x0, y0)

    if no_poly is None:
        return centroids
    return centroids[:int(no_poly)]

def _selected_centroids(centroids, no_poly):
    if no_poly is None:
        return list(centroids)

    no_poly = int(no_poly)
    if no_poly < 0:
        raise ValueError(f"no_poly must be non-negative, got {no_poly}")
    if no_poly > len(centroids):
        raise ValueError(f"no_poly={no_poly} exceeds available centroids={len(centroids)}")

    return list(centroids[:no_poly])

def _hg_regular_centroids(xmax, ymax, nx, ny):
    x_margin = float(xmax) / 50.0
    y_margin = float(ymax) / 50.0
    return cartesian_centroids(
        float(xmax) - 2.0 * x_margin,
        float(ymax) - 2.0 * y_margin,
        nx,
        ny,
        x_margin,
        y_margin,
    )

def _default_hg_inradius(xmax, ymax, legacy_radius):
    scale = min(float(xmax), float(ymax)) / 250.0
    return float(legacy_radius) * scale

def _normalize_problem_type(problem_type):
    if isinstance(problem_type, str):
        problem_type = problem_type.strip()
        names = {
            "Square": 1,
            "Rhomboid": 2,
            "Octagon": 3,
            "Subchannel": 4,
            "Toy_FixedSource": 5,
        }
        if problem_type in names:
            return names[problem_type]
    return int(problem_type)


HG_VERTEX_BUILDERS = {
    1: regular_grid_square,
    2: regular_grid_rhomboid,
    3: regular_grid_octagon,
}

PROBLEM_TYPES = {
    1: regular_grid_square,
    2: regular_grid_rhomboid,
    3: regular_grid_octagon,
    4: regular_grid_square,
    5: None,
}



# Main to call

def build_cmfd_grid_cfg(cfg):
    """Build cfg['CMFD'] from the launcher cfg values."""
    cmfd_cfg = build_cartesian_cmfd_grid_cfg(
        cfg["case"]["xmax"],
        cfg["case"].get("ymax", cfg["case"]["xmax"]),
        cfg["mesh_gl"]["nx_gl"],
        cfg["mesh_gl"].get("ny_gl"),
    )
    cfg["CMFD"] = cmfd_cfg["CMFD"]

    return cfg

def build_hgcmfd_grid_cfg(cfg):
    """Build cfg['HGCMFD'] from the launcher cfg values."""
    hgcmfd_cfg = build_problem_hgcmfd_grid_cfg(
        cfg["case"]["problem_type"],
        cfg["case"]["xmax"],
        cfg["case"].get("ymax", cfg["case"]["xmax"]),
    )
    cfg["HGCMFD"] = hgcmfd_cfg["HGCMFD"]
    return cfg

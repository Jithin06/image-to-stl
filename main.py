import io
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion, gaussian_filter, zoom
from stl import mesh as stl_mesh
import torch
from transformers import pipeline as hf_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Image → STL")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
    expose_headers=["X-Mesh-Width", "X-Mesh-Depth", "X-Mesh-Height", "X-Mesh-Triangles",
                    "X-Shape-Detected"],
)

_depth_pipeline = None
_sam_pipeline   = None
DIST_DIR = Path(__file__).parent / "client" / "dist"


def _device() -> int | str:
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return -1


# ── model loaders (lazy, singleton) ──────────────────────────────────────────

def _get_depth_pipeline():
    global _depth_pipeline
    if _depth_pipeline is None:
        logger.info("Loading Depth-Anything-V2-Small (~100 MB on first run)…")
        _depth_pipeline = hf_pipeline(
            "depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
            device=_device(),
        )
        logger.info("Depth model ready.")
    return _depth_pipeline


def _get_sam_pipeline():
    global _sam_pipeline
    if _sam_pipeline is None:
        logger.info("Loading SAM ViT-Base (~375 MB on first run)…")
        _sam_pipeline = hf_pipeline(
            "mask-generation",
            model="facebook/sam-vit-base",
            device=_device(),
        )
        logger.info("SAM ready.")
    return _sam_pipeline


# ── SAM mask extraction ───────────────────────────────────────────────────────

def _get_main_masks(pil_image: Image.Image) -> list[np.ndarray]:
    sam = _get_sam_pipeline()
    raw_result = sam(pil_image, points_per_batch=32)

    if isinstance(raw_result, list):
        raw_result = raw_result[0] if raw_result else {}

    raw_masks = raw_result.get("masks", [])
    img_arr   = np.array(pil_image.convert("RGB"), dtype=np.float32)
    img_area  = pil_image.width * pil_image.height
    scored: list[tuple[float, np.ndarray]] = []

    for m in raw_masks:
        if isinstance(m, Image.Image):
            arr = np.array(m.convert("L")) > 127
        else:
            arr = np.asarray(m, dtype=bool)

        area = int(arr.sum())
        if not (0.05 * img_area < area < 0.90 * img_area):
            continue

        # Score by colour variance inside the mask: flat/uniform regions
        # (e.g. a white background) score very low; the actual subject scores
        # high because it has varied colours/textures.
        pixels = img_arr[arr]                       # shape (N, 3)
        colour_var = float(pixels.std(axis=0).mean())
        scored.append((colour_var, arr))

    # Return top-3 by colour variance (most interesting / least background-like)
    scored.sort(key=lambda x: x[0], reverse=True)
    return [arr for _, arr in scored[:3]]


# ── shape classification ──────────────────────────────────────────────────────

def _classify_shape(mask: np.ndarray, depth: np.ndarray) -> str:
    ys, xs = np.where(mask)
    if len(xs) < 200:
        return "unknown"

    area      = int(mask.sum())
    eroded    = binary_erosion(mask)
    perimeter = int((mask & ~eroded).sum())
    circ      = 4.0 * np.pi * area / (perimeter ** 2 + 1e-6)

    cx   = float(xs.mean());  cy = float(ys.mean())
    rx   = float((xs.max() - xs.min()) / 2 + 1e-6)
    ry   = float((ys.max() - ys.min()) / 2 + 1e-6)
    asp  = min(rx, ry) / max(rx, ry)

    d_vals = depth[ys, xs].astype(np.float32)
    d_rng  = float(d_vals.max() - d_vals.min())
    if d_rng < 1e-4:
        return "unknown"
    dv = (d_vals - d_vals.min()) / d_rng

    # Flat surfaces (cubes, boxes, walls) have nearly uniform depth — their
    # normalised std is very small.  Reject them before attempting curved-shape
    # correlation so a square face is never mistaken for a sphere.
    d_std = float(dv.std())
    if d_std < 0.15:
        logger.info(f"flat surface detected (d_std={d_std:.3f}), returning unknown")
        return "unknown"

    # Fit a linear plane to the normalised depth.
    # Boxes/cubes photographed at an angle produce a linear depth ramp that
    # correlates well with curved models. If R² of the plane fit is high the
    # object is boxy/flat — classify it as "box" so we can emit a proper cuboid.
    xn = (xs - cx) / (rx + 1e-6)
    yn = (ys - cy) / (ry + 1e-6)
    A_plane = np.c_[xn, yn, np.ones(len(xn))]
    coef, _, _, _ = np.linalg.lstsq(A_plane, dv, rcond=None)
    plane_fit = A_plane @ coef
    ss_plane  = float(np.sum((dv - plane_fit) ** 2))
    ss_total  = float(np.sum((dv - dv.mean()) ** 2))
    plane_r2  = 1.0 - ss_plane / (ss_total + 1e-6)

    if plane_r2 > 0.80:
        logger.info(f"box (plane_r2={plane_r2:.2f} circ={circ:.2f} asp={asp:.2f})")
        return "box"

    if circ > 0.75 and asp > 0.80:
        r  = (rx + ry) / 2
        dx = (xs - cx) / r;  dy = (ys - cy) / r
        sp = np.sqrt(np.clip(1.0 - dx**2 - dy**2, 0.0, 1.0))
        sp = (sp - sp.min()) / (sp.max() - sp.min() + 1e-6)
        corr     = float(np.corrcoef(dv, sp)[0, 1])
        ss_sphere = float(np.sum((dv - sp) ** 2))
        # Sphere must fit meaningfully better than a linear plane (≥30% lower SS).
        # A cube's diagonal depth ramp looks curved but a plane fits it equally well.
        if corr > 0.55 and ss_sphere < ss_plane * 0.70:
            logger.info(f"sphere  (circ={circ:.2f} asp={asp:.2f} corr={corr:.2f} "
                        f"ss_sphere={ss_sphere:.1f} ss_plane={ss_plane:.1f})")
            return "sphere"

    if circ > 0.45 and asp < 0.55:
        dx = (xs - cx) / rx
        cp = np.sqrt(np.clip(1.0 - dx**2, 0.0, 1.0))
        cp = (cp - cp.min()) / (cp.max() - cp.min() + 1e-6)
        corr    = float(np.corrcoef(dv, cp)[0, 1])
        ss_cyl  = float(np.sum((dv - cp) ** 2))
        if corr > 0.55 and ss_cyl < ss_plane * 0.70:
            logger.info(f"cylinder (circ={circ:.2f} asp={asp:.2f} corr={corr:.2f} "
                        f"ss_cyl={ss_cyl:.1f} ss_plane={ss_plane:.1f})")
            return "cylinder"

    return "unknown"


def _detect_shape(
    depth: np.ndarray, pil_image: Image.Image
) -> tuple[str, np.ndarray | None]:
    """Run SAM + classify; returns (shape, mask_or_None)."""
    try:
        masks = _get_main_masks(pil_image)
    except Exception as exc:
        logger.warning(f"SAM failed ({exc}), falling back to heightmap.")
        return "unknown", None

    if not masks:
        return "unknown", None

    h_d, w_d = depth.shape
    best_candidate: np.ndarray | None = None   # largest mask even if shape unknown

    for mask in masks:
        if mask.shape != (h_d, w_d):
            mp = Image.fromarray(mask.astype(np.uint8) * 255)
            mp = mp.resize((w_d, h_d), Image.NEAREST)
            mask = np.array(mp) > 127

        # Keep the first (largest area-filtered) mask as the fallback for
        # organic/unknown shapes so the heightmap builder can still mask out
        # the background even when no parametric shape is detected.
        if best_candidate is None:
            best_candidate = mask

        shape = _classify_shape(mask, depth)
        if shape != "unknown":
            return shape, mask

    return "unknown", best_candidate


# ── parametric mesh builders ──────────────────────────────────────────────────

def _build_sphere_mesh(max_height: float) -> tuple[stl_mesh.Mesh, dict]:
    """UV sphere with diameter = max_height, south pole at z=0."""
    radius = max_height / 2.0
    N, M = 64, 64

    def v(theta: float, phi: float) -> np.ndarray:
        return np.array([
            radius * np.sin(theta) * np.cos(phi),
            radius * np.sin(theta) * np.sin(phi),
            radius * np.cos(theta) + radius,   # shift: south pole (cos π = -1) → z=0
        ], dtype=np.float64)

    tris: list[np.ndarray] = []

    for i in range(N):
        theta1 = np.pi * i / N
        theta2 = np.pi * (i + 1) / N
        for j in range(M):
            phi1 = 2.0 * np.pi * j / M
            phi2 = 2.0 * np.pi * (j + 1) / M

            p00 = v(theta1, phi1)
            p01 = v(theta1, phi2)
            p10 = v(theta2, phi1)
            p11 = v(theta2, phi2)

            if i == 0:
                # North cap — p00 == p01 (north pole)
                tris.append(np.array([p00, p10, p11]))
            elif i == N - 1:
                # South cap — p10 == p11 (south pole)
                tris.append(np.array([p00, p10, p01]))
            else:
                tris.append(np.array([p00, p10, p11]))
                tris.append(np.array([p00, p11, p01]))

    all_tris = np.array(tris, dtype=np.float64)
    m = stl_mesh.Mesh(np.zeros(len(all_tris), dtype=stl_mesh.Mesh.dtype))
    m.vectors = all_tris
    m.update_normals()

    diam = round(max_height, 1)
    return m, {"width": diam, "depth": diam, "height": diam, "triangles": len(all_tris)}


def _build_cylinder_mesh(mask: np.ndarray, max_height: float) -> tuple[stl_mesh.Mesh, dict]:
    """Cylinder whose diameter = max_height and height matches the mask aspect ratio."""
    ys, xs = np.where(mask)
    width_px  = float(xs.max() - xs.min()) + 1e-6
    height_px = float(ys.max() - ys.min()) + 1e-6

    radius_mm = max_height / 2.0
    cyl_h = float(np.clip(max_height * height_px / width_px, 5.0, 200.0))

    M = 64
    tris: list[np.ndarray] = []
    cb = np.array([0.0, 0.0, 0.0])
    ct = np.array([0.0, 0.0, cyl_h])

    for j in range(M):
        phi1 = 2.0 * np.pi * j / M
        phi2 = 2.0 * np.pi * (j + 1) / M

        b1 = np.array([radius_mm * np.cos(phi1), radius_mm * np.sin(phi1), 0.0])
        b2 = np.array([radius_mm * np.cos(phi2), radius_mm * np.sin(phi2), 0.0])
        t1 = np.array([radius_mm * np.cos(phi1), radius_mm * np.sin(phi1), cyl_h])
        t2 = np.array([radius_mm * np.cos(phi2), radius_mm * np.sin(phi2), cyl_h])

        # Side — outward normals
        tris.append(np.array([b1, b2, t1]))
        tris.append(np.array([b2, t2, t1]))
        # Top cap — normal +z
        tris.append(np.array([ct, t1, t2]))
        # Bottom cap — normal -z
        tris.append(np.array([cb, b2, b1]))

    all_tris = np.array(tris, dtype=np.float64)
    m = stl_mesh.Mesh(np.zeros(len(all_tris), dtype=stl_mesh.Mesh.dtype))
    m.vectors = all_tris
    m.update_normals()

    diam = round(2 * radius_mm, 1)
    return m, {"width": diam, "depth": diam, "height": round(cyl_h, 1), "triangles": len(all_tris)}


def _build_box_mesh(mask: np.ndarray, max_height: float) -> tuple[stl_mesh.Mesh, dict]:
    """Solid axis-aligned box sized from the mask bounding box.

    For roughly square masks (cubes) the Z height is set equal to the XY span
    so the result looks like a cube rather than a flat slab.
    """
    ys, xs = np.where(mask)
    w_px = float(xs.max() - xs.min()) + 1e-6
    h_px = float(ys.max() - ys.min()) + 1e-6
    asp  = min(w_px, h_px) / max(w_px, h_px)

    # Scale the longest side to 100 mm
    scale = 100.0 / max(w_px, h_px)
    w_mm  = round(w_px * scale, 1)
    h_mm  = round(h_px * scale, 1)

    # For a nearly-square mask (cube) make the height equal to the XY span
    # so it looks like a proper cube, not a pancake.
    if asp > 0.80:
        z_mm = (w_mm + h_mm) / 2.0
    else:
        z_mm = float(np.clip(max_height, 5.0, 200.0))

    x0, y0, z0 = 0.0, 0.0, 0.0
    x1, y1, z1 = w_mm, h_mm, z_mm

    # 6 faces × 2 triangles each = 12 triangles
    faces = [
        # bottom  (-z)
        [[x0,y0,z0],[x1,y1,z0],[x1,y0,z0]],
        [[x0,y0,z0],[x0,y1,z0],[x1,y1,z0]],
        # top  (+z)
        [[x0,y0,z1],[x1,y0,z1],[x1,y1,z1]],
        [[x0,y0,z1],[x1,y1,z1],[x0,y1,z1]],
        # front  (-y)
        [[x0,y0,z0],[x1,y0,z0],[x1,y0,z1]],
        [[x0,y0,z0],[x1,y0,z1],[x0,y0,z1]],
        # back  (+y)
        [[x0,y1,z0],[x1,y1,z1],[x1,y1,z0]],
        [[x0,y1,z0],[x0,y1,z1],[x1,y1,z1]],
        # left  (-x)
        [[x0,y0,z0],[x0,y0,z1],[x0,y1,z1]],
        [[x0,y0,z0],[x0,y1,z1],[x0,y1,z0]],
        # right  (+x)
        [[x1,y0,z0],[x1,y1,z1],[x1,y0,z1]],
        [[x1,y0,z0],[x1,y1,z0],[x1,y1,z1]],
    ]

    all_tris = np.array(faces, dtype=np.float64)
    m = stl_mesh.Mesh(np.zeros(len(all_tris), dtype=stl_mesh.Mesh.dtype))
    m.vectors = all_tris
    m.update_normals()

    return m, {"width": w_mm, "depth": h_mm, "height": round(z_mm, 1), "triangles": len(all_tris)}


# ── heightmap mesh builder (generic / unknown shapes) ─────────────────────────

def _build_mesh(depth: np.ndarray, max_height: float) -> tuple[stl_mesh.Mesh, dict]:
    """Watertight bas-relief mesh from a [0,1] depth map."""
    h, w = depth.shape

    MAX_RES = 250
    if max(h, w) > MAX_RES:
        s     = MAX_RES / max(h, w)
        depth = np.clip(zoom(depth, (s, s), order=3).astype(np.float32), 0.0, 1.0)
        h, w  = depth.shape

    sxy   = 100.0 / max(h, w)
    x_max = (w - 1) * sxy
    y_max = (h - 1) * sxy

    xs = np.arange(w, dtype=np.float64) * sxy
    ys = np.arange(h, dtype=np.float64) * sxy
    X, Y = np.meshgrid(xs, ys)
    Z    = depth.astype(np.float64) * max_height

    ii, jj = np.mgrid[0:h-1, 0:w-1]
    ii, jj = ii.ravel(), jj.ravel()

    A = np.c_[X[ii,   jj  ], Y[ii,   jj  ], Z[ii,   jj  ]]
    B = np.c_[X[ii,   jj+1], Y[ii,   jj+1], Z[ii,   jj+1]]
    C = np.c_[X[ii+1, jj  ], Y[ii+1, jj  ], Z[ii+1, jj  ]]
    D = np.c_[X[ii+1, jj+1], Y[ii+1, jj+1], Z[ii+1, jj+1]]

    top = np.concatenate([np.stack([A, B, C], 1), np.stack([B, D, C], 1)])

    zA = np.c_[X[ii,   jj  ], Y[ii,   jj  ], np.zeros(len(ii))]
    zB = np.c_[X[ii,   jj+1], Y[ii,   jj+1], np.zeros(len(ii))]
    zC = np.c_[X[ii+1, jj  ], Y[ii+1, jj  ], np.zeros(len(ii))]
    zD = np.c_[X[ii+1, jj+1], Y[ii+1, jj+1], np.zeros(len(ii))]
    bot = np.concatenate([np.stack([zA, zC, zB], 1), np.stack([zB, zC, zD], 1)])

    idx = np.arange(h - 1)
    y0v, y1v = ys[idx], ys[idx + 1]

    z0v, z1v = Z[idx, 0], Z[idx + 1, 0]
    xv0 = np.zeros(h - 1)
    lA = np.c_[xv0, y0v, np.zeros(h-1)]; lB = np.c_[xv0, y1v, z1v]
    lC = np.c_[xv0, y1v, np.zeros(h-1)]; lD = np.c_[xv0, y0v, z0v]
    left = np.concatenate([np.stack([lA, lB, lC], 1), np.stack([lA, lD, lB], 1)])

    z0v, z1v = Z[idx, w-1], Z[idx + 1, w-1]
    xvR = np.full(h - 1, x_max)
    rA = np.c_[xvR, y0v, np.zeros(h-1)]; rB = np.c_[xvR, y1v, np.zeros(h-1)]
    rC = np.c_[xvR, y1v, z1v];           rD = np.c_[xvR, y0v, z0v]
    right = np.concatenate([np.stack([rA, rB, rC], 1), np.stack([rA, rC, rD], 1)])

    jdx = np.arange(w - 1)
    x0v, x1v = xs[jdx], xs[jdx + 1]
    z0v, z1v = Z[0, jdx], Z[0, jdx + 1]
    yv0 = np.zeros(w - 1)
    fA = np.c_[x0v, yv0, np.zeros(w-1)]; fB = np.c_[x1v, yv0, np.zeros(w-1)]
    fC = np.c_[x1v, yv0, z1v];           fD = np.c_[x0v, yv0, z0v]
    front = np.concatenate([np.stack([fA, fB, fC], 1), np.stack([fA, fC, fD], 1)])

    z0v, z1v = Z[h-1, jdx], Z[h-1, jdx + 1]
    yvR = np.full(w - 1, y_max)
    bA = np.c_[x0v, yvR, np.zeros(w-1)]; bB = np.c_[x1v, yvR, z1v]
    bC = np.c_[x1v, yvR, np.zeros(w-1)]; bD = np.c_[x0v, yvR, z0v]
    back = np.concatenate([np.stack([bA, bB, bC], 1), np.stack([bA, bD, bB], 1)])

    all_tris = np.concatenate([top, bot, left, right, front, back], 0)
    m = stl_mesh.Mesh(np.zeros(len(all_tris), dtype=stl_mesh.Mesh.dtype))
    m.vectors = all_tris
    m.update_normals()

    return m, {
        "width":     round(x_max, 1),
        "depth":     round(y_max, 1),
        "height":    round(max_height, 1),
        "triangles": len(all_tris),
    }


# ── routes ────────────────────────────────────────────────────────────────────

@app.post("/generate-stl")
async def generate_stl(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    max_height: float = Form(20.0),
):
    if not (image.content_type or "").startswith("image/"):
        raise HTTPException(400, "Upload must be an image file.")

    max_height = float(np.clip(max_height, 5.0, 50.0))

    raw = await image.read()
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Cannot decode image.")

    # 1 ── Marigold depth estimation ──────────────────────────────────────────
    pipe   = _get_depth_pipeline()
    result = pipe(pil)
    raw_d: np.ndarray = result["predicted_depth"].squeeze().float().numpy()
    dmin, dmax = raw_d.min(), raw_d.max()
    depth_norm = (raw_d - dmin) / (dmax - dmin + 1e-8)

    # 2 ── SAM shape detection ────────────────────────────────────────────────
    shape, best_mask = _detect_shape(depth_norm, pil)

    # 3 ── Build mesh ─────────────────────────────────────────────────────────
    if shape == "sphere":
        logger.info("Building parametric sphere mesh.")
        mesh, dims = _build_sphere_mesh(max_height)

    elif shape == "cylinder" and best_mask is not None:
        logger.info("Building parametric cylinder mesh.")
        mesh, dims = _build_cylinder_mesh(best_mask, max_height)

    elif shape == "box" and best_mask is not None:
        logger.info("Building parametric box mesh.")
        mesh, dims = _build_box_mesh(best_mask, max_height)

    else:
        # Generic shape: heightmap bas-relief.
        #
        # If SAM gave us a mask, use it to zero-out the background before
        # building the heightmap.  Without this the full image rectangle is
        # extruded (background + object), which creates a flat slab with
        # bumps rather than an object-shaped relief.
        depth_work = depth_norm.copy()

        if best_mask is not None:
            # Resize mask to depth-map resolution if needed
            hd, wd = depth_work.shape
            if best_mask.shape != (hd, wd):
                mp = Image.fromarray(best_mask.astype(np.uint8) * 255)
                mp = mp.resize((wd, hd), Image.NEAREST)
                best_mask = np.array(mp) > 127

            # Zero out everything outside the object, then re-normalise so
            # the object's depth spans [0, 1].
            depth_work = depth_work * best_mask.astype(np.float32)
            obj_max = depth_work.max()
            if obj_max > 1e-6:
                depth_work = depth_work / obj_max

            # Equalize only the object pixels so background noise doesn't
            # pollute the histogram stretch.
            obj_vals  = (depth_work[best_mask] * 255).astype(np.uint8)
            hist, _   = np.histogram(obj_vals, bins=256, range=(0, 255))
            cdf       = hist.cumsum()
            cdf_min   = int(cdf[cdf > 0][0])
            n_px      = int(best_mask.sum())
            lut       = np.round(
                (cdf - cdf_min) / max(n_px - cdf_min, 1) * 255
            ).astype(np.uint8)
            eq_full              = np.zeros_like(depth_work)
            eq_full[best_mask]   = lut[(depth_work[best_mask] * 255).astype(np.uint8)] / 255.0
            depth_work = eq_full
        else:
            # No mask available — fall back to whole-image equalization
            depth_u8   = Image.fromarray((depth_work * 255).astype(np.uint8))
            depth_work = np.array(ImageOps.equalize(depth_u8), dtype=np.float32) / 255.0

        depth_smooth = gaussian_filter(depth_work, sigma=2.0)
        mesh, dims   = _build_mesh(depth_smooth, max_height)

    tmp = tempfile.NamedTemporaryFile(suffix=".stl", delete=False)
    tmp.close()
    mesh.save(tmp.name)

    stem = os.path.splitext(image.filename or "model")[0]
    background_tasks.add_task(os.unlink, tmp.name)

    return FileResponse(
        tmp.name,
        media_type="application/octet-stream",
        filename=stem + ".stl",
        headers={
            "X-Mesh-Width":     str(dims["width"]),
            "X-Mesh-Depth":     str(dims["depth"]),
            "X-Mesh-Height":    str(dims["height"]),
            "X-Mesh-Triangles": str(dims["triangles"]),
            "X-Shape-Detected": shape,
        },
    )


@app.get("/{full_path:path}")
async def serve_frontend(full_path: str):
    if not DIST_DIR.exists():
        return HTMLResponse(
            "<p>Frontend not built — run: <code>cd client && npm install && npm run build</code></p>"
        )
    target = DIST_DIR / full_path
    if target.is_file():
        return FileResponse(str(target))
    return FileResponse(str(DIST_DIR / "index.html"))

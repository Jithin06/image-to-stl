# Image → STL

Convert any photo into a **3D-printable bas-relief tile** using local AI depth estimation — no API key, no cloud, runs entirely on your machine.

## Stack

| Layer | Technology |
|---|---|
| Backend | Python · FastAPI · Uvicorn |
| Depth AI | Depth-Anything-V2-Small (Hugging Face Transformers, runs locally) |
| Mesh | numpy-stl · scipy |
| Frontend | React 18 · Vite (no UI framework, plain CSS) |

## How it works

1. Upload an image in the browser
2. **Depth-Anything-V2-Small** estimates a per-pixel depth map locally
3. The depth map is Gaussian-blurred, then normalised to `[0, 1]`
4. Each pixel becomes a mesh vertex: `z = depth × max_height`, `x/y` scaled so the longest dimension is 100 mm
5. A watertight mesh is built: top surface + bottom grid + four side walls — every boundary edge is shared by exactly two triangles (no T-junctions)
6. The STL is streamed back and auto-downloaded

## Quickstart

### Backend

```bash
# Python 3.9+
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

**First run:** the depth model (~97 MB) downloads automatically from Hugging Face and is cached for all future runs.

### Frontend — development (hot-reload)

```bash
cd client
npm install
npm run dev          # starts on http://localhost:5173
```

Vite proxies `/generate-stl` → `http://localhost:8000`, so both servers can run simultaneously without CORS issues.

### Frontend — production build

```bash
cd client
npm run build        # outputs to client/dist/
```

After building, the FastAPI server serves the compiled app at `http://localhost:8000`. No separate frontend process needed.

## Project structure

```
image-to-stl/
├── main.py              # FastAPI app + mesh generation
├── requirements.txt
├── README.md
└── client/              # React frontend
    ├── index.html
    ├── package.json
    ├── vite.config.js   # dev proxy: /generate-stl → :8000
    └── src/
        ├── main.jsx
        ├── App.jsx      # all UI components
        └── App.css
```

## Mesh correctness

The mesh is guaranteed watertight by construction:

- **Top surface** and **bottom face** both use the same `(h−1)×(w−1)` quad grid, so every wall-bottom vertex aligns with a bottom-face vertex — no T-junctions
- **Four side walls** each form a quad strip stitching the surface perimeter to the base perimeter
- Triangle winding verified analytically for each face group so `update_normals()` produces consistent outward normals

## Hardware notes

| Hardware | Typical inference (512 px image) |
|---|---|
| CUDA GPU | ~1–3 s |
| Apple Silicon (MPS) | ~3–8 s |
| CPU only | ~15–40 s |

The server auto-detects CUDA → MPS → CPU in that order.

## Mesh dimensions

- Longest XY dimension: **100 mm** (shorter axis scales proportionally)
- Max height: **5–50 mm**, default 20 mm (slider in UI)
- Mesh resolution: input downsampled to 250 px on the long edge → ~125 K triangles

## Printing tips

- Layer height: 0.2 mm · Infill: 15–20 %
- No supports needed — the base is always flat
- PLA or PETG both work well
- Scale in your slicer to change the physical size

## Example use cases

- Portrait medallions from headshots
- Landscape topography tiles from scenic photos
- Textured coasters from macro / flat-lay photography
- Decorative wall panels from architectural photos

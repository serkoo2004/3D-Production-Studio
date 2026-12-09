# 3D Production Studio

<p align="center">
  <strong>100% Local Image-to-3D Reconstruction, 3D Mold Customization &amp; Multi-Color Bambu Studio (<code>.3MF</code>) Workbench</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20--%203.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10-3.13" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Three.js-Offline%20Viewport-000000?style=flat-square&logo=threedotjs&logoColor=white" alt="Three.js" />
  <img src="https://img.shields.io/badge/VRAM-4GB%20GPU%20Safe-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="4GB VRAM Optimized" />
  <img src="https://img.shields.io/badge/Slicer-Bambu%20Studio%20%2F%20OrcaSlicer%20(.3MF)-F59E0B?style=flat-square" alt="Bambu Studio 3MF" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" />
</p>

---

**3D Production Studio** (*3D Üretim ve Geometri Stüdyosu*) is a self-contained desktop workstation built for makers and 3D printing workflows. It turns single or multi-view images—and optional text concepts—into **watertight, Z=0 build-plate aligned meshes** ready for **Bambu Studio** and **OrcaSlicer** (`.3MF`, `.STL`, `.OBJ`, `.GLB`), running completely locally even on **4 GB VRAM laptop GPUs**.

In addition to standalone 3D generation, it includes a **1:1 millimeter 3D Mold/Template Customizer** (`Manifold3D` CSG) that maps logos, stencils, photos, or 3D attachments directly onto existing `.STL` / `.3MF` parts (such as phone cases, plaques, or enclosures) while automatically protecting camera cutouts and ports.

---

## Showcase

### 1. Local 3D Engine Comparison (Watertight Hollow Cavities & Clean Topology)
Both **Hunyuan3D-2.0 Pro (1.1B)** and **TripoSG 1.5B SDF** preserve true concave cavities and sharp industrial geometry while staying under a strict 4 GB VRAM footprint (`2.27 GB` – `2.89 GB` peak):

<p align="center">
  <img src="docs/images/engine_compare_showcase.png" alt="Hunyuan3D-2.0 Pro vs TripoSG 1.5B SDF Mortar Comparison" width="92%" />
</p>

### 2. 1:1 mm 3D Mold Customization (Phone Case `.STL` + Custom Graphics)
Upload any `.STL` / `.3MF` template at **exact 1:1 mm scale**. The geometry pipeline detects the outer printable surface (e.g. `-Z` phone case backplate), maps local wall thickness and hole boundaries (`~0.22 mm/px` high-res conformal subgrid), and exports multi-part **AMS-ready `.3MF`** (`Kalip_Govde` + `Tasarim_Katmani`):

| Logo / Emblem Modes (`Inlay`, `Emboss`, `Engrave`) | Real Photo-to-Stencil (`AMS Inlay`) & `2.5D Emboss` |
| :---: | :---: |
| ![Case Emblem Modes](docs/images/case_emblem_showcase.png) | ![Case Photo Modes](docs/images/case_photo_showcase.png) |

### 3. Multi-View Conflict Guard & Clean 3D Reconstruction
When multi-view inputs contain mismatched angles or severe occlusion, a fast pre-Marching-Cubes SDF corner boundary check catches geometric collapse early and automatically rescues reconstruction using the cleanest view on `Hunyuan3D-2.0 Pro`:

<p align="center">
  <img src="docs/images/dragonfruit_3d_showcase.png" alt="3D Dragonfruit Watertight Output" width="68%" />
</p>

---

## Core Capabilities

- **Multiple Local 3D Engines (100% Free, Zero Mandatory Cloud Fees):**
  - `Hunyuan3D-2.0 Pro (1.1B)` — High-detail organic & general 3D reconstruction (`bfloat16` + layer offload).
  - `TripoSG 1.5B SDF` — Crisp Rectified Flow SDF geometry for hard-surface, cylindrical, and functional parts.
  - `Hunyuan3D-2MV` — 4-angle multi-view reconstruction with automatic SDF-boundary conflict rescue.
  - `Hunyuan3D-2mini Turbo` — Fast turnaround local engine.
  - `Local 2.5D Relief` — Instant CPU watertight plaque/relief generator.
- **4 GB VRAM Safety Engineering:**
  - Enforces an `80%` CUDA per-process memory cap on `<= 6.5 GB` GPUs to keep Windows DWM responsive and prevent system freezes.
  - Sequential CPU offload + `bfloat16` on Ampere+ GPUs + pre-allocated chunked SDF VAE decoding.
- **Cutout-Safe 3D Mold/Template Engine (`app/template_customizer.py`):**
  - Automatic `-Z / +Z / ±Y / ±X` printable surface detection with proper upright 6-axis orientation.
  - Largest inscribed safe-rectangle solver avoids camera cutouts, USB ports, and rims (`hole_intrusion = 0`).
  - Supports **AMS Flush Inlay** (2-part `.3MF`), **2.5D Conformal Emboss**, **Wall-Safe Engrave**, and **Full 3D Attachment**.
  - Adaptive OpenCV CLAHE stencil & relief pipeline for converting both sharp vector logos and natural photos.
- **Slicer-Ready Post-Processing & Export:**
  - Solid `Manifold3D` Z=0 flat-base slicing (`trim_by_plane`) for reliable bed adhesion.
  - Balanced `En × Boy` millimeter scaling + PyMeshLab quadric decimation (`<= 260k` faces) for fast slicing and smooth Three.js viewport rendering.
  - Native 3MF Core Spec 1.2.3 `<basematerials>` + `<components>` multi-color exporter (`app/export_3mf.py`) verified for **Bambu Studio** & **OrcaSlicer**.
- **Optional Cloud Concept Generation:**
  - Supports **OpenAI (`gpt-image-2.5`)** and **Google Gemini (`Nano Banana 2.1 / 3 Pro`)** to turn Turkish/English text prompts into clean `1:1` orthographic/isometric studio concepts before 3D reconstruction.

---

## Architecture Overview

```text
3D-Production-Studio/
├── app/
│   ├── web_server.py            # FastAPI backend, REST & background job endpoints, UI serving
│   ├── desktop_launcher.py      # Headless Windows app launcher (Edge/Chrome --app mode)
│   ├── backend_bridge.py        # Engine routing, Manifold3D flat-base cut, scaling & decimation
│   ├── local_hunyuan3d.py       # Hunyuan3D-2.0 Pro / MV / Mini inference + 4GB VRAM guard + rembg
│   ├── local_triposg.py         # TripoSG 1.5B SDF inference + sequential offload + pre-alloc decode
│   ├── template_customizer.py   # 1:1 mm mold analysis, subgrid conformal CSG & photo stencil/relief
│   ├── export_3mf.py            # Native single & multi-part AMS .3MF Core Spec writer
│   ├── cloud_image_generators.py# Optional OpenAI / Gemini studio concept generator
│   └── static/                  # Offline Three.js 256×256 build-plate viewport & workspace UI
├── engines/
│   ├── Hunyuan3D-2/hy3dgen/     # Lightweight pure-Python Hunyuan3D DiT/VAE runtime
│   └── TripoSG/triposg/         # Lightweight pure-Python TripoSG Rectified Flow SDF runtime
├── installer/
│   ├── build_installer.ps1      # Builds standalone IExpress .EXE and shareable .ZIP packages
│   ├── install.ps1              # Automated Python/CUDA/venv setup + weight verification + shortcuts
│   └── setup.cmd                # Installer bootstrapper
├── Baslat_3D_Uygulama.bat       # Quick Windows launch script
├── Kurulum_Guncelle.bat         # Dependency & PyTorch CUDA setup script
└── requirements.txt
```

---

## Quick Start (Windows)

### Option A — One-Click Windows Installer (Recommended)
Download `3D_Uretim_Studyosu_Kurulum.exe` (or `3D_Uretim_Studyosu_Kurulum_Paketi.zip`) from the [**Releases**](../../releases) page and run it. The installer automatically configures Python 3.11, PyTorch CUDA, all dependencies, local weights, and creates a Desktop shortcut (**3D Üretim Stüdyosu**).

### Option B — From Source
```powershell
git clone https://github.com/serkoo2004/3D-Production-Studio.git
cd 3D-Production-Studio

# 1. Create virtual environment & install CUDA PyTorch + dependencies
Kurulum_Guncelle.bat

# 2. (Optional) Configure cloud concept keys in .env
copy .env.example .env

# 3. Launch Web Studio (opens at http://127.0.0.1:7860)
Baslat_3D_Uygulama.bat
```

> Model weights (~4.9 GB for `Hunyuan3D-2.0 Pro`, ~4.0 GB for `TripoSG 1.5B`) are downloaded on demand into `models/` and cached locally—they are never bundled inside the Git repository.

---

## License

Studio application code is licensed under the **MIT License** — see [LICENSE](LICENSE).
Embedded inference modules in `engines/Hunyuan3D-2/` and `engines/TripoSG/` remain subject to their respective upstream licenses.

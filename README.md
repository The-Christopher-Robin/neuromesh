# NeuroMesh

Neural 3D human mesh reconstruction from monocular depth images with real-time OpenGL rendering.

## What it does

NeuroMesh reconstructs 3D human body meshes from single-view depth images using a parametric body model and a CNN encoder. The pipeline:

1. A **parametric body model** (inspired by SMPL-X) generates 3D meshes from shape and pose parameters
2. A **differentiable renderer** produces depth maps from meshes for training supervision
3. A **CNN encoder** learns to predict body parameters from depth input
4. A **C++ renderer** with OpenGL displays reconstructed meshes in real-time with skeletal animation

## Tech Stack

- **Python / PyTorch** — model training, differentiable rendering, data generation
- **C++ / OpenGL / GLSL** — real-time mesh viewer with Phong shading and skeletal animation
- **Blender** — mesh export pipeline (OBJ) for visualization and debugging
- **NumPy** — data processing and mesh operations

## Project Structure

```
neuromesh/
├── neuromesh/           # Python package
│   ├── model/
│   │   ├── body_model.py    # Parametric body model
│   │   └── encoder.py       # CNN encoder network
│   ├── renderer.py          # Differentiable depth renderer
│   ├── dataset.py           # Synthetic data generation
│   └── utils.py             # Mesh I/O, metrics
├── renderer/            # C++ OpenGL viewer
│   ├── src/                 # Source files
│   ├── shaders/             # GLSL shaders
│   └── CMakeLists.txt
├── scripts/
│   ├── train.py             # Training loop
│   ├── evaluate.py          # Compute reconstruction metrics
│   ├── export_blender.py    # Export meshes to OBJ
│   └── generate_mesh.py     # Generate template meshes
├── configs/             # Training configurations
└── tests/               # Unit tests
```

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9+ and PyTorch 2.0+ required.

## Usage

### Generate training data and train

```bash
# Quick training run (CPU, ~5 min)
python scripts/train.py --config configs/quick.yaml

# Full training (recommended for best results)
python scripts/train.py --config configs/default.yaml
```

### Evaluate reconstruction quality

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt
```

### Export meshes for Blender

```bash
# Single reconstruction
python scripts/export_blender.py --mode single --output outputs/export

# Animation sequence (30 frames)
python scripts/export_blender.py --mode animation --output outputs/animation --frames 30
```

### Generate template meshes

```bash
python scripts/generate_mesh.py
```

### Build and run the C++ renderer

```bash
cd renderer
mkdir build && cd build
cmake ..
cmake --build . --config Release
./neuromesh_viewer ../../outputs/export/ground_truth.obj
```

Controls: left-click drag to orbit, scroll to zoom, middle-click to pan, Space to toggle animation, W for wireframe, R to reset camera.

## Architecture

The body model parameterizes human meshes with:
- **Shape parameters (β)**: 10-dimensional vector controlling body proportions via linear blend shapes
- **Pose parameters (θ)**: 72-dimensional vector (24 joints × 3 axis-angle) controlling articulation

Training uses synthetic depth images rendered from random parameter samples. The encoder is a CNN with residual-style blocks that regresses both shape and pose parameters from a single depth image. Loss combines per-vertex L2 distance with parameter regression loss.

## Running tests

```bash
python -m pytest tests/ -v
```

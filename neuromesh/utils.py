import torch
import numpy as np
from pathlib import Path


def compute_vertex_error(pred_vertices, gt_vertices):
    """
    Compute per-vertex Euclidean distance (in mm, assuming meter-scale meshes).

    Args:
        pred_vertices: (B, V, 3) predicted vertices
        gt_vertices: (B, V, 3) ground truth vertices
    Returns:
        mean_error: scalar mean per-vertex error in mm
        per_sample_error: (B,) mean error per sample in mm
    """
    diff = pred_vertices - gt_vertices
    per_vertex = torch.norm(diff, dim=-1)
    per_sample = per_vertex.mean(dim=-1) * 1000.0
    mean_error = per_sample.mean()
    return mean_error, per_sample


def export_obj(vertices, faces, filepath):
    """
    Export mesh to Wavefront OBJ format for Blender import.

    Args:
        vertices: (V, 3) numpy array or tensor
        faces: (F, 3) numpy array or tensor (0-indexed)
        filepath: output path
    """
    if torch.is_tensor(vertices):
        vertices = vertices.detach().cpu().numpy()
    if torch.is_tensor(faces):
        faces = faces.detach().cpu().numpy()

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w") as f:
        f.write(f"# NeuroMesh exported mesh\n")
        f.write(f"# Vertices: {len(vertices)}, Faces: {len(faces)}\n\n")

        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        f.write("\n")

        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def export_animation_sequence(body_model, betas, thetas_sequence, output_dir):
    """
    Export a sequence of posed meshes as numbered OBJ files for Blender animation.

    Args:
        body_model: ParametricBodyModel instance
        betas: (1, S) shape parameters
        thetas_sequence: (T, P) sequence of pose parameters
        output_dir: directory to write frames
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    faces = body_model.get_faces().cpu().numpy()

    with torch.no_grad():
        for t, theta in enumerate(thetas_sequence):
            verts, _ = body_model(
                betas.unsqueeze(0) if betas.dim() == 1 else betas,
                theta.unsqueeze(0) if theta.dim() == 1 else theta,
            )
            export_obj(verts[0], faces, output_dir / f"frame_{t:04d}.obj")

    return len(thetas_sequence)


def load_config(config_path):
    """Load YAML configuration file."""
    import yaml
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

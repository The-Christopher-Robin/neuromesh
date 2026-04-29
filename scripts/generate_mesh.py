"""
Generate a mesh OBJ file from the parametric body model for the C++ renderer.
This bridges the Python pipeline with the C++ visualization.
"""
import sys
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from neuromesh.model.body_model import ParametricBodyModel
from neuromesh.utils import export_obj, load_config


def main():
    config = load_config("configs/default.yaml")
    output_dir = Path("outputs/export")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Initializing body model...")
    body_model = ParametricBodyModel(
        num_shape_params=config["model"]["num_shape_params"],
        num_pose_params=config["model"]["num_pose_params"],
    )

    with torch.no_grad():
        betas = torch.zeros(1, config["model"]["num_shape_params"])
        thetas = torch.zeros(1, config["model"]["num_pose_params"])
        verts_neutral, joints = body_model(betas, thetas)
        export_obj(verts_neutral[0], body_model.get_faces(), output_dir / "neutral_pose.obj")
        print(f"  Exported neutral pose: {output_dir / 'neutral_pose.obj'}")

        betas_varied = torch.randn(1, config["model"]["num_shape_params"]) * 1.0
        thetas_posed = torch.zeros(1, config["model"]["num_pose_params"])
        thetas_posed[0, 11*3] = 0.4
        thetas_posed[0, 15*3] = -0.3
        thetas_posed[0, 5*3] = -0.2
        thetas_posed[0, 8*3] = 0.2
        verts_posed, _ = body_model(betas_varied, thetas_posed)
        export_obj(verts_posed[0], body_model.get_faces(), output_dir / "posed_sample.obj")
        print(f"  Exported posed sample: {output_dir / 'posed_sample.obj'}")

        # T-pose reference for renderer
        export_obj(verts_neutral[0], body_model.get_faces(), output_dir / "ground_truth.obj")
        print(f"  Exported ground truth for renderer: {output_dir / 'ground_truth.obj'}")

    print("\nMesh files ready for Blender import or C++ renderer.")
    print(f"Total vertices: {verts_neutral.shape[1]}")
    print(f"Total faces: {body_model.get_faces().shape[0]}")


if __name__ == "__main__":
    main()

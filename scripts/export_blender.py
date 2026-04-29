"""
Export reconstructed meshes to OBJ format for Blender visualization.
Can export single frames or animation sequences.
"""
import sys
import argparse
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from neuromesh.model.body_model import ParametricBodyModel
from neuromesh.model.encoder import MeshEncoder
from neuromesh.renderer import SoftRenderer
from neuromesh.utils import export_obj, export_animation_sequence, load_config


def export_single(body_model, encoder, renderer, config, device, output_path):
    """Export a single reconstructed mesh from a random depth input."""
    body_model.eval()
    encoder.eval()

    with torch.no_grad():
        betas = torch.randn(1, config["model"]["num_shape_params"], device=device)
        thetas = torch.randn(1, config["model"]["num_pose_params"], device=device) * 0.15
        gt_verts, gt_joints = body_model(betas, thetas)

        depth = renderer.render_depth(gt_verts)
        pred_betas, pred_thetas = encoder(depth)
        pred_verts, _ = body_model(pred_betas, pred_thetas)

    faces = body_model.get_faces()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    export_obj(gt_verts[0], faces, output_path.parent / "ground_truth.obj")
    export_obj(pred_verts[0], faces, output_path.parent / "reconstruction.obj")
    print(f"Exported ground_truth.obj and reconstruction.obj to {output_path.parent}")


def export_animation(body_model, config, device, output_dir, num_frames=30):
    """Export a walking animation sequence as numbered OBJ files."""
    body_model.eval()

    betas = torch.randn(config["model"]["num_shape_params"], device=device) * 0.5

    thetas_seq = []
    for t in range(num_frames):
        theta = torch.zeros(config["model"]["num_pose_params"], device=device)
        phase = 2 * np.pi * t / num_frames

        # left hip and knee
        theta[11 * 3] = 0.3 * np.sin(phase)
        theta[12 * 3] = 0.2 * max(0, np.sin(phase))
        # right hip and knee
        theta[15 * 3] = 0.3 * np.sin(phase + np.pi)
        theta[16 * 3] = 0.2 * max(0, np.sin(phase + np.pi))
        # arms swing opposite to legs
        theta[5 * 3] = -0.2 * np.sin(phase)
        theta[8 * 3] = -0.2 * np.sin(phase + np.pi)

        thetas_seq.append(theta)

    thetas_sequence = torch.stack(thetas_seq)
    n = export_animation_sequence(body_model, betas, thetas_sequence, output_dir)
    print(f"Exported {n} animation frames to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Export meshes for Blender")
    parser.add_argument("--mode", choices=["single", "animation"], default="single")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output", type=str, default="outputs/export")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    body_model = ParametricBodyModel(
        num_shape_params=config["model"]["num_shape_params"],
        num_pose_params=config["model"]["num_pose_params"],
    ).to(device)

    if args.mode == "single":
        encoder = MeshEncoder(
            image_size=config["data"]["image_size"],
            num_shape_params=config["model"]["num_shape_params"],
            num_pose_params=config["model"]["num_pose_params"],
            channels=config["model"]["encoder_channels"],
            latent_dim=config["model"]["latent_dim"],
        ).to(device)

        ckpt_path = Path(args.checkpoint)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            encoder.load_state_dict(ckpt["encoder_state"])
            print(f"Loaded checkpoint from epoch {ckpt['epoch']+1}")
        else:
            print("Warning: no checkpoint found, using untrained encoder")

        renderer = SoftRenderer(image_size=config["data"]["image_size"])
        export_single(body_model, encoder, renderer, config, device, args.output)

    elif args.mode == "animation":
        export_animation(body_model, config, device, args.output, args.frames)


if __name__ == "__main__":
    main()

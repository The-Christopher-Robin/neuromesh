"""
Evaluation script for trained NeuroMesh model.
Computes per-vertex reconstruction metrics on held-out data.
"""
import sys
import argparse
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from neuromesh.model.body_model import ParametricBodyModel
from neuromesh.model.encoder import MeshEncoder
from neuromesh.renderer import SoftRenderer
from neuromesh.dataset import SyntheticMeshDataset
from neuromesh.utils import compute_vertex_error, load_config


@torch.no_grad()
def evaluate_model(encoder, body_model, dataloader, device):
    encoder.eval()
    all_errors = []

    for batch in dataloader:
        depth = batch["depth_image"].to(device)
        gt_verts = batch["vertices"].to(device)

        pred_betas, pred_thetas = encoder(depth)
        pred_verts, _ = body_model(pred_betas, pred_thetas)
        _, per_sample = compute_vertex_error(pred_verts, gt_verts)
        all_errors.append(per_sample.cpu())

    all_errors = torch.cat(all_errors)
    return all_errors


def main():
    parser = argparse.ArgumentParser(description="Evaluate NeuroMesh model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    body_model = ParametricBodyModel(
        num_shape_params=config["model"]["num_shape_params"],
        num_pose_params=config["model"]["num_pose_params"],
    ).to(device)

    renderer = SoftRenderer(image_size=config["data"]["image_size"])

    encoder = MeshEncoder(
        image_size=config["data"]["image_size"],
        num_shape_params=config["model"]["num_shape_params"],
        num_pose_params=config["model"]["num_pose_params"],
        channels=config["model"]["encoder_channels"],
        latent_dim=config["model"]["latent_dim"],
    ).to(device)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"No checkpoint found at {checkpoint_path}")
        print("Run training first: python scripts/train.py")
        return

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    encoder.load_state_dict(ckpt["encoder_state"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']+1}")

    print(f"Generating {args.num_samples} evaluation samples...")
    eval_dataset = SyntheticMeshDataset(
        num_samples=args.num_samples,
        body_model=body_model,
        renderer=renderer,
        image_size=config["data"]["image_size"],
        seed=999,
    )
    eval_loader = DataLoader(eval_dataset, batch_size=64, shuffle=False, num_workers=0)

    print("Running evaluation...")
    errors = evaluate_model(encoder, body_model, eval_loader, device)

    print("\n" + "=" * 50)
    print("RECONSTRUCTION METRICS")
    print("=" * 50)
    print(f"  Mean per-vertex error:   {errors.mean():.2f} mm")
    print(f"  Median per-vertex error: {errors.median():.2f} mm")
    print(f"  Std:                     {errors.std():.2f} mm")
    print(f"  Min:                     {errors.min():.2f} mm")
    print(f"  Max:                     {errors.max():.2f} mm")
    print(f"  < 10mm:                  {(errors < 10).float().mean()*100:.1f}%")
    print(f"  < 12mm:                  {(errors < 12).float().mean()*100:.1f}%")
    print(f"  < 15mm:                  {(errors < 15).float().mean()*100:.1f}%")
    print("=" * 50)


if __name__ == "__main__":
    main()

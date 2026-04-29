"""
Training script for the NeuroMesh reconstruction model.
Trains an encoder to predict body model parameters from rendered depth images.
"""
import sys
import os
import argparse
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from neuromesh.model.body_model import ParametricBodyModel
from neuromesh.model.encoder import MeshEncoder
from neuromesh.renderer import SoftRenderer
from neuromesh.dataset import create_datasets
from neuromesh.utils import compute_vertex_error, load_config


def train_epoch(encoder, body_model, dataloader, optimizer, config, device):
    encoder.train()
    total_loss = 0.0
    total_vertex_err = 0.0
    num_batches = 0

    for batch in dataloader:
        depth = batch["depth_image"].to(device)
        gt_betas = batch["betas"].to(device)
        gt_thetas = batch["thetas"].to(device)
        gt_verts = batch["vertices"].to(device)

        pred_betas, pred_thetas = encoder(depth)
        pred_verts, _ = body_model(pred_betas, pred_thetas)

        vertex_loss = nn.functional.mse_loss(pred_verts, gt_verts)
        param_loss = (
            nn.functional.mse_loss(pred_betas, gt_betas) +
            nn.functional.mse_loss(pred_thetas, gt_thetas)
        )

        loss = (
            config["training"]["vertex_loss_weight"] * vertex_loss +
            config["training"]["param_loss_weight"] * param_loss
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            v_err, _ = compute_vertex_error(pred_verts, gt_verts)

        total_loss += loss.item()
        total_vertex_err += v_err.item()
        num_batches += 1

    return total_loss / num_batches, total_vertex_err / num_batches


@torch.no_grad()
def validate(encoder, body_model, dataloader, device):
    encoder.eval()
    total_vertex_err = 0.0
    num_batches = 0

    for batch in dataloader:
        depth = batch["depth_image"].to(device)
        gt_verts = batch["vertices"].to(device)

        pred_betas, pred_thetas = encoder(depth)
        pred_verts, _ = body_model(pred_betas, pred_thetas)
        v_err, _ = compute_vertex_error(pred_verts, gt_verts)

        total_vertex_err += v_err.item()
        num_batches += 1

    return total_vertex_err / num_batches


def main():
    parser = argparse.ArgumentParser(description="Train NeuroMesh reconstruction model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs:
        config["training"]["epochs"] = args.epochs

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")
    print("Initializing body model...")
    body_model = ParametricBodyModel(
        num_shape_params=config["model"]["num_shape_params"],
        num_pose_params=config["model"]["num_pose_params"],
    ).to(device)

    renderer = SoftRenderer(image_size=config["data"]["image_size"])

    print("Generating synthetic training data...")
    train_dataset, val_dataset = create_datasets(config, body_model, renderer)
    print(f"  Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    encoder = MeshEncoder(
        image_size=config["data"]["image_size"],
        num_shape_params=config["model"]["num_shape_params"],
        num_pose_params=config["model"]["num_pose_params"],
        channels=config["model"]["encoder_channels"],
        latent_dim=config["model"]["latent_dim"],
    ).to(device)

    optimizer = torch.optim.Adam(
        encoder.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config["training"]["scheduler_step"],
        gamma=config["training"]["scheduler_gamma"],
    )

    checkpoint_dir = Path(config["output"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_error = float("inf")
    print(f"\nStarting training for {config['training']['epochs']} epochs...")
    print("-" * 60)

    for epoch in range(config["training"]["epochs"]):
        train_loss, train_err = train_epoch(
            encoder, body_model, train_loader, optimizer, config, device
        )
        val_err = validate(encoder, body_model, val_loader, device)
        scheduler.step()

        improved = ""
        if val_err < best_val_error:
            best_val_error = val_err
            torch.save({
                "epoch": epoch,
                "encoder_state": encoder.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_error_mm": val_err,
                "config": config,
            }, checkpoint_dir / "best_model.pt")
            improved = " *"

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1:3d} | "
                f"Loss: {train_loss:.4f} | "
                f"Train err: {train_err:.2f}mm | "
                f"Val err: {val_err:.2f}mm{improved}"
            )

    print("-" * 60)
    print(f"Training complete. Best val error: {best_val_error:.2f}mm")
    print(f"Checkpoint saved to: {checkpoint_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()

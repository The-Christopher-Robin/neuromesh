import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path

from neuromesh.model.body_model import ParametricBodyModel
from neuromesh.renderer import SoftRenderer


class SyntheticMeshDataset(Dataset):
    """
    Generates synthetic training pairs: (rendered_depth_image, body_params).
    Uses the parametric body model to create meshes from random parameters,
    then renders them to depth maps as training input.
    """

    def __init__(self, num_samples, body_model, renderer, image_size=128, seed=42):
        self.num_samples = num_samples
        self.image_size = image_size
        self.body_model = body_model
        self.renderer = renderer

        rng = np.random.RandomState(seed)
        self.betas = torch.tensor(
            rng.randn(num_samples, body_model.num_shape_params).astype(np.float32) * 1.5
        )
        self.thetas = torch.tensor(
            rng.randn(num_samples, body_model.num_pose_params).astype(np.float32) * 0.15
        )

        self._precompute_data()

    def _precompute_data(self):
        """Pre-render all depth maps and store ground truth vertices."""
        self.depth_images = []
        self.gt_vertices = []

        batch_size = 128
        with torch.no_grad():
            for start in range(0, self.num_samples, batch_size):
                end = min(start + batch_size, self.num_samples)
                b = self.betas[start:end]
                t = self.thetas[start:end]

                verts, _ = self.body_model(b, t)
                depth = self.renderer.render_depth(verts)

                self.depth_images.append(depth.cpu())
                self.gt_vertices.append(verts.cpu())

        self.depth_images = torch.cat(self.depth_images, dim=0)
        self.gt_vertices = torch.cat(self.gt_vertices, dim=0)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            "depth_image": self.depth_images[idx],
            "betas": self.betas[idx],
            "thetas": self.thetas[idx],
            "vertices": self.gt_vertices[idx],
        }


def create_datasets(config, body_model, renderer):
    """Create train and validation datasets from config."""
    train_dataset = SyntheticMeshDataset(
        num_samples=config["data"]["num_train_samples"],
        body_model=body_model,
        renderer=renderer,
        image_size=config["data"]["image_size"],
        seed=42,
    )
    val_dataset = SyntheticMeshDataset(
        num_samples=config["data"]["num_val_samples"],
        body_model=body_model,
        renderer=renderer,
        image_size=config["data"]["image_size"],
        seed=123,
    )
    return train_dataset, val_dataset

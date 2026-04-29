"""Tests for the differentiable soft renderer."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from neuromesh.renderer import SoftRenderer
from neuromesh.model.body_model import ParametricBodyModel


@pytest.fixture
def renderer():
    return SoftRenderer(image_size=64)


@pytest.fixture
def body_model():
    return ParametricBodyModel(num_vertices=256, num_joints=24)


def test_depth_render_shape(renderer, body_model):
    betas = torch.zeros(2, 10)
    thetas = torch.zeros(2, 72)
    verts, _ = body_model(betas, thetas)
    depth = renderer.render_depth(verts)
    assert depth.shape == (2, 1, 64, 64)


def test_depth_non_zero(renderer, body_model):
    betas = torch.zeros(1, 10)
    thetas = torch.zeros(1, 72)
    verts, _ = body_model(betas, thetas)
    depth = renderer.render_depth(verts)
    assert depth.sum() > 0, "Depth map should contain non-zero values"


def test_silhouette_render(renderer, body_model):
    betas = torch.zeros(2, 10)
    thetas = torch.zeros(2, 72)
    verts, _ = body_model(betas, thetas)
    sil = renderer.render_silhouette(verts)
    assert sil.shape == (2, 1, 64, 64)
    assert sil.sum() > 0, "Silhouette should have occupied pixels"


def test_different_poses_different_renders(renderer, body_model):
    betas = torch.zeros(1, 10)
    t1 = torch.zeros(1, 72)
    t2 = torch.randn(1, 72) * 0.2
    v1, _ = body_model(betas, t1)
    v2, _ = body_model(betas, t2)
    d1 = renderer.render_depth(v1)
    d2 = renderer.render_depth(v2)
    diff = (d1 - d2).abs().sum().item()
    assert diff > 0, "Different poses should produce different depth maps"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

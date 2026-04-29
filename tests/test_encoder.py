"""Tests for the mesh encoder network."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from neuromesh.model.encoder import MeshEncoder


@pytest.fixture
def encoder():
    return MeshEncoder(
        image_size=64,
        num_shape_params=10,
        num_pose_params=72,
        channels=(16, 32, 64, 128),
        latent_dim=256,
    )


def test_encoder_output_shape(encoder):
    depth = torch.randn(4, 1, 64, 64)
    betas, thetas = encoder(depth)
    assert betas.shape == (4, 10)
    assert thetas.shape == (4, 72)


def test_encoder_gradient_flow(encoder):
    depth = torch.randn(2, 1, 64, 64, requires_grad=True)
    betas, thetas = encoder(depth)
    loss = betas.sum() + thetas.sum()
    loss.backward()
    assert depth.grad is not None
    assert depth.grad.abs().sum() > 0


def test_encoder_deterministic(encoder):
    encoder.eval()
    depth = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        b1, t1 = encoder(depth)
        b2, t2 = encoder(depth)
    assert torch.allclose(b1, b2)
    assert torch.allclose(t1, t2)


def test_encoder_different_inputs(encoder):
    encoder.train()
    d1 = torch.randn(4, 1, 64, 64) * 3
    d2 = -torch.ones(4, 1, 64, 64) * 2
    with torch.no_grad():
        b1, t1 = encoder(d1)
        b2, t2 = encoder(d2)
    assert (b1 - b2).abs().max() > 1e-5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

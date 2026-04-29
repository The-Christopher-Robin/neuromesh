"""Tests for the parametric body model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from neuromesh.model.body_model import ParametricBodyModel


@pytest.fixture
def body_model():
    return ParametricBodyModel(
        num_vertices=512, num_joints=24,
        num_shape_params=10, num_pose_params=72
    )


def test_forward_shape(body_model):
    batch_size = 4
    betas = torch.randn(batch_size, 10)
    thetas = torch.randn(batch_size, 72) * 0.1
    verts, joints = body_model(betas, thetas)
    assert verts.shape == (batch_size, 512, 3)
    assert joints.shape == (batch_size, 24, 3)


def test_zero_params_identity(body_model):
    betas = torch.zeros(1, 10)
    thetas = torch.zeros(1, 72)
    verts, _ = body_model(betas, thetas)
    template = body_model.get_template()
    diff = (verts[0] - template).abs().max().item()
    assert diff < 0.1, f"Zero params should be near template, got diff={diff}"


def test_shape_params_change_mesh(body_model):
    thetas = torch.zeros(2, 72)
    betas_a = torch.zeros(2, 10)
    betas_b = torch.randn(2, 10) * 2.0
    verts_a, _ = body_model(betas_a, thetas)
    verts_b, _ = body_model(betas_b, thetas)
    diff = (verts_a - verts_b).abs().mean().item()
    assert diff > 0.001, "Different shape params should produce different meshes"


def test_pose_params_change_mesh(body_model):
    betas = torch.zeros(2, 10)
    thetas_a = torch.zeros(2, 72)
    thetas_b = torch.randn(2, 72) * 0.2
    verts_a, _ = body_model(betas, thetas_a)
    verts_b, _ = body_model(betas, thetas_b)
    diff = (verts_a - verts_b).abs().mean().item()
    assert diff > 0.0005, "Different pose params should produce different meshes"


def test_differentiable(body_model):
    betas = torch.randn(2, 10, requires_grad=True)
    thetas = torch.randn(2, 72, requires_grad=True)
    verts, joints = body_model(betas, thetas)
    loss = verts.sum()
    loss.backward()
    assert betas.grad is not None
    assert betas.grad.abs().sum() > 0


def test_batch_consistency(body_model):
    betas = torch.randn(1, 10)
    thetas = torch.randn(1, 72) * 0.1
    verts_single, _ = body_model(betas, thetas)

    betas_batch = betas.expand(4, -1)
    thetas_batch = thetas.expand(4, -1)
    verts_batch, _ = body_model(betas_batch, thetas_batch)

    for i in range(4):
        diff = (verts_single[0] - verts_batch[i]).abs().max().item()
        assert diff < 1e-5, f"Batch element {i} differs from single: {diff}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

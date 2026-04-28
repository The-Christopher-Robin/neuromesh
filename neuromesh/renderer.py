import torch
import torch.nn.functional as F
import numpy as np


class SoftRenderer:
    """
    Differentiable soft rasterizer for generating depth maps from meshes.
    Uses orthographic projection and a soft z-buffer approach for gradient flow.
    """

    def __init__(self, image_size=128, sigma=1e-4):
        self.image_size = image_size
        self.sigma = sigma

    def render_depth(self, vertices, faces=None, camera_rot=None, camera_trans=None):
        """
        Render a depth map from vertices using orthographic projection.

        Args:
            vertices: (B, V, 3) mesh vertices
            faces: (F, 3) face indices (optional, used for face-based rendering)
            camera_rot: (B, 3, 3) rotation matrix (optional)
            camera_trans: (B, 3) translation (optional)
        Returns:
            depth_map: (B, 1, H, W) rendered depth image
        """
        batch_size = vertices.shape[0]
        device = vertices.device

        if camera_rot is not None:
            vertices = torch.bmm(vertices, camera_rot.transpose(1, 2))
        if camera_trans is not None:
            vertices = vertices + camera_trans.unsqueeze(1)

        x = vertices[..., 0]
        y = vertices[..., 1]
        z = vertices[..., 2]

        img_size = self.image_size
        x_ndc = (x - x.min(dim=1, keepdim=True).values) / \
                (x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values + 1e-8)
        y_ndc = (y - y.min(dim=1, keepdim=True).values) / \
                (y.max(dim=1, keepdim=True).values - y.min(dim=1, keepdim=True).values + 1e-8)

        px = (x_ndc * (img_size - 1)).long().clamp(0, img_size - 1)
        py = (y_ndc * (img_size - 1)).long().clamp(0, img_size - 1)

        z_norm = (z - z.min(dim=1, keepdim=True).values) / \
                 (z.max(dim=1, keepdim=True).values - z.min(dim=1, keepdim=True).values + 1e-8)

        depth_map = torch.zeros(batch_size, img_size, img_size, device=device)

        for b in range(batch_size):
            indices = py[b] * img_size + px[b]
            depth_flat = depth_map[b].view(-1)
            depth_flat.scatter_reduce_(0, indices, z_norm[b], reduce="amax")
            depth_map[b] = depth_flat.view(img_size, img_size)

        depth_map = depth_map.unsqueeze(1)
        return depth_map

    def render_silhouette(self, vertices, faces=None):
        """
        Render a binary silhouette from vertices.

        Args:
            vertices: (B, V, 3) mesh vertices
        Returns:
            silhouette: (B, 1, H, W) binary silhouette image
        """
        batch_size = vertices.shape[0]
        device = vertices.device
        img_size = self.image_size

        x = vertices[..., 0]
        y = vertices[..., 1]

        x_ndc = (x - x.min(dim=1, keepdim=True).values) / \
                (x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values + 1e-8)
        y_ndc = (y - y.min(dim=1, keepdim=True).values) / \
                (y.max(dim=1, keepdim=True).values - y.min(dim=1, keepdim=True).values + 1e-8)

        x_ndc = x_ndc * 0.8 + 0.1
        y_ndc = y_ndc * 0.8 + 0.1

        px = (x_ndc * (img_size - 1)).long().clamp(0, img_size - 1)
        py = (y_ndc * (img_size - 1)).long().clamp(0, img_size - 1)

        silhouette = torch.zeros(batch_size, img_size, img_size, device=device)

        for b in range(batch_size):
            silhouette[b, py[b], px[b]] = 1.0

        kernel_size = 3
        silhouette = silhouette.unsqueeze(1)
        kernel = torch.ones(1, 1, kernel_size, kernel_size, device=device) / (kernel_size ** 2)
        silhouette = F.conv2d(silhouette, kernel, padding=kernel_size // 2)
        silhouette = (silhouette > 0.01).float()

        return silhouette


def generate_random_camera(batch_size, device="cpu"):
    """Generate random camera rotation for data augmentation."""
    angles = torch.randn(batch_size, 3, device=device) * 0.3
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    Rx = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1).clone()
    Rx[:, 1, 1] = cos_a[:, 0]
    Rx[:, 1, 2] = -sin_a[:, 0]
    Rx[:, 2, 1] = sin_a[:, 0]
    Rx[:, 2, 2] = cos_a[:, 0]

    Ry = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1).clone()
    Ry[:, 0, 0] = cos_a[:, 1]
    Ry[:, 0, 2] = sin_a[:, 1]
    Ry[:, 2, 0] = -sin_a[:, 1]
    Ry[:, 2, 2] = cos_a[:, 1]

    return Rx @ Ry

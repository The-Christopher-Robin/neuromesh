import torch
import torch.nn as nn


class MeshEncoder(nn.Module):
    """
    CNN encoder that takes a depth/silhouette image and regresses
    body model parameters (shape betas + pose thetas).
    Architecture: ResNet-style blocks -> global average pooling -> FC regressors.
    """

    def __init__(self, image_size=128, num_shape_params=10, num_pose_params=72,
                 channels=(32, 64, 128, 256), latent_dim=512):
        super().__init__()
        self.num_shape_params = num_shape_params
        self.num_pose_params = num_pose_params

        layers = []
        in_ch = 1
        for out_ch in channels:
            layers.append(self._conv_block(in_ch, out_ch))
            in_ch = out_ch

        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels[-1], latent_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
        )

        self.shape_head = nn.Linear(latent_dim, num_shape_params)
        self.pose_head = nn.Linear(latent_dim, num_pose_params)

        self._init_weights()

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def _init_weights(self):
        nn.init.xavier_normal_(self.shape_head.weight)
        nn.init.zeros_(self.shape_head.bias)
        nn.init.xavier_normal_(self.pose_head.weight)
        nn.init.zeros_(self.pose_head.bias)

    def forward(self, depth_image):
        """
        Args:
            depth_image: (B, 1, H, W) single-channel depth or silhouette image
        Returns:
            betas: (B, num_shape_params) predicted shape params
            thetas: (B, num_pose_params) predicted pose params
        """
        features = self.backbone(depth_image)
        pooled = self.pool(features).flatten(1)
        latent = self.fc(pooled)
        betas = self.shape_head(latent)
        thetas = self.pose_head(latent) * 0.1
        return betas, thetas

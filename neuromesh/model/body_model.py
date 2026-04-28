import torch
import torch.nn as nn
import numpy as np


class ParametricBodyModel(nn.Module):
    """
    Parametric body model inspired by SMPL-X.

    Takes shape (beta) and pose (theta) parameters and deforms a template mesh.
    Uses shape blend shapes for identity variation and pose blend shapes for
    articulation, with joint positions regressed from vertices.
    """

    def __init__(self, num_vertices=1024, num_joints=24,
                 num_shape_params=10, num_pose_params=72):
        super().__init__()
        self.num_vertices = num_vertices
        self.num_joints = num_joints
        self.num_shape_params = num_shape_params
        self.num_pose_params = num_pose_params

        template_v, faces, joint_regressor = self._build_template(num_vertices, num_joints)

        self.register_buffer("template_vertices", template_v)
        self.register_buffer("faces", faces)
        self.register_buffer("joint_regressor", joint_regressor)

        # Shape basis: linear subspace for body shape variation
        shape_basis = torch.randn(num_shape_params, num_vertices * 3) * 0.015
        self.register_buffer("shape_basis", shape_basis)

        # Pose basis: linear subspace for pose-dependent deformation
        pose_basis = torch.randn(num_pose_params, num_vertices * 3) * 0.008
        self.register_buffer("pose_basis", pose_basis)

    def forward(self, betas, thetas):
        """
        Args:
            betas: (B, num_shape_params) shape parameters
            thetas: (B, num_pose_params) pose parameters
        Returns:
            vertices: (B, V, 3) deformed mesh vertices
            joints: (B, J, 3) joint positions
        """
        batch_size = betas.shape[0]

        # Apply shape blend shapes
        shape_disp = torch.matmul(betas, self.shape_basis).view(batch_size, -1, 3)
        v_shaped = self.template_vertices.unsqueeze(0) + shape_disp

        # Apply pose-dependent deformations
        pose_disp = torch.matmul(thetas, self.pose_basis).view(batch_size, -1, 3)
        v_posed = v_shaped + pose_disp

        # Regress joint positions from vertices
        joints = torch.matmul(self.joint_regressor.unsqueeze(0), v_posed)

        return v_posed, joints

    @staticmethod
    def _build_template(num_vertices, num_joints):
        """Build a humanoid mesh template with joint regression weights."""
        np.random.seed(7)

        joint_positions = np.array([
            [0.0, 0.0, 0.0],       # pelvis
            [0.0, 0.15, 0.0],      # spine1
            [0.0, 0.30, 0.0],      # spine2
            [0.0, 0.42, 0.0],      # spine3
            [0.0, 0.52, 0.0],      # neck
            [0.0, 0.62, 0.0],      # head
            [-0.08, -0.02, 0.0],   # left_hip
            [-0.08, -0.25, 0.0],   # left_knee
            [-0.08, -0.48, 0.0],   # left_ankle
            [0.08, -0.02, 0.0],    # right_hip
            [0.08, -0.25, 0.0],    # right_knee
            [0.08, -0.48, 0.0],    # right_ankle
            [-0.15, 0.42, 0.0],    # left_collar
            [-0.28, 0.38, 0.0],    # left_shoulder
            [-0.42, 0.34, 0.0],    # left_elbow
            [-0.55, 0.30, 0.0],    # left_wrist
            [0.15, 0.42, 0.0],     # right_collar
            [0.28, 0.38, 0.0],     # right_shoulder
            [0.42, 0.34, 0.0],     # right_elbow
            [0.55, 0.30, 0.0],     # right_wrist
            [-0.08, -0.52, 0.02],  # left_foot
            [0.08, -0.52, 0.02],   # right_foot
            [0.0, 0.67, 0.0],      # head_top
            [0.0, 0.0, 0.0],       # pelvis (duplicate for 24)
        ], dtype=np.float32)[:num_joints]

        # Body part definitions: (joint_idx, radius, num_verts_fraction)
        body_parts = [
            (0, 1, 0.07, 0.12),     # pelvis → spine1
            (1, 2, 0.065, 0.10),    # spine1 → spine2
            (2, 3, 0.06, 0.08),     # spine2 → spine3
            (3, 4, 0.05, 0.06),     # spine3 → neck
            (4, 5, 0.065, 0.08),    # neck → head
            (6, 7, 0.045, 0.08),    # left hip → knee
            (7, 8, 0.035, 0.07),    # left knee → ankle
            (9, 10, 0.045, 0.08),   # right hip → knee
            (10, 11, 0.035, 0.07),  # right knee → ankle
            (13, 14, 0.03, 0.06),   # left shoulder → elbow
            (14, 15, 0.025, 0.06),  # left elbow → wrist
            (17, 18, 0.03, 0.06),   # right shoulder → elbow
            (18, 19, 0.025, 0.06),  # right elbow → wrist
        ]

        all_verts = []
        all_joint_assignments = []

        total_fraction = sum(bp[3] for bp in body_parts)
        for j_start, j_end, radius, frac in body_parts:
            n_verts = max(10, int(num_vertices * frac / total_fraction))
            start = joint_positions[j_start]
            end = joint_positions[j_end]

            for _ in range(n_verts):
                t = np.random.uniform(0, 1)
                angle = np.random.uniform(0, 2 * np.pi)
                r = radius * (1.0 + 0.15 * np.random.randn())

                pos = start * (1 - t) + end * t
                direction = end - start
                length = np.linalg.norm(direction)
                if length > 1e-6:
                    direction /= length
                perp1 = np.cross(direction, [0, 0, 1])
                if np.linalg.norm(perp1) < 1e-6:
                    perp1 = np.cross(direction, [0, 1, 0])
                perp1 /= np.linalg.norm(perp1)
                perp2 = np.cross(direction, perp1)
                offset = perp1 * np.cos(angle) * r + perp2 * np.sin(angle) * r
                all_verts.append(pos + offset)
                # Assign to nearest joint
                nearest = j_start if t < 0.5 else j_end
                all_joint_assignments.append(nearest)

        # Pad or trim to exact num_vertices
        while len(all_verts) < num_vertices:
            idx = np.random.randint(len(all_verts))
            all_verts.append(all_verts[idx] + np.random.randn(3) * 0.005)
            all_joint_assignments.append(all_joint_assignments[idx])
        all_verts = all_verts[:num_vertices]
        all_joint_assignments = all_joint_assignments[:num_vertices]

        vertices = torch.tensor(np.array(all_verts, dtype=np.float32))

        # Build joint regressor (J x V) - sparse weights from vertices to joints
        joint_reg = np.zeros((num_joints, num_vertices), dtype=np.float32)
        for v_idx, j_idx in enumerate(all_joint_assignments):
            joint_reg[j_idx, v_idx] = 1.0
        # Normalize rows
        row_sums = joint_reg.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        joint_reg /= row_sums
        joint_regressor = torch.tensor(joint_reg)

        # Generate faces via Delaunay-like connectivity
        faces_list = []
        for i in range(0, num_vertices - 2, 1):
            # Connect nearby vertices
            j = (i + 1) % num_vertices
            k = (i + 2) % num_vertices
            faces_list.append([i, j, k])
        # Additional connectivity for better mesh
        for _ in range(num_vertices):
            i = np.random.randint(num_vertices)
            dists = np.linalg.norm(np.array(all_verts) - all_verts[i], axis=1)
            nearest = np.argsort(dists)[1:3]
            faces_list.append([i, nearest[0], nearest[1]])

        faces = torch.tensor(np.array(faces_list[:num_vertices * 2], dtype=np.int64))

        return vertices, faces, joint_regressor

    def get_faces(self):
        return self.faces

    def get_template(self):
        return self.template_vertices.clone()

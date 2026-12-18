"""
Biomechanical Forward-Kinematic 33-Landmark Dataset Generator for AsanaVision.

Constructs anatomically realistic 3D MediaPipe-compatible human skeletons (33 landmarks)
for all 20 yoga poses, applies camera viewpoint & body-proportion augmentations, and
extracts the exact normalized coordinates + 10 joint angles used during live inference.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feature_extraction import (
    FEATURE_NAMES,
    normalize_landmarks,
    extract_joint_angles,
)

ALL_POSES = [
    "Anantasana",
    "Ardhakati Chakrasana",
    "Balasana",
    "Bhujangasana",
    "Halasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Paschimottanasana",
    "Sarvangasana",
    "Setu Bandhasana",
    "Tadasana",
    "Trikonasana",
    "Ustrasana",
    "Utkatasana",
    "Vajrasana",
    "Viparita Karani",
    "Virabhadrasana I",
    "Virabhadrasana II",
    "Vrikshasana",
]

INITIAL_3_POSES = ["Tadasana", "Bhujangasana", "Vajrasana"]


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else np.array([0.0, -1.0, 0.0], dtype=np.float32)


def _rotate_3d(pts: np.ndarray, yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Applies small 3D camera viewpoint rotation (yaw around Y, pitch around X, roll around Z)."""
    ry, rp, rr = np.radians([yaw_deg, pitch_deg, roll_deg])
    cy, sy = np.cos(ry), np.sin(ry)
    cp, sp = np.cos(rp), np.sin(rp)
    cr, sr = np.cos(rr), np.sin(rr)

    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    rot_z = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)

    return pts @ (rot_z @ rot_x @ rot_y).T


# Each pose spec defines 3D unit directions in MediaPipe image space (+X right, +Y down, +Z away):
#   torso: hip_mid -> shoulder_mid
#   sh_axis: left_shoulder -> right_shoulder direction (before normalization)
#   hip_axis: left_hip -> right_hip direction
#   l_uarm, l_farm, r_uarm, r_farm: upper arm & forearm directions
#   l_thigh, l_shin, r_thigh, r_shin: thigh & shin directions
#   side_symmetric: if True, also randomly mirrors left/right limbs for unilateral poses
POSE_KINEMATIC_SPECS: Dict[str, Dict[str, object]] = {
    "Tadasana": {
        "torso": [0.0, -1.0, 0.0],
        "sh_axis": [1.0, 0.0, 0.0],
        "hip_axis": [1.0, 0.0, 0.0],
        "l_uarm": [-0.08, 0.99, 0.0],
        "l_farm": [-0.05, 0.99, -0.05],
        "r_uarm": [0.08, 0.99, 0.0],
        "r_farm": [0.05, 0.99, -0.05],
        "l_thigh": [-0.03, 1.0, 0.0],
        "l_shin": [0.0, 1.0, 0.0],
        "r_thigh": [0.03, 1.0, 0.0],
        "r_shin": [0.0, 1.0, 0.0],
        "symmetric_limbs": False,
    },
    "Vrikshasana": {
        "torso": [0.0, -1.0, 0.0],
        "sh_axis": [1.0, 0.0, 0.0],
        "hip_axis": [1.0, 0.0, 0.0],
        "l_uarm": [-0.25, -0.95, 0.0],
        "l_farm": [0.15, -0.98, 0.0],
        "r_uarm": [0.25, -0.95, 0.0],
        "r_farm": [-0.15, -0.98, 0.0],
        "l_thigh": [0.0, 1.0, 0.0],
        "l_shin": [0.0, 1.0, 0.0],
        "r_thigh": [0.82, 0.55, -0.15],
        "r_shin": [-0.72, 0.68, 0.05],
        "symmetric_limbs": True,
    },
    "Virabhadrasana I": {
        "torso": [0.08, -0.99, 0.0],
        "sh_axis": [0.35, 0.0, 0.93],
        "hip_axis": [0.35, 0.0, 0.93],
        "l_uarm": [0.05, -0.99, 0.05],
        "l_farm": [0.05, -0.99, 0.05],
        "r_uarm": [0.05, -0.99, -0.05],
        "r_farm": [0.05, -0.99, -0.05],
        "l_thigh": [-0.55, 0.83, 0.0],
        "l_shin": [-0.50, 0.86, 0.0],
        "r_thigh": [0.88, 0.45, 0.0],
        "r_shin": [0.02, 1.0, 0.0],
        "symmetric_limbs": True,
    },
    "Virabhadrasana II": {
        "torso": [0.0, -1.0, 0.0],
        "sh_axis": [1.0, 0.0, 0.0],
        "hip_axis": [1.0, 0.0, 0.0],
        "l_uarm": [-1.0, 0.0, 0.0],
        "l_farm": [-1.0, 0.0, 0.0],
        "r_uarm": [1.0, 0.0, 0.0],
        "r_farm": [1.0, 0.0, 0.0],
        "l_thigh": [-0.55, 0.83, 0.0],
        "l_shin": [-0.50, 0.86, 0.0],
        "r_thigh": [0.92, 0.38, 0.0],
        "r_shin": [0.02, 1.0, 0.0],
        "symmetric_limbs": True,
    },
    "Trikonasana": {
        "torso": [0.78, -0.62, 0.0],
        "sh_axis": [0.50, 0.86, 0.0],
        "hip_axis": [0.95, 0.0, 0.25],
        "l_uarm": [-0.15, -0.98, 0.0],
        "l_farm": [-0.10, -0.99, 0.0],
        "r_uarm": [0.15, 0.98, 0.0],
        "r_farm": [0.10, 0.99, 0.0],
        "l_thigh": [-0.45, 0.89, 0.0],
        "l_shin": [-0.45, 0.89, 0.0],
        "r_thigh": [0.45, 0.89, 0.0],
        "r_shin": [0.45, 0.89, 0.0],
        "symmetric_limbs": True,
    },
    "Utkatasana": {
        "torso": [0.52, -0.85, 0.0],
        "sh_axis": [0.30, 0.0, 0.95],
        "hip_axis": [0.30, 0.0, 0.95],
        "l_uarm": [0.45, -0.89, 0.0],
        "l_farm": [0.45, -0.89, 0.0],
        "r_uarm": [0.45, -0.89, 0.0],
        "r_farm": [0.45, -0.89, 0.0],
        "l_thigh": [0.75, 0.65, 0.0],
        "l_shin": [-0.20, 0.98, 0.0],
        "r_thigh": [0.75, 0.65, 0.0],
        "r_shin": [-0.20, 0.98, 0.0],
        "symmetric_limbs": False,
    },
    "Ardhakati Chakrasana": {
        "torso": [0.48, -0.87, 0.0],
        "sh_axis": [0.87, 0.48, 0.0],
        "hip_axis": [1.0, 0.0, 0.0],
        "l_uarm": [0.40, -0.91, 0.0],
        "l_farm": [0.55, -0.83, 0.0],
        "r_uarm": [0.15, 0.98, 0.0],
        "r_farm": [0.15, 0.98, 0.0],
        "l_thigh": [0.0, 1.0, 0.0],
        "l_shin": [0.0, 1.0, 0.0],
        "r_thigh": [0.0, 1.0, 0.0],
        "r_shin": [0.0, 1.0, 0.0],
        "symmetric_limbs": True,
    },
    "Kati Chakrasana": {
        "torso": [0.0, -1.0, 0.0],
        "sh_axis": [0.55, 0.0, 0.83],
        "hip_axis": [1.0, 0.0, 0.0],
        "l_uarm": [0.40, 0.05, 0.91],
        "l_farm": [0.70, -0.05, 0.70],
        "r_uarm": [-0.40, 0.05, -0.91],
        "r_farm": [-0.70, -0.05, -0.70],
        "l_thigh": [-0.08, 1.0, 0.0],
        "l_shin": [0.0, 1.0, 0.0],
        "r_thigh": [0.08, 1.0, 0.0],
        "r_shin": [0.0, 1.0, 0.0],
        "symmetric_limbs": True,
    },
    "Vajrasana": {
        "torso": [0.05, -0.99, 0.0],
        "sh_axis": [0.30, 0.0, 0.95],
        "hip_axis": [0.30, 0.0, 0.95],
        "l_uarm": [0.10, 0.99, 0.0],
        "l_farm": [0.75, 0.65, 0.0],
        "r_uarm": [0.10, 0.99, 0.0],
        "r_farm": [0.75, 0.65, 0.0],
        "l_thigh": [0.99, 0.08, 0.0],
        "l_shin": [-0.99, 0.10, 0.0],
        "r_thigh": [0.99, 0.08, 0.0],
        "r_shin": [-0.99, 0.10, 0.0],
        "symmetric_limbs": False,
    },
    "Bhujangasana": {
        "torso": [0.65, -0.75, 0.0],
        "sh_axis": [0.25, 0.0, 0.96],
        "hip_axis": [0.25, 0.0, 0.96],
        "l_uarm": [-0.15, 0.98, 0.0],
        "l_farm": [0.15, 0.98, 0.0],
        "r_uarm": [-0.15, 0.98, 0.0],
        "r_farm": [0.15, 0.98, 0.0],
        "l_thigh": [-0.98, 0.15, 0.0],
        "l_shin": [-1.0, 0.0, 0.0],
        "r_thigh": [-0.98, 0.15, 0.0],
        "r_shin": [-1.0, 0.0, 0.0],
        "symmetric_limbs": False,
    },
    "Marjariasana": {
        "torso": [0.99, -0.05, 0.0],
        "sh_axis": [0.20, 0.0, 0.98],
        "hip_axis": [0.20, 0.0, 0.98],
        "l_uarm": [0.0, 1.0, 0.0],
        "l_farm": [0.0, 1.0, 0.0],
        "r_uarm": [0.0, 1.0, 0.0],
        "r_farm": [0.0, 1.0, 0.0],
        "l_thigh": [0.0, 1.0, 0.0],
        "l_shin": [-1.0, 0.0, 0.0],
        "r_thigh": [0.0, 1.0, 0.0],
        "r_shin": [-1.0, 0.0, 0.0],
        "symmetric_limbs": False,
    },
    "Parvatasana": {
        "torso": [0.72, 0.69, 0.0],
        "sh_axis": [0.20, 0.0, 0.98],
        "hip_axis": [0.20, 0.0, 0.98],
        "l_uarm": [0.70, 0.71, 0.0],
        "l_farm": [0.70, 0.71, 0.0],
        "r_uarm": [0.70, 0.71, 0.0],
        "r_farm": [0.70, 0.71, 0.0],
        "l_thigh": [-0.62, 0.78, 0.0],
        "l_shin": [-0.60, 0.80, 0.0],
        "r_thigh": [-0.62, 0.78, 0.0],
        "r_shin": [-0.60, 0.80, 0.0],
        "symmetric_limbs": False,
    },
    "Balasana": {
        "torso": [0.96, 0.25, 0.0],
        "sh_axis": [0.20, 0.0, 0.98],
        "hip_axis": [0.20, 0.0, 0.98],
        "l_uarm": [0.98, 0.15, 0.0],
        "l_farm": [1.0, 0.0, 0.0],
        "r_uarm": [0.98, 0.15, 0.0],
        "r_farm": [1.0, 0.0, 0.0],
        "l_thigh": [0.96, 0.28, 0.0],
        "l_shin": [-0.99, 0.08, 0.0],
        "r_thigh": [0.96, 0.28, 0.0],
        "r_shin": [-0.99, 0.08, 0.0],
        "symmetric_limbs": False,
    },
    "Paschimottanasana": {
        "torso": [0.92, -0.38, 0.0],
        "sh_axis": [0.20, 0.0, 0.98],
        "hip_axis": [0.20, 0.0, 0.98],
        "l_uarm": [0.96, 0.25, 0.0],
        "l_farm": [0.99, 0.10, 0.0],
        "r_uarm": [0.96, 0.25, 0.0],
        "r_farm": [0.99, 0.10, 0.0],
        "l_thigh": [1.0, 0.0, 0.0],
        "l_shin": [1.0, 0.0, 0.0],
        "r_thigh": [1.0, 0.0, 0.0],
        "r_shin": [1.0, 0.0, 0.0],
        "symmetric_limbs": False,
    },
    "Ustrasana": {
        "torso": [-0.72, -0.69, 0.0],
        "sh_axis": [0.25, 0.0, 0.96],
        "hip_axis": [0.25, 0.0, 0.96],
        "l_uarm": [-0.20, 0.98, 0.0],
        "l_farm": [-0.15, 0.98, 0.0],
        "r_uarm": [-0.20, 0.98, 0.0],
        "r_farm": [-0.15, 0.98, 0.0],
        "l_thigh": [-0.10, 0.99, 0.0],
        "l_shin": [-1.0, 0.0, 0.0],
        "r_thigh": [-0.10, 0.99, 0.0],
        "r_shin": [-1.0, 0.0, 0.0],
        "symmetric_limbs": False,
    },
    "Setu Bandhasana": {
        "torso": [-0.90, 0.42, 0.0],
        "sh_axis": [0.20, 0.0, 0.98],
        "hip_axis": [0.20, 0.0, 0.98],
        "l_uarm": [0.98, 0.15, 0.0],
        "l_farm": [1.0, 0.0, 0.0],
        "r_uarm": [0.98, 0.15, 0.0],
        "r_farm": [1.0, 0.0, 0.0],
        "l_thigh": [0.95, 0.30, 0.0],
        "l_shin": [0.05, 0.99, 0.0],
        "r_thigh": [0.95, 0.30, 0.0],
        "r_shin": [0.05, 0.99, 0.0],
        "symmetric_limbs": False,
    },
    "Sarvangasana": {
        "torso": [-0.08, -0.99, 0.0],
        "sh_axis": [0.20, 0.0, 0.98],
        "hip_axis": [0.20, 0.0, 0.98],
        "l_uarm": [-0.15, 0.98, 0.0],
        "l_farm": [0.35, -0.93, 0.0],
        "r_uarm": [-0.15, 0.98, 0.0],
        "r_farm": [0.35, -0.93, 0.0],
        "l_thigh": [0.05, -0.99, 0.0],
        "l_shin": [0.05, -0.99, 0.0],
        "r_thigh": [0.05, -0.99, 0.0],
        "r_shin": [0.05, -0.99, 0.0],
        "symmetric_limbs": False,
        "invert_head": True,
    },
    "Halasana": {
        "torso": [-0.30, -0.95, 0.0],
        "sh_axis": [0.20, 0.0, 0.98],
        "hip_axis": [0.20, 0.0, 0.98],
        "l_uarm": [0.98, 0.15, 0.0],
        "l_farm": [1.0, 0.0, 0.0],
        "r_uarm": [0.98, 0.15, 0.0],
        "r_farm": [1.0, 0.0, 0.0],
        "l_thigh": [-0.92, 0.38, 0.0],
        "l_shin": [-0.88, 0.45, 0.0],
        "r_thigh": [-0.92, 0.38, 0.0],
        "r_shin": [-0.88, 0.45, 0.0],
        "symmetric_limbs": False,
        "invert_head": True,
    },
    "Viparita Karani": {
        "torso": [-0.99, -0.05, 0.0],
        "sh_axis": [0.20, 0.0, 0.98],
        "hip_axis": [0.20, 0.0, 0.98],
        "l_uarm": [0.95, 0.25, 0.0],
        "l_farm": [0.95, 0.25, 0.0],
        "r_uarm": [0.95, 0.25, 0.0],
        "r_farm": [0.95, 0.25, 0.0],
        "l_thigh": [0.02, -0.99, 0.0],
        "l_shin": [0.02, -0.99, 0.0],
        "r_thigh": [0.02, -0.99, 0.0],
        "r_shin": [0.02, -0.99, 0.0],
        "symmetric_limbs": False,
    },
    "Anantasana": {
        "torso": [-0.98, -0.18, 0.0],
        "sh_axis": [0.15, 0.98, 0.0],
        "hip_axis": [0.15, 0.98, 0.0],
        "l_uarm": [-0.40, -0.91, 0.0],
        "l_farm": [0.60, -0.80, 0.0],
        "r_uarm": [0.55, -0.83, 0.0],
        "r_farm": [0.45, -0.89, 0.0],
        "l_thigh": [0.99, 0.05, 0.0],
        "l_shin": [0.99, 0.05, 0.0],
        "r_thigh": [0.35, -0.93, 0.0],
        "r_shin": [0.35, -0.93, 0.0],
        "symmetric_limbs": True,
    },
}


def build_mediapipe_skeleton(pose_name: str, rng: np.random.Generator) -> np.ndarray:
    """
    Constructs a realistic 33x3 MediaPipe pose landmark array from a pose's 3D kinematic spec,
    with randomized left/right mirroring, body proportions, camera viewpoint, and joint jitter.
    """
    spec = POSE_KINEMATIC_SPECS.get(pose_name, POSE_KINEMATIC_SPECS["Tadasana"])

    # Randomize body proportions slightly per person
    scale = rng.uniform(0.90, 1.12)
    torso_len = 0.55 * scale
    sh_half = 0.16 * rng.uniform(0.90, 1.10)
    hip_half = 0.11 * rng.uniform(0.90, 1.10)
    uarm_len = 0.28 * scale
    farm_len = 0.25 * scale
    hand_len = 0.08 * scale
    thigh_len = 0.42 * scale
    shin_len = 0.40 * scale
    foot_len = 0.12 * scale

    torso_dir = _unit(np.array(spec["torso"], dtype=np.float32) + rng.normal(0, 0.04, 3))
    sh_axis = _unit(np.array(spec["sh_axis"], dtype=np.float32) + rng.normal(0, 0.03, 3))
    hip_axis = _unit(np.array(spec["hip_axis"], dtype=np.float32) + rng.normal(0, 0.03, 3))

    l_uarm_d = _unit(np.array(spec["l_uarm"], dtype=np.float32) + rng.normal(0, 0.05, 3))
    l_farm_d = _unit(np.array(spec["l_farm"], dtype=np.float32) + rng.normal(0, 0.05, 3))
    r_uarm_d = _unit(np.array(spec["r_uarm"], dtype=np.float32) + rng.normal(0, 0.05, 3))
    r_farm_d = _unit(np.array(spec["r_farm"], dtype=np.float32) + rng.normal(0, 0.05, 3))

    l_thigh_d = _unit(np.array(spec["l_thigh"], dtype=np.float32) + rng.normal(0, 0.05, 3))
    l_shin_d = _unit(np.array(spec["l_shin"], dtype=np.float32) + rng.normal(0, 0.05, 3))
    r_thigh_d = _unit(np.array(spec["r_thigh"], dtype=np.float32) + rng.normal(0, 0.05, 3))
    r_shin_d = _unit(np.array(spec["r_shin"], dtype=np.float32) + rng.normal(0, 0.05, 3))

    # For unilateral poses, randomly swap left & right limb configurations
    if spec.get("symmetric_limbs") and rng.random() < 0.5:
        l_uarm_d, r_uarm_d = r_uarm_d * np.array([-1, 1, 1]), l_uarm_d * np.array([-1, 1, 1])
        l_farm_d, r_farm_d = r_farm_d * np.array([-1, 1, 1]), l_farm_d * np.array([-1, 1, 1])
        l_thigh_d, r_thigh_d = r_thigh_d * np.array([-1, 1, 1]), l_thigh_d * np.array([-1, 1, 1])
        l_shin_d, r_shin_d = r_shin_d * np.array([-1, 1, 1]), l_shin_d * np.array([-1, 1, 1])

    pts = np.zeros((33, 3), dtype=np.float32)
    hip_mid = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    sh_mid = hip_mid + torso_dir * torso_len

    # Hips (23, 24) and Shoulders (11, 12)
    pts[23] = hip_mid - hip_axis * hip_half
    pts[24] = hip_mid + hip_axis * hip_half
    pts[11] = sh_mid - sh_axis * sh_half
    pts[12] = sh_mid + sh_axis * sh_half

    # Head & face landmarks (0..10)
    head_dir = np.array([0.0, 1.0, 0.0], dtype=np.float32) if spec.get("invert_head") else torso_dir
    head_center = sh_mid + head_dir * (0.16 * scale)
    pts[0] = head_center + np.array([0.0, 0.0, -0.05], dtype=np.float32)
    for idx in range(1, 11):
        side = -1.0 if idx in (1, 2, 3, 7, 9) else 1.0
        pts[idx] = head_center + np.array([side * 0.03 * (idx % 3 + 1), -0.02, -0.03], dtype=np.float32)

    # Arms: Left (13, 15, 17, 19, 21), Right (14, 16, 18, 20, 22)
    pts[13] = pts[11] + l_uarm_d * uarm_len
    pts[15] = pts[13] + l_farm_d * farm_len
    pts[17] = pts[15] + l_farm_d * hand_len
    pts[19] = pts[15] + l_farm_d * (hand_len * 0.9)
    pts[21] = pts[15] + l_farm_d * (hand_len * 0.6)

    pts[14] = pts[12] + r_uarm_d * uarm_len
    pts[16] = pts[14] + r_farm_d * farm_len
    pts[18] = pts[16] + r_farm_d * hand_len
    pts[20] = pts[16] + r_farm_d * (hand_len * 0.9)
    pts[22] = pts[16] + r_farm_d * (hand_len * 0.6)

    # Legs: Left (25, 27, 29, 31), Right (26, 28, 30, 32)
    pts[25] = pts[23] + l_thigh_d * thigh_len
    pts[27] = pts[25] + l_shin_d * shin_len
    pts[29] = pts[27] + np.array([0.0, 0.03, 0.02], dtype=np.float32)
    pts[31] = pts[27] + np.array([0.04, 0.03, -foot_len], dtype=np.float32)

    pts[26] = pts[24] + r_thigh_d * thigh_len
    pts[28] = pts[26] + r_shin_d * shin_len
    pts[30] = pts[28] + np.array([0.0, 0.03, 0.02], dtype=np.float32)
    pts[32] = pts[28] + np.array([0.04, 0.03, -foot_len], dtype=np.float32)

    # Random horizontal mirror (e.g. side-profile facing left vs right)
    if rng.random() < 0.5:
        pts[:, 0] *= -1.0

    # Small camera viewpoint variation & natural landmark jitter
    pts = _rotate_3d(
        pts,
        yaw_deg=float(rng.uniform(-14.0, 14.0)),
        pitch_deg=float(rng.uniform(-8.0, 8.0)),
        roll_deg=float(rng.uniform(-5.0, 5.0)),
    )
    pts += rng.normal(0.0, 0.012, size=(33, 3)).astype(np.float32)

    return pts


def generate_pose_sample(pose_name: str, rng: np.random.Generator = None) -> np.ndarray:
    """
    Generates a single 109-dim feature vector (99 normalized coords + 10 joint angles)
    computed via the exact same normalization and angle extraction used at inference time.
    """
    if rng is None:
        rng = np.random.default_rng()

    raw_coords = build_mediapipe_skeleton(pose_name, rng)
    norm_coords = normalize_landmarks(raw_coords)
    angles_dict = extract_joint_angles(norm_coords)

    flat_coords = norm_coords.flatten()
    angle_vec = np.array([
        angles_dict["left_elbow_angle"],
        angles_dict["right_elbow_angle"],
        angles_dict["left_knee_angle"],
        angles_dict["right_knee_angle"],
        angles_dict["left_shoulder_angle"],
        angles_dict["right_shoulder_angle"],
        angles_dict["left_hip_angle"],
        angles_dict["right_hip_angle"],
        angles_dict["torso_vertical_angle"],
        angles_dict["shoulder_horizontal_angle"],
    ], dtype=np.float32)

    return np.concatenate([flat_coords, angle_vec])


def create_dataset(
    output_path: str,
    samples_per_pose: int = 350,
    poses: List[str] = None,
) -> pd.DataFrame:
    if poses is None:
        poses = ALL_POSES

    rng = np.random.default_rng(42)
    data_rows = []
    for pose in poses:
        for _ in range(samples_per_pose):
            feat = generate_pose_sample(pose, rng=rng)
            row = list(feat) + [pose]
            data_rows.append(row)

    columns = FEATURE_NAMES + ["label"]
    df = pd.DataFrame(data_rows, columns=columns)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated forward-kinematic pose dataset at {output_path} ({len(df)} samples across {len(poses)} poses).")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate forward-kinematic pose dataset for AsanaVision")
    parser.add_argument("--output", type=str, default="data/processed/pose_landmarks.csv")
    parser.add_argument("--samples", type=int, default=350)
    parser.add_argument("--initial_only", action="store_true")
    args = parser.parse_args()

    target_poses = INITIAL_3_POSES if args.initial_only else ALL_POSES
    create_dataset(args.output, samples_per_pose=args.samples, poses=target_poses)

# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Locate a stationary left-held cube from calibrated FR3 camera views."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robots.dual_franka.cube_feedback import ee_to_pad
from robots.dual_franka.env_client import DualFrankaEnvClient
from robots.dual_franka.perception import _camera_to_right_base
from rpent.spatial.transforms import invert_transform, validate_se3

_CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
_ANGLES = np.linspace(0, 2 * np.pi, 32, endpoint=False)
_DIRECTIONS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_MIN_MASK_PIXELS = 180
_MAX_CAMERA_RESIDUAL_MM = 18.0
_IN_HAND_RADIUS_M = 0.085
_OUTLIER_DISTANCE_M = 0.035


@dataclass
class _View:
    name: str
    k: np.ndarray
    extrinsic: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    mask: np.ndarray
    points: np.ndarray
    outline: np.ndarray
    scale: float
    status: str

    def residuals(
        self, center: np.ndarray, rotation: np.ndarray, edge: float
    ) -> tuple[np.ndarray, np.ndarray]:
        # Compare the projected convex hull and the signed distance to the six faces.
        corners = center + edge * _CORNERS @ rotation.T
        camera = (corners - self.extrinsic[:3, 3]) @ self.extrinsic[:3, :3]
        uv = camera @ self.k.T
        boundary = ((uv[:, :2] / uv[:, 2:]) @ _DIRECTIONS.T).max(axis=0)
        surface = np.abs((self.points - center) @ rotation).max(axis=1) - edge / 2
        return surface, (boundary - self.outline) * self.scale

    def fit(self, prior: np.ndarray, edge: float) -> np.ndarray:
        def errors(x: np.ndarray) -> np.ndarray:
            surface, contour = self.residuals(
                x[:3], Rotation.from_rotvec(x[3:]).as_matrix(), edge
            )
            return np.r_[surface, np.tile(contour, 6)]

        lo = np.r_[prior - 0.035, np.full(3, -0.35)]
        hi = np.r_[prior + 0.035, np.full(3, 0.35)]
        result = least_squares(
            errors,
            np.r_[prior, 0, 0, 0],
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=0.0015,
        )
        if not result.success:
            raise ValueError(f"{self.name} cube fit failed to converge")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_rotvec(result.x[3:]).as_matrix()
        pose[:3, 3] = result.x[:3]
        return pose


def _view(
    name: str,
    info: dict[str, Any],
    calib: dict[str, Any],
    state: dict[str, Any],
    frames: list[dict[str, Any]],
    key: str,
    prior: np.ndarray,
    edge: float,
) -> _View:
    import cv2

    role = name.split("_")[0]
    params = calib["parameters"]
    serial = info["serial_number"]
    if (
        not serial
        or serial != calib["camera_serial"]
        or info["depth_unit"] != "m"
        or info["depth_aligned_to_color"] is not True
        or params["eye_on_hand"] is not (role != "base")
        or (role == "base" and params["robot_base_frame"] != "right_base")
        or (role != "base" and calib["arm"] != role)
    ):
        raise ValueError(
            f"Invalid {name} calibration, serial number or aligned depth metadata"
        )
    transform = validate_se3(_camera_to_right_base(calib, state, {}))
    k = np.asarray(info["intrinsic_K"], dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
    ):
        raise ValueError(f"Invalid {name} camera intrinsics")
    rgb = np.asarray(frames[len(frames) // 2]["raw_camera_frames"][key])
    stack = np.stack([f["raw_camera_depths"][key] for f in frames])
    if (
        rgb.dtype != np.uint8
        or rgb.shape != (*stack.shape[1:], 3)
        or list(rgb.shape[1::-1]) != info["raw_resolution"]
    ):
        raise ValueError(f"Inconsistent {name} image and depth shapes")
    # A majority of captures must have valid depth at each surface sample.
    depth = np.median(np.where(np.isfinite(stack) & (stack > 0), stack, 0), axis=0)
    camera = (prior - transform[:3, 3]) @ transform[:3, :3]
    if camera[2] <= edge:
        raise ValueError("cube outside forward view")
    scale = camera[2] / k[0, 0]
    uv = (k @ camera)[:2] / camera[2]
    y, x = np.indices(depth.shape)
    roi = ((x - uv[0]) ** 2 + (y - uv[1]) ** 2) < (1.45 * edge / scale) ** 2
    # Limit coloured tiles to the held-object neighbourhood, including depth holes.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    candidate = (
        roi
        & (hsv[:, :, 1] > 75)
        & (hsv[:, :, 2] > 65)
        & ((depth == 0) | (np.abs(depth - camera[2]) < 1.35 * edge))
    )
    closed = cv2.morphologyEx(
        candidate.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if len(stats) < 2:
        raise ValueError("no coloured cube in view")
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = labels == label
    rows, cols = np.nonzero(mask)
    h, w = depth.shape
    if (
        len(rows) < max(100, 0.32 * (edge / scale) ** 2)
        or rows.min() == 0
        or cols.min() == 0
        or rows.max() == h - 1
        or cols.max() == w - 1
    ):
        raise ValueError("incomplete cube silhouette")
    hull = cv2.convexHull(np.column_stack((cols, rows)).astype(np.int32)).reshape(-1, 2)
    outline = (hull @ _DIRECTIONS.T).max(axis=0)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    v, u = np.nonzero(inner & candidate & (depth > 0))
    xyz = (np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(k).T) * depth[
        v, u, None
    ]
    points = xyz @ transform[:3, :3].T + transform[:3, 3]
    nearby = np.linalg.norm(points - prior, axis=1) < edge * 1.19
    points = points[nearby]
    if len(points) < max(100, 0.12 * len(rows)):
        raise ValueError("too little valid cube depth")
    sample = points[np.linspace(0, len(points) - 1, min(384, len(points)), dtype=int)]
    clean_depth = np.where(np.abs(depth - camera[2]) < 1.35 * edge, depth, 0)
    return _View(
        name,
        k,
        transform,
        rgb,
        clean_depth,
        mask,
        sample,
        outline,
        scale,
        calib.get("calibration_status", "unknown"),
    )


@dataclass
class _Fit:
    view: _View
    pose: np.ndarray
    mode: str
    depth_residual_mm: float | None = None
    weight: float = 0.0


def _average_rotations(rotations: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted chordal L2 mean on SO(3), matching R2's multi-camera fusion."""
    if len(rotations) == 1:
        return rotations[0].copy()
    acc = sum(float(w) * r for r, w in zip(rotations, weights))
    u, _, vt = np.linalg.svd(acc)
    mean = u @ vt
    if np.linalg.det(mean) < 0:
        u[:, -1] *= -1.0
        mean = u @ vt
    return mean


def _foundation_fits(
    views: list[_View],
    edge_m: float,
    prior: np.ndarray,
    previous_pose: np.ndarray | None,
    rejected: dict[str, str],
) -> list[_Fit]:
    """Apply R2's in-hand depth, distance and visibility weighting in right_base."""
    from robots.dual_franka.cube_foundationpose import CubeFoundationPose

    active = []
    for view in views:
        if view.mask.sum() < _MIN_MASK_PIXELS:
            rejected[view.name] = "Fewer than 180 cube mask pixels"
        else:
            active.append(view)
    if not active:
        return []
    seeds = None
    if previous_pose is not None:
        previous = validate_se3(previous_pose)
        seeds = [invert_transform(v.extrinsic) @ previous for v in active]
    model = CubeFoundationPose(edge_m)
    estimates = model.estimate_many(
        [(v.k, v.rgb, v.depth, v.mask) for v in active], seeds=seeds
    )
    fits = []
    for view, (optical, depth_mm, mode) in zip(active, estimates, strict=True):
        if not 0 <= depth_mm < _MAX_CAMERA_RESIDUAL_MM:
            rejected[view.name] = (
                f"Rendered depth residual {depth_mm:.2f} mm (limit <18 mm)"
            )
            continue
        pose = view.extrinsic @ optical
        if np.linalg.norm(pose[:3, 3] - prior) > _IN_HAND_RADIUS_M:
            rejected[view.name] = "Outside the 85 mm in-hand region"
            continue
        distance = max(0.08, np.linalg.norm(optical[:3, 3]))
        coverage = min(1.0, np.sqrt(view.mask.sum() / 1500.0))
        weight = coverage / (distance**2 * (1 + (depth_mm / 2.5) ** 2))
        fits.append(_Fit(view, pose, mode, depth_mm, float(weight)))
    return fits


def _snapshot(
    env: DualFrankaEnvClient,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    first = env.get_robot_state()
    frames = [env.get_observation() for _ in range(5)]
    state = env.get_robot_state()
    for side in ("left_arm", "right_arm"):
        poses = []
        for current in [first, state]:
            arm = current[side]
            if arm["tcp_pose_frame"] != "right_base":
                raise ValueError("Camera localization requires right_base TCPs")
            poses.append(ee_to_pad(arm["tcp_pose"], arm["gripper_position"]))
        p, q = poses
        if np.linalg.norm(p[:3] - q[:3]) > 0.001 or abs(p[3:] @ q[3:]) < np.cos(0.005):
            raise ValueError(f"{side} moved during camera capture")
    left = state["left_arm"]
    return state, frames, ee_to_pad(left["tcp_pose"], left["gripper_position"])


def locate_cube(
    env: DualFrankaEnvClient,
    config: str,
    edge_m: float,
    backend: str,
    *,
    previous_pose: np.ndarray | None = None,
) -> dict[str, Any]:
    """Estimate a left-held cube in right_base, retaining disagreements for inspection.

    Args:
        env: Attached dual FR3 service. Only state and camera reads are used.
        config: Robot YAML with the camera serials and hand-eye transforms.
        edge_m: Measured cube side length in metres.
        backend: Either rgbd for a local box fit or foundationpose for CUDA registration.
        previous_pose: Last accepted cube transform in right_base for tracking.

    Returns:
        Estimated pose, per-view residuals, rejected views and motion blockers.
    """
    import yaml

    if backend not in ("rgbd", "foundationpose") or not 0.045 <= edge_m <= 0.065:
        raise ValueError(f"Invalid cube backend {backend!r} or edge {edge_m}")
    path = Path(config).expanduser()
    perception = yaml.safe_load(path.read_text())["perception"]
    meta = env.get_camera_meta()
    if not meta:
        raise ValueError("Missing camera metadata")
    state, frames, pad = _snapshot(env)
    prior = pad[:3] + np.array([0, -edge_m / 3, edge_m / 4])
    views = []
    rejected = {}
    serials = set()
    for name in ("base", "left_wrist", "right_wrist"):
        try:
            spec = perception["projection_views"][name]
            key = spec["raw_key"]
            info = meta[key]
            filename = Path(
                perception["calibration"][spec["calibration_key"]]
            ).expanduser()
            calib = yaml.safe_load((path.parent / filename).read_text())
            if info["serial_number"] in serials:
                raise ValueError("duplicate camera serial")
            view = _view(name, info, calib, state, frames, key, prior, edge_m)
            serials.add(info["serial_number"])
            views.append(view)
        except (KeyError, ValueError, OSError) as exc:
            rejected[name] = str(exc)
    if backend == "foundationpose":
        fits = _foundation_fits(views, edge_m, prior, previous_pose, rejected)
    else:
        fits = []
        for view in views:
            pose = view.fit(prior, edge_m)
            surface, outline = view.residuals(
                pose[:3, 3], pose[:3, :3], edge_m
            )
            residual = float(np.median(np.abs(surface)))
            error = float(np.median(np.abs(outline)))
            weight = 1 / (0.0015 + residual + error)
            fits.append(_Fit(view, pose, "rgbd", weight=float(weight)))
    estimates = {}
    blockers = []
    symmetry = Rotation.create_group("O")
    if not fits:
        raise ValueError(f"No reliable cube depth in any view: {rejected}")
    # R2-style fusion: reject views that disagree in position with the
    # highest-weight fit, then canonicalize rotations by cube symmetry and
    # average inliers. Orientation disagreements are reported, not blocking.
    anchor = max(fits, key=lambda fit: fit.weight)
    prior_rotation = (
        Rotation.identity()
        if previous_pose is None
        else Rotation.from_matrix(previous_pose[:3, :3])
    )
    candidates = Rotation.from_matrix(anchor.pose[:3, :3]) * symmetry
    reference = candidates[
        np.argmin((prior_rotation.inv() * candidates).magnitude())
    ]
    # The two symmetric left grips differ by a half turn about the approach axis.
    holder = Rotation.from_quat(pad[3:]) * Rotation.from_euler("x", -np.pi / 2)
    holder_frames = holder * Rotation.from_euler("y", [[0.0], [np.pi]])
    inliers = []
    for fit in fits:
        view, pose = fit.view, fit.pose
        delta = np.linalg.norm(pose[:3, 3] - anchor.pose[:3, 3])
        if delta >= _OUTLIER_DISTANCE_M:
            rejected[view.name] = (
                f"Outlier {delta * 1000:.1f} mm from {anchor.view.name}"
            )
            continue
        candidates = Rotation.from_matrix(pose[:3, :3]) * symmetry
        rot = candidates[np.argmin((reference.inv() * candidates).magnitude())]
        center = pose[:3, 3]
        surface, outline = view.residuals(center, rot.as_matrix(), edge_m)
        residual = float(np.median(np.abs(surface)))
        error = float(np.median(np.abs(outline)))
        if not np.isfinite([residual, error]).all() or max(residual, error) > 0.005:
            rejected[view.name] = (
                f"Unreliable fit, surface {residual * 1000:.1f} mm, outline {error * 1000:.1f} mm"
            )
            continue
        holder_error = float((holder_frames.inv() * rot).magnitude().min())
        inliers.append((view, center, rot, holder_error, residual, error))
        estimates[view.name] = {
            "center_m": center.tolist(),
            "rotation_xyzw": rot.as_quat().tolist(),
            "rotation_deg": float(np.rad2deg(rot.magnitude())),
            "holder_error_deg": float(np.rad2deg(holder_error)),
            "surface_error_m": residual,
            "outline_error_m": error,
            "mode": fit.mode,
            "depth_residual_mm": fit.depth_residual_mm,
            "mask_pixels": int(view.mask.sum()),
            "weight": float(fit.weight),
            "calibration": view.status,
        }
    if not inliers:
        raise ValueError(f"No reliable cube depth in any view: {rejected}")
    centers = [item[1] for item in inliers]
    rotations = [item[2] for item in inliers]
    weights = [estimates[item[0].name]["weight"] for item in inliers]
    spread = max(
        (np.linalg.norm(c - d) for c, d in itertools.combinations(centers, 2)),
        default=0.0,
    )
    if len(inliers) < 2:
        blockers.append("Need two independent calibrated views of the cube")
    angular_spread = max(
        ((a.inv() * b).magnitude() for a, b in itertools.combinations(rotations, 2)),
        default=0.0,
    )
    center = np.average(centers, axis=0, weights=weights)
    rotation = Rotation.from_matrix(
        _average_rotations(
            [r.as_matrix() for r in rotations],
            [w / sum(weights) for w in weights],
        )
    )
    return {
        "backend": backend,
        "coordinate_frame": "right_base",
        "center_m": center.tolist(),
        "rotation_xyzw": rotation.as_quat().tolist(),
        "rotation_deg": float(np.rad2deg(rotation.magnitude())),
        "rotation_spread_deg": float(np.rad2deg(angular_spread)),
        "left_pad_offset_cube_m": rotation.inv().apply(pad[:3] - center).tolist(),
        "views": estimates,
        "rejected": rejected,
        "spread_m": float(spread),
        "blockers": blockers,
    }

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

"""Right-arm approach geometry for a stationary, left-held cube."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from robots.dual_franka.cube_feedback import ee_to_pad, flange_pad_xyz, pad_to_ee
from robots.dual_franka.cube_geometry import (
    check_left_pad,
    check_pad_separation,
    turn_axis,
)

# These are staging distances for this rig, not a link collision model.
_START_CLEARANCE_M = 0.120
_STAGING_M = 0.150


def _segment(start: np.ndarray, end: np.ndarray, step_m: float) -> np.ndarray:
    """Interpolate EE poses with a continuous quaternion sign."""
    before, after = Rotation.from_quat([start[3:], end[3:]])
    delta = (after * before.inv()).as_rotvec()
    translation = end[:3] - start[:3]
    fraction = max(
        np.linalg.norm(translation) / step_m,
        np.linalg.norm(delta) / np.deg2rad(5),
    )
    if fraction < 1e-9:
        return np.empty((0, 7))
    steps = int(np.ceil(fraction))
    t = np.linspace(0, 1, steps + 1)[1:, None]
    rotations = Rotation.from_rotvec(t * delta) * before
    return np.column_stack((start[:3] + t * translation, rotations.as_quat()))


def plan_approach(
    move: str,
    start_ee: Sequence[float] | np.ndarray,
    width_m: float,
    left_pad: Sequence[float] | np.ndarray,
    center_m: Sequence[float] | np.ndarray,
    edge_m: float,
    bounds: np.ndarray,
    *,
    cube_rotation: Rotation | None = None,
) -> list[list[float]]:
    """Plan a staged approach with the right hand open in right_base.

    Args:
        move: U, U', R or R'.
        start_ee: Current right EE pose in xyz metres and xyzw.
        width_m: Measured right jaw gap in metres.
        left_pad: Stationary left pad midpoint pose in xyz metres and xyzw.
        center_m: Cube centre in metres in right_base.
        edge_m: Cube edge in metres.
        bounds: Lower and upper right EE XYZ bounds in metres.
        cube_rotation: Planned cube-to-right_base rotation. Defaults to identity.

    Returns:
        Absolute EE waypoints excluding the start. Hold the final EE pose
        during closure and verify contact and geometry from fresh feedback.

    Raises:
        ValueError: If the start, grasp geometry or EE path fails checks.
            The operator still needs to check link clearance and reachability.
    """
    frame = Rotation.identity() if cube_rotation is None else cube_rotation
    outward = turn_axis(move, frame)
    if not 0.045 <= edge_m <= 0.065:
        raise ValueError(f"Expected edge_m in [0.045, 0.065], got {edge_m}")
    if not 0.084 <= width_m <= 0.085:
        raise ValueError(f"Expected open right hand (84–85 mm), got {width_m} m")
    center = np.asarray(center_m, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError(f"Expected a finite XYZ centre in metres, got {center}")
    left = np.asarray(left_pad, dtype=float)
    check_left_pad(left, center, edge_m, cube_rotation=frame)
    start = np.asarray(start_ee, dtype=float)
    pad = ee_to_pad(start, width_m)
    if max(center[1] - start[1], start[2] - center[2]) < _START_CLEARANCE_M:
        raise ValueError(
            f"Expected right EE clear on -Y or above cube, got {start[:3]}"
        )

    # Both grasps close along local X to avoid the holder on local +Y.
    top = move[0] == "U"
    nominal = frame * Rotation.from_euler("x", 180 if top else -90, degrees=True)
    current = Rotation.from_quat(pad[3:])
    orientation = min(
        (nominal, nominal * Rotation.from_euler("z", 180, degrees=True)),
        key=lambda rot: (rot * current.inv()).magnitude(),
    )

    # The pads extend towards the cube as the jaw gap shrinks at fixed EE.
    # Centre that travel about the selected layer's midpoint.
    travel = flange_pad_xyz(edge_m)[2] - flange_pad_xyz(width_m)[2]
    grip = center + outward * (edge_m / 3 + travel / 2)
    closed = grip - outward * travel
    check_pad_separation(left[:3], closed, frame)
    target = np.asarray(pad_to_ee(np.r_[grip, orientation.as_quat()], width_m))

    # Lift on the right side, align away from the left hand, then enter
    # the selected face along its normal with no further wrist rotation.
    height = max(start[2], center[2] + _STAGING_M)
    high = np.r_[start[:2], height]
    staging = center + outward * _STAGING_M
    waypoints = np.array(
        [
            start,
            np.r_[high, start[3:]],
            np.r_[high, target[3:]],
            np.r_[staging[:2], height, target[3:]],
            np.r_[staging, target[3:]],
            target,
        ]
    )
    # XYZ segments are linear, so endpoint checks cover the entire path.
    if (
        bounds.shape != (2, 3)
        or not np.isfinite(bounds).all()
        or np.any(bounds[0] >= bounds[1])
    ):
        raise ValueError(f"Expected ordered finite (2, 3) EE bounds, got {bounds}")
    xyz = waypoints[:, :3]
    if np.any((xyz < bounds[0]) | (xyz > bounds[1])):
        raise ValueError(f"Right EE approach outside workspace {bounds}, got {xyz}")
    segments = []
    previous = start
    for i, waypoint in enumerate(waypoints[1:], start=1):
        segment = _segment(
            previous, waypoint, 0.005 if i == len(waypoints) - 1 else 0.010
        )
        if len(segment):
            segments.append(segment)
            previous = segment[-1]
    return np.vstack(segments).tolist()

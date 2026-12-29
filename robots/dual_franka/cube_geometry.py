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

"""Right pad midpoint trajectories for a stationary, axis-aligned cube."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

_OUTWARD = {"U": (0, 0, 1), "R": (0, -1, 0)}
_MAX_RADIUS_M = 0.004
_ROUNDOFF_M = 1e-12


def _vector(name: str, values: Sequence[float] | np.ndarray, size: int) -> np.ndarray:
    vector = np.asarray(values)
    if (
        vector.shape != (size,)
        or vector.dtype.kind not in "iuf"
        or not np.isfinite(vector).all()
    ):
        raise ValueError(f"{name} must contain {size} finite numbers, got {values!r}")
    return vector.astype(float, copy=False)


def plan_turn(
    move: str,
    start_pose: Sequence[float] | np.ndarray,
    center_m: Sequence[float] | np.ndarray,
    edge_m: float,
) -> list[list[float]]:
    """Plan a quarter turn of an already gripped layer in right_base.

    The left hand holds the remaining layers fixed. The caller verifies pad
    alignment, grip and clearance. The front and top faces point along -X and +Z.

    Args:
        move: U or R, optionally followed by an apostrophe to reverse it.
        start_pose: Right inner pad midpoint xyz in metres and xyzw quaternion.
        center_m: Cube centre xyz in metres.
        edge_m: Cube edge length in metres, between 0.045 and 0.065.

    Returns:
        Absolute midpoint poses at five-degree intervals, excluding the start.

    Raises:
        ValueError: If the move, geometry or starting pose is invalid.
    """
    if move not in ("U", "U'", "R", "R'"):
        raise ValueError(f"Expected U, U', R or R', got {move!r}")
    if not isinstance(edge_m, Real) or not 0.045 <= edge_m <= 0.065:
        raise ValueError(f"Expected edge_m in [0.045, 0.065], got {edge_m!r}")
    pose = _vector("start_pose", start_pose, 7)
    center = _vector("center_m", center_m, 3)
    norm = np.linalg.norm(pose[3:])
    if abs(norm - 1) > 1e-3:
        raise ValueError(f"Expected a unit xyzw quaternion, got norm {norm}")

    axis = np.asarray(_OUTWARD[move[0]])
    offset = pose[:3] - center
    depth = offset @ axis
    if not edge_m / 6 + _ROUNDOFF_M < depth < edge_m / 2 - _ROUNDOFF_M:
        raise ValueError(
            f"Expected pad midpoint inside the {move[0]} layer, got axial offset {depth} m"
        )
    radius = np.linalg.norm(offset - depth * axis)
    if radius > _MAX_RADIUS_M + _ROUNDOFF_M:
        raise ValueError(
            f"Expected pad midpoint within {_MAX_RADIUS_M} m of the turn axis, got {radius} m"
        )

    # Singmaster clockwise turns are negative about the outward normal.
    angle = np.pi / 2 if move.endswith("'") else -np.pi / 2
    angles = np.linspace(0, angle, 19)[1:]
    turns = Rotation.from_rotvec(angles[:, None] * axis)
    positions = center + turns.apply(offset)
    orientations = turns * Rotation.from_quat(pose[3:])
    return np.column_stack((positions, orientations.as_quat())).tolist()

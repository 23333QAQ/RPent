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

"""Pad alignment and quarter turns for a stationary cube in right_base."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

_OUTWARD = {"U": (0, 0, 1), "R": (0, -1, 0)}
_MAX_CORRECTION_RAD = np.deg2rad(2.0)
_ALIGNMENT_COS = np.cos(np.deg2rad(5.0))
_MIN_PAD_SEPARATION_M = 0.020
_MAX_RADIUS_M = 0.008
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


def compensated_rotation(measured: Rotation) -> Rotation:
    """Limit the rotation vector from the nominal cube frame as in R2 twists."""
    angle = measured.magnitude()
    if angle <= _MAX_CORRECTION_RAD:
        return measured
    return Rotation.from_rotvec(measured.as_rotvec() * (_MAX_CORRECTION_RAD / angle))


def turn_axis(move: str, cube_rotation: Rotation) -> np.ndarray:
    """Return the selected face's outward unit normal in right_base."""
    if move not in ("U", "U'", "R", "R'"):
        raise ValueError(f"Expected U, U', R or R', got {move!r}")
    return cube_rotation.apply(_OUTWARD[move[0]])


def check_layer_positions(
    move: str, offsets: np.ndarray, edge_m: float, axis: np.ndarray
) -> None:
    """Require all right pad offsets to stay inside the layer near its axis."""
    depths = offsets @ axis
    if not np.all(
        (depths > edge_m / 6 + _ROUNDOFF_M) & (depths < edge_m / 2 - _ROUNDOFF_M)
    ):
        raise ValueError(
            f"Expected pad midpoint inside the {move[0]} layer, got axial offsets {depths} m"
        )
    radius = np.linalg.norm(offsets - np.outer(depths, axis), axis=1).max()
    if not radius <= _MAX_RADIUS_M + _ROUNDOFF_M:
        raise ValueError(
            f"Expected pad midpoint within {_MAX_RADIUS_M} m of the turn axis, got {radius} m"
        )


def check_pad_separation(
    left_xyz: np.ndarray, right_xyz: np.ndarray, cube_rotation: Rotation
) -> None:
    """Check pad midpoint clearance in the plane perpendicular to jaw closure."""
    delta = cube_rotation.inv().apply(right_xyz - left_xyz)
    separation = np.linalg.norm(delta[..., 1:], axis=-1).min()
    if not separation >= _MIN_PAD_SEPARATION_M:
        raise ValueError(
            f"Insufficient separation between pad midpoints in YZ: {separation:.4f} m"
        )


def plan_turn(
    move: str,
    start_pose: Sequence[float] | np.ndarray,
    center_m: Sequence[float] | np.ndarray,
    edge_m: float,
    *,
    cube_rotation: Rotation | None = None,
) -> list[list[float]]:
    """Plan a quarter turn of an already gripped layer in right_base.

    The left hand holds the remaining layers fixed. The caller verifies pad
    alignment, grip and clearance. The local front and top faces are -X and +Z.

    Args:
        move: U or R, optionally followed by an apostrophe to reverse it.
        start_pose: Right inner pad midpoint xyz in metres and xyzw quaternion.
        center_m: Cube centre xyz in metres.
        edge_m: Cube edge length in metres, between 0.045 and 0.065.
        cube_rotation: Planned cube-to-right_base rotation. Defaults to identity.

    Returns:
        Absolute midpoint poses at five-degree intervals, excluding the start.

    Raises:
        ValueError: If the move, geometry or starting pose is invalid.
    """
    axis = turn_axis(
        move, Rotation.identity() if cube_rotation is None else cube_rotation
    )
    if not isinstance(edge_m, Real) or not 0.045 <= edge_m <= 0.065:
        raise ValueError(f"Expected edge_m in [0.045, 0.065], got {edge_m!r}")
    pose = _vector("start_pose", start_pose, 7)
    center = _vector("center_m", center_m, 3)
    norm = np.linalg.norm(pose[3:])
    if abs(norm - 1) > 1e-3:
        raise ValueError(f"Expected a unit xyzw quaternion, got norm {norm}")

    offset = pose[:3] - center
    check_layer_positions(move, offset[None, :], edge_m, axis)

    # Singmaster clockwise turns are negative about the outward normal.
    angle = np.pi / 2 if move.endswith("'") else -np.pi / 2
    angles = np.linspace(0, angle, 19)[1:]
    turns = Rotation.from_rotvec(angles[:, None] * axis)
    positions = center + turns.apply(offset)
    orientations = turns * Rotation.from_quat(pose[3:])
    return np.column_stack((positions, orientations.as_quat())).tolist()


def check_left_pad(
    left_pad: Sequence[float] | np.ndarray,
    center_m: Sequence[float] | np.ndarray,
    edge_m: float,
    *,
    cube_rotation: Rotation | None = None,
) -> None:
    """Require the stationary body to be held on local +Y with local X closure."""
    left = _vector("left_pad", left_pad, 7)
    to_cube = Rotation.identity() if cube_rotation is None else cube_rotation.inv()
    offset = to_cube.apply(left[:3] - _vector("center_m", center_m, 3))
    axes = (to_cube * Rotation.from_quat(left[3:])).as_matrix()
    if (
        -axes[1, 2] < _ALIGNMENT_COS
        or abs(axes[0, 0]) < _ALIGNMENT_COS
        or abs(offset[0]) > 0.008
        or not edge_m / 6 < offset[1] < 0.040
        or not -0.040 < offset[2] < edge_m / 6
    ):
        raise ValueError(
            f"Left pad midpoint must hold the stationary body, got cube-frame offset {offset} m"
        )


def check_right_pad(move: str, right_pad: np.ndarray, cube_rotation: Rotation) -> None:
    """Check the approach normal and jaw direction against the observed edges."""
    axes = (cube_rotation.inv() * Rotation.from_quat(right_pad[3:])).as_matrix()
    closing = np.max(np.abs(axes[:2, 0])) if move[0] == "U" else abs(axes[0, 0])
    if (
        axes[:, 2] @ -np.asarray(_OUTWARD[move[0]]) < _ALIGNMENT_COS
        or closing < _ALIGNMENT_COS
    ):
        raise ValueError(
            "Expected the right approach normal to the selected face and jaws parallel to a cube edge"
        )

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

"""Offline checks for the dual-Franka pad trajectory in right_base."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.dual_franka.cube_geometry import check_left_pad, plan_turn

_CENTER = np.array([0.41, -0.26, 0.18])
_EDGE = 0.06
_TILT = Rotation.from_euler("xyz", [2, -2, 2.5], degrees=True)
_QUAT = Rotation.from_euler("x", 61, degrees=True).as_quat()
_START = np.r_[_CENTER + [0, 0, 0.02], _QUAT]


@pytest.mark.parametrize(
    ("move", "axis_offset", "step_deg", "front_after"),
    [
        ("U", [0, 0, 0.02], [0, 0, -5], [0, 1, 0]),
        ("U'", [0, 0, 0.02], [0, 0, 5], [0, -1, 0]),
        ("R", [0, -0.02, 0], [0, 5, 0], [0, 0, 1]),
        ("R'", [0, -0.02, 0], [0, -5, 0], [0, 0, -1]),
    ],
)
def test_turn_about_cube_axis(
    move: str, axis_offset: list[float], step_deg: list[int], front_after: list[int]
) -> None:
    pivot = _CENTER + axis_offset
    start = np.r_[pivot + [-0.002, 0, 0], _QUAT]
    path = plan_turn(move, start.tolist(), _CENTER.tolist(), _EDGE)
    assert isinstance(path, list)
    assert all(isinstance(pose, list) for pose in path)
    poses = np.vstack([start, *path])
    assert poses.shape == (19, 7)
    np.testing.assert_allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0)

    orientations = Rotation.from_quat(poses[:, 3:])
    increments = orientations[1:] * orientations[:-1].inv()
    np.testing.assert_allclose(
        np.rad2deg(increments.as_rotvec()), np.tile(step_deg, (18, 1)), atol=1e-10
    )
    # The gripped point has constant coordinates in the rotating pad frame.
    local = orientations.inv().apply(poses[:, :3] - pivot)
    np.testing.assert_allclose(local, np.tile([-0.002, 0, 0], (19, 1)), atol=1e-12)
    np.testing.assert_allclose(poses[-1, :3], pivot + 0.002 * np.array(front_after))


@pytest.mark.parametrize("move", ["U", "U'", "R", "R'"])
def test_tilt_rotates_the_whole_arc_about_the_cube_center(move: str) -> None:
    # Each starting radius is 3.9 mm in the cube frame but over 4 mm in right_base.
    offset = [-0.0039, 0, 0.02] if move[0] == "U" else [0.0039, -0.02, 0]
    reference = np.asarray(
        plan_turn(move, np.r_[_CENTER + offset, _QUAT], _CENTER, _EDGE)
    )
    start = np.r_[
        _CENTER + _TILT.apply(offset), (_TILT * Rotation.from_quat(_QUAT)).as_quat()
    ]
    poses = np.asarray(plan_turn(move, start, _CENTER, _EDGE, cube_rotation=_TILT))
    np.testing.assert_allclose(
        poses[:, :3],
        _CENTER + _TILT.apply(reference[:, :3] - _CENTER),
        atol=1e-12,
        rtol=0,
    )
    expected = _TILT * Rotation.from_quat(reference[:, 3:])
    error = expected.inv() * Rotation.from_quat(poses[:, 3:])
    np.testing.assert_allclose(error.magnitude(), 0, atol=1e-12)


@pytest.mark.parametrize(("x_m", "yaw_deg"), [(0.0085, 0), (0, -6)])
def test_left_pad_limits_apply_in_cube_frame(x_m: float, yaw_deg: int) -> None:
    axes = _TILT * Rotation.from_euler("ZX", [yaw_deg, 90], degrees=True)
    pad = np.r_[_CENTER + _TILT.apply([x_m, 0.025, 0]), axes.as_quat()]
    check_left_pad(pad, _CENTER, _EDGE)
    with pytest.raises(ValueError, match="stationary"):
        check_left_pad(pad, _CENTER, _EDGE, cube_rotation=_TILT)


@pytest.mark.parametrize("edge", [0.045, 0.065])
def test_centered_turn_preserves_position(edge: float) -> None:
    poses = np.asarray(plan_turn("U", _START, _CENTER, edge))
    np.testing.assert_allclose(poses[:, :3], np.tile(_START[:3], (18, 1)))


def test_eight_mm_radial_limit() -> None:
    start = _START.copy()
    start[0] += 0.008
    assert len(plan_turn("U", start, _CENTER, _EDGE)) == 18
    start[0] += 0.000001
    with pytest.raises(ValueError, match="turn axis"):
        plan_turn("U", start, _CENTER, _EDGE)


@pytest.mark.parametrize("move", ["", "F", "U2", "R U", "u", "R "])
def test_reject_unsupported_move(move: str) -> None:
    with pytest.raises(ValueError, match="Expected U"):
        plan_turn(move, _START, _CENTER, _EDGE)


@pytest.mark.parametrize("edge", [0.0449, 0.0651, np.inf, np.nan])
def test_reject_invalid_edge(edge: float) -> None:
    with pytest.raises(ValueError, match="edge_m"):
        plan_turn("U", _START, _CENTER, edge)


@pytest.mark.parametrize("depth", [-0.02, 0, 0.01, 0.03, 0.04])
def test_reject_midpoint_outside_right_layer(depth: float) -> None:
    start = np.r_[_CENTER + [0, -depth, 0], _QUAT]
    with pytest.raises(ValueError, match="inside the R layer"):
        plan_turn("R'", start, _CENTER, _EDGE)


@pytest.mark.parametrize(
    ("pose", "center", "message"),
    [
        (_START[:6], _CENTER, "start_pose"),
        (_START[None, :], _CENTER, "start_pose"),
        (np.r_[np.nan, _START[1:]], _CENTER, "start_pose"),
        (np.r_[_START[:6], np.inf], _CENTER, "start_pose"),
        (np.r_[_START[:3], np.zeros(4)], _CENTER, "unit xyzw"),
        (np.r_[_START[:3], 1.01 * _QUAT], _CENTER, "unit xyzw"),
        (_START, _CENTER[:2], "center_m"),
        (_START, np.array([0, 0, np.nan]), "center_m"),
    ],
)
def test_reject_invalid_inputs(
    pose: np.ndarray, center: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        plan_turn("U", pose, center, _EDGE)

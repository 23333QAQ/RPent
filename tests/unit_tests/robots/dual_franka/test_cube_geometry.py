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

from robots.dual_franka.cube_geometry import plan_turn

_CENTER = np.array([0.41, -0.26, 0.18])
_EDGE = 0.06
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


@pytest.mark.parametrize("edge", [0.045, 0.065])
def test_centered_turn_preserves_position(edge: float) -> None:
    poses = np.asarray(plan_turn("U", _START, _CENTER, edge))
    np.testing.assert_allclose(poses[:, :3], np.tile(_START[:3], (18, 1)))


def test_four_mm_radial_limit() -> None:
    start = _START.copy()
    start[0] += 0.004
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

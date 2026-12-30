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

"""Geometry and failure cases of the right-hand cube approach."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.dual_franka.cube_approach import plan_approach
from robots.dual_franka.cube_feedback import ee_to_pad, pad_to_ee
from robots.dual_franka.cube_geometry import plan_turn

_CENTER = np.array([0.45, 0.25, 0.21])
_BOUNDS = np.array([[0.30, -0.80, 0.0], [0.80, 0.80, 0.70]])
_START = np.r_[
    0.46,
    -0.03,
    0.18,
    Rotation.from_euler("xyz", [176, 10, -26], degrees=True).as_quat(),
]


def _left(edge: float) -> np.ndarray:
    return np.r_[
        _CENTER + [0, edge / 3, -edge / 6],
        Rotation.from_euler("x", 90, degrees=True).as_quat(),
    ]


@pytest.mark.parametrize("move", ["U", "U'", "R", "R'"])
@pytest.mark.parametrize(
    ("edge", "width"), [(0.045, 0.085), (0.055, 0.084), (0.065, 0.085)]
)
def test_approach_keeps_open_and_closed_pads_inside_layer(
    move: str, edge: float, width: float
) -> None:
    path = plan_approach(
        move, _START.tolist(), width, _left(edge), _CENTER, edge, _BOUNDS
    )
    poses = np.vstack([_START, *path])
    assert np.all((poses[:, :3] >= _BOUNDS[0]) & (poses[:, :3] <= _BOUNDS[1]))
    distance = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
    rotations = Rotation.from_quat(poses[:, 3:])
    angles = (rotations[1:] * rotations[:-1].inv()).magnitude()
    assert distance.max() <= 0.010 + 1e-12
    assert angles.max() <= np.deg2rad(5) + 1e-12
    assert np.all((distance > 1e-9) | (angles > 1e-9))
    assert np.all((poses[1:, 3:] * poses[:-1, 3:]).sum(axis=1) > 0)
    assert np.all(poses[1:, 2][angles > 1e-9] > _CENTER[2] + 0.12)
    assert np.all(distance[angles > 1e-9] < 1e-9)

    toward_cube = np.array([0, 0, -1] if move[0] == "U" else [0, 1, 0])
    last = np.diff(poses[-10:, :3], axis=0)
    assert np.all(last @ toward_cube > 0)
    assert distance[-9:].max() <= 0.005 + 1e-12
    np.testing.assert_allclose(np.cross(last, toward_cube), 0, atol=1e-12)
    open_pad = ee_to_pad(path[-1], width)
    axes = Rotation.from_quat(open_pad[3:]).as_matrix()
    np.testing.assert_allclose(axes[:, 2], toward_cube, atol=1e-12)
    assert abs(axes[0, 0]) == pytest.approx(1)
    closed_pad = ee_to_pad(path[-1], edge)
    np.testing.assert_allclose(
        (open_pad[:3] + closed_pad[:3]) / 2, _CENTER - toward_cube * edge / 3
    )
    for gap in (width, edge + 0.003, edge, edge - 0.003):
        grasp = ee_to_pad(path[-1], gap)
        assert len(plan_turn(move, grasp, _CENTER, edge)) == 18


@pytest.mark.parametrize("move", ["U", "R"])
def test_tilted_approach_follows_face_normal(move: str) -> None:
    cube = Rotation.from_euler("xyz", [2, -2, 2.5], degrees=True)
    edge, width = 0.055, 0.085
    left = np.r_[
        _CENTER + cube.apply([-0.0039, edge / 3, -edge / 6]),
        (cube * Rotation.from_euler("x", 90, degrees=True)).as_quat(),
    ]
    path = plan_approach(
        move, _START, width, left, _CENTER, edge, _BOUNDS, cube_rotation=cube
    )
    normal = cube.apply([0, 0, 1] if move == "U" else [0, -1, 0])
    steps = np.diff(np.asarray(path)[-10:, :3], axis=0)
    assert np.all(steps @ normal < 0)
    np.testing.assert_allclose(np.cross(steps, normal), 0, atol=1e-12)
    opened = ee_to_pad(path[-1], width)
    closed = ee_to_pad(path[-1], edge)
    axes = Rotation.from_quat(opened[3:]).as_matrix()
    np.testing.assert_allclose(axes[:, 2], -normal, atol=1e-12)
    assert abs(axes[:, 0] @ cube.apply([1, 0, 0])) == pytest.approx(1)
    np.testing.assert_allclose(
        (opened[:3] + closed[:3]) / 2, _CENTER + normal * edge / 3, atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("yaw", [0, 180])
def test_already_aligned_open_hand_does_not_spin(yaw: int) -> None:
    pose = Rotation.from_euler("x", 180, degrees=True) * Rotation.from_euler(
        "z", yaw, degrees=True
    )
    start = pad_to_ee(np.r_[_START[:3], pose.as_quat()], 0.085)
    start[3:] = (-np.array(start[3:])).tolist()
    path = plan_approach("U", start, 0.085, _left(0.055), _CENTER, 0.055, _BOUNDS)
    np.testing.assert_allclose(
        np.asarray(path)[:, 3:], np.tile(start[3:], (len(path), 1)), atol=1e-12
    )


def test_preflight_checks_lift_even_when_start_and_grip_fit() -> None:
    bounds = _BOUNDS.copy()
    bounds[1, 2] = 0.32
    with pytest.raises(ValueError, match="outside workspace"):
        plan_approach("U", _START, 0.085, _left(0.055), _CENTER, 0.055, bounds)


def test_rejects_interference_with_upper_left_grasp() -> None:
    left = _left(0.055)
    left[:3] = _CENTER + [0, 0.011, 0.008]
    with pytest.raises(ValueError, match="separation"):
        plan_approach("U", _START, 0.085, left, _CENTER, 0.055, _BOUNDS)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"move": "F"}, "Expected U"),
        ({"width_m": 0.070}, "open right"),
        ({"edge_m": 0.08}, "edge_m"),
        ({"start_ee": np.r_[_CENTER, _START[3:]]}, "clear"),
        ({"start_ee": np.r_[_START[:3], np.zeros(4)]}, "unit xyzw"),
        ({"center_m": [np.nan, 0, 0]}, "centre"),
        ({"left_pad": np.r_[_CENTER, _left(0.055)[3:]]}, "stationary"),
        ({"bounds": np.full((2, 3), np.nan)}, "bounds"),
    ],
)
def test_rejects_unsupported_start(change: dict, message: str) -> None:
    args = {
        "move": "U",
        "start_ee": _START,
        "width_m": 0.085,
        "left_pad": _left(0.055),
        "center_m": _CENTER,
        "edge_m": 0.055,
        "bounds": _BOUNDS,
    }
    with pytest.raises(ValueError, match=message):
        plan_approach(**(args | change))

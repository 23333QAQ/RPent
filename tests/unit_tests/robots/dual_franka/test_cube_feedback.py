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

"""Offline tests of dual Franka arm and Robotiq state conversion."""

import numpy as np
import pytest

from robots.dual_franka.cube_feedback import pad_to_ee, read_grasp


def _arm(width: float, pose: list[float]) -> dict:
    return {
        "tcp_pose_frame": "right_base",
        "tcp_pose": np.array(pose),
        "gripper_max_width": 0.085,
        "gripper_position": width,
        "gripper_feedback": {
            "ok": True,
            "gACT": 1,
            "gSTA": 3,
            "gGTO": 1,
            "fault": 0,
            "gOBJ": 2,
            "contact": "closing",
            "width_m": width,
        },
    }


@pytest.fixture
def state() -> dict:
    """Known EE poses for a vertical left pad axis and horizontal right axis."""
    return {
        "coordinate_frame": "right_base",
        "joint_health": {"left": {"status": "ok"}, "right": {"status": "ok"}},
        "left_arm": _arm(0.054, [0.4, 0, 0.2, 0, 0, -0.3826834324, 0.9238795325]),
        "right_arm": _arm(
            0.051,
            [0.3, 0.1, 0.25, -0.2705980501, 0.6532814824, -0.2705980501, 0.6532814824],
        ),
    }


def test_grasp_uses_both_measured_widths_and_already_aligned_left_pose(
    state: dict,
) -> None:
    state["left_arm"]["raw_tcp_pose"] = np.zeros(7)
    grasp = read_grasp(state, 0.051)
    np.testing.assert_allclose(
        grasp.left, [0.4, 0, 0.24889411765, 0, 0, 0, 1], atol=1e-9
    )
    np.testing.assert_allclose(
        grasp.right, [0.3496, 0.1, 0.25, 0, 2**-0.5, 0, 2**-0.5], atol=1e-9
    )
    assert grasp.right_width_m == 0.051
    command = pad_to_ee(grasp.right, grasp.right_width_m)
    assert isinstance(command, list)
    np.testing.assert_allclose(command, state["right_arm"]["tcp_pose"], atol=1e-9)


@pytest.mark.parametrize(("width", "ee_z"), [(0, 0.1384), (0.085, 0.1584)])
def test_stroke_endpoints_have_calibrated_depth(width: float, ee_z: float) -> None:
    command = pad_to_ee([0.3, 0.1, 0.2, 0, 0, 0, 1], width)
    np.testing.assert_allclose(
        command, [0.3, 0.1, ee_z, 0, 0, -0.3826834324, 0.9238795325]
    )


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("has_errors", True),
        ("controller_fault", "stopped"),
        ("tcp_pose_frame", "left_base"),
        ("tcp_pose", [0] * 6),
        ("tcp_pose", [0] * 7),
        ("tcp_pose", [0, 0, 0, 0, 0, 0, 0.5]),
        ("tcp_pose", [np.inf, 0, 0, 0, 0, 0, 1]),
        ("tcp_pose", [0, 0, 0, 0, 0, np.nan, 1]),
        ("gripper_max_width", 0.08),
        ("gripper_position", 0.05),
        ("gripper_feedback", None),
    ],
)
def test_invalid_arm_state_blocks_grasp(
    state: dict, side: str, field: str, value: object
) -> None:
    state[f"{side}_arm"][field] = value
    with pytest.raises(ValueError, match=side):
        read_grasp(state, 0.051)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ok", False),
        ("gACT", 0),
        ("gSTA", 1),
        ("gGTO", 0),
        ("fault", 9),
        ("gOBJ", 3),
        ("contact", "opening"),
        ("width_m", 0.054001),
        ("width_m", 0.047999),
        ("width_m", np.nan),
        ("width_m", None),
    ],
)
def test_unverified_contact_is_rejected(state: dict, field: str, value: object) -> None:
    arm = state["right_arm"]
    arm["gripper_feedback"][field] = value
    arm["gripper_position"] = arm["gripper_feedback"]["width_m"]
    with pytest.raises(ValueError, match="right"):
        read_grasp(state, 0.051)


@pytest.mark.parametrize("status", ["warning", "critical", "unknown", None])
def test_both_health_reports_are_required(state: dict, status: str | None) -> None:
    state["joint_health"]["left"]["status"] = status
    with pytest.raises(ValueError, match="left joint_health"):
        read_grasp(state, 0.051)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ok", False),
        ("controller_fault", "reflex"),
        ("gripper_fault", "offline"),
        ("coordinate_frame", None),
        ("joint_health", {}),
    ],
)
def test_rpc_errors_or_missing_state_are_rejected(
    state: dict, key: str, value: object
) -> None:
    state[key] = value
    with pytest.raises(ValueError):
        read_grasp(state, 0.051)


@pytest.mark.parametrize("width", [np.nan, np.inf, -0.001, 0.086])
def test_bad_dimensions_are_rejected(state: dict, width: float) -> None:
    with pytest.raises(ValueError, match="edge_m"):
        read_grasp(state, width)
    with pytest.raises(ValueError, match="width_m"):
        pad_to_ee(state["right_arm"]["tcp_pose"], width)


def test_bad_command_pose_is_rejected() -> None:
    with pytest.raises(ValueError, match="unit xyzw"):
        pad_to_ee([0, 0, 0, 0, 0, 0, 3], 0.051)


@pytest.mark.parametrize("field", ["ok", "fault", "gOBJ", "gGTO", "width_m", "contact"])
def test_checked_hand_fields_are_required(state: dict, field: str) -> None:
    del state["left_arm"]["gripper_feedback"][field]
    with pytest.raises(ValueError, match="left"):
        read_grasp(state, 0.051)


def test_boolean_is_not_a_width(state: dict) -> None:
    with pytest.raises(ValueError, match="width_m"):
        pad_to_ee(state["right_arm"]["tcp_pose"], False)

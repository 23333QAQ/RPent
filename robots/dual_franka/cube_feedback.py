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

"""Checked Robotiq contact and Franka end-effector poses for cube turns."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

from robots.dual_franka.cube_hold import LeftHoldReference
from rpent.spatial.transforms import invert_transform, pose_to_se3, se3_to_pose

_STROKE_M = 0.085
_WIDTH_TOLERANCE_M = 0.003
_FLANGE_TO_EE = pose_to_se3(
    [0, 0, 0.1034, 0, 0, -math.sin(math.pi / 8), math.cos(math.pi / 8)],
    quat_order="xyzw",
)


@dataclass(frozen=True)
class Grasp:
    """Inner pad midpoints in right_base (xyz metres, xyzw) and measured jaw gaps."""

    left: np.ndarray
    right: np.ndarray
    right_width_m: float
    left_width_m: float


def _pose_matrix(pose: object, name: str) -> np.ndarray:
    values = np.asarray(pose)
    if (
        values.shape != (7,)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Expected {name} with 7 finite numbers, got {pose!r}")
    norm = np.linalg.norm(values[3:])
    if abs(norm - 1) > 1e-3:
        raise ValueError(f"Expected unit xyzw in {name}, got norm {norm}")
    return pose_to_se3(values, quat_order="xyzw")


def flange_pad_xyz(width_m: float) -> list[float]:
    """Return the harness pad midpoint in the flange frame for a measured gap."""
    return [0.0, 0.0, 0.165 - 0.020 * width_m / _STROKE_M]


def check_native_state(side: str, state: dict[str, object]) -> None:
    """Require the configured FR3 tool transform and a stationary arm."""
    if state.get("ok") is not True:
        raise ValueError(f"Unable to read {side} native state: {state.get('error')}")
    transform = np.asarray(state.get("f_t_ee"))
    if (
        transform.shape != (4, 4)
        or transform.dtype.kind not in "iuf"
        or not np.allclose(transform, _FLANGE_TO_EE, atol=1e-5, rtol=0)
    ):
        raise ValueError(
            f"Unexpected {side} F_T_EE for the dual FR3 harness: {transform}"
        )
    raw = _record(state.get("raw_base_state"), f"{side} native state")
    dq = np.asarray(raw.get("joint_velocities"))
    if dq.shape != (7,) or dq.dtype.kind not in "iuf" or not np.all(np.abs(dq) < 0.015):
        raise ValueError(f"Expected stationary {side} joints, got {dq} rad/s")


def _ee_from_pad(width_m: float) -> np.ndarray:
    """Return inverse(F_T_EE) @ F_T_pad for the dual Franka harness.

    F_T_EE rotates -45 degrees about flange Z and translates 103.4 mm
    along it. Pad axes match the flange (+X closing, +Z approach).
    Flange-to-pad depth interpolates from 165 mm closed to 145 mm open.
    """
    flange_from_pad = np.eye(4)
    flange_from_pad[:3, 3] = flange_pad_xyz(width_m)
    return invert_transform(_FLANGE_TO_EE) @ flange_from_pad


def ee_to_pad(ee_pose: Sequence[float] | np.ndarray, width_m: float) -> np.ndarray:
    """Return the pad frame in right_base at the measured jaw opening."""
    if not 0 <= width_m <= _STROKE_M:
        raise ValueError(f"Invalid Robotiq width {width_m} m")
    return se3_to_pose(
        _pose_matrix(ee_pose, "tcp_pose") @ _ee_from_pad(width_m), quat_order="xyzw"
    )


def pad_to_ee(pad_pose: Sequence[float] | np.ndarray, width_m: float) -> list[float]:
    """Convert a pad midpoint target to an absolute move_pose target.

    Args:
        pad_pose: Inner pad midpoint in right_base (xyz metres, xyzw).
        width_m: Measured jaw gap in metres.

    Returns:
        Franka O_T_EE in right_base (xyz metres, xyzw).

    Raises:
        ValueError: If the pose or jaw gap is invalid.
    """
    if (
        isinstance(width_m, bool)
        or not isinstance(width_m, Real)
        or not 0 <= width_m <= _STROKE_M
    ):
        raise ValueError(f"Expected width_m in [0, {_STROKE_M}], got {width_m!r}")
    base_from_pad = _pose_matrix(pad_pose, "pad_pose")
    base_from_ee = base_from_pad @ invert_transform(_ee_from_pad(width_m))
    return se3_to_pose(base_from_ee, quat_order="xyzw").tolist()


def _record(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"Expected a {name} record, got {type(value).__name__}")
    return value


def _check_controller(record: dict[str, object], name: str) -> None:
    for flag in ("controller_fault", "gripper_fault", "has_errors"):
        if record.get(flag):
            raise ValueError(f"{name} reported {flag}={record[flag]!r}")
    if record.get("ok", True) is not True:
        raise ValueError(f"Expected successful {name}, got {record.get('error')!r}")


def _checked_width(
    arm: dict[str, object], side: str, edge_m: float, opened: bool
) -> float:
    feedback = _record(arm.get("gripper_feedback"), f"{side} gripper_feedback")
    if feedback.get("ok") is not True:
        raise ValueError(
            f"Unverified {side} gripper feedback: {feedback.get('error')!r}"
        )
    required = {
        "fault": 0,
        "gACT": 1,
        "gSTA": 3,
        "gGTO": 1,
        "gOBJ": 3 if opened else 2,
        "contact": None if opened else "closing",
    }
    for key, expected in required.items():
        observed = feedback.get(key)
        if (
            key not in feedback
            or not isinstance(observed, type(expected))
            or isinstance(observed, bool)
            or observed != expected
        ):
            raise ValueError(f"Expected {side} {key}={expected!r}, got {observed!r}")
    stroke = arm.get("gripper_max_width")
    if not isinstance(stroke, Real) or stroke != _STROKE_M:
        raise ValueError(f"Expected {side} 2F-85 stroke {_STROKE_M} m, got {stroke!r}")
    width = feedback.get("width_m")
    if opened:
        if not isinstance(width, Real) or not 0.084 <= width <= _STROKE_M:
            raise ValueError(f"Expected open right hand at 84–85 mm, got {width!r} m")
    elif (
        not isinstance(width, Real)
        or not 0 < width <= _STROKE_M
        or abs(width - edge_m) > _WIDTH_TOLERANCE_M + 1e-12
    ):
        raise ValueError(
            f"Expected {side} width_m within 3 mm of {edge_m} m, got {width!r}"
        )
    position = arm.get("gripper_position")
    if not isinstance(position, Real) or position != width:
        raise ValueError(
            f"Expected {side} gripper_position {width} m, got {position!r}"
        )
    return float(width)


def read_grasp(
    state: dict[str, object],
    edge_m: float,
    *,
    right_open: bool = False,
    left_hold: LeftHoldReference | None = None,
) -> Grasp:
    """Validate one dual-arm get_robot_state sample and recover both pad poses.

    Args:
        state: External dual Franka RPC state with measured 2F-85 feedback.
        edge_m: Cube edge length in metres.
        right_open: Require a fully open right hand for approach.
        left_hold: Fixed left reference for the current cube rig.

    Returns:
        Grasp in right_base. The service already converts the left TCP pose.

    Raises:
        ValueError: If either pose, controller, joint health or grip is unverified.
    """
    if not isinstance(edge_m, Real) or not 0 < edge_m <= _STROKE_M:
        raise ValueError(f"Expected edge_m in (0, {_STROKE_M}], got {edge_m!r}")
    state = _record(state, "robot state")
    _check_controller(state, "robot state")
    frame = state.get("coordinate_frame")
    if frame != "right_base":
        raise ValueError(f"Expected coordinate_frame right_base, got {frame!r}")
    health = _record(state.get("joint_health"), "joint_health")

    def read_arm(side: str) -> tuple[np.ndarray, float]:
        arm = _record(state.get(f"{side}_arm"), f"{side}_arm")
        _check_controller(arm, side)
        report = _record(health.get(side), f"joint_health.{side}")
        if side == "left" and left_hold is not None:
            left_hold.check(report, arm)
        elif report.get("status") != "ok":
            raise ValueError(
                f"Expected {side} joint_health ok, got {report.get('status')!r}"
            )
        frame = arm.get("tcp_pose_frame")
        if frame != "right_base":
            raise ValueError(
                f"Expected {side} tcp_pose_frame right_base, got {frame!r}"
            )
        width = _checked_width(arm, side, edge_m, side == "right" and right_open)
        try:
            return ee_to_pad(arm.get("tcp_pose"), width), width
        except ValueError as exc:
            raise ValueError(f"Invalid {side} tcp_pose: {exc}") from exc

    left, left_width = read_arm("left")
    right, width = read_arm("right")
    return Grasp(left, right, width, left_width)

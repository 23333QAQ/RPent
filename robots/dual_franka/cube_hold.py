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

"""Task 528 left-hand reference, independent of the server's reset target."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np


def _number(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"Expected finite {name}, got {value!r}")
    return float(value)


def _joints(value: object, name: str) -> tuple[float, ...]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (tuple, list)) or len(value) != 7:
        raise ValueError(f"Expected seven joint angles for {name}, got {value!r}")
    return tuple(_number(angle, name) for angle in value)


@dataclass(frozen=True)
class LeftHoldReference:
    """Check a fixed left grasp against native-pose-v2 joint telemetry."""

    positions: tuple[float, ...]
    reset: tuple[float, ...]
    tolerance: float
    thresholds: dict[str, float]

    @classmethod
    def from_rig(cls, data: dict[str, Any]) -> LeftHoldReference | None:
        """Read the optional cube reference once, before connecting to the rig."""
        if "cube" not in data:
            return None
        try:
            cube = data["cube"]
            positions = _joints(cube["left_hold_q_rad"], "cube.left_hold_q_rad")
            reset = _joints(data["workspace"]["joint_reset_qpos"][0], "left reset")
            tolerance = _number(cube["max_hold_drift_rad"], "cube.max_hold_drift_rad")
            left = data["joint_health"]["thresholds"]["left"]
            keys = (
                "drift_l2",
                "q1",
                "q3",
                "min_joint_margin",
                "sigma_min",
                "condition_number",
            )
            thresholds = {
                key: _number(left[key], key)
                for name in keys
                for key in (f"warning_{name}", f"critical_{name}")
            }
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Incomplete left cube hold configuration: {exc}") from exc
        if (
            not 0
            < tolerance
            <= thresholds["warning_drift_l2"]
            < thresholds["critical_drift_l2"]
        ):
            raise ValueError(
                f"Invalid cube.max_hold_drift_rad or drift thresholds: {tolerance}"
            )
        return cls(positions, reset, tolerance, thresholds)

    def check(self, report: dict[str, Any], arm: dict[str, Any]) -> float:
        """Return hold drift in radians or reject incomplete or unhealthy feedback."""
        q = _joints(report.get("q"), "left q")
        measured = _joints(arm.get("arm_joint_position"), "left arm_joint_position")
        if not np.allclose(measured, q, rtol=0, atol=1e-5):
            raise ValueError("Left joint telemetry disagrees with joint_health")
        drift = math.dist(measured, self.positions)
        if drift > self.tolerance:
            raise ValueError(
                f"Left hold drift {drift:.5f} rad exceeds {self.tolerance} rad"
            )
        nominal = _joints(report.get("nominal_q"), "left nominal_q")
        reset_drift = _number(report.get("drift_l2"), "left drift_l2")
        # V2 formats the reason before rounding its float32 norm for the wire.
        reset_delta = np.subtract(measured, self.reset, dtype=np.float32)
        raw_drift = float(np.linalg.norm(reset_delta))
        if (
            not np.allclose(nominal, self.reset, rtol=0, atol=1e-5)
            or abs(raw_drift - reset_drift) > 1e-5
        ):
            raise ValueError(
                "Left reset reference or reported joint drift disagrees with the rig"
            )
        expected = "ok"
        for level in ("warning", "critical"):
            if raw_drift > self.thresholds[f"{level}_drift_l2"]:
                expected = level
        reasons = report.get("reasons")
        expected_reasons = [] if expected == "ok" else [f"drift_l2={raw_drift:.4g}"]
        if report.get("status") != expected or reasons != expected_reasons:
            raise ValueError(
                f"Unexpected left joint_health {report.get('status')!r}: {reasons}"
            )

        # A critical reset drift masks warning-level reasons in the V2 summary.
        native = report.get("native")
        if (
            not isinstance(native, dict)
            or not {"robot_mode", "has_errors"} <= native.keys()
        ):
            raise ValueError(f"Missing left native health summary: {native!r}")
        # RLinf's FrankaRobotState supplies q and dq, but no SDK mode/error pair.
        # The V2 summary explicitly represents both unavailable fields as null.
        if native["robot_mode"] is None and native["has_errors"] is None:
            if "robot_mode" in arm or "has_errors" in arm:
                raise ValueError("Left arm state disagrees with the V2 native summary")
        elif (
            native["robot_mode"] not in ("RobotMode.Idle", "Idle", "1")
            or native["has_errors"] is not False
        ):
            raise ValueError(f"Expected idle left controller, got {native!r}")
        dq = _joints(arm.get("arm_joint_velocity"), "left arm_joint_velocity")
        if max(map(abs, dq)) >= 0.015:
            raise ValueError(f"Expected stationary left joints, got {dq} rad/s")
        for key in (
            "joint_contact",
            "cartesian_contact",
            "joint_collision",
            "cartesian_collision",
        ):
            if native.get(key) is not False:
                raise ValueError(f"Expected left {key}=False, got {native.get(key)!r}")
        for key in ("current_errors", "last_motion_errors"):
            if native.get(key) != []:
                raise ValueError(f"Expected no left {key}, got {native.get(key)!r}")
        metrics = {"q1": q[0], "q3": q[2]}
        for key in ("min_joint_margin", "sigma_min", "condition_number"):
            metrics[key] = _number(report.get(key), key)
        for key, value in metrics.items():
            for level in ("warning", "critical"):
                limit = self.thresholds[f"{level}_{key}"]
                # Fail closed at the reported precision of the telemetry.
                if (
                    value >= limit
                    if key in ("q1", "condition_number")
                    else value <= limit
                ):
                    raise ValueError(
                        f"Left {key}={value} reached {level} limit {limit}"
                    )
        return drift

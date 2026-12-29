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

"""One right-hand cube turn with a stationary left holder on a dual FR3 rig."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from scipy.spatial.transform import Rotation

from robots.dual_franka.cube_feedback import (
    Grasp,
    check_native_state,
    flange_pad_xyz,
    pad_to_ee,
    read_grasp,
)
from robots.dual_franka.cube_geometry import plan_turn
from robots.dual_franka.env_client import DualFrankaEnvClient
from robots.dual_franka.tasks import CUBE_MOVES
from rpent.spatial.cube_state import CubeState, invert_moves, parse_moves
from rpent.utils.rpc.http_rpc import HttpRpcClient

_SYNTHETIC_CENTER = (0.5, 0.2875, 0.25)
_DEFAULT_EDGE_M = 0.055
_POSITION_M = 0.002
_ROTATION_RAD = 0.025


def compile_moves(moves: str) -> dict[str, Any]:
    """Apply supported turns to a solved reference cube without commanding a robot."""
    tokens = parse_moves(moves)
    if not tokens or any(move not in CUBE_MOVES for move in tokens):
        raise ValueError(f"Expected quarter turns of U or R, got {moves!r}")
    cube = CubeState()
    cube.apply_moves(tokens)
    return {
        "moves": tokens,
        "inverse": invert_moves(tokens),
        "facelets_from_solved": cube.to_facelet_string(),
        "turns_require_separate_runs": True,
    }


def _workspace(config: str) -> np.ndarray:
    import yaml

    with Path(config).expanduser().open() as stream:
        data = yaml.safe_load(stream)
    try:
        robot = data["robot"]
        hands = [robot["arms"][side]["gripper"]["type"] for side in ("left", "right")]
        limits = data["joint_health"]["position_limits"]
        transform = np.asarray(
            data["perception"]["base_frames"]["T_right_base_left_base"]["matrix"],
            dtype=float,
        )
        bounds = np.asarray(
            [data["workspace"][f"ee_pose_limit_{end}"] for end in ("min", "max")],
            dtype=float,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid dual FR3 rig file {config}: {exc}") from exc
    if (
        robot.get("single_node") is not True
        or hands != ["rpent_robotiq_2f85"] * 2
        or limits != "fr3_5_9"
    ):
        raise ValueError(
            f"Expected single-node FR3 with two 2F-85 hands, got {hands}, {limits}"
        )
    expected = np.eye(4)
    expected[1, 3] = 0.575
    if transform.shape != (4, 4) or not np.allclose(transform, expected, atol=1e-6):
        raise ValueError(
            f"Expected a 0.575 m left base offset along +Y, got {transform}"
        )
    if (
        bounds.shape != (2, 2, 6)
        or not np.isfinite(bounds).all()
        or np.any(bounds[0] >= bounds[1])
    ):
        raise ValueError(f"Invalid dual-arm EE limits in {config}")
    return bounds[:, 1, :3]


def _check_meta(meta: dict[str, Any]) -> None:
    required = {
        "ok": True,
        "supports_move_pose": True,
        "lento_protocol": "native-pose-v2",
        "arms": ["left", "right"],
        "action_dim": 20,
        "per_arm_dim": 10,
        "joint_position_limits": "fr3_5_9",
        "supports_gripper_reactivation": ["left", "right"],
        "controller_fault": None,
        "gripper_fault": None,
    }
    for key, value in required.items():
        if key not in meta or meta[key] != value:
            raise ValueError(
                f"Expected server {key}={value!r}, got {meta.get(key, 'missing')!r}"
            )


def _read_start(env: DualFrankaEnvClient, edge_m: float) -> Grasp:
    grip = read_grasp(env.get_robot_state(), edge_m)
    for side, width in (("left", grip.left_width_m), ("right", grip.right_width_m)):
        check_native_state(side, env.get_native_state(side, flange_pad_xyz(width)))
    return grip


def _check_tracking(
    grasp: Grasp, initial: Grasp, target: list[float] | np.ndarray
) -> None:
    for side, actual, expected in (
        ("left", grasp.left, initial.left),
        ("right", grasp.right, target),
    ):
        delta = np.linalg.norm(actual[:3] - expected[:3])
        angle = (
            Rotation.from_quat(actual[3:]).inv() * Rotation.from_quat(expected[3:])
        ).magnitude()
        if delta > _POSITION_M or angle > _ROTATION_RAD:
            raise ValueError(
                f"{side} pad tracking error {delta:.5f} m, {angle:.4f} rad"
            )
    for side, width, start in (
        ("left", grasp.left_width_m, initial.left_width_m),
        ("right", grasp.right_width_m, initial.right_width_m),
    ):
        if abs(width - start) > 0.001:
            raise ValueError(f"{side} grip changed from {start} to {width} m")


@dataclass
class CubeRun:
    """Own one attempt and keep the execution count separate from the plan."""

    move: str
    mode: str
    center_m: tuple[float, float, float]
    edge_m: float
    endpoint: str | None = None
    bounds: np.ndarray | None = None
    status: str = field(init=False, default="ready")
    verified_steps: int = field(init=False, default=0)
    plan: dict[str, Any] = field(init=False, default_factory=dict)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> CubeRun:
        """Validate CLI options before loading any service or creating a client."""
        if args.dashboard or args.explore or args.planner == "flash" or args.flash_plan:
            raise ValueError(
                "Cube task 528 requires a single evaluation through the CLI"
            )
        mode = args.cube_mode or "offline"
        move = args.cube_move or "U"
        edge = _DEFAULT_EDGE_M if args.cube_edge_m is None else args.cube_edge_m
        if not 0.045 <= edge <= 0.065:
            raise ValueError(f"Expected --cube-edge-m in [0.045, 0.065], got {edge}")
        center = args.cube_center_m
        if center is not None and (len(center) != 3 or not np.isfinite(center).all()):
            raise ValueError(f"Expected finite --cube-center-m X Y Z, got {center}")
        if mode == "offline":
            if args.env_endpoint or args.robot_config:
                raise ValueError(
                    "Offline mode does not accept --env-endpoint or --robot-config"
                )
            return cls(move, mode, tuple(center or _SYNTHETIC_CENTER), edge)
        if not args.env_endpoint or not args.robot_config or center is None:
            raise ValueError(
                f"{mode} requires --env-endpoint, --robot-config and --cube-center-m"
            )
        endpoint = urlsplit(args.env_endpoint)
        if (
            endpoint.scheme != "http"
            or endpoint.hostname not in {"127.0.0.1", "localhost"}
            or not endpoint.port
            or endpoint.path not in ("", "/")
            or endpoint.username
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError(
                "Expected a local external server at http://127.0.0.1:PORT"
            )
        return cls(
            move,
            mode,
            tuple(center),
            edge,
            args.env_endpoint,
            _workspace(args.robot_config),
        )

    def prompt_vars(self) -> dict[str, str]:
        """Bind the planner to the exact direction chosen by the operator."""
        return {
            "cube_mode": self.mode,
            "cube_move": self.move,
            "cube_tool": "twist_top" if self.move[0] == "U" else "twist_side",
        }

    def _prepare(self, grip: Grasp) -> None:
        pads = plan_turn(self.move, grip.right, self.center_m, self.edge_m)
        outward = np.array([0, 0, 1] if self.move[0] == "U" else [0, -1, 0])
        axes = Rotation.from_quat(grip.right[3:]).as_matrix()
        limit = np.cos(np.deg2rad(5))
        closing = (
            np.max(np.abs(axes[:2, 0])) if self.move[0] == "U" else abs(axes[0, 0])
        )
        if axes[:, 2] @ -outward < limit or closing < limit:
            raise ValueError(
                "Expected the right approach normal to the selected face and jaws parallel to a cube edge"
            )
        left_offset = grip.left[:3] - self.center_m
        left_axes = Rotation.from_quat(grip.left[3:]).as_matrix()
        if (
            -left_axes[1, 2] < limit
            or abs(left_axes[0, 0]) < limit
            or abs(left_offset[0]) > 0.004
            or not self.edge_m / 6 < left_offset[1] < self.edge_m / 2
            or not -self.edge_m / 2 < left_offset[2] < self.edge_m / 6
        ):
            raise ValueError(
                f"Left pad midpoint must hold the stationary body, got offset {left_offset} m"
            )
        targets = [pad_to_ee(pad, grip.right_width_m) for pad in pads]
        if self.bounds is not None:
            positions = np.asarray(
                [
                    pad_to_ee(grip.right, grip.right_width_m),
                    *targets,
                ]
            )[:, :3]
            if np.any(positions < self.bounds[0]) or np.any(positions > self.bounds[1]):
                raise ValueError("Right EE trajectory exceeds configured XYZ bounds")
        self.plan = {
            "move": self.move,
            "mode": self.mode,
            "coordinate_frame": "right_base",
            "center_m": list(self.center_m),
            "edge_m": self.edge_m,
            "left_pad_xyzw": grip.left.tolist(),
            "right_pad_start_xyzw": grip.right.tolist(),
            "left_width_m": grip.left_width_m,
            "right_width_m": grip.right_width_m,
            "right_pad_targets_xyzw": pads,
            "right_ee_targets_xyzw": targets,
            "symbolic_reference": compile_moves(self.move),
        }

    def _offline(self) -> None:
        center = np.array(self.center_m)
        top = self.move[0] == "U"
        direction = np.array([0, 0, 1] if top else [0, -1, 0])
        rotation = Rotation.from_euler("x", 180 if top else -90, degrees=True)
        right = np.r_[center + direction * self.edge_m / 3, rotation.as_quat()]
        left = np.r_[
            center + np.array([0, self.edge_m / 3, -self.edge_m / 6]),
            Rotation.from_euler("x", 90, degrees=True).as_quat(),
        ]
        self._prepare(Grasp(left, right, self.edge_m, self.edge_m))

    def attempt(
        self, ask: Callable[[str], str | None], check_cancelled: Callable[[], None]
    ) -> None:
        """Attempt one plan or turn. Any interruption consumes this run."""
        if self.status != "ready":
            raise RuntimeError(f"One attempt per run, current status is {self.status}")
        self.status = "stopped"
        check_cancelled()
        if self.mode == "offline":
            self._offline()
            self.status = "simulated"
            return
        if (
            self.mode not in {"preview", "execute"}
            or self.endpoint is None
            or self.bounds is None
        ):
            raise ValueError("Expected a configured preview or execute run")
        with closing(HttpRpcClient(self.endpoint, prefer_msgpack=False)) as rpc:
            env = DualFrankaEnvClient(rpc, reset_on_connect=False)
            _check_meta(env.meta)
            grip = _read_start(env, self.edge_m)
            self._prepare(grip)
            if self.mode == "preview":
                self.status = "previewed"
                return
            check_cancelled()
            approval = f"TURN {self.move}"
            answer = ask(
                f"Physical right-hand {self.move} on {self.endpoint}, 90 degrees in 18 steps. "
                f"Centre {self.center_m} m in right_base, edge {self.edge_m} m. "
                "The left controller actively holds its pose. "
                "Verify calibration, both grips, clearances and emergency stop. "
                f"Type {approval} to move: "
            )
            if answer != approval:
                raise RuntimeError("Operator did not approve the physical turn")
            check_cancelled()
            current = _read_start(env, self.edge_m)
            _check_tracking(current, grip, grip.right)
            self._prepare(current)
            for target, pad in zip(
                self.plan["right_ee_targets_xyzw"],
                self.plan["right_pad_targets_xyzw"],
                strict=True,
            ):
                check_cancelled()
                result = env.move_pose(
                    "right",
                    target,
                    pos_tolerance_m=_POSITION_M,
                    rot_tolerance_rad=_ROTATION_RAD,
                )
                if (
                    result.get("ok") is not True
                    or result.get("arm") != "right"
                    or result.get("coordinate_frame") != "right_base"
                ):
                    raise RuntimeError(
                        f"Unverified right arm command at step {self.verified_steps + 1}"
                    )
                feedback = read_grasp(result["robot_state"], self.edge_m)
                _check_tracking(feedback, current, pad)
                self.verified_steps += 1
            check_cancelled()
            verdict = ask(
                f"Inspect the actual cube. Type success only if {self.move} turned exactly one layer by 90 degrees: "
            )
            self.status = "operator_verified" if verdict == "success" else "unverified"


def main() -> None:
    """Write a synthetic turn plan to stdout without connecting to a server."""
    parser = argparse.ArgumentParser(
        description="Plan one synthetic Franka cube turn offline."
    )
    parser.add_argument("--move", choices=CUBE_MOVES, default="U")
    parser.add_argument("--edge-m", type=float, default=_DEFAULT_EDGE_M)
    args = parser.parse_args()
    run = CubeRun(args.move, "offline", _SYNTHETIC_CENTER, args.edge_m)
    run.attempt(lambda _: None, lambda: None)
    sys.stdout.write(json.dumps(run.plan, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

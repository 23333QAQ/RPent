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
    ee_to_pad,
    flange_pad_xyz,
    pad_to_ee,
    read_grasp,
)
from robots.dual_franka.cube_geometry import (
    check_layer_positions,
    check_left_pad,
    check_pad_separation,
    check_right_pad,
    compensated_rotation,
    plan_turn,
    turn_axis,
)
from robots.dual_franka.cube_hold import LeftHoldReference
from robots.dual_franka.env_client import DualFrankaEnvClient
from robots.dual_franka.tasks import CUBE_MOVES
from rpent.spatial.cube_state import CubeState, invert_moves, parse_moves
from rpent.spatial.transforms import pose_to_se3
from rpent.utils.rpc.http_rpc import HttpRpcClient

_SYNTHETIC_CENTER = (0.5, 0.2875, 0.25)
_DEFAULT_EDGE_M = 0.055
_POSITION_M = 0.005
_ROTATION_RAD = 0.04
# Between-capture slip gate: looser than motion tracking to absorb vision noise.
_SLIP_POSITION_M = 0.010
_SLIP_ROTATION_RAD = np.deg2rad(10)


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


def _read_rig(config: str) -> tuple[np.ndarray, LeftHoldReference | None]:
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
    return bounds[:, 1, :3], LeftHoldReference.from_rig(data)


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
    center_m: tuple[float, float, float] | None
    edge_m: float
    endpoint: str | None = None
    bounds: np.ndarray | None = None
    config: str | None = None
    vision: str | None = None
    auto_grasp: bool = False
    left_hold: LeftHoldReference | None = None
    approach_steps: int = field(init=False, default=0)
    status: str = field(init=False, default="ready")
    verified_steps: int = field(init=False, default=0)
    plan: dict[str, Any] = field(init=False, default_factory=dict)
    _cube_rotation: Rotation = field(init=False, default_factory=Rotation.identity)
    _initial_pose: tuple[np.ndarray, Rotation] | None = field(init=False, default=None)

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
        if (mode == "offline" or center is not None) and (
            args.cube_vision or args.cube_auto_grasp
        ):
            raise ValueError(
                "Camera options require preview or execute without --cube-center-m"
            )
        if mode == "offline":
            if args.env_endpoint or args.robot_config:
                raise ValueError(
                    "Offline mode does not accept --env-endpoint or --robot-config"
                )
            return cls(move, mode, tuple(center or _SYNTHETIC_CENTER), edge)
        if not args.env_endpoint or not args.robot_config:
            raise ValueError(f"{mode} requires --env-endpoint and --robot-config")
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
        bounds, left_hold = _read_rig(args.robot_config)
        return cls(
            move,
            mode,
            tuple(center) if center is not None else None,
            edge,
            args.env_endpoint,
            bounds,
            left_hold=left_hold,
            config=args.robot_config,
            vision=(args.cube_vision or "rgbd") if center is None else None,
            auto_grasp=bool(args.cube_auto_grasp),
        )

    def prompt_vars(self) -> dict[str, str]:
        """Bind the planner to the exact direction chosen by the operator."""
        return {
            "cube_mode": self.mode,
            "cube_move": self.move,
            "cube_tool": "twist_top" if self.move[0] == "U" else "twist_side",
        }

    def _check_pad_path(
        self, left: np.ndarray, right: np.ndarray, positions: np.ndarray
    ) -> None:
        """Check the same physical path against each contributing pose and the fusion."""
        poses = {"fused": (self.center_m, self._cube_rotation)}
        if self.vision == "foundationpose":
            for name, view in self.plan["localization"]["views"].items():
                poses[name] = (
                    view["center_m"],
                    Rotation.from_quat(view["rotation_xyzw"]),
                )
        for name, (center, rotation) in poses.items():
            try:
                check_left_pad(left, center, self.edge_m, cube_rotation=rotation)
                check_right_pad(self.move, right, rotation)
                check_pad_separation(left[:3], positions, rotation)
                check_layer_positions(
                    self.move,
                    positions - center,
                    self.edge_m,
                    turn_axis(self.move, rotation),
                )
            except ValueError as exc:
                raise ValueError(f"{name} cube geometry: {exc}") from exc

    def _prepare(self, grip: Grasp) -> None:
        if self.center_m is None:
            raise ValueError("Missing cube localization")
        rotation = compensated_rotation(self._cube_rotation)
        pads = plan_turn(
            self.move, grip.right, self.center_m, self.edge_m, cube_rotation=rotation
        )
        # The compensation cap must not hide a bad grasp or an off-axis arc.
        check_right_pad(self.move, grip.right, rotation)
        right_xyz = np.vstack([grip.right, *pads])[:, :3]
        self._check_pad_path(grip.left, grip.right, right_xyz)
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
            **self.plan,
            "move": self.move,
            "mode": self.mode,
            "coordinate_frame": "right_base",
            "center_m": list(self.center_m),
            "cube_rotation_xyzw": self._cube_rotation.as_quat().tolist(),
            "compensated_rotation_xyzw": rotation.as_quat().tolist(),
            "turn_axis_right_base": turn_axis(self.move, rotation).tolist(),
            "edge_m": self.edge_m,
            "left_pad_xyzw": grip.left.tolist(),
            "right_pad_start_xyzw": grip.right.tolist(),
            "left_width_m": grip.left_width_m,
            "right_width_m": grip.right_width_m,
            "right_pad_targets_xyzw": pads,
            "right_ee_targets_xyzw": targets,
            "symbolic_reference": compile_moves(self.move),
        }

    def _locate(self, env: DualFrankaEnvClient) -> None:
        from robots.dual_franka.cube_vision import locate_cube

        if not self.config or not self.vision:
            raise ValueError(
                "Automatic cube localization requires a configured camera rig"
            )
        seed = None
        if self.vision == "foundationpose" and self._initial_pose is not None:
            seed = pose_to_se3(
                np.r_[self.center_m, self._cube_rotation.as_quat()], quat_order="xyzw"
            )
        report = locate_cube(
            env, self.config, self.edge_m, self.vision, previous_pose=seed
        )
        self.plan["localization"] = report
        measured = tuple(report["center_m"])
        blockers = list(report["blockers"])
        if blockers:
            raise ValueError(
                f"Cube centre {measured} m cannot be used: " + " / ".join(blockers)
            )
        center = np.asarray(measured)
        quat = np.asarray(report["rotation_xyzw"])
        if (
            report["coordinate_frame"] != "right_base"
            or center.shape != (3,)
            or quat.shape != (4,)
            or not np.isfinite(center).all()
            or not np.isfinite(quat).all()
            or abs(np.linalg.norm(quat) - 1) > 1e-3
        ):
            raise ValueError(
                f"Expected a finite right_base cube pose, got {center}, {quat}"
            )
        observed = Rotation.from_quat(quat)
        if self._initial_pose is None:
            self._initial_pose = (center, observed)
        else:
            # Check both incremental slip and total drift before limiting compensation.
            previous = (np.asarray(self.center_m), self._cube_rotation)
            for origin, reference in (self._initial_pose, previous):
                if np.linalg.norm(center - origin) > _SLIP_POSITION_M:
                    raise ValueError(f"Cube moved from {origin} to {measured} m")
                angle = (reference.inv() * observed).magnitude()
                if angle > _SLIP_ROTATION_RAD:
                    raise ValueError(
                        f"Cube rotated by {angle:.4f} rad between captures "
                        f"(limit {_SLIP_ROTATION_RAD:.4f} rad)"
                    )
        self.center_m = measured
        self._cube_rotation = observed

    def _read_start(
        self, env: DualFrankaEnvClient, *, right_open: bool = False
    ) -> Grasp:
        grip = read_grasp(
            env.get_robot_state(),
            self.edge_m,
            right_open=right_open,
            left_hold=self.left_hold,
        )
        for side, width in (("left", grip.left_width_m), ("right", grip.right_width_m)):
            check_native_state(side, env.get_native_state(side, flange_pad_xyz(width)))
        return grip

    def _move(
        self, env: DualFrankaEnvClient, target: list[float], *, right_open: bool = False
    ) -> Grasp:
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
                f"Unverified right arm command at {target}: "
                f"ok={result.get('ok')!r}, arm={result.get('arm')!r}, "
                f"frame={result.get('coordinate_frame')!r}, "
                f"error={result.get('final_error_m')} m, "
                f"{result.get('final_error_rad')} rad, "
                f"steps={result.get('steps_used')}"
            )
        return read_grasp(
            result["robot_state"],
            self.edge_m,
            right_open=right_open,
            left_hold=self.left_hold,
        )

    def _approach(
        self,
        env: DualFrankaEnvClient,
        ask: Callable[[str], str | None],
        check_cancelled: Callable[[], None],
    ) -> Grasp:
        from robots.dual_franka.cube_approach import plan_approach

        if env.meta.get("supports_set_gripper_width") is not True:
            raise ValueError("Automatic grasp requires a width-controlled right hand")
        start = self._read_start(env, right_open=True)
        rotation = compensated_rotation(self._cube_rotation)
        targets = plan_approach(
            self.move,
            pad_to_ee(start.right, start.right_width_m),
            start.right_width_m,
            start.left,
            self.center_m,
            self.edge_m,
            self.bounds,
            cube_rotation=rotation,
        )
        width = self.edge_m - 0.003
        self.plan.update(
            {
                "right_approach_ee_xyzw": targets,
                "approach_axis_right_base": turn_axis(self.move, rotation).tolist(),
                "approach_center_m": list(self.center_m),
                "right_target_gap_m": width,
            }
        )

        def check_closure(open_grip: Grasp, final_ee: list[float]) -> Grasp:
            # Recheck the approved endpoint against the latest unclipped pose.
            open_pad = ee_to_pad(final_ee, open_grip.right_width_m)
            self._check_pad_path(open_grip.left, open_pad, open_pad[None, :3])
            predicted = Grasp(
                open_grip.left,
                ee_to_pad(final_ee, self.edge_m),
                self.edge_m,
                open_grip.left_width_m,
            )
            self._prepare(predicted)
            return predicted

        predicted = check_closure(start, targets[-1])
        if self.mode == "preview":
            return predicted
        check_cancelled()
        if (
            ask(
                f"Approach {self.move} at {self.center_m} m in right_base with the open "
                f"right hand in {len(targets)} steps. Left holds. Check calibration, full "
                "path clearance and emergency stop. No link collision checking. "
                f"Type APPROACH {self.move}: "
            )
            != f"APPROACH {self.move}"
        ):
            raise RuntimeError("Right-hand approach not approved")
        check_cancelled()
        self._locate(env)
        current = self._read_start(env, right_open=True)
        _check_tracking(current, start, start.right)
        check_closure(current, targets[-1])
        for target in targets:
            check_cancelled()
            current = self._move(env, target, right_open=True)
            _check_tracking(current, start, ee_to_pad(target, start.right_width_m))
            self.approach_steps += 1

        check_cancelled()
        if (
            ask(
                f"Verify only the selected layer is between the right pads. Close toward {width:.4f} m. Type GRIP {self.move}: "
            )
            != f"GRIP {self.move}"
        ):
            raise RuntimeError("Right-hand grip not approved")
        check_cancelled()
        self._locate(env)
        current = self._read_start(env, right_open=True)
        _check_tracking(current, start, ee_to_pad(targets[-1], start.right_width_m))
        check_closure(current, pad_to_ee(current.right, current.right_width_m))
        check_cancelled()
        result = env.set_gripper_width("right", width_m=width)
        if (
            result.get("ok") is not True
            or result.get("arm") != "right"
            or result.get("target_width_m") != width
        ):
            raise RuntimeError("Unverified right hand closure")
        closed = self._read_start(env)
        expected = Grasp(
            start.left,
            ee_to_pad(targets[-1], closed.right_width_m),
            closed.right_width_m,
            start.left_width_m,
        )
        _check_tracking(closed, expected, expected.right)
        return closed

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
            if self.vision:
                self._locate(env)
            if self.auto_grasp:
                if self.vision is None:
                    raise ValueError("Automatic grasp requires camera localization")
                grip = self._approach(env, ask, check_cancelled)
            else:
                grip = self._read_start(env)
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
            if self.vision:
                self._locate(env)
            current = self._read_start(env)
            _check_tracking(current, grip, grip.right)
            self._prepare(current)
            for target, pad in zip(
                self.plan["right_ee_targets_xyzw"],
                self.plan["right_pad_targets_xyzw"],
                strict=True,
            ):
                check_cancelled()
                feedback = self._move(env, target)
                _check_tracking(feedback, current, pad)
                self.verified_steps += 1
            check_cancelled()
            verdict = ask(
                f"Inspect the actual cube. Type success only if {self.move} turned exactly one layer by 90 degrees: "
            )
            self.status = "operator_verified" if verdict == "success" else "unverified"


def main() -> None:
    """Print a synthetic plan or run a read-only camera or hardware check."""
    parser = argparse.ArgumentParser(
        description="Inspect one Franka cube turn without moving hardware."
    )
    parser.add_argument("--move", dest="cube_move", choices=CUBE_MOVES, default="U")
    parser.add_argument(
        "--edge-m", dest="cube_edge_m", type=float, default=_DEFAULT_EDGE_M
    )
    parser.add_argument(
        "--mode", choices=("offline", "locate", "preview"), default="offline"
    )
    parser.add_argument("--robot-config")
    parser.add_argument("--env-endpoint")
    parser.add_argument("--cube-vision", choices=("rgbd", "foundationpose"))
    parser.add_argument("--cube-auto-grasp", action="store_true")
    parser.set_defaults(
        dashboard=False,
        explore=False,
        planner=None,
        flash_plan=None,
        cube_center_m=None,
    )
    args = parser.parse_args()
    args.cube_mode = "preview" if args.mode == "locate" else args.mode
    try:
        run = CubeRun.from_args(args)
        if args.mode == "locate":
            from robots.dual_franka.cube_vision import locate_cube

            with closing(HttpRpcClient(run.endpoint, prefer_msgpack=False)) as rpc:
                env = DualFrankaEnvClient(rpc, reset_on_connect=False)
                _check_meta(env.meta)
                result = locate_cube(env, run.config, run.edge_m, run.vision)
                state = env.get_robot_state()
                result["joint_health"] = {
                    side: {
                        key: state["joint_health"][side][key]
                        for key in ("status", "reasons")
                    }
                    for side in ("left", "right")
                }
                if run.left_hold is not None:
                    try:
                        drift = run.left_hold.check(
                            state["joint_health"]["left"], state["left_arm"]
                        )
                    except ValueError as exc:
                        result["left_hold"] = {"status": "blocked", "reason": str(exc)}
                    else:
                        result["left_hold"] = {
                            "status": "ok",
                            "drift_l2_rad": drift,
                            "max_hold_drift_rad": run.left_hold.tolerance,
                        }
        else:
            run.attempt(lambda _: None, lambda: None)
            result = run.plan
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{args.mode} stopped: {exc}\n")
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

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

"""Exercise a complete Franka cube turn against an isolated HTTP peer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from threading import Thread

import numpy as np
import pytest

from robots.dual_franka import robot_spec
from robots.dual_franka.cube import CubeRun, compile_moves
from robots.dual_franka.cube_feedback import pad_to_ee
from robots.dual_franka.tasks import CUBE_MOVES
from robots.r2.cube_state import CubeState
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.rpc.http_rpc import HttpRpcServer


def _args(*extra: str, task: str = "528") -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    robot_spec.get_robot_spec().add_cli_args(parser, use_dashboard=False)
    parser.set_defaults(
        dashboard=False,
        explore=False,
        planner="api",
        output_dir=None,
        memory_dir=None,
        tui=False,
    )
    return parser.parse_args(["--task-id", task, *extra])


def _toolkit(args, tmp_path, answers=()):
    spec = robot_spec.get_robot_spec()
    config = spec.parse_config(args)
    events = NullDashboardEventSink()
    owned, runtime = spec.init_runtime(args, tmp_path, events, None)
    assert owned == []
    replies = iter(answers)
    return robot_spec.get_toolkit(
        runtime_kwargs=runtime,
        config=config,
        dashboard_events=events,
        state_output_dir=tmp_path,
        operator_input=lambda prompt, check: next(replies, None),
    )


@pytest.mark.parametrize("move", CUBE_MOVES)
def test_offline_task_exposes_one_direction_and_no_generic_motion(tmp_path, move):
    toolkit = _toolkit(_args("--cube-move", move), tmp_path)
    selected = "twist_top" if move.startswith("U") else "twist_side"
    assert {tool.name for tool in toolkit.list_tools()} == {
        "compile_moves",
        "view_env_state",
        "finish",
        selected,
    }
    finish = {"status": "success", "summary": "offline plan"}
    assert toolkit.execute_tool("finish", finish).is_error
    observed = toolkit.execute_tool(selected, {}).data
    assert observed["status"] == "simulated"
    assert observed["verified_motion_steps"] == 0
    path = json.loads(Path(observed["plan_path"]).read_text())
    assert len(path["right_ee_targets_xyzw"]) == 18
    assert path["move"] == move
    assert toolkit.execute_tool("finish", finish).data["_finish"]
    assert toolkit.execute_tool(selected, {}).is_error
    toolkit.close()


def test_compiler_matches_r2_reference_and_rejects_unsupported_faces():
    assert (
        compile_moves("R U U' R'")["facelets_from_solved"]
        == CubeState().to_facelet_string()
    )
    assert compile_moves("U R'")["inverse"] == ["R", "U'"]
    for bad in ("", "F", "U2", "B R", "x"):
        with pytest.raises(ValueError):
            compile_moves(bad)


@pytest.mark.parametrize(
    "flags",
    [
        ("--cube-mode", "execute"),
        ("--cube-mode", "preview"),
        ("--cube-edge-m", "nan"),
        ("--cube-edge-m", "0"),
        ("--cube-center-m", "nan", "0", "0"),
        ("--env-endpoint", "http://localhost:1"),
    ],
)
def test_incomplete_or_mixed_mode_rejected_before_runtime(flags):
    with pytest.raises(ValueError):
        robot_spec.get_robot_spec().parse_config(_args(*flags))


def test_cube_options_cannot_fall_back_to_task_zero():
    with pytest.raises(ValueError, match="528"):
        robot_spec.get_robot_spec().parse_config(
            _args("--cube-mode", "offline", task="0")
        )


def _hand(z, rotation, y=0.2875):
    return {
        "tcp_pose_frame": "right_base",
        "tcp_pose": pad_to_ee([0.5, y, z, *rotation], 0.055),
        "gripper_position": 0.055,
        "gripper_max_width": 0.085,
        "gripper_feedback": {
            "ok": True,
            "gGTO": 1,
            "gACT": 1,
            "gSTA": 3,
            "fault": 0,
            "gOBJ": 2,
            "contact": "closing",
            "width_m": 0.055,
        },
    }


class _Peer:
    def __init__(self):
        self.meta = {
            "ok": True,
            "explicit_reset_only": True,
            "supports_move_pose": True,
            "arms": ["left", "right"],
            "supports_gripper_reactivation": ["left", "right"],
            "controller_fault": None,
            "gripper_fault": None,
            "action_dim": 20,
            "per_arm_dim": 10,
            "lento_protocol": "native-pose-v2",
            "joint_position_limits": "fr3_5_9",
        }
        self.state = {
            "coordinate_frame": "right_base",
            "joint_health": {"left": {"status": "ok"}, "right": {"status": "ok"}},
            "left_arm": _hand(0.2405, [2**-0.5, 0, 0, 2**-0.5], 0.306),
            "right_arm": _hand(0.268, [1, 0, 0, 0]),
        }
        self.calls = []
        self.fault = ""

    def dispatch(self, method, args, kwargs):
        self.calls.append(method)
        assert not args
        if method == "env.get_env_meta":
            return self.meta
        if method == "env.get_robot_state":
            if self.fault == "moved" and self.calls.count(method) == 2:
                self.state["left_arm"]["tcp_pose"][0] += 0.006
            return self.state
        if method == "env.get_native_state":
            assert kwargs["arm"] in ("left", "right")
            np.testing.assert_allclose(
                kwargs["pad"], [0, 0, 0.165 - 0.020 * 0.055 / 0.085]
            )
            c = 2**-0.5
            mount = [[c, c, 0, 0], [-c, c, 0, 0], [0, 0, 1, 0.1034], [0, 0, 0, 1]]
            if self.fault == "mount" and kwargs["arm"] == "left":
                mount[2][3] = 0.1
            speed = 0.1 if self.fault == "moving" and kwargs["arm"] == "right" else 0
            return {
                "ok": True,
                "f_t_ee": mount,
                "raw_base_state": {"joint_velocities": [speed] * 7},
            }
        assert method == "env.move_pose"
        assert kwargs["arm"] == "right"
        assert 0 < kwargs["pos_tolerance_m"] <= 0.005
        assert 0 < kwargs["rot_tolerance_rad"] < np.deg2rad(5)
        if self.fault == "timeout":
            raise TimeoutError("lost reply")
        if self.fault != "stale":
            self.state["right_arm"]["tcp_pose"] = kwargs["target_pose_xyzw"]
        if self.fault == "drift":
            self.state["left_arm"]["tcp_pose"][0] += 0.006
        if self.fault == "hold_drift":
            left = _left_report(offset=0.03)
            self.state["joint_health"]["left"] = left
            self.state["left_arm"]["arm_joint_position"] = left["q"]
        if self.fault == "released":
            self.state["right_arm"]["gripper_feedback"]["gOBJ"] = 3
        return {
            "ok": self.fault != "rejected",
            "coordinate_frame": "right_base",
            "arm": "right",
            "robot_state": self.state,
        }


@pytest.fixture
def rig(tmp_path):
    peer = _Peer()
    path = tmp_path / "test.yaml"
    transform = np.eye(4)
    transform[1, 3] = 0.575
    path.write_text(
        json.dumps(
            {
                "robot": {
                    "single_node": True,
                    "arms": {
                        side: {"gripper": {"type": "rpent_robotiq_2f85"}}
                        for side in ("left", "right")
                    },
                },
                "perception": {
                    "base_frames": {
                        "T_right_base_left_base": {"matrix": transform.tolist()}
                    }
                },
                "joint_health": {"position_limits": "fr3_5_9"},
                "workspace": {
                    "ee_pose_limit_min": [[0.3, -0.8, 0, -3.15, -3.15, -3.15]] * 2,
                    "ee_pose_limit_max": [[0.8, 0.8, 0.7, 3.15, 3.15, 3.15]] * 2,
                },
            }
        )
    )
    with HttpRpcServer(("127.0.0.1", 0), peer.dispatch) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield (
                peer,
                _args(
                    "--cube-mode",
                    "execute",
                    "--robot-config",
                    str(path),
                    "--env-endpoint",
                    f"http://127.0.0.1:{server.server_port}",
                    "--cube-center-m",
                    "0.50",
                    "0.2875",
                    "0.25",
                ),
            )
        finally:
            server.shutdown()
            thread.join()


def _left_report(offset=0.0):
    q = [-0.13442 + offset, 0.41336, 0.04741, -2.31154, -1.64922, 1.56006, 1.11488]
    reset = [0.0681, 0.1548, -0.0377, -2.1714, -0.0263, 2.3060, -1.4592]
    drift = np.subtract(q, reset)
    norm = float(np.linalg.norm(drift))
    return {
        "status": "critical",
        "reasons": [f"drift_l2={norm:.4g}"],
        "q": q,
        "nominal_q": reset,
        "drift_l2": round(norm, 5),
        "drift_from_nominal": drift.round(5).tolist(),
        "max_abs_drift": 2.57408,
        "min_joint_margin": 0.76546,
        "worst_margin_joint": 4,
        "condition_number": 8.2504,
        "sigma_min": 0.22516,
        "native": {
            "robot_mode": "RobotMode.Idle",
            "has_errors": False,
            "current_errors": [],
            "last_motion_errors": [],
            "joint_contact": False,
            "cartesian_contact": False,
            "joint_collision": False,
            "cartesian_collision": False,
        },
    }


@pytest.fixture
def holding_rig(rig):
    peer, args = rig
    left = _left_report()
    peer.state["joint_health"]["left"] = left
    peer.state["left_arm"]["arm_joint_position"] = np.asarray(left["q"])
    peer.state["left_arm"]["arm_joint_velocity"] = np.zeros(7)
    path = Path(args.robot_config)
    config = json.loads(path.read_text())
    config["workspace"]["joint_reset_qpos"] = [
        left["nominal_q"],
        [-0.0973, 0.1881, 0.0126, -2.1071, 0.0018, 2.3003, 1.5573],
    ]
    config["joint_health"]["thresholds"] = {
        "left": {
            "warning_drift_l2": 2.4,
            "critical_drift_l2": 3.1,
            "warning_q1": 1.7,
            "critical_q1": 2.1,
            "warning_q3": -1.6,
            "critical_q3": -2.1,
            "warning_condition_number": 75.0,
            "critical_condition_number": 100.0,
            "warning_sigma_min": 0.03,
            "critical_sigma_min": 0.02,
            "warning_min_joint_margin": 0.45,
            "critical_min_joint_margin": 0.25,
        }
    }
    config["cube"] = {"left_hold_q_rad": left["q"], "max_hold_drift_rad": 0.02}
    path.write_text(json.dumps(config))
    return peer, args


@pytest.mark.parametrize("mode", ["preview", "execute"])
def test_hold_reference_is_scoped_to_configured_runs(holding_rig, mode):
    peer, args = holding_rig
    args.cube_mode = mode
    path = Path(args.robot_config)
    original = path.read_text()
    run = CubeRun.from_args(args)
    answers = iter(["TURN U", "success"])
    run.attempt(lambda _: next(answers), lambda: None)
    assert run.status == ("previewed" if mode == "preview" else "operator_verified")
    assert peer.calls.count("env.move_pose") == (0 if mode == "preview" else 18)
    assert peer.state["joint_health"]["left"] == _left_report()
    assert path.read_text() == original

    config = json.loads(original)
    del config["cube"]
    path.write_text(json.dumps(config))
    peer.calls.clear()
    with pytest.raises(ValueError, match="left joint_health"):
        CubeRun.from_args(args).attempt(lambda _: "TURN U", lambda: None)
    assert "env.move_pose" not in peer.calls


@pytest.mark.parametrize(
    "fault", ["contact", "previous", "sigma", "margin", "extra", "right", "hold_drift"]
)
def test_hold_reference_preserves_other_stops(holding_rig, fault):
    peer, args = holding_rig
    health = peer.state["joint_health"]
    left = health["left"]
    if fault == "contact":
        left["native"]["joint_contact"] = True
    elif fault == "previous":
        left["native"]["last_motion_errors"] = ["joint_reflex"]
    elif fault == "sigma":
        left["sigma_min"] = 0.025
    elif fault == "margin":
        left["min_joint_margin"] = 0.35
    elif fault == "extra":
        left["reasons"].append("controller_error")
    elif fault == "right":
        health["right"] = {"status": "critical", "reasons": ["drift_l2=3.2"]}
    else:
        peer.fault = fault
    run = CubeRun.from_args(args)
    with pytest.raises(ValueError):
        run.attempt(lambda _: "TURN U", lambda: None)
    assert run.status == "stopped" and run.verified_steps == 0
    assert peer.calls.count("env.move_pose") == (1 if fault == "hold_drift" else 0)


def test_rlinf_holder_requires_stationary_consistent_joint_data(holding_rig):
    peer, args = holding_rig
    args.cube_mode = "preview"
    report = peer.state["joint_health"]["left"]
    report["native"].update(robot_mode=None, has_errors=None)
    run = CubeRun.from_args(args)
    run.attempt(lambda _: None, lambda: None)
    assert run.status == "previewed"
    arm = peer.state["left_arm"]
    arm["arm_joint_velocity"][3] = 0.02
    with pytest.raises(ValueError, match="stationary left"):
        CubeRun.from_args(args).attempt(lambda _: None, lambda: None)
    arm["arm_joint_velocity"][3] = 0
    arm["arm_joint_position"][0] += 0.001
    with pytest.raises(ValueError, match="disagrees"):
        CubeRun.from_args(args).attempt(lambda _: None, lambda: None)
    assert "env.move_pose" not in peer.calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("robot_mode", "RobotMode.Reflex"),
        ("has_errors", True),
        ("current_errors", ["joint_reflex"]),
        ("cartesian_collision", True),
    ],
)
def test_hold_reference_does_not_clear_native_faults(holding_rig, field, value):
    peer, args = holding_rig
    peer.state["joint_health"]["left"]["native"][field] = value
    with pytest.raises(ValueError):
        CubeRun.from_args(args).attempt(lambda _: "TURN U", lambda: None)
    assert "env.move_pose" not in peer.calls


def test_hold_reference_keeps_fci_fault_as_a_hard_stop(holding_rig):
    peer, args = holding_rig
    peer.meta["controller_fault"] = "left: FCI state read failed: Net Exception"
    run = CubeRun.from_args(args)
    with pytest.raises(ValueError, match="FCI state read failed"):
        run.attempt(lambda _: "TURN U", lambda: None)
    assert peer.calls == ["env.get_env_meta"]


def test_malformed_hold_reference_rejected_before_connection(holding_rig):
    peer, args = holding_rig
    path = Path(args.robot_config)
    config = json.loads(path.read_text())
    config["cube"]["left_hold_q_rad"].pop()
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        CubeRun.from_args(args)
    assert not peer.calls


def test_preview_does_not_issue_actions(rig, tmp_path):
    peer, args = rig
    args.cube_mode = "preview"
    toolkit = _toolkit(args, tmp_path)
    result = toolkit.execute_tool("twist_top", {})
    assert result.data["status"] == "previewed"
    assert result.data["planned_steps"] == 18
    assert peer.calls == [
        "env.get_env_meta",
        "env.get_robot_state",
        "env.get_native_state",
        "env.get_native_state",
    ]
    toolkit.close()


@pytest.mark.parametrize("verdict", ["success", "failure", None])
def test_external_turn_requires_independent_operator_verdict(rig, tmp_path, verdict):
    peer, args = rig
    toolkit = _toolkit(args, tmp_path, ["TURN U", verdict])
    result = toolkit.execute_tool("twist_top", {})
    assert result.data["verified_motion_steps"] == 18, result.data
    assert toolkit.solved() is (verdict == "success")
    assert result.is_error is (verdict != "success")
    assert toolkit.execute_tool("twist_top", {}).is_error
    toolkit.close()
    assert (
        peer.calls
        == ["env.get_env_meta"]
        + ["env.get_robot_state", "env.get_native_state", "env.get_native_state"] * 2
        + ["env.move_pose"] * 18
    )


@pytest.mark.parametrize(
    "fault", ["moved", "timeout", "stale", "drift", "released", "rejected"]
)
def test_stops_on_first_uncertain_command_and_never_retries(rig, tmp_path, fault):
    peer, args = rig
    peer.fault = fault
    toolkit = _toolkit(args, tmp_path, ["TURN U", "success"])
    for _ in range(2):
        assert toolkit.execute_tool("twist_top", {}).is_error
    assert not toolkit.solved()
    assert peer.calls.count("env.move_pose") == (0 if fault == "moved" else 1)
    toolkit.close()


@pytest.mark.parametrize(
    "failure",
    [
        "operator",
        "protocol",
        "controller",
        "workspace",
        "jaws",
        "left",
        "joint",
        "moving",
        "mount",
    ],
)
def test_preflight_rejections_never_move(rig, tmp_path, failure):
    peer, args = rig
    if failure in ("mount", "moving"):
        peer.fault = failure
    elif failure == "protocol":
        peer.meta["supports_move_pose"] = False
    elif failure == "controller":
        peer.meta["controller_fault"] = "stopped"
    elif failure == "workspace":
        path = Path(args.robot_config)
        rig_data = json.loads(path.read_text())
        rig_data["workspace"]["ee_pose_limit_max"][1][2] = 0.30
        path.write_text(json.dumps(rig_data))
    elif failure == "jaws":
        peer.state["right_arm"] = _hand(0.268, [0, 0, 0, 1])
    elif failure == "left":
        peer.state["left_arm"] = _hand(0.265, [0, 0, 0, 1])
    elif failure == "joint":
        peer.state["joint_health"]["left"]["status"] = "warning"
    toolkit = _toolkit(
        args, tmp_path, ["TURN R" if failure == "operator" else "TURN U", "success"]
    )
    assert toolkit.execute_tool("twist_top", {}).is_error
    assert not toolkit.solved()
    assert "env.move_pose" not in peer.calls
    toolkit.close()


def test_cancellation_before_second_waypoint(rig):
    peer, args = rig
    run = CubeRun.from_args(args)

    def cancel():
        if "env.move_pose" in peer.calls:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        run.attempt(lambda _: "TURN U", cancel)
    assert run.status == "stopped"
    assert peer.calls.count("env.move_pose") == 1


def test_camera_options_only_in_camera_runs(rig):
    _, args = rig
    args.cube_auto_grasp = True
    with pytest.raises(ValueError, match="Camera options"):
        CubeRun.from_args(args)
    args.cube_center_m = None
    args.cube_vision = "foundationpose"
    run = CubeRun.from_args(args)
    assert run.center_m is None and run.auto_grasp and run.vision == "foundationpose"
    with pytest.raises(ValueError, match="Camera options"):
        CubeRun.from_args(_args("--cube-auto-grasp"))
    with pytest.raises(ValueError, match="528"):
        robot_spec.get_robot_spec().parse_config(
            _args("--cube-vision", "rgbd", task="0")
        )

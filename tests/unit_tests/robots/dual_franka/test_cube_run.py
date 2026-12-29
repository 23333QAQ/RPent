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
        assert 0 < kwargs["pos_tolerance_m"] <= 0.002
        assert 0 < kwargs["rot_tolerance_rad"] < np.deg2rad(5)
        if self.fault == "timeout":
            raise TimeoutError("lost reply")
        if self.fault != "stale":
            self.state["right_arm"]["tcp_pose"] = kwargs["target_pose_xyzw"]
        if self.fault == "drift":
            self.state["left_arm"]["tcp_pose"][0] += 0.006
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

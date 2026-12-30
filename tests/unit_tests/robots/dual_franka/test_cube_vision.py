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

"""Calibrated three-camera localization on synthetic metric RGB-D captures."""

from pathlib import Path
from unittest.mock import create_autospec

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from robots.dual_franka.cube_feedback import ee_to_pad, pad_to_ee
from robots.dual_franka.cube_foundationpose import CubeFoundationPose
from robots.dual_franka.cube_vision import locate_cube

_CENTER = np.array([0.49, 0.21, 0.24])
_EDGE = 0.060
_K = np.array([[228, 0, 95.5], [0, 226, 71.5], [0, 0, 1.0]])


def _camera(offset: list[float]) -> np.ndarray:
    """Look at the cube from a calibrated location in right_base."""
    forward = -np.asarray(offset) / np.linalg.norm(offset)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    transform[:3, 3] = _CENTER + offset
    return transform


def _render(
    camera: np.ndarray, center: np.ndarray, rotation: Rotation | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect pixel rays with the box and store optical Z in metres."""
    y, x = np.indices((144, 192))
    rays = np.stack((x, y, np.ones_like(y)), axis=2) @ np.linalg.inv(_K).T
    rays = rays @ camera[:3, :3].T
    offset = center - camera[:3, 3]
    if rotation is not None:
        rays = rays @ rotation.as_matrix()
        offset = rotation.inv().apply(offset)
    lo, hi = (offset - _EDGE / 2) / rays, (offset + _EDGE / 2) / rays
    near = np.minimum(lo, hi).max(axis=2)
    far = np.maximum(lo, hi).min(axis=2)
    hit = (near > 0) & (near <= far)
    rgb = np.full((*hit.shape, 3), 110, dtype=np.uint8)
    rgb[hit] = [220, 110, 15]
    return rgb, np.where(hit, near, 0.85).astype(np.float32)


class _Rig:
    """Camera reads only. All poses are already expressed in right_base."""

    def __init__(self, directory: Path, *, holder_tilt_deg: float = 0.0) -> None:
        self.config = str(directory / "rig.yaml")
        left = _CENTER + [0.002, 0.022, -0.009]
        self.state = {
            "left_arm": {
                "tcp_pose_frame": "right_base",
                "tcp_pose": pad_to_ee(
                    np.r_[
                        left,
                        Rotation.from_euler(
                            "x", 90 + holder_tilt_deg, degrees=True
                        ).as_quat(),
                    ],
                    _EDGE,
                ),
                "gripper_position": _EDGE,
            },
            "right_arm": {
                "tcp_pose_frame": "right_base",
                "tcp_pose": [0.46, -0.06, 0.18, 1, 0, 0, 0],
                "gripper_position": 0.085,
            },
        }
        self.cameras = {
            "base": _camera([-0.26, -0.11, 0.32]),
            "left_wrist": _camera([0.045, 0.18, 0.11]),
            "right_wrist": _camera([0.06, -0.21, 0.15]),
        }
        self.rgb, self.depth, self.meta = {}, {}, {}
        projection, calibration = {}, {}
        for index, (name, camera) in enumerate(self.cameras.items()):
            key = f"{name}_0_rgb"
            serial = str(100000000000 + index)
            self.rgb[key], self.depth[key] = _render(camera, _CENTER)
            self.meta[key] = {
                "serial_number": serial,
                "depth_unit": "m",
                "depth_aligned_to_color": True,
                "intrinsic_K": _K.tolist(),
                "raw_resolution": [192, 144],
            }
            arm = name.split("_")[0]
            extrinsic = camera
            if name != "base":
                tcp = self.state[f"{arm}_arm"]["tcp_pose"]
                ee = np.eye(4)
                ee[:3, :3] = Rotation.from_quat(tcp[3:]).as_matrix()
                ee[:3, 3] = tcp[:3]
                extrinsic = np.linalg.inv(ee) @ camera
            calib = {
                "camera_serial": serial,
                "parameters": {
                    "eye_on_hand": name != "base",
                    "robot_base_frame": "left_base" if arm == "left" else "right_base",
                    "robot_effector_frame": f"{arm}_ee_O_T_EE",
                },
                "arm": arm,
                "calibration_status": "validated",
                "transformation": {"matrix": extrinsic.tolist()},
            }
            filename = f"{name}.yaml"
            (directory / filename).write_text(yaml.safe_dump(calib))
            projection[name] = {"raw_key": key, "calibration_key": f"{name}_camera"}
            calibration[f"{name}_camera"] = filename
        perception = {"calibration": calibration, "projection_views": projection}
        Path(self.config).write_text(yaml.safe_dump({"perception": perception}))

    def get_camera_meta(self) -> dict:
        return self.meta

    def get_robot_state(self) -> dict:
        return self.state

    def get_observation(self) -> dict:
        return {"raw_camera_frames": self.rgb, "raw_camera_depths": self.depth}


@pytest.fixture
def rig(tmp_path: Path) -> _Rig:
    return _Rig(tmp_path)


def test_rgbd_fuses_calibrated_views_without_double_left_base_offset(rig: _Rig) -> None:
    rig.depth["left_wrist_0_rgb"][::2] = 0
    rig.depth["right_wrist_0_rgb"][:, ::3] = np.nan
    result = locate_cube(rig, rig.config, _EDGE, "rgbd")
    assert result["coordinate_frame"] == "right_base"
    assert result["views"].keys() == rig.cameras.keys()
    assert not result["blockers"] and not result["rejected"]
    for view in result["views"].values():
        np.testing.assert_allclose(view["center_m"], _CENTER, atol=0.001)
    np.testing.assert_allclose(result["center_m"], _CENTER, atol=0.001)
    assert Rotation.from_quat(result["rotation_xyzw"]).magnitude() < np.deg2rad(2)


def test_occluded_wrist_does_not_prevent_two_view_fusion(rig: _Rig) -> None:
    rig.rgb["right_wrist_0_rgb"].fill(110)
    result = locate_cube(rig, rig.config, _EDGE, "rgbd")
    assert set(result["views"]) == {"base", "left_wrist"}
    assert set(result["rejected"]) == {"right_wrist"}
    assert not result["blockers"]
    np.testing.assert_allclose(result["center_m"], _CENTER, atol=0.001)


def test_wrong_serial_and_missing_depth_leave_single_diagnostic_view(rig: _Rig) -> None:
    rig.meta["base_0_rgb"]["serial_number"] = "wrong"
    rig.depth["right_wrist_0_rgb"].fill(0)
    result = locate_cube(rig, rig.config, _EDGE, "rgbd")
    assert set(result["views"]) == {"left_wrist"}
    assert "serial" in result["rejected"]["base"]
    assert "depth" in result["rejected"]["right_wrist"]
    assert result["blockers"]


def test_no_valid_depth_never_returns_left_gripper_prior(rig: _Rig) -> None:
    for depth in rig.depth.values():
        depth.fill(np.nan)
    with pytest.raises(ValueError, match="No reliable cube depth"):
        locate_cube(rig, rig.config, _EDGE, "rgbd")


def test_camera_disagreement_within_outlier_gate_is_fused(rig: _Rig) -> None:
    key = "right_wrist_0_rgb"
    rig.rgb[key], rig.depth[key] = _render(
        rig.cameras["right_wrist"], _CENTER + [0.009, 0, 0]
    )
    result = locate_cube(rig, rig.config, _EDGE, "rgbd")
    assert len(result["views"]) == 3
    assert result["spread_m"] == pytest.approx(0.009, abs=0.0015)
    assert not result["blockers"]


def test_camera_outlier_beyond_outlier_gate_is_rejected(rig: _Rig) -> None:
    key = "right_wrist_0_rgb"
    rig.rgb[key], rig.depth[key] = _render(
        rig.cameras["right_wrist"], _CENTER + [0.045, 0, 0]
    )
    result = locate_cube(rig, rig.config, _EDGE, "rgbd")
    assert set(result["views"]) == {"base", "left_wrist"}
    assert "Outlier" in result["rejected"]["right_wrist"]
    assert not result["blockers"]


@pytest.mark.parametrize("arm", ["left_arm", "right_arm"])
def test_motion_between_state_samples_rejects_capture(
    rig: _Rig, arm: str, monkeypatch
) -> None:
    changed = {**rig.state, arm: dict(rig.state[arm])}
    tcp = np.asarray(changed[arm]["tcp_pose"]).copy()
    tcp[0] += 0.005
    changed[arm]["tcp_pose"] = tcp
    monkeypatch.setattr(rig, "get_robot_state", iter([rig.state, changed]).__next__)
    with pytest.raises(ValueError, match=f"{arm} moved"):
        locate_cube(rig, rig.config, _EDGE, "rgbd")


def test_registration_rotations_equivalent_by_cube_symmetry(
    rig: _Rig, monkeypatch
) -> None:
    model = create_autospec(CubeFoundationPose)
    optical_poses = []
    for i, camera in enumerate(rig.cameras.values()):
        pose = np.eye(4)
        pose[:3, 3] = _CENTER
        pose[:3, :3] = Rotation.from_euler("z", 90 * i, degrees=True).as_matrix()
        optical_poses.append(np.linalg.inv(camera) @ pose)
    model.return_value.estimate_many.return_value = [
        (pose, 1.0, "register") for pose in optical_poses
    ]
    monkeypatch.setattr(
        "robots.dual_franka.cube_foundationpose.CubeFoundationPose", model
    )
    result = locate_cube(rig, rig.config, _EDGE, "foundationpose")
    assert not result["blockers"]
    assert len(result["views"]) == 3
    np.testing.assert_allclose(result["center_m"], _CENTER, atol=1e-8)
    assert Rotation.from_quat(result["rotation_xyzw"]).magnitude() < 1e-8


def _registration(
    rig: _Rig, rotations: list[Rotation]
) -> list[tuple[np.ndarray, float, str]]:
    poses = []
    for camera, rotation in zip(rig.cameras.values(), rotations, strict=False):
        pose = np.eye(4)
        pose[:3, :3] = rotation.as_matrix()
        pose[:3, 3] = _CENTER
        poses.append((np.linalg.inv(camera) @ pose, 1.0, "register"))
    return poses


@pytest.mark.parametrize("failure", ["depth", "outlier"])
def test_foundationpose_excludes_bad_views_and_weights_inliers(
    rig, monkeypatch, failure
):
    model = create_autospec(CubeFoundationPose)
    registrations = _registration(rig, [Rotation.identity()] * 3)
    base, left, right = registrations
    if failure == "depth":
        registrations[0] = (base[0], 18.0, "register")
    else:
        base[0][:3, 3] += rig.cameras["base"][:3, :3].T @ [0.036, 0, 0]
    registrations[2] = (right[0], 2.5, "register")
    right[0][:3, 3] += rig.cameras["right_wrist"][:3, :3].T @ [0.002, 0, 0]
    model.return_value.estimate_many.return_value = registrations
    monkeypatch.setattr(
        "robots.dual_franka.cube_foundationpose.CubeFoundationPose", model
    )
    report = locate_cube(rig, rig.config, _EDGE, "foundationpose")
    assert failure in report["rejected"]["base"].lower()
    assert set(report["views"]) == {"left_wrist", "right_wrist"}
    weights = []
    for name, registration in [("left_wrist", left), ("right_wrist", registrations[2])]:
        pose, depth, _ = registration
        visibility = min(1, np.sqrt(report["views"][name]["mask_pixels"] / 1500))
        weight = visibility / (
            np.linalg.norm(pose[:3, 3]) ** 2 * (1 + (depth / 2.5) ** 2)
        )
        assert report["views"][name]["weight"] == pytest.approx(weight)
        weights.append(weight)
    np.testing.assert_allclose(
        report["center_m"],
        _CENTER + [0.002 * weights[1] / sum(weights), 0, 0],
        atol=1e-10,
    )


@pytest.mark.parametrize("degrees", [[3, -3, 0], [6, 6, 6]])
def test_orientation_disagreement_is_reported_without_blocking(
    rig, monkeypatch, degrees
):
    model = create_autospec(CubeFoundationPose)
    model.return_value.estimate_many.return_value = _registration(
        rig, [Rotation.from_euler("x", a, degrees=True) for a in degrees]
    )
    monkeypatch.setattr(
        "robots.dual_franka.cube_foundationpose.CubeFoundationPose", model
    )
    result = locate_cube(rig, rig.config, _EDGE, "foundationpose")
    assert len(result["views"]) == 3
    assert result["rotation_spread_deg"] == pytest.approx(max(degrees) - min(degrees))
    assert not result["blockers"]


def test_foundationpose_checks_orientation_relative_to_measured_holder(
    tmp_path, monkeypatch
):
    rig = _Rig(tmp_path, holder_tilt_deg=5.5)
    observed = Rotation.from_euler("x", 6.0, degrees=True)
    for name, camera in rig.cameras.items():
        key = f"{name}_0_rgb"
        rig.rgb[key], rig.depth[key] = _render(camera, _CENTER, observed)
    model = create_autospec(CubeFoundationPose)
    model.return_value.estimate_many.return_value = _registration(rig, [observed] * 3)
    monkeypatch.setattr(
        "robots.dual_franka.cube_foundationpose.CubeFoundationPose", model
    )
    result = locate_cube(rig, rig.config, _EDGE, "foundationpose")
    assert result["rotation_deg"] == pytest.approx(6)
    assert result["views"]["base"]["holder_error_deg"] == pytest.approx(0.5)
    assert not result["blockers"]


@pytest.fixture
def automatic(rig: _Rig):
    """Run all acquisition and motion RPCs on an isolated RGB-D test rig."""
    from threading import Thread

    from robots.dual_franka.cube import CubeRun
    from rpent.utils.rpc.http_rpc import HttpRpcServer

    state = rig.state
    state["coordinate_frame"] = "right_base"
    state["joint_health"] = {arm: {"status": "ok"} for arm in ("left", "right")}

    def hand(side: str, width: float, contact: bool) -> None:
        state[side + "_arm"].update(
            {
                "gripper_max_width": 0.085,
                "gripper_position": width,
                "gripper_feedback": {
                    "ok": True,
                    "fault": 0,
                    "gACT": 1,
                    "gSTA": 3,
                    "gGTO": 1,
                    "gOBJ": 2 if contact else 3,
                    "contact": "closing" if contact else None,
                    "width_m": width,
                },
            }
        )

    hand("left", _EDGE, True)
    hand("right", 0.085, False)
    rig.rgb["right_wrist_0_rgb"].fill(110)
    commands = []

    def dispatch(method, args, kwargs):
        if method == "env.get_env_meta":
            return {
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
                "supports_set_gripper_width": True,
            }
        if method == "env.get_camera_meta":
            return rig.meta
        if method == "env.get_robot_state":
            return state
        if method == "env.get_observation":
            return {**rig.get_observation(), "states": np.zeros(20)}
        if method == "env.get_native_state":
            c = 2**-0.5
            return {
                "ok": True,
                "f_t_ee": [
                    [c, c, 0, 0],
                    [-c, c, 0, 0],
                    [0, 0, 1, 0.1034],
                    [0, 0, 0, 1],
                ],
                "raw_base_state": {"joint_velocities": [0] * 7},
            }
        commands.append(method)
        assert kwargs["arm"] == "right"
        if method == "env.set_gripper_width":
            assert kwargs["width_m"] == pytest.approx(_EDGE - 0.003)
            hand("right", _EDGE, True)
            return {"ok": True, "arm": "right", "target_width_m": kwargs["width_m"]}
        assert method == "env.move_pose"
        state["right_arm"]["tcp_pose"] = kwargs["target_pose_xyzw"]
        return {
            "ok": True,
            "arm": "right",
            "robot_state": state,
            "coordinate_frame": "right_base",
        }

    with HttpRpcServer(("127.0.0.1", 0), dispatch) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            run = CubeRun(
                "U",
                "execute",
                None,
                _EDGE,
                f"http://127.0.0.1:{server.server_port}",
                np.array([[0.3, -0.8, 0], [0.8, 0.8, 0.7]]),
                config=rig.config,
                vision="rgbd",
                auto_grasp=True,
            )
            yield run, commands
        finally:
            server.shutdown()
            thread.join()


def test_automatic_preview_only_reads(automatic):
    run, commands = automatic
    run.mode = "preview"
    run.attempt(lambda _: pytest.fail("Unexpected prompt"), lambda: None)
    assert run.status == "previewed" and not commands
    assert run.plan["right_approach_ee_xyzw"]
    assert len(run.plan["right_ee_targets_xyzw"]) == 18
    np.testing.assert_allclose(run.center_m, _CENTER, atol=0.001)


@pytest.mark.parametrize("case", ["axial", "radial"])
def test_approach_checks_each_camera_against_the_actual_grasp(
    automatic, rig, monkeypatch, case
):
    run, commands = automatic
    run.vision = "foundationpose"
    model = create_autospec(CubeFoundationPose)
    registrations = _registration(rig, [Rotation.identity()] * 2)
    delta = np.array([0, 0.018, 0] if case == "radial" else [0, 0, 0.005])
    for name, sign, registration in zip(
        ("base", "left_wrist"), (-1, 1), registrations, strict=True
    ):
        offset = sign * delta / 2
        camera = rig.cameras[name]
        registration[0][:3, 3] += camera[:3, :3].T @ offset
        key = f"{name}_0_rgb"
        rig.rgb[key], rig.depth[key] = _render(camera, _CENTER + offset)
    model.return_value.estimate_many.return_value = registrations
    monkeypatch.setattr(
        "robots.dual_franka.cube_foundationpose.CubeFoundationPose", model
    )
    if case == "axial":
        with pytest.raises(RuntimeError, match="approach not approved"):
            run.attempt(lambda _: None, lambda: None)
        assert len(run.plan["right_ee_targets_xyzw"]) == 18
    else:
        with pytest.raises(ValueError, match="base cube geometry: .*turn axis"):
            run.attempt(lambda _: pytest.fail("Unexpected prompt"), lambda: None)
    assert run.plan["localization"]["spread_m"] == pytest.approx(np.linalg.norm(delta))
    assert not commands


@pytest.mark.parametrize(("move", "angle"), [("U", 1.5), ("R'", 4.0)])
def test_compensated_camera_approach_and_turn(automatic, rig, monkeypatch, move, angle):
    run, commands = automatic
    run.move = move
    run.vision = "foundationpose"
    unit = np.array([2, -1, 2]) / 3
    observed = Rotation.from_rotvec(unit * np.deg2rad(angle))
    corrected = Rotation.from_rotvec(unit * np.deg2rad(min(2, angle)))
    # The final capture is within the drift limit but changes the turn axis.
    final_observed = Rotation.from_euler("x", 0.4, degrees=True) * observed
    final_vector = final_observed.as_rotvec()
    final_corrected = Rotation.from_rotvec(
        final_vector * min(1, np.deg2rad(2) / np.linalg.norm(final_vector))
    )
    # The automatic rig has two fixed, usable views. The right wrist is occluded.
    for name in ("base", "left_wrist"):
        key = f"{name}_0_rgb"
        rig.rgb[key], rig.depth[key] = _render(rig.cameras[name], _CENTER, observed)
    model = create_autospec(CubeFoundationPose)
    symmetry = Rotation.from_euler("z", 90, degrees=True)
    model.return_value.estimate_many.side_effect = [
        _registration(rig, [pose, pose * symmetry])
        for pose in (observed, observed, observed, final_observed)
    ]
    monkeypatch.setattr(
        "robots.dual_franka.cube_foundationpose.CubeFoundationPose", model
    )
    replies = iter([f"APPROACH {move}", f"GRIP {move}", f"TURN {move}", "success"])
    run.attempt(lambda _: next(replies), lambda: None)
    assert run.verified_steps == 18
    assert commands.count("env.set_gripper_width") == 1
    calls = model.return_value.estimate_many.call_args_list
    assert len(calls) == 4
    assert calls[0].kwargs["seeds"] is None
    for call in calls[1:]:
        cube = np.eye(4)
        cube[:3, :3] = observed.as_matrix()
        cube[:3, 3] = _CENTER
        for name, seed in zip(
            ("base", "left_wrist"), call.kwargs["seeds"], strict=True
        ):
            np.testing.assert_allclose(rig.cameras[name] @ seed, cube, atol=1e-12)
    normal = [0, 0, 1] if move == "U" else [0, -1, 0]
    approach_axis = corrected.apply(normal)
    axis = final_corrected.apply(normal)
    plan = run.plan
    np.testing.assert_allclose(plan["turn_axis_right_base"], axis, atol=1e-12)
    np.testing.assert_allclose(
        plan["approach_axis_right_base"], approach_axis, atol=1e-12
    )
    for key, expected in [
        ("cube_rotation_xyzw", final_observed),
        ("compensated_rotation_xyzw", final_corrected),
    ]:
        error = Rotation.from_quat(plan[key]).inv() * expected
        assert error.magnitude() < 1e-12
    open_pad = ee_to_pad(plan["right_approach_ee_xyzw"][-1], 0.085)
    np.testing.assert_allclose(
        Rotation.from_quat(open_pad[3:]).apply([0, 0, 1]), -approach_axis, atol=1e-12
    )
    initial = Rotation.from_quat(plan["right_pad_start_xyzw"][3:])
    final_pad = ee_to_pad(rig.state["right_arm"]["tcp_pose"], _EDGE)
    spin = Rotation.from_quat(final_pad[3:]) * initial.inv()
    np.testing.assert_allclose(
        spin.as_rotvec(), axis * (-np.pi / 2 if move == "U" else np.pi / 2), atol=1e-12
    )


@pytest.mark.parametrize(
    "angles", [[3.0, 15.0], [3.0, 4.0, 15.0], [3.0, 4.0, 4.5, 16.0], [3.5, 2.5, 14.5]]
)
def test_raw_rotation_drift_stops_each_approved_stage(
    automatic, rig, monkeypatch, angles
):
    run, commands = automatic
    run.vision = "foundationpose"
    model = create_autospec(CubeFoundationPose)
    # The compensated axes match even when the raw frames disagree.
    model.return_value.estimate_many.side_effect = [
        _registration(rig, [Rotation.from_euler("x", angle, degrees=True)] * 2)
        for angle in angles
    ]
    monkeypatch.setattr(
        "robots.dual_franka.cube_foundationpose.CubeFoundationPose", model
    )
    replies = iter(["APPROACH U", "GRIP U", "TURN U"])
    with pytest.raises(ValueError, match="Cube rotated"):
        run.attempt(lambda _: next(replies), lambda: None)
    assert run.status == "stopped" and run.verified_steps == 0
    if len(angles) == 2:
        assert not commands
    elif len(angles) == 3:
        assert commands and "env.set_gripper_width" not in commands
    else:
        assert commands[-1] == "env.set_gripper_width"


@pytest.mark.parametrize("move", ["U", "R'"])
def test_three_operator_approvals_and_post_close_feedback(automatic, move):
    run, commands = automatic
    run.move = move
    replies = iter([f"APPROACH {move}", f"GRIP {move}", f"TURN {move}", "success"])
    run.attempt(lambda _: next(replies), lambda: None)
    assert run.status == "operator_verified"
    assert run.approach_steps > 0 and run.verified_steps == 18
    assert (
        commands
        == ["env.move_pose"] * run.approach_steps
        + ["env.set_gripper_width"]
        + ["env.move_pose"] * 18
    )


@pytest.mark.parametrize(
    "stage", ["approach", "grip", "turn", "shift", "health", "open"]
)
def test_automatic_turn_stops_at_first_failed_gate(automatic, rig, stage):
    run, commands = automatic
    if stage == "health":
        rig.state["joint_health"]["left"]["status"] = "critical"
    if stage == "open":
        rig.state["right_arm"]["gripper_feedback"]["gOBJ"] = 2

    def reply(prompt):
        if "APPROACH U" in prompt:
            if stage == "shift":
                for name, camera in rig.cameras.items():
                    key = f"{name}_0_rgb"
                    rig.rgb[key], rig.depth[key] = _render(
                        camera, _CENTER + [0.015, 0, 0]
                    )
            return None if stage == "approach" else "APPROACH U"
        if "GRIP U" in prompt:
            return None if stage == "grip" else "GRIP U"
        return None

    with pytest.raises((RuntimeError, ValueError)):
        run.attempt(reply, lambda: None)
    assert run.status == "stopped" and not run.verified_steps
    if stage in ("approach", "shift", "health", "open"):
        assert not commands
    elif stage == "grip":
        assert commands and "env.set_gripper_width" not in commands
    else:
        assert commands[-1] == "env.set_gripper_width"


def test_calibration_status_does_not_block_approach(automatic, rig):
    run, commands = automatic
    path = Path(rig.config).parent / "base.yaml"
    calibration = yaml.safe_load(path.read_text())
    calibration["calibration_status"] = "candidate_requires_independent_validation"
    path.write_text(yaml.safe_dump(calibration))
    with pytest.raises(RuntimeError, match="approach not approved"):
        run.attempt(lambda _: "deny", lambda: None)
    assert run.plan["localization"]["views"]["base"]["calibration"] == (
        "candidate_requires_independent_validation"
    )
    assert not commands

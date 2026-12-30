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

"""CPU contract tests for the optional FoundationPose backend."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robots.dual_franka.cube_foundationpose import CubeFoundationPose


def test_missing_checkout_reports_configuration(monkeypatch) -> None:
    monkeypatch.delenv("FOUNDATIONPOSE_DIR", raising=False)
    with pytest.raises(RuntimeError, match="FOUNDATIONPOSE_DIR"):
        CubeFoundationPose(0.055)


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch) -> Mock:
    """Stand in for the CUDA model with local weights and an optical pose."""
    monkeypatch.delenv("FOUNDATIONPOSE_PYTHON", raising=False)
    source = tmp_path / "estimater.py"
    source.touch()
    monkeypatch.setenv("FOUNDATIONPOSE_DIR", str(tmp_path))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=type("Tensor", (), {}),
            cuda=SimpleNamespace(is_available=lambda: True),
        ),
    )
    model = Mock()
    model.return_value.diameter = np.float64(0.095)

    def register(**kwargs):
        model.return_value.pose_last = object()
        return model.return_value.register.return_value

    model.return_value.register.side_effect = register
    monkeypatch.setitem(
        sys.modules,
        "estimater",
        SimpleNamespace(
            __file__=str(source),
            FoundationPose=model,
            ScorePredictor=object,
            PoseRefinePredictor=object,
            dr=SimpleNamespace(RasterizeCudaContext=object),
        ),
    )
    return model


def test_unavailable_cuda_restores_import_path(checkout: Mock, monkeypatch) -> None:
    previous = list(sys.path)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=type("Tensor", (), {}),
            cuda=SimpleNamespace(is_available=lambda: False),
        ),
    )
    with pytest.raises(RuntimeError, match="CUDA"):
        CubeFoundationPose(0.055)
    assert sys.path == previous


@pytest.mark.parametrize("edge_m", [0.055, 0.06])
def test_metric_mesh_mask_and_camera_frame(checkout: Mock, edge_m: float) -> None:
    pytest.importorskip("trimesh")
    previous = list(sys.path)
    backend = CubeFoundationPose(edge_m)
    assert sys.path == previous

    init = checkout.call_args.kwargs
    np.testing.assert_allclose(
        init["mesh"].bounds, [[-edge_m / 2] * 3, [edge_m / 2] * 3], atol=1e-9
    )
    symmetries = init["symmetry_tfs"]
    assert np.unique(symmetries, axis=0).shape == (24, 4, 4)
    np.testing.assert_allclose(np.linalg.det(symmetries), 1, atol=1e-6)

    expected = np.eye(4)
    expected[:3, 3] = [-0.02, 0.05, 0.175]
    register = checkout.return_value.register
    register.return_value = expected
    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    depth = np.full((4, 5), 0.160)
    depth[0] = np.nan
    mask = np.ones((4, 5), dtype=bool)
    mask[:, 0] = False
    k = np.array([[606, 0, 2.5], [0, 607, 2], [0, 0, 1]])
    actual = backend.register(k, rgb, depth, mask)
    np.testing.assert_allclose(actual, expected)
    frame = register.call_args.kwargs
    np.testing.assert_array_equal(frame["ob_mask"], mask & np.isfinite(depth))
    np.testing.assert_allclose(frame["depth"], np.nan_to_num(depth))
    np.testing.assert_array_equal(frame["K"], k)
    assert frame["depth"].dtype == frame["K"].dtype == np.float32
    assert np.isnan(depth[0]).all()


def test_reject_invalid_registration_and_missing_depth(checkout: Mock) -> None:
    pytest.importorskip("trimesh")
    backend = CubeFoundationPose(0.055)
    rgb = np.zeros((3, 3, 3), dtype=np.uint8)
    depth = np.full((3, 3), 0.18)
    mask = np.ones((3, 3), dtype=bool)
    register = checkout.return_value.register
    with pytest.raises(ValueError, match="masked depth"):
        backend.register(np.eye(3), rgb, depth * 0, mask)
    register.assert_not_called()

    register.return_value = np.eye(4)
    with pytest.raises(ValueError, match="in front"):
        backend.register(np.eye(3), rgb, depth, mask)
    register.return_value = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="proper rotation"):
        backend.register(np.eye(3), rgb, depth, mask)
    register.side_effect = None
    register.return_value = np.eye(4)
    with pytest.raises(ValueError, match="translation guess"):
        backend.register(np.eye(3), rgb, depth, mask)


def test_isolated_batch_uses_one_model_and_preserves_order(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("trimesh")
    monkeypatch.setenv("FOUNDATIONPOSE_PYTHON", sys.executable)
    monkeypatch.setenv("FOUNDATIONPOSE_DIR", str(tmp_path))
    (tmp_path / "torch.py").write_text(
        "class Tensor: pass\nclass cuda:\n    def is_available(): return True\n"
    )
    (tmp_path / "estimater.py").write_text(
        """
import numpy as np
from types import SimpleNamespace

dr = SimpleNamespace(RasterizeCudaContext=object)
PoseRefinePredictor = ScorePredictor = object

class FoundationPose:
    def __init__(self, **kwargs):
        self.index = 0
        self.diameter = np.float64(0.095)

    def register(self, *, K, rgb, depth, ob_mask, iteration):
        assert type(self.diameter) is float
        self.index += 1
        self.pose_last = np.eye(4)
        self.pose_last[:3, 3] = [self.index * 0.01, K[0, 2] * .001, depth[ob_mask].mean()]
        return self.pose_last
"""
    )
    backend = CubeFoundationPose(0.055)

    def view(rows, z):
        k = np.array([[605, 0, rows], [0, 604, 2], [0, 0, 1]])
        rgb = np.zeros((rows, 4, 3), dtype=np.uint8)
        return k, rgb, np.full((rows, 4), z), np.ones((rows, 4), dtype=bool)

    poses = backend.register_many([view(5, 0.6), view(7, 0.25)])
    np.testing.assert_allclose(poses[0][:3, 3], [0.01, 0.005, 0.6], atol=1e-6)
    np.testing.assert_allclose(poses[1][:3, 3], [0.02, 0.007, 0.25], atol=1e-6)


def test_isolated_child_error_has_context(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FOUNDATIONPOSE_PYTHON", sys.executable)
    monkeypatch.setenv("FOUNDATIONPOSE_DIR", str(tmp_path))
    (tmp_path / "estimater.py").touch()
    (tmp_path / "torch.py").write_text("raise ImportError('missing CUDA library')")
    backend = CubeFoundationPose(0.055)
    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    depth = np.full((4, 5), 0.25)
    with pytest.raises(RuntimeError, match="missing CUDA library"):
        backend.register(np.eye(3), rgb, depth, depth > 0)


def _scored_view(z: float = 0.25):
    k = np.array([[605, 0, 3], [0, 604, 3], [0, 0, 1]])
    rgb = np.zeros((6, 6, 3), dtype=np.uint8)
    mask = np.ones((6, 6), dtype=bool)
    mask[0] = False
    return k, rgb, np.full((6, 6), z), mask


def _tensor(data: np.ndarray) -> Mock:
    value = Mock()
    value.detach.return_value.cpu.return_value.numpy.return_value = data
    return value


@pytest.mark.parametrize("failure", ["residual", "nan", "reflection", "sparse"])
def test_seeded_batch_tracks_or_registers_per_view(
    checkout: Mock, failure: str
) -> None:
    pytest.importorskip("trimesh")
    backend = CubeFoundationPose(0.055)
    model = checkout.return_value
    torch = sys.modules["torch"]
    torch.float32 = np.float32
    torch.as_tensor = lambda data, **kwargs: data
    to_center = np.eye(4)
    to_center[0, 3] = -0.002
    model.get_tf_to_centered_mesh.return_value = _tensor(to_center)
    seeds = [np.eye(4), np.eye(4)]
    seeds[0][:3, 3] = [0.01, 0.02, 0.25]
    seeds[1][:3, 3] = [-0.03, 0, 0.25]
    expected = iter(seeds)

    def track_one(*, rgb, depth, K, iteration):
        seed = next(expected)
        np.testing.assert_allclose(model.pose_last[0] @ to_center, seed)
        assert iteration == 3
        pose = seed.copy()
        if pose[0, 3] < 0:
            if failure == "nan":
                pose[2, 3] = np.nan
            elif failure == "reflection":
                pose[0, 0] = -1
            else:
                pose[2, 3] += 0.008
        else:
            pose[2, 3] += 0.003
        return pose

    def render(*, H, W, ob_in_cams, **kwargs):
        z = ob_in_cams[0, 2, 3]
        depth = np.full((H, W), z)
        depth[0] = 0.5
        if z > 0.255 and failure == "sparse":
            depth[1] = 0
        return None, [_tensor(depth)], None

    sys.modules["estimater"].nvdiffrast_render = render
    model.track_one.side_effect = track_one
    registered = seeds[1].copy()
    registered[2, 3] = 0.251
    model.register.return_value = registered
    first, second = backend.estimate_many([_scored_view(), _scored_view()], seeds)
    assert first[2] == "track"
    assert first[1] == pytest.approx(3.0)
    assert second[2] == "register"
    assert second[1] == pytest.approx(1.0)
    np.testing.assert_allclose(second[0], registered)
    assert model.register.call_count == 1
    assert model.register.call_args.kwargs["iteration"] == 5


def test_depth_residual_uses_masked_median_and_minimum_overlap(checkout: Mock) -> None:
    pytest.importorskip("trimesh")
    backend = CubeFoundationPose(0.055)
    torch = sys.modules["torch"]
    torch.float32 = np.float32
    torch.as_tensor = lambda data, **kwargs: data
    pose = np.eye(4)
    pose[2, 3] = 0.25
    checkout.return_value.register.return_value = pose
    predicted = np.full((6, 6), 0.251)
    predicted[:3] = 0.26
    sys.modules["estimater"].nvdiffrast_render = lambda **kwargs: (
        None,
        [_tensor(predicted)],
        None,
    )
    view = _scored_view()
    _, residual, method = backend.estimate_many([view])[0]
    assert method == "register"
    assert residual == pytest.approx(1.0)
    view[2][1] = 0
    assert backend.estimate_many([view])[0][1] == 25.0
    with pytest.raises(ValueError, match="camera seeds"):
        backend.estimate_many([view], [])
    with pytest.raises(ValueError, match="in front"):
        backend.estimate_many([view], [np.eye(4)])
    checkout.return_value.track_one.assert_not_called()


def test_isolated_depth_scores_and_seeds_round_trip(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("trimesh")
    monkeypatch.setenv("FOUNDATIONPOSE_PYTHON", sys.executable)
    monkeypatch.setenv("FOUNDATIONPOSE_DIR", str(tmp_path))
    (tmp_path / "torch.py").write_text(
        """
import numpy as np
float32 = np.float32
class Tensor:
    def __init__(self, array):
        self.array = array
    def detach(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.array

def as_tensor(data, dtype, device):
    return data.astype(dtype)
class cuda:
    def is_available():
        return True
"""
    )
    (tmp_path / "estimater.py").write_text(
        """
from types import SimpleNamespace
import numpy as np
import torch
dr = SimpleNamespace(RasterizeCudaContext=object)
PoseRefinePredictor = ScorePredictor = object

def nvdiffrast_render(H, W, ob_in_cams, **kwargs):
    depth = np.full((H, W), ob_in_cams[0, 2, 3])
    return None, [torch.Tensor(depth)], None

class FoundationPose:
    def __init__(self, **kwargs):
        self.diameter = 0.095
        self.glctx = kwargs["glctx"]
        self.mesh_tensors = {}

    def get_tf_to_centered_mesh(self):
        return torch.Tensor(np.eye(4))

    def track_one(self, **kwargs):
        return self.pose_last[0]

    def register(self, **kwargs):
        self.pose_last = np.eye(4)
        self.pose_last[2, 3] = 0.253
        return self.pose_last
"""
    )
    backend = CubeFoundationPose(0.055)
    seed = np.eye(4)
    seed[2, 3] = 0.249
    first, second = backend.estimate_many(
        [_scored_view(), _scored_view(0.26)], [seed, seed]
    )
    assert first[2] == "track"
    assert first[1] == pytest.approx(1.0, abs=1e-4)
    assert second[2] == "register"
    assert second[1] == pytest.approx(7.0, abs=1e-4)
    assert backend.estimate_many([_scored_view()])[0][2] == "register"

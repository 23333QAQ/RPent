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

"""FoundationPose registration, tracking and depth scoring for Franka RGB-D views."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from estimater import FoundationPose
    from trimesh import Trimesh

_View = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
_Batch = tuple[np.ndarray, np.ndarray, np.ndarray]
_MAX_TRACK_RESIDUAL_MM = 4.0


def _cube_mesh(edge_m: float) -> Trimesh:
    import trimesh

    # Leave two 0.8 mm seams per axis while preserving the measured outer edge.
    gap = 0.0008
    cell = (edge_m - 2 * gap) / 3
    parts = []
    for index in itertools.product((-1, 0, 1), repeat=3):
        if index != (0, 0, 0):
            part = trimesh.creation.box(extents=[cell] * 3)
            part.apply_translation(np.array(index) * (cell + gap))
            parts.append(part)
    mesh = trimesh.util.concatenate(parts)
    mesh.unmerge_vertices()
    return mesh


def _load_model(directory: Path, edge_m: float) -> FoundationPose:
    from scipy.spatial.transform import Rotation

    symmetries = np.repeat(np.eye(4, dtype=np.float32)[None], 24, axis=0)
    symmetries[:, :3, :3] = Rotation.create_group("O").as_matrix()

    # FoundationPose imports siblings by name and adds its own build paths.
    previous = sys.path.copy()
    sys.path.insert(0, str(directory))
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("FoundationPose requires a visible CUDA device.")
        import estimater

        if Path(estimater.__file__).resolve() != directory / "estimater.py":
            raise RuntimeError("Loaded estimater does not match FOUNDATIONPOSE_DIR.")
        mesh = _cube_mesh(edge_m)
        with TemporaryDirectory(prefix="franka-cube-") as debug_dir:
            model = estimater.FoundationPose(
                model_pts=mesh.vertices,
                model_normals=mesh.vertex_normals,
                symmetry_tfs=symmetries,
                mesh=mesh,
                scorer=estimater.ScorePredictor(),
                refiner=estimater.PoseRefinePredictor(),
                glctx=estimater.dr.RasterizeCudaContext(),
                debug=0,
                debug_dir=debug_dir,
            )
        # A NumPy float64 radius promotes the CUDA crop offsets above K's float32.
        model.diameter = float(model.diameter)
        return model
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Could not load FoundationPose. Check the local score and refinement "
            f"weights, CUDA PyTorch, nvdiffrast, trimesh and checkout dependencies ({exc})."
        ) from exc
    finally:
        sys.path[:] = previous


def _prepare(
    k: np.ndarray, rgb: np.ndarray, depth_m: np.ndarray, mask: np.ndarray
) -> _View:
    if (
        k.shape != (3, 3)
        or depth_m.ndim != 2
        or mask.shape != depth_m.shape
        or rgb.shape != (*depth_m.shape, 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Expected 3x3 intrinsics, aligned RGB uint8, depth and mask.")
    valid = np.isfinite(depth_m) & (depth_m > 0)
    foreground = np.asarray(mask, dtype=bool) & valid
    if np.count_nonzero(foreground) < 4:
        raise ValueError("FoundationPose needs at least four masked depth samples.")
    return (
        np.ascontiguousarray(k, dtype=np.float32),
        np.ascontiguousarray(rgb),
        np.where(valid, depth_m, 0).astype(np.float32),
        foreground,
    )


def _depth_residual_mm(model: FoundationPose, view: _View, pose: np.ndarray) -> float:
    """Compare rendered and observed optical depth inside the segmented cube."""
    import torch
    from estimater import nvdiffrast_render

    k, _, depth, mask = view
    _, rendered, _ = nvdiffrast_render(
        K=k,
        H=depth.shape[0],
        W=depth.shape[1],
        ob_in_cams=torch.as_tensor(pose[None], dtype=torch.float32, device="cuda"),
        glctx=model.glctx,
        mesh_tensors=model.mesh_tensors,
        use_light=False,
    )
    predicted = rendered[0].detach().cpu().numpy()
    overlap = mask & (depth > 0.04) & (predicted > 0.04) & np.isfinite(predicted)
    if np.count_nonzero(overlap) < 25:
        return 25.0
    return float(np.median(np.abs(predicted[overlap] - depth[overlap])) * 1000)


def _track(
    model: FoundationPose, view: _View, seed: np.ndarray
) -> tuple[np.ndarray, float] | None:
    import torch

    k, rgb, depth, _ = view
    # FoundationPose tracks the centred mesh, while the supplied seed is for the object.
    to_center = model.get_tf_to_centered_mesh().detach().cpu().numpy()
    centered = seed @ np.linalg.inv(to_center)
    model.pose_last = torch.as_tensor(
        centered[None], dtype=torch.float32, device="cuda"
    )
    pose = np.asarray(model.track_one(rgb=rgb, depth=depth, K=k, iteration=3))
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or pose[2, 3] <= 0
        or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-7)
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-6)
    ):
        return None
    residual = _depth_residual_mm(model, view, pose)
    if residual <= _MAX_TRACK_RESIDUAL_MM:
        return pose, residual
    return None


def _infer(
    model: FoundationPose,
    views: list[_View],
    score_depth: bool,
    seeds: np.ndarray | None,
) -> _Batch:
    poses = []
    residuals = np.zeros(len(views))
    tracked = np.zeros(len(views), dtype=bool)
    for i, view in enumerate(views):
        if seeds is not None:
            result = _track(model, view, seeds[i])
            if result is not None:
                pose, residuals[i] = result
                poses.append(pose)
                tracked[i] = True
                continue
        k, rgb, depth, mask = view
        # Sparse depth after internal erosion yields only a translation guess.
        model.pose_last = None
        pose = model.register(K=k, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
        if model.pose_last is None:
            raise ValueError(
                "FoundationPose returned a translation guess without registration."
            )
        if score_depth:
            residuals[i] = _depth_residual_mm(model, view, pose)
        poses.append(pose)
    return np.stack(poses), residuals, tracked


def _optical_pose(pose: np.ndarray) -> np.ndarray:
    from rpent.spatial.transforms import validate_se3

    transform = validate_se3(pose)
    if transform[2, 3] <= 0:
        raise ValueError("Expected FoundationPose cube in front of the RGB-D camera.")
    return transform


class CubeFoundationPose:
    """Register segmented views using a local or isolated CUDA FoundationPose."""

    def __init__(self, edge_m: float) -> None:
        root = os.environ.get("FOUNDATIONPOSE_DIR")
        if not root or not (Path(root).expanduser() / "estimater.py").is_file():
            raise RuntimeError(
                "Set FOUNDATIONPOSE_DIR to a local FoundationPose checkout containing "
                "estimater.py and the score and refinement weights."
            )
        self._directory = Path(root).expanduser().resolve()
        self._edge_m = edge_m
        interpreter = os.environ.get("FOUNDATIONPOSE_PYTHON")
        self._python = (
            Path(interpreter).expanduser().absolute() if interpreter else None
        )
        if self._python is None:
            self._model = _load_model(self._directory, edge_m)
        elif not self._python.is_file() or not os.access(self._python, os.X_OK):
            raise RuntimeError(
                "Expected FOUNDATIONPOSE_PYTHON to name an executable Python interpreter."
            )

    def register(
        self, k: np.ndarray, rgb: np.ndarray, depth_m: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """Estimate one cube-to-optical-camera transform in metres."""
        return self.register_many([(k, rgb, depth_m, mask)])[0]

    def register_many(self, views: list[_View]) -> list[np.ndarray]:
        """Register all views in order, loading the score and refinement weights once.

        Args:
            views: Tuples of color intrinsics, RGB uint8, aligned depth in metres
                and a cube foreground mask. Different cameras may have different sizes.

        Returns:
            Cube-to-camera transforms in metres, up to the 24 proper cube symmetries.
        """
        if not views:
            return []
        poses, _, _ = self._run(views, score_depth=False, seeds=None)
        return [_optical_pose(pose) for pose in poses]

    def estimate_many(
        self, views: list[_View], seeds: list[np.ndarray] | None = None
    ) -> list[tuple[np.ndarray, float, str]]:
        """Estimate and depth-score a batch, registering when tracking is unreliable.

        Args:
            views: Camera intrinsics, RGB, aligned metric depth and mask per camera.
            seeds: Optional cube-to-optical transforms in the same order as the views.

        Returns:
            Each camera's cube-to-optical transform, median rendered depth error
            in millimetres and method (track or register), in input order.
        """
        if seeds is not None and len(seeds) != len(views):
            raise ValueError(f"Expected {len(views)} camera seeds, got {len(seeds)}")
        if not views:
            return []
        priors = (
            None if seeds is None else np.stack([_optical_pose(seed) for seed in seeds])
        )
        poses, residuals, tracked = self._run(views, score_depth=True, seeds=priors)
        return [
            (
                _optical_pose(pose),
                float(residual),
                "track" if used_track else "register",
            )
            for pose, residual, used_track in zip(
                poses, residuals, tracked, strict=True
            )
        ]

    def _run(
        self, views: list[_View], *, score_depth: bool, seeds: np.ndarray | None
    ) -> _Batch:
        prepared = [_prepare(*view) for view in views]
        if self._python is None:
            batch = _infer(self._model, prepared, score_depth, seeds)
        else:
            batch = self._run_isolated(self._python, prepared, score_depth, seeds)
        poses, residuals, tracked = batch
        if poses.shape != (len(views), 4, 4):
            raise ValueError(
                f"Expected {len(views)} FoundationPose transforms, got {poses.shape}."
            )
        if (
            residuals.shape != (len(views),)
            or tracked.shape != (len(views),)
            or not np.isfinite(residuals).all()
            or np.any(residuals < 0)
        ):
            raise ValueError(
                f"Expected one finite depth score and mode per view, got {residuals}, {tracked}"
            )
        return batch

    def _run_isolated(
        self,
        python: Path,
        views: list[_View],
        score_depth: bool,
        seeds: np.ndarray | None,
    ) -> _Batch:
        with TemporaryDirectory(prefix="franka-views-") as temp:
            # Only the numeric arrays normalized by _prepare cross this boundary.
            np.savez(
                Path(temp, "views.npz"),
                *itertools.chain.from_iterable(views),
                score_depth=score_depth,
                seeds=np.empty((0, 4, 4)) if seeds is None else seeds,
            )
            try:
                result = subprocess.run(
                    [
                        str(python),
                        "-I",
                        str(Path(__file__).resolve()),
                        str(self._directory),
                        str(self._edge_m),
                        str(len(views)),
                    ],
                    cwd=temp,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=180,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    "FoundationPose registration exceeded 180 seconds."
                ) from exc
            if result.returncode:
                detail = result.stderr.decode(errors="replace").strip().splitlines()
                message = detail[-1][:400] if detail else "no error output"
                raise RuntimeError(
                    f"FoundationPose exited with code {result.returncode}: {message}"
                )
            with np.load(Path(temp, "poses.npz"), allow_pickle=False) as output:
                return output["poses"], output["residuals"], output["tracked"]


if __name__ == "__main__":
    # The model environment needs no RPent install.
    directory, edge, count = sys.argv[1:]
    with np.load("views.npz", allow_pickle=False) as data:
        batch = [
            (
                data[f"arr_{i}"],
                data[f"arr_{i + 1}"],
                data[f"arr_{i + 2}"],
                data[f"arr_{i + 3}"],
            )
            for i in range(0, 4 * int(count), 4)
        ]
        score_depth = bool(data["score_depth"])
        seeds = data["seeds"]
    poses, residuals, tracked = _infer(
        _load_model(Path(directory), float(edge)),
        batch,
        score_depth,
        seeds if len(seeds) else None,
    )
    np.savez("poses.npz", poses=poses, residuals=residuals, tracked=tracked)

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

"""Planner tools limited to one operator-selected Franka cube turn."""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from robots.dual_franka.cube import CubeRun, compile_moves
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import Tool, Toolkit, ToolResult, tool


class CubeToolkit(Toolkit):
    """Expose cube planning and one right-arm primitive without generic motion tools."""

    def __init__(
        self,
        *,
        run: CubeRun,
        output_dir: str | Path,
        dashboard_events: DashboardEventSink,
        operator_input: Callable[[str, Callable[[], None]], str | None] | None,
    ) -> None:
        super().__init__(
            dashboard_events=dashboard_events,
            state=EnvState(output_dir),
            memory=None,
            action_model_available=False,
        )
        self.run = run
        self._operator_input = operator_input
        self.add_tool(self.view_env_state)
        self.add_tool(self.compile_moves)
        self.add_tool(self.twist_top if run.move[0] == "U" else self.twist_side)
        finish = self._tools["finish"]
        self.add_tool(finish.with_handler(partial(self._finish, finish)), replace=True)
        self.state.reset()
        with self.state.record_step(state=self._snapshot()):
            pass
        self._publish_step(self.state.get())

    def _ask(self, prompt: str) -> str | None:
        if self._operator_input is not None:
            return self._operator_input(prompt, self.raise_if_cancelled)
        if sys.stdin is None or not sys.stdin.isatty():
            return None
        try:
            return input(prompt).strip()
        except EOFError:
            return None

    def _finish(self, inner: Tool, **kwargs: Any) -> ToolResult:
        if kwargs["status"].strip().lower() == "success" and not self.solved():
            return ToolResult(
                data={
                    "error": f"No successful {self.run.mode} result. Current status is {self.run.status}."
                }
            )
        return inner(**kwargs)

    def _snapshot(self) -> dict[str, Any]:
        return {
            **self.run.prompt_vars(),
            "status": self.run.status,
            "planned_steps": len(self.run.plan.get("right_ee_targets_xyzw", [])),
            "verified_motion_steps": self.run.verified_steps,
            "auto_grasp": self.run.auto_grasp,
            "planned_approach_steps": len(
                self.run.plan.get("right_approach_ee_xyzw", [])
            ),
            "verified_approach_steps": self.run.approach_steps,
            "center_m": self.run.center_m,
            "vision": self.run.vision,
            "terminated": self.solved(),
        }

    @tool(readonly=True)
    def view_env_state(self) -> ToolResult:
        """Read the selected turn, plan status and count of verified motion steps."""
        return ToolResult(data=self._snapshot())

    @tool(readonly=True)
    def compile_moves(self, moves: str) -> ToolResult:
        """Preview U and R quarter turns symbolically from a solved reference.

        Args:
            moves: Space-separated Singmaster turns. An apostrophe reverses a turn.
        """
        return ToolResult(data=compile_moves(moves))

    @tool
    def twist_top(self) -> ToolResult:
        """Attempt the configured U or U' once. Only execute mode can move hardware."""
        return self._turn()

    @tool
    def twist_side(self) -> ToolResult:
        """Attempt the configured R or R' once. Only execute mode can move hardware."""
        return self._turn()

    def _turn(self) -> ToolResult:
        self.run.attempt(self._ask, self.raise_if_cancelled)
        if not self.solved():
            return ToolResult(
                data={"error": "Physical turn was not verified by the operator"}
            )
        return ToolResult(data=self._snapshot())

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        """Record command progress and keep waypoints in a separate JSON artifact."""
        status = self._snapshot()
        with self.state.record_step(
            state=status,
            terminated=self.solved(),
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        ) as step:
            if self.run.plan:
                self.state.save("cube_plan.json", self.run.plan, step=step)
                status["plan_path"] = str(
                    self.state.artifact_path("cube_plan.json", step=step)
                )
        return ToolResult(data=status)

    def solved(self) -> bool:
        """Report completion of the requested plan or verified single turn."""
        return self.run.status in {"simulated", "previewed", "operator_verified"}

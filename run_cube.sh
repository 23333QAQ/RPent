#!/usr/bin/env bash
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

# Keep bare moves offline. Every physical phase requires a local confirmation.
set +x
set -euo pipefail
umask 077

usage() {
    echo "Usage: bash run_cube.sh [offline|locate|preview|execute] [U | \"U'\" | R | \"R'\"]"
    echo "Default: offline U. locate and preview are read-only. execute requires approval."
    echo "Camera options: CUBE_VISION=foundationpose|rgbd, CUBE_EDGE_M=0.055"
}

mode=offline
case "${1-}" in
    offline|locate|preview|execute) mode="$1"; shift ;;
    -h|--help) usage; exit 0 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi
move="${1-U}"
case "$move" in
    U|"U'"|R|"R'") ;;
    *) usage >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -x .venv-franka/bin/rpent ]]; then
    echo "Missing .venv-franka/bin/rpent in $PWD" >&2
    exit 1
fi
source .venv-franka/bin/activate
export PATH="$HOME/.local/bin:$PATH"

args=(--cube-mode "$mode" --cube-move "$move")
if [[ "$mode" != offline ]]; then
    vision="${CUBE_VISION:-foundationpose}"
    if [[ "$vision" == foundationpose && -z "${FOUNDATIONPOSE_DIR:-}" && -f ../RPent-franka-assets/env.sh ]]; then
        source ../RPent-franka-assets/env.sh
    fi
    rig=(--env-endpoint "${CUBE_ENDPOINT:-http://127.0.0.1:18081}"
         --robot-config "${CUBE_RIG:-robots/dual_franka/config/uav001.local.yaml}"
         --cube-vision "$vision")
    edge="${CUBE_EDGE_M:-0.055}"
    if [[ "$mode" == locate || "$mode" == preview ]]; then
        exec .venv-franka/bin/python -m robots.dual_franka.cube \
            --mode "$mode" --move "$move" --edge-m "$edge" --cube-auto-grasp "${rig[@]}"
    fi
    if [[ ! -t 0 ]]; then
        echo "Execute requires an interactive operator terminal." >&2
        exit 2
    fi
    args+=("${rig[@]}" --cube-edge-m "$edge" --cube-auto-grasp)
fi

cfg="$HOME/.claude/settings.json"
if ! jq -e '[.env.ANTHROPIC_BASE_URL, .env.ANTHROPIC_AUTH_TOKEN] | all(type == "string" and length > 0)' "$cfg" >/dev/null; then
    echo "Expected ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN under env in $cfg" >&2
    exit 1
fi
unset ANTHROPIC_API_KEY
ANTHROPIC_BASE_URL="$(jq -er '.env.ANTHROPIC_BASE_URL' "$cfg")"
ANTHROPIC_AUTH_TOKEN="$(jq -er '.env.ANTHROPIC_AUTH_TOKEN' "$cfg")"
export ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN

echo "Task 528 | Claude | $mode | Right-hand turn $move"
exec .venv-franka/bin/rpent \
    --robot dual_franka --task-id 528 \
    --planner claude_code --model claude-opus-5-5 \
    "${args[@]}"

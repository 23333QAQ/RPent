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

# Use the configured Claude service to plan one synthetic right-hand turn.
set +x
set -euo pipefail
umask 077

usage() {
    echo "Usage: bash run_cube.sh [U | \"U'\" | R | \"R'\"]"
    echo "Default: U. Uses the Claude API with simulated poses. No robot connection."
}

if (( $# > 1 )); then
    usage >&2
    exit 2
fi
move="${1-U}"
case "$move" in
    U|"U'"|R|"R'") ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -x .venv-franka/bin/rpent ]]; then
    echo "Missing .venv-franka/bin/rpent in $PWD" >&2
    exit 1
fi
source .venv-franka/bin/activate
export PATH="$HOME/.local/bin:$PATH"

cfg="$HOME/.claude/settings.json"
if ! jq -e '[.env.ANTHROPIC_BASE_URL, .env.ANTHROPIC_AUTH_TOKEN] | all(type == "string" and length > 0)' "$cfg" >/dev/null; then
    echo "Expected ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN under env in $cfg" >&2
    exit 1
fi
unset ANTHROPIC_API_KEY
ANTHROPIC_BASE_URL="$(jq -er '.env.ANTHROPIC_BASE_URL' "$cfg")"
ANTHROPIC_AUTH_TOKEN="$(jq -er '.env.ANTHROPIC_AUTH_TOKEN' "$cfg")"
export ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN

echo "Task 528 | Claude | Offline right-hand turn $move | No robot motion"
exec .venv-franka/bin/rpent \
    --robot dual_franka --task-id 528 \
    --planner claude_code --model claude-opus-5-5 \
    --cube-mode offline --cube-move "$move"

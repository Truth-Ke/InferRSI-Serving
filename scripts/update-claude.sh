#!/usr/bin/env bash
# Refresh the project-local Claude skill and Python CLI together.
set -euo pipefail
cd "$(dirname "$0")/.."
skill=serving-optimization
target=".claude/skills/$skill"
mkdir -p .claude/skills
if [[ -e "$target" && ! -L "$target" ]]; then
    echo "Existing unmanaged Skill directory: $target" >&2
    exit 1
fi
ln -sfn "../../.agents/skills/$skill" "$target"
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
if .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python -m pip install --force-reinstall --no-deps -e .
else
    "${PIP_PYTHON:-python3}" -m pip --python .venv/bin/python install --force-reinstall --no-deps -e .
fi
git rev-parse HEAD
realpath .venv/bin/inferrsi-serving
.venv/bin/python -I -c 'import inferrsi_serving; print(inferrsi_serving.__file__)'
realpath "$target"
sha256sum "$target/SKILL.md" "$target"/stages/*.md "$target"/stages/environment/*.md
.venv/bin/inferrsi-serving --help

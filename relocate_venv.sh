#!/usr/bin/env bash
# Repoint an in-repo virtualenv after the repo directory was renamed.
#
# A venv hardcodes its own absolute path in pyvenv.cfg, the activate
# scripts, every console-script shebang under bin/, and any editable-install
# finder written by `pip install -e .`. Renaming the parent directory
# invalidates all of them at once: activate prepends a dead directory to
# PATH ("command not found") and each console script gets a broken
# interpreter ("not found", from the shebang, not the script).
set -euo pipefail

OLD_PATH="${1:?usage: relocate_venv.sh <old-repo-path> <new-repo-path> <venv-dir>}"
NEW_PATH="${2:?}"
VENV="${3:?}"

[ -d "$VENV" ] || { echo "venv not found: $VENV" >&2; exit 1; }

echo "Rewriting ${OLD_PATH} -> ${NEW_PATH} inside ${VENV}"
# -I restricts to text files, so compiled extensions and shared objects are
# never touched. Symlinks (bin/python -> the base interpreter) are absolute
# to the SYSTEM python and are correctly left alone.
mapfile -t HITS < <(grep -rlI -- "$OLD_PATH" "$VENV" 2>/dev/null || true)

if [ "${#HITS[@]}" -eq 0 ]; then
  echo "No references found. Nothing to do."
  exit 0
fi

printf '  %s\n' "${HITS[@]}"
for f in "${HITS[@]}"; do
  [ -L "$f" ] && continue
  sed -i "s|${OLD_PATH}|${NEW_PATH}|g" "$f"
done
echo "Rewrote ${#HITS[@]} file(s)."

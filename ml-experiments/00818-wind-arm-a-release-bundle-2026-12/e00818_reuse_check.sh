#!/usr/bin/env bash
# Check that the reused experiment files equal the reviewed commits, and print the shell hashes.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=ml-experiments
fail=0
check() { # commit path...
  local c=$1; shift
  for p in "$@"; do
    if ! git diff --quiet "$c" -- "$p"; then echo "DIFFERS from $c: $p"; fail=1; fi
    if [ -n "$(git status --porcelain --untracked-files=all -- "$p")" ]; then
      echo "UNTRACKED OR MODIFIED: $p"; fail=1
    fi
  done
}
check c7c97aaa6 $D/00814-wind-network-with-missing-weather
check 4c09b4f94 $D/00811-*
for p in $D/00666-* $D/00742-* $D/00745-* $D/00785-* src/studies uv.lock; do
  check c7c97aaa6 "$p"
done
# pyproject.toml may differ only in tool.ty.overrides (lines of other experiments).
git diff c7c97aaa6 -- pyproject.toml
if ! python3 - <<'PYEOF'
import subprocess, tomllib
old = tomllib.loads(subprocess.check_output(["git", "show", "c7c97aaa6:pyproject.toml"], text=True))
new = tomllib.load(open("pyproject.toml", "rb"))
for d in (old, new):
    d.get("tool", {}).get("ty", {}).pop("overrides", None)
raise SystemExit(0 if old == new else 1)
PYEOF
then echo "pyproject.toml differs outside tool.ty.overrides"; fail=1; fi
sha256sum $D/00818-*/*.sh
[ "$fail" = 0 ] && echo "reuse check: byte-identical to the reviewed commits"
exit "$fail"

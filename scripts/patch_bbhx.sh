#!/bin/bash
# Apply the bbhx patches of INSTALL.md (section 2) to the bbhx of the active python environment.
# Patches already applied are skipped, so it is safe to run again.
#     bash scripts/patch_bbhx.sh            # run from anywhere, with the environment active
#     bash scripts/patch_bbhx.sh SITE_DIR   # the site-packages directory holding bbhx/, if not the active one
set -euo pipefail
PATCHES=$(cd "$(dirname "$0")/../patches" && pwd)
SITE=${1:-$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('bbhx').origin)))")}
[[ -f $SITE/bbhx/response/fastfdresponse.py ]] || { echo "no bbhx under $SITE" >&2; exit 1; }
echo "bbhx in $SITE"
for name in orbits-ptr tstart-window orbital-delay; do
    p=$PATCHES/bbhx-1.2.3-$name.patch
    if patch -p1 -R -f -s --dry-run -d "$SITE" < "$p" > /dev/null 2>&1; then
        echo "  $name: already applied"
    elif patch -p1 -N -f -s --dry-run -d "$SITE" < "$p" > /dev/null 2>&1; then
        patch -p1 -N -f -s -d "$SITE" < "$p"
        echo "  $name: applied"
    else
        echo "  $name: does not apply (bbhx is not 1.2.3, or the file was edited by hand)" >&2; exit 1
    fi
done

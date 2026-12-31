#!/bin/zsh
# Mount Panorama v2: survey -> model -> LibreCorsa circuit. build.sh [importer arguments]
set -e; cd ${0:A:h}/..; mkdir -p export/v2; [[ -f sources/elev_layer2.json ]] || gunzip -k sources/elev_layer2.json.gz; PY=v2/py; q() { grep -vE "brotli|^$" || true; }
[[ -f export/v2/kerbs.json ]] || $PY v2/kerbs.py | q
($PY v2/tex.py 2>&1 | q | cut -c1-80; $PY v2/ads.py | q; $PY v2/rubber.py | q) & ($PY v2/ground.py 2>&1 | q); wait
$PY v2/site.py | q; $PY v2/model.py | q; $PY v2/settings.py; v2/import.sh "$@"; $PY v2/finish.py | q; $PY v2/corners.py | q; $PY v2/pit.py | q; $PY v2/trees.py | q; $PY v2/life.py | q

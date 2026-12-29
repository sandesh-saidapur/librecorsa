#!/bin/zsh
# GLB -> the game's public/tracks/bathurst. Extra arguments go to the importer (--no-line-opt, --light-lines ...)
HERE=${0:A:h}
cd ${LC:-$HOME/Documents/librecorsa} && uv run -q --python 3.14 --no-project --with-requirements scripts/tracks/requirements.txt python -P scripts/tracks/build_blender_track.py bathurst --glb $HERE/../export/v2/bathurst.glb "$@" 2>&1 | grep -vE "progress:|Download|Installed"

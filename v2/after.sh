#!/bin/zsh
# After v2/build.sh: racing lines driven by the AI, KTX2 model, prepared road, names of both in the source. after.sh [work folder]
set -e; LC=${LC:-$HOME/Documents/librecorsa}; W=${1:-${TMPDIR:-/tmp}/bathurst-ktx}; mkdir -p $W; cd $LC; T=public/tracks/bathurst
npx tsx scripts/ai/check-lines.ts --track bathurst --write | grep bathurst & node scripts/tracks/ktx2-track-textures.mjs $T/bathurst.glb $W/bathurst.ktx2.glb --track-data $T/track_data.json --jobs 8 --cache $W/cache > $W/log 2>&1; wait
python3 -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); json.dump(d,open(p,'w'),ensure_ascii=False,separators=(',',':'))" $T/track_data.json
h=$(shasum -a 256 $W/bathurst.ktx2.glb | cut -c1-8); rm -f $T/bathurst.ktx2.*.glb $T/bathurst.road.*.glb; cp $W/bathurst.ktx2.glb $T/bathurst.ktx2.$h.glb; sed -i '' -E "s#(bathurst/bathurst.glb\", build: \")[0-9a-f]{8}#\1$h#" src/lib/ktx2-models.ts
b=$(node --import tsx scripts/tracks/bake-road.ts bathurst 2>/dev/null | sed -nE 's/^ *bathurst: "([0-9a-f]{8})",.*/\1/p'); sed -i '' -E "s#(bathurst: \")[0-9a-f]{8}#\1$b#" src/lib/road-bakes.ts; echo "ktx2 $h road $b"

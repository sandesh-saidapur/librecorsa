# Mount Panorama for LibreCorsa: build scripts

These scripts make `public/tracks/bathurst/` from measurements. No Blender, no hand-modelled parts, nothing from another game or a mod.

```
LC=/path/to/librecorsa v2/build.sh                 # everything, with the importer's racing-line search
LC=/path/to/librecorsa v2/build.sh --no-line-opt   # keeps the racing lines already there (about a minute)
```

You need `uv`, `zsh` and a LibreCorsa clone (its importer, fonts and `public/tracks` are used).

## How it works

| Step | File | What it does |
| --- | --- | --- |
| Survey | `v2/survey.py` | Every reading: kerbs, walls, gravel, pit roads, side roads, signs, fences, banks, woods |
| Frames | `v2/geo.py` | The lap's coordinates; the road is what lies between the painted lines (`export/edges_v2.json`) |
| Kerbs | `v2/kerbs.py` | Width per metre and block cuts measured on the photos (`export/v2/kerbs.json`) |
| Ground | `v2/ground.py` | One height field and one triangle surface for road, pit road, kerbs, gravel and grass |
| Textures | `v2/tex.py`, `v2/site.py` | Asphalt, kerb paint, walls with made-up adverts, signs, the site's grass picture |
| Model | `v2/model.py`, `v2/props.py` | Kerbs, paint, barriers, fences, buildings, bridges, start lights |
| Import | `v2/settings.py`, `v2/import.sh` | Settings for `scripts/tracks/build_blender_track.py`, then the importer |
| After | `v2/finish.py`, `v2/pit.py`, `v2/trees.py` | Corner names, pit data, instanced trees |
| Racing lines | `v2/lines2.py` | The optimiser's fast lines with The Chase held on a line the cars can drive |
| Checks | `v2/shake.py`, `v2/smoothcheck.py`, `v2/wallcheck.py` | Vertical shake at speed along the lap, kinks in the lap and the pit lane, ground height at every wall |

To move something, change its reading in `v2/survey.py` and build again. The pit data is worked out from the pit road each time.

`v2/kerbs.py`, `scripts/lines_survey.py` and `scripts/imagery.py` read NSW aerial imagery, which isn't kept here. Their results are, so a build doesn't need it.

## Sources

- Road centrelines, 2 m contours: © State of New South Wales (Spatial Services, a business unit of the Department of Customer Service NSW), CC BY 4.0 and CC BY 3.0 AU
- Buildings, byroads, power poles, corner names: © OpenStreetMap contributors, ODbL
- Distant land: Terrain Tiles (Mapzen, on AWS Open Data; SRTM by NASA / USGS, and Geoscience Australia elevation data, © Commonwealth of Australia (Geoscience Australia), CC BY 4.0)
- Material photos in `sources/cc0`: Poly Haven, CC0

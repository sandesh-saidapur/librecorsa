# Mount Panorama for LibreCorsa: build scripts

These scripts make `public/tracks/bathurst/` from measurements. No hand-modelled parts, nothing from another game or a mod. Blender is only needed to photograph the products on the adverts again.

```
LC=/path/to/librecorsa v2/build.sh                 # everything, with the importer's racing-line search
LC=/path/to/librecorsa v2/build.sh --no-line-opt   # keeps the racing lines already there (about a minute)
LC=/path/to/librecorsa v2/after.sh                 # AI check of the lines, KTX2 model, prepared road
```

You need `uv`, `zsh` and a LibreCorsa clone (its importer, fonts and `public/tracks` are used).

## How it works

| Step | File | What it does |
| --- | --- | --- |
| Survey | `v2/survey.py` | Every reading: kerbs, walls, gravel, pit roads, side roads, signs, fences, banks, woods |
| Frames | `v2/geo.py` | The lap's coordinates; the road is what lies between the painted lines (`export/edges_v2.json`) |
| Kerbs | `v2/kerbs.py` | Width per metre and block cuts measured on the photos (`export/v2/kerbs.json`) |
| Ground | `v2/ground.py` | One height field and one triangle surface for road, pit road, kerbs, gravel and grass |
| Adverts | `art/fetch.py`, `art/shots.py`, `art/ads.mjs` | Product pictures rendered in Blender from CC0 models, then every advert laid out in HTML; the results are in `art/out` |
| Textures | `v2/tex.py`, `v2/ads.py`, `v2/site.py` | Asphalt, kerb paint, the adverts weathered, relief maps, the site's grass picture |
| Model | `v2/model.py`, `v2/props.py`, `v2/rubber.py` | Kerbs, paint, barriers, fences, buildings, billboards, gantries, garages, rubber and skid marks |
| Import | `v2/settings.py`, `v2/import.sh` | Settings for `scripts/tracks/build_blender_track.py`, then the importer |
| After | `v2/finish.py`, `v2/corners.py`, `v2/pit.py`, `v2/trees.py`, `v2/life.py` | Corner names, the 23 official turns, pit data, instanced trees, campsites and paddock |
| Racing lines | `v2/lines2.py` | The optimiser's fast lines with The Chase held on a line the cars can drive |
| Checks | `v2/shake.py`, `v2/smoothcheck.py`, `v2/wallcheck.py` | Vertical shake at speed along the lap, kinks in the lap and the pit lane, ground height at every wall |
| In the game | `v2/drive.mjs`, `v2/views.py` | A full lap, or pictures from set views, in the real game in headless Chrome |

To move something, change its reading in `v2/survey.py` and build again. The pit data is worked out from the pit road each time.

`v2/kerbs.py`, `scripts/lines_survey.py` and `scripts/imagery.py` read NSW aerial imagery, which isn't kept here. Their results are, so a build doesn't need it.

## Sources

- Road centrelines, 2 m contours: © State of New South Wales (Spatial Services, a business unit of the Department of Customer Service NSW), CC BY 4.0 and CC BY 3.0 AU
- Buildings, byroads, power poles, corner names: © OpenStreetMap contributors, ODbL
- Distant land: Terrain Tiles (Mapzen, on AWS Open Data; SRTM by NASA / USGS, and Geoscience Australia elevation data, © Commonwealth of Australia (Geoscience Australia), CC BY 4.0)
- Material photos and relief maps in `sources/cc0`, and the products in the adverts and garages (`art/cut`): Poly Haven, CC0
- Advert lettering: SIL OFL fonts from google/fonts, fetched by `art/fetch.py`

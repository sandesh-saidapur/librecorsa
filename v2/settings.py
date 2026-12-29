"""The importer's settings beside the GLB (export/v2/bathurst.json)"""
import json
from geo import ROOT
d = json.load(open(f'{ROOT}/blender/bathurst.json')); b = json.load(open(f'{ROOT}/export/v2/boxes.json'))
d.update(sideRoadWidths=True, minWidthM=7.4, gridBoxes=b['gridBoxes'], pitBoxes=b['pitBoxes'], pitboxes=28, clip=9000)
d['credit']['note'] = ("Built from scratch by Sandesh Saidapur for LibreCorsa from open survey data. Road centrelines and 2 m contours: \u00a9 State of New South Wales (Spatial Services, a business unit of the Department of Customer Service NSW), CC BY 4.0 and CC BY 3.0 AU; "
    "road edges, kerbs, barriers and tree spots measured on NSW aerial imagery. Distant land: Terrain Tiles (Mapzen, on AWS Open Data). Buildings, byroads, power poles and corner names: \u00a9 OpenStreetMap contributors, ODbL. "
    "Ground, bark and wall materials: Poly Haven, CC0. Kerbs, signs and adverts drawn by the build scripts; the firms on them are made up.")
json.dump(d, open(f'{ROOT}/export/v2/bathurst.json', 'w'), indent=1)

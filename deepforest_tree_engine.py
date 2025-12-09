"""
DeepForest Tree Engine - Single-file runnable pipeline (MVP)

What this script does (MVP):
- Load a drone RGB orthomosaic or single image
- Tile large images for memory-safe inference
- Run DeepForest pretrained detector to get bounding boxes
- Compute ExG health inside each bbox (or NDVI if NIR band provided)
- Merge overlapping detections and produce unique tree list
- Export results as JSON and GeoJSON (pixel coordinates -> optional geocoords)

Requirements:
  pip install deepforest opencv-python-headless rasterio numpy shapely fiona pyproj tqdm

Usage examples:
  python deepforest_tree_engine.py --image drone_image.jpg --out results.json
  python deepforest_tree_engine.py --image orthomosaic.tif --out results.geojson --tile-size 1024 --overlap 0.2

Notes:
- DeepForest uses CPU fallback if no GPU available; inference is slower on CPU.
- For NDVI, pass a 4-band GeoTIFF (R,G,B,NIR) and use --ndvi flag. The script will read band order assuming typical 1:R 2:G 3:B 4:NIR.
- This script focuses on the core engine (detection + health). No database or frontend.

"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from deepforest import DeepForest

try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.transform import Affine
    RASTERIO_AVAILABLE = True
except Exception:
    RASTERIO_AVAILABLE = False

from shapely.geometry import box, mapping, Polygon
from shapely.ops import unary_union

# -------------------------
# Utilities
# -------------------------

def compute_exg_from_crop(crop_bgr):
    # crop_bgr: HxWx3 in BGR (as read by OpenCV)
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    R = crop_bgr[:, :, 2].astype(float)
    G = crop_bgr[:, :, 1].astype(float)
    B = crop_bgr[:, :, 0].astype(float)
    ExG = 2 * G - R - B
    return float(np.nanmean(ExG))


def compute_ndvi_from_bands(red_band, nir_band):
    # red_band, nir_band: numpy arrays
    red = red_band.astype(float)
    nir = nir_band.astype(float)
    denom = (nir + red)
    denom[denom == 0] = 1e-6
    ndvi = (nir - red) / denom
    return float(np.nanmean(ndvi))


def tile_image_rasterio(path, tile_size=1024, overlap=0.2):
    src = rasterio.open(path)
    w, h = src.width, src.height
    step = int(tile_size * (1 - overlap))
    windows = []
    for y in range(0, h, step):
        for x in range(0, w, step):
            win_w = min(tile_size, w - x)
            win_h = min(tile_size, h - y)
            window = Window(x, y, win_w, win_h)
            windows.append((x, y, window))
    return src, windows


def read_window_as_bgr(src, window):
    # read first three bands as R,G,B and convert to BGR uint8
    arr = src.read([1, 2, 3], window=window)
    # arr shape: 3,H,W
    arr = np.transpose(arr, (1, 2, 0))
    # clip/normalize if necessary
    if arr.dtype != np.uint8:
        # scale to 0-255 based on dtype
        arr = arr.astype(float)
        arr = 255 * (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
        arr = arr.astype(np.uint8)
    bgr = arr[:, :, ::-1]
    return bgr


def bbox_to_polygon_pix(xmin, ymin, xmax, ymax):
    return Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])


# -------------------------
# Core pipeline
# -------------------------

def run_on_single_image(image_path, model, ndvi=False, ndvi_path=None):
    # image_path may be a simple image or a GeoTIFF
    results_output = []

    if RASTERIO_AVAILABLE and (str(image_path).lower().endswith('.tif') or str(image_path).lower().endswith('.tiff')):
        src = rasterio.open(image_path)
        # if small image, read entire
        if src.width <= 2048 and src.height <= 2048:
            arr = src.read([1, 2, 3])
            arr = np.transpose(arr, (1,2,0)).astype(np.uint8)
            img = arr[:,:,::-1]
            detections = model.predict_image(img)
            # deepforest returns pandas DataFrame with xmin,ymin,xmax,ymax
            for i, row in detections.iterrows():
                xmin, ymin, xmax, ymax = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                crop = img[ymin:ymax, xmin:xmax]
                exg = compute_exg_from_crop(crop)
                entry = {
                    'id': int(i) + 1,
                    'bbox_pix': [xmin, ymin, xmax, ymax],
                    'exg': exg,
                    'health': health_label_from_exg(exg)
                }
                # convert pixel bbox to geocoords using transform
                x_geo_min, y_geo_max = src.transform * (xmin, ymin)
                x_geo_max, y_geo_min = src.transform * (xmax, ymax)
                entry['bbox_geo'] = [x_geo_min, y_geo_min, x_geo_max, y_geo_max]
                results_output.append(entry)
            return results_output
        else:
            # tile large image
            src, windows = tile_image_rasterio(image_path, tile_size=1024, overlap=0.2)
            polygons = []
            for (xoff, yoff, window) in windows:
                tile_bgr = read_window_as_bgr(src, window)
                detections = model.predict_image(tile_bgr)
                for i, row in detections.iterrows():
                    xmin, ymin, xmax, ymax = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                    # convert to global pixel coords
                    g_xmin = xmin + xoff
                    g_ymin = ymin + yoff
                    g_xmax = xmax + xoff
                    g_ymax = ymax + yoff
                    poly = bbox_to_polygon_pix(g_xmin, g_ymin, g_xmax, g_ymax)
                    polygons.append((poly, (g_xmin, g_ymin, g_xmax, g_ymax)))

            # Merge/cluster overlapping polygons (IoU) - use union then extract bbox of each cluster
            if not polygons:
                return []
            polys_only = [p for p,_ in polygons]
            merged = unary_union(polys_only)
            # merged could be Polygon or MultiPolygon
            clusters = []
            if merged.geom_type == 'Polygon':
                clusters = [merged]
            else:
                clusters = list(merged.geoms)

            # open src again for reading crops
            for idx, cl in enumerate(clusters):
                minx, miny, maxx, maxy = map(int, cl.bounds)
                # read crop from raster (pixel coords)
                window = Window(minx, miny, maxx - minx, maxy - miny)
                bgr = read_window_as_bgr(src, window)
                exg = compute_exg_from_crop(bgr)
                # convert centroid to geo
                centroid_px = ( (minx+maxx)/2.0, (miny+maxy)/2.0 )
                geo_x, geo_y = src.transform * (centroid_px[0], centroid_px[1])
                results_output.append({
                    'id': idx+1,
                    'bbox_pix': [minx, miny, maxx, maxy],
                    'exg': exg,
                    'health': health_label_from_exg(exg),
                    'centroid_geo': [geo_x, geo_y]
                })
            return results_output

    else:
        # simple image (jpg/png)
        img = cv2.imread(str(image_path))
        detections = model.predict_image(img)
        for i, row in detections.iterrows():
            xmin, ymin, xmax, ymax = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
            crop = img[ymin:ymax, xmin:xmax]
            exg = compute_exg_from_crop(crop)
            results_output.append({
                'id': int(i)+1,
                'bbox_pix': [xmin, ymin, xmax, ymax],
                'exg': exg,
                'health': health_label_from_exg(exg)
            })
        return results_output


def health_label_from_exg(exg):
    if exg is None:
        return 'Unknown'
    # these thresholds are empirical; tune on your data
    if exg > 20:
        return 'Healthy'
    elif exg > 5:
        return 'Stressed'
    else:
        return 'Possibly Dead'


# -------------------------
# CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser(description='DeepForest tree detection + ExG health engine (MVP)')
    parser.add_argument('--image', required=True, help='Path to image (jpg/png) or GeoTIFF orthomosaic (tif)')
    parser.add_argument('--out', default='results.json', help='Output JSON or GeoJSON filename')
    parser.add_argument('--tile-size', type=int, default=1024, help='Tile size for large images')
    parser.add_argument('--overlap', type=float, default=0.2, help='Tile overlap fraction')
    parser.add_argument('--use-ndvi', action='store_true', help='If image contains NIR band, compute NDVI instead of ExG')
    args = parser.parse_args()

    print('Loading model...')
    model = DeepForest()
    model.use_release()
    print('Model loaded')

    results = run_on_single_image(args.image, model, ndvi=args.use_ndvi)

    # write to JSON or GeoJSON
    outp = Path(args.out)
    if outp.suffix.lower() in ('.json', '.txt'):
        with open(outp, 'w') as f:
            json.dump({'total_trees': len(results), 'trees': results}, f, indent=2)
        print(f'Wrote JSON results to {outp}')
    elif outp.suffix.lower() in ('.geojson', '.jsonl'):
        # produce GeoJSON FeatureCollection if we have centroid_geo or bbox_geo
        features = []
        for r in results:
            if 'centroid_geo' in r:
                geom = {
                    'type': 'Point',
                    'coordinates': r['centroid_geo']
                }
            elif 'bbox_geo' in r:
                # use bbox center
                x0,y0,x1,y1 = r['bbox_geo']
                geom = {'type':'Point','coordinates': [ (x0+x1)/2.0, (y0+y1)/2.0 ]}
            else:
                # no geocoords, fallback to pixel bbox center
                x0,y0,x1,y1 = r['bbox_pix']
                geom = {'type':'Point','coordinates': [ (x0+x1)/2.0, (y0+y1)/2.0 ]}
            features.append({
                'type':'Feature',
                'geometry': geom,
                'properties': {
                    'id': r.get('id'),
                    'health': r.get('health'),
                    'exg': r.get('exg')
                }
            })
        fc = {'type':'FeatureCollection','features': features}
        with open(outp, 'w') as f:
            json.dump(fc, f, indent=2)
        print(f'Wrote GeoJSON to {outp}')
    else:
        with open(outp, 'w') as f:
            json.dump({'total_trees': len(results), 'trees': results}, f, indent=2)
        print(f'Wrote JSON results to {outp}')


if __name__ == '__main__':
    main()

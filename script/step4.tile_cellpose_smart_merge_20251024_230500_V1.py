#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complete Tile-based Cellpose Pipeline with Smart Boundary Fusion
基于质量评分的智能边界融合

Strategy:
1. 将ROI切分为overlapping tiles
2. 并行Cellpose推理（GPU）+ 并行GeoJSON转换（CPU）  
3. 智能融合：基于到边界距离的质量评分，保留高质量细胞

Author: xiaohong xin
Date: 2025-10-24
Version: V1
"""

import numpy as np
import cv2
import json
import uuid
import sys
import argparse
import time
from pathlib import Path
from typing import List, Tuple, Dict
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import logging
import openslide
from cellpose import models
import torch
from shapely.geometry import Polygon
from shapely.ops import unary_union

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_roi_from_geojson(geojson_path: str) -> Dict:
    """Load ROI bounding box from GeoJSON"""
    with open(geojson_path) as f:
        data = json.load(f)
    
    coords = data['features'][0]['geometry']['coordinates'][0]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    
    return {
        'x': int(min(xs)),
        'y': int(min(ys)),
        'width': int(max(xs) - min(xs)),
        'height': int(max(ys) - min(ys))
    }


def create_tile_grid(roi: Dict, tile_size: int = 2048, overlap: int = 256) -> List[Dict]:
    """
    Create overlapping tile grid
    
    Returns:
        List of tile specifications with global coordinates
    """
    tiles = []
    stride = tile_size - overlap
    
    for y in range(0, roi['height'], stride):
        for x in range(0, roi['width'], stride):
            x_end = min(x + tile_size, roi['width'])
            y_end = min(y + tile_size, roi['height'])
            
            tiles.append({
                'tile_id': len(tiles),
                'local_x': x,
                'local_y': y,
                'local_x_end': x_end,
                'local_y_end': y_end,
                'global_x': roi['x'] + x,
                'global_y': roi['y'] + y,
                'width': x_end - x,
                'height': y_end - y
            })
    
    return tiles


def extract_and_save_tile(slide_path: str, tile: Dict, output_dir: Path) -> str:
    """Extract tile image from slide and save"""
    slide = openslide.OpenSlide(slide_path)
    
    region = slide.read_region(
        (tile['global_x'], tile['global_y']),
        0,
        (tile['width'], tile['height'])
    )
    
    img = np.array(region.convert('RGB'))
    
    # Save tile
    tile_path = output_dir / f"tile_{tile['tile_id']:04d}.png"
    cv2.imwrite(str(tile_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    slide.close()
    
    return str(tile_path)


def process_tile_cellpose(args):
    """
    Process single tile with Cellpose
    
    Args:
        args: (tile_path, tile_info, gpu_id, model_params)
    
    Returns:
        masks and tile_info
    """
    tile_path, tile_info, gpu_id, model_params = args
    
    try:
        # Load image
        img = cv2.imread(tile_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Cellpose
        device = torch.device(f'cuda:{gpu_id}')
        model = models.Cellpose(
            gpu=True,
            model_type=model_params['model_type'],
            device=device
        )
        
        masks, _, _, _ = model.eval(
            img,
            diameter=model_params['diameter'],
            channels=model_params['channels'],
            flow_threshold=model_params['flow_threshold'],
            cellprob_threshold=model_params['cellprob_threshold'],
            normalize=True
        )
        
        return {
            'tile_id': tile_info['tile_id'],
            'tile_info': tile_info,
            'masks': masks,
            'n_cells': len(np.unique(masks)) - 1,
            'success': True
        }
        
    except Exception as e:
        logger.error(f"Tile {tile_info['tile_id']} failed: {e}")
        return {'tile_id': tile_info['tile_id'], 'success': False}


def masks_to_cells_with_quality(masks: np.ndarray, tile_info: Dict, max_points: int = 100) -> List[Dict]:
    """
    Convert masks to cell objects with quality scores
    
    Returns:
        List of cells with centroids, polygons, and quality scores
    """
    cells = []
    cell_ids = np.unique(masks)
    cell_ids = cell_ids[cell_ids > 0]
    
    # Tile bbox for quality scoring
    tile_bbox = {
        'x_min': 0,
        'y_min': 0,
        'x_max': masks.shape[1],
        'y_max': masks.shape[0]
    }
    
    # IMPORTANT: overlap width for quality scoring
    overlap_width = 256
    
    for cell_id in cell_ids:
        # Extract bbox
        y, x = np.where(masks == cell_id)
        if len(y) == 0:
            continue
        
        y_min, y_max = int(y.min()), int(y.max() + 1)
        x_min, x_max = int(x.min()), int(x.max() + 1)
        
        # Centroid (local coordinates)
        cx_local = float(x.mean())
        cy_local = float(y.mean())
        
        # Quality score - distance to nearest boundary
        dist_to_boundary = min(
            cx_local - tile_bbox['x_min'],
            tile_bbox['x_max'] - cx_local,
            cy_local - tile_bbox['y_min'],
            tile_bbox['y_max'] - cy_local
        )
        
        # Normalize by overlap width
        quality_score = min(dist_to_boundary / overlap_width, 1.0)
        
        # Extract ROI
        roi = masks[y_min:y_max, x_min:x_max]
        cell_mask = (roi == cell_id).astype(np.uint8)
        
        # Contours with more detail
        contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_L1)
        if not contours:
            continue
        
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        
        if area < 10:
            continue
        
        # Gentle simplification to preserve shape
        perimeter = cv2.arcLength(contour, True)
        epsilon = perimeter * 0.005  # 0.5% tolerance
        contour = cv2.approxPolyDP(contour, epsilon, True)
        
        # Limit points if still too many
        if len(contour) > max_points:
            step = len(contour) // max_points
            contour = contour[::step]
        
        if len(contour) < 3:
            continue
        
        # Convert to global coordinates
        coords = []
        for pt in contour:
            gx = int(pt[0][0] + x_min + tile_info['global_x'])
            gy = int(pt[0][1] + y_min + tile_info['global_y'])
            coords.append([gx, gy])
        
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        
        # Global centroid
        cx_global = cx_local + tile_info['global_x']
        cy_global = cy_local + tile_info['global_y']
        
        cells.append({
            'centroid': (cx_global, cy_global),
            'polygon': coords,
            'area': float(area),
            'quality_score': quality_score,
            'tile_id': tile_info['tile_id'],
            'tile_bbox': {
                'x_min': tile_info['global_x'],
                'y_min': tile_info['global_y'],
                'x_max': tile_info['global_x'] + tile_info['width'],
                'y_max': tile_info['global_y'] + tile_info['height']
            }
        })
    
    return cells


def smart_merge_cells(all_cells: List[List[Dict]], iou_threshold: float = 0.3) -> List[Dict]:
    """
    Smart merge cells from overlapping tiles using quality scores
    
    Strategy:
    1. Build spatial index by centroid
    2. For each pair of nearby cells:
       - Calculate IoU OR centroid distance
       - If overlap detected, keep the one with higher quality score
    """
    logger.info("Smart merging cells from overlapping tiles...")
    
    # Flatten all cells
    flat_cells = []
    for cells in all_cells:
        flat_cells.extend(cells)
    
    logger.info(f"  Total cells before merge: {len(flat_cells)}")
    
    # Build spatial index (grid-based, smaller grid for better detection)
    grid_size = 30  # pixels - smaller grid for better overlap detection
    spatial_index = {}
    
    for i, cell in enumerate(flat_cells):
        cx, cy = cell['centroid']
        key = (int(cx / grid_size), int(cy / grid_size))
        
        if key not in spatial_index:
            spatial_index[key] = []
        spatial_index[key].append(i)
    
    # Find duplicates using IoU and quality scores
    to_keep = set(range(len(flat_cells)))
    removed_count = 0
    
    logger.info("  Computing IoU and quality scores...")
    
    for key, indices in tqdm(spatial_index.items(), desc="Merging", ncols=80):
        # Check neighboring cells in a 3x3 grid
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                neighbor_key = (key[0] + dx, key[1] + dy)
                if neighbor_key not in spatial_index:
                    continue
                
                neighbor_indices = spatial_index[neighbor_key]
                
                # Compare all pairs
                for i1 in indices:
                    if i1 not in to_keep:
                        continue
                    
                    cell1 = flat_cells[i1]
                    cx1, cy1 = cell1['centroid']
                    poly1 = Polygon(cell1['polygon'])
                    
                    if not poly1.is_valid:
                        poly1 = poly1.buffer(0)  # Try to fix invalid polygons
                    
                    if not poly1.is_valid:
                        continue
                    
                    for i2 in neighbor_indices:
                        if i2 <= i1 or i2 not in to_keep:
                            continue
                        
                        cell2 = flat_cells[i2]
                        cx2, cy2 = cell2['centroid']
                        
                        # Quick centroid distance check first (much faster)
                        dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
                        
                        # If centroids are very close, likely duplicate
                        if dist < 15:  # 15 pixels threshold
                            score1 = cell1['quality_score']
                            score2 = cell2['quality_score']
                            
                            if score1 < score2:
                                to_keep.discard(i1)
                                removed_count += 1
                                break
                            else:
                                to_keep.discard(i2)
                                removed_count += 1
                            continue
                        
                        # If centroids are far, skip expensive IoU calculation
                        if dist > 60:  # No overlap possible
                            continue
                        
                        # Calculate IoU for moderate distances
                        poly2 = Polygon(cell2['polygon'])
                        
                        if not poly2.is_valid:
                            poly2 = poly2.buffer(0)
                        
                        if not poly2.is_valid:
                            continue
                        
                        try:
                            intersection = poly1.intersection(poly2).area
                            
                            # If no intersection, skip
                            if intersection == 0:
                                continue
                            
                            union = poly1.union(poly2).area
                            
                            if union == 0:
                                continue
                            
                            iou = intersection / union
                            
                            # If overlap, keep the one with higher quality score
                            if iou > iou_threshold:
                                score1 = cell1['quality_score']
                                score2 = cell2['quality_score']
                                
                                if score1 < score2:
                                    to_keep.discard(i1)
                                    removed_count += 1
                                    break  # i1 removed, no need to check more
                                else:
                                    to_keep.discard(i2)
                                    removed_count += 1
                        
                        except Exception as e:
                            continue
    
    # Keep only unique cells
    unique_cells = [flat_cells[i] for i in sorted(to_keep)]
    
    logger.info(f"  Cells after merge: {len(unique_cells)}")
    logger.info(f"  Removed duplicates: {len(flat_cells) - len(unique_cells)}")
    
    return unique_cells


def cells_to_geojson(cells: List[Dict]) -> Dict:
    """Convert cells to QuPath-compatible GeoJSON"""
    features = []
    
    for cell in cells:
        feature = {
            "type": "Feature",
            "id": str(uuid.uuid4()),
            "geometry": {
                "type": "Polygon",
                "coordinates": [cell['polygon']]
            },
            "properties": {
                "objectType": "detection"
            }
        }
        features.append(feature)
    
    return {
        "type": "FeatureCollection",
        "features": features
    }


def main():
    parser = argparse.ArgumentParser(
        description='Tile-based Cellpose with Smart Merge',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--slide', required=True, help='Slide image path (SVS)')
    parser.add_argument('--roi', required=True, help='ROI GeoJSON file')
    parser.add_argument('--output', required=True, help='Output GeoJSON file')
    parser.add_argument('--tile-size', type=int, default=2048)
    parser.add_argument('--overlap', type=int, default=256)
    parser.add_argument('--model', default='cyto2')
    parser.add_argument('--diameter', type=float, default=30)
    parser.add_argument('--n-gpus', type=int, default=2)
    parser.add_argument('--iou-threshold', type=float, default=0.3, help='IoU threshold for merging (lower=more aggressive)')
    parser.add_argument('--max-points', type=int, default=100, help='Maximum points per polygon')
    parser.add_argument('--temp-dir', default='./temp_tiles')
    
    args = parser.parse_args()
    
    total_start = time.time()
    
    logger.info("=" * 80)
    logger.info("TILE-BASED CELLPOSE WITH SMART BOUNDARY FUSION V2")
    logger.info("=" * 80)
    logger.info(f"Slide: {args.slide}")
    logger.info(f"ROI: {args.roi}")
    logger.info(f"Tile size: {args.tile_size}, Overlap: {args.overlap}")
    logger.info(f"GPUs: {args.n_gpus}")
    logger.info(f"IoU threshold: {args.iou_threshold} (lower=more aggressive deduplication)")
    logger.info(f"Max points: {args.max_points} (higher=better shape accuracy)")
    logger.info("")
    
    # Step 1: Load ROI
    logger.info("Step 1: Loading ROI...")
    roi = load_roi_from_geojson(args.roi)
    logger.info(f"  ROI: {roi['width']} x {roi['height']} at ({roi['x']}, {roi['y']})")
    logger.info("")
    
    # Step 2: Create tiles
    logger.info("Step 2: Creating tile grid...")
    tiles = create_tile_grid(roi, args.tile_size, args.overlap)
    logger.info(f"  Created {len(tiles)} tiles")
    logger.info("")
    
    # Step 3: Extract tile images
    logger.info("Step 3: Extracting tile images...")
    temp_dir = Path(args.temp_dir)
    temp_dir.mkdir(exist_ok=True)
    
    tile_paths = []
    for tile in tqdm(tiles, desc="Extracting", ncols=80):
        path = extract_and_save_tile(args.slide, tile, temp_dir)
        tile_paths.append(path)
    logger.info(f"  Saved {len(tile_paths)} tiles to {temp_dir}")
    logger.info("")
    
    # Step 4: Cellpose inference (parallel GPU)
    logger.info(f"Step 4: Cellpose inference ({args.n_gpus} GPUs)...")
    
    model_params = {
        'model_type': args.model,
        'diameter': args.diameter,
        'channels': [0, 0],
        'flow_threshold': 0.4,
        'cellprob_threshold': 0.0
    }
    
    cellpose_args = [
        (tile_paths[i], tiles[i], i % args.n_gpus, model_params)
        for i in range(len(tiles))
    ]
    
    cellpose_results = []
    with Pool(args.n_gpus) as pool:
        for result in tqdm(
            pool.imap_unordered(process_tile_cellpose, cellpose_args),
            total=len(tiles),
            desc="Cellpose",
            ncols=80
        ):
            if result['success']:
                cellpose_results.append(result)
    
    total_cells = sum(r['n_cells'] for r in cellpose_results)
    logger.info(f"  Detected {total_cells} cells total")
    logger.info("")
    
    # Step 5: Convert to cells with quality scores (parallel CPU)
    logger.info("Step 5: Converting to cells with quality scores...")
    logger.info(f"  Max points per polygon: {args.max_points}")
    
    conversion_args = [(r['masks'], r['tile_info'], args.max_points) for r in cellpose_results]
    
    all_cells = []
    with Pool(cpu_count()) as pool:
        for cells in tqdm(
            pool.starmap(masks_to_cells_with_quality, conversion_args),
            total=len(conversion_args),
            desc="Converting",
            ncols=80
        ):
            all_cells.append(cells)
    
    logger.info(f"  Converted {sum(len(c) for c in all_cells)} cells")
    logger.info("")
    
    # Step 6: Smart merge
    logger.info("Step 6: Smart merging with quality scores...")
    unique_cells = smart_merge_cells(all_cells, args.iou_threshold)
    logger.info("")
    
    # Step 7: Save GeoJSON
    logger.info("Step 7: Saving GeoJSON...")
    geojson = cells_to_geojson(unique_cells)
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(geojson, f)
    
    file_size = output_path.stat().st_size / (1024**2)
    logger.info(f"  Saved: {output_path} ({file_size:.2f} MB)")
    logger.info("")
    
    # Summary
    total_time = time.time() - total_start
    
    logger.info("=" * 80)
    logger.info("COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    logger.info(f"Tiles: {len(tiles)}")
    logger.info(f"Cells detected: {total_cells}")
    logger.info(f"Unique cells after merge: {len(unique_cells)}")
    logger.info(f"Deduplication rate: {(1 - len(unique_cells)/total_cells)*100:.1f}%")
    logger.info(f"Output: {output_path}")
    logger.info("=" * 80)
    
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


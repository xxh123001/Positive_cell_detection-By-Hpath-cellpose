#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3: Convert Masks to GeoJSON (Parallel CPU)
并行CPU将masks转换为GeoJSON

Ultra-fast parallel mask-to-GeoJSON conversion
超快速并行mask转GeoJSON

Author: xiaohong xin
Date: 2025-10-24
Version: V1
"""

import numpy as np
import cv2
import json
import uuid
import argparse
from pathlib import Path
from tqdm import tqdm
import logging
import time
from multiprocessing import Pool, cpu_count

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def process_single_mask(args):
    """Convert single tile mask to GeoJSON"""
    mask_file, tile_info, simplify_level = args
    
    try:
        # Load mask
        masks = np.load(mask_file)
        cell_ids = np.unique(masks)
        cell_ids = cell_ids[cell_ids > 0]  # Exclude background
        
        features = []
        
        for cell_id in cell_ids:
            # Extract cell region
            y, x = np.where(masks == cell_id)
            if len(y) == 0:
                continue
            
            # Get bounding box
            y_min, y_max = int(y.min()), int(y.max() + 1)
            x_min, x_max = int(x.min()), int(x.max() + 1)
            
            # Extract ROI
            roi = masks[y_min:y_max, x_min:x_max]
            cell_mask = (roi == cell_id).astype(np.uint8)
            
            # Find contours
            contours, _ = cv2.findContours(
                cell_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            if not contours:
                continue
            
            # Get largest contour
            contour = max(contours, key=cv2.contourArea)
            
            # Simplify contour
            perimeter = cv2.arcLength(contour, True)
            epsilon = perimeter / simplify_level
            contour = cv2.approxPolyDP(contour, epsilon, True)
            
            if len(contour) < 3:
                continue
            
            # Convert to global coordinates
            coords = []
            for pt in contour:
                gx = int(pt[0][0] + x_min + tile_info['global_x'])
                gy = int(pt[0][1] + y_min + tile_info['global_y'])
                coords.append([gx, gy])
            
            # Close polygon
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            
            # Create feature
            features.append({
                "type": "Feature",
                "id": str(uuid.uuid4()),
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [coords]
                },
                "properties": {
                    "objectType": "detection",
                    "tile_id": tile_info['tile_id']
                }
            })
        
        return {
            'tile_id': tile_info['tile_id'],
            'success': True,
            'n_features': len(features),
            'features': features
        }
        
    except Exception as e:
        logger.error(f"Tile {tile_info['tile_id']} conversion failed: {e}")
        return {
            'tile_id': tile_info['tile_id'],
            'success': False,
            'error': str(e)
        }


def masks_to_geojson_parallel(output_dir: str, n_workers: int = 32, 
                             simplify_level: int = 16):
    """Convert all masks to GeoJSON in parallel"""
    
    output_path = Path(output_dir)
    masks_dir = output_path / "masks"
    geojson_dir = output_path / "geojson_tiles"
    geojson_dir.mkdir(exist_ok=True)
    
    logger.info("="*80)
    logger.info("STEP 3: MASKS TO GEOJSON (PARALLEL CPU)")
    logger.info("="*80)
    logger.info(f"Input: {masks_dir}")
    logger.info(f"Output: {geojson_dir}")
    logger.info(f"Workers: {n_workers}")
    logger.info(f"Simplification: 1/{simplify_level}")
    logger.info("")
    
    # Load tile specs
    specs_file = output_path / "tile_specs.json"
    with open(specs_file) as f:
        specs = json.load(f)
    
    tiles = specs['tiles']
    logger.info(f"Loaded {len(tiles)} tile specifications")
    logger.info("")
    
    # Prepare tasks
    logger.info("Preparing conversion tasks...")
    tasks = []
    for tile in tiles:
        mask_file = masks_dir / f"tile_{tile['tile_id']:04d}_masks.npy"
        
        if not mask_file.exists():
            logger.warning(f"Mask for tile {tile['tile_id']} not found, skipping")
            continue
        
        # Skip if already converted
        geojson_file = geojson_dir / f"tile_{tile['tile_id']:04d}.geojson"
        if geojson_file.exists():
            continue
        
        tasks.append((str(mask_file), tile, simplify_level))
    
    logger.info(f"Tasks to process: {len(tasks)}")
    logger.info("")
    
    if len(tasks) == 0:
        logger.info("All tiles already converted!")
        return
    
    # Run parallel conversion
    logger.info(f"Converting masks to GeoJSON ({n_workers} workers)...")
    start_time = time.time()
    
    results = []
    with Pool(processes=n_workers) as pool:
        for result in tqdm(
            pool.imap_unordered(process_single_mask, tasks),
            total=len(tasks),
            desc=f"Converting ({n_workers} CPUs)",
            ncols=80
        ):
            results.append(result)
            
            # Save individual tile GeoJSON
            if result['success']:
                tile_id = result['tile_id']
                geojson_file = geojson_dir / f"tile_{tile_id:04d}.geojson"
                
                with open(geojson_file, 'w') as f:
                    json.dump({
                        "type": "FeatureCollection",
                        "features": result['features']
                    }, f)
    
    elapsed = time.time() - start_time
    
    # Save results
    results_file = output_path / "geojson_conversion_results.json"
    
    # Don't save features in results (too large)
    results_summary = [
        {k: v for k, v in r.items() if k != 'features'}
        for r in results
    ]
    
    with open(results_file, 'w') as f:
        json.dump({
            'n_workers': n_workers,
            'simplify_level': simplify_level,
            'processing_time': elapsed,
            'results': results_summary
        }, f, indent=2)
    
    # Summary
    success_count = sum(1 for r in results if r['success'])
    total_features = sum(r.get('n_features', 0) for r in results if r['success'])
    
    logger.info("")
    logger.info("="*80)
    logger.info("STEP 3 COMPLETE")
    logger.info("="*80)
    logger.info(f"Converted: {success_count}/{len(results)} tiles")
    logger.info(f"Total features: {total_features:,}")
    logger.info(f"Processing time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    logger.info(f"Speed: {len(results)/elapsed:.2f} tiles/s")
    logger.info(f"Results: {results_file}")
    logger.info("="*80)


def main():
    parser = argparse.ArgumentParser(description='Step 3: Parallel mask to GeoJSON conversion')
    parser.add_argument('--output', required=True, help='Output directory (from step1)')
    parser.add_argument('--n-workers', type=int, default=32, help='Number of CPU workers (default: 32)')
    parser.add_argument('--simplify', type=int, default=16, help='Contour simplification level (default: 16)')
    
    args = parser.parse_args()
    
    masks_to_geojson_parallel(
        output_dir=args.output,
        n_workers=args.n_workers,
        simplify_level=args.simplify
    )


if __name__ == '__main__':
    main()


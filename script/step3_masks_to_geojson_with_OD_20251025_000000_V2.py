#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3 Enhanced: Convert Masks to GeoJSON with Optical Density Features
并行CPU将masks转换为GeoJSON并提取光密度特征

Ultra-fast parallel mask-to-GeoJSON conversion WITH optical density measurement
超快速并行mask转GeoJSON + 光密度值提取（用于IHC阳性率计算）

Author: xiaohong xin
Date: 2025-10-25
Version: V2 (Enhanced with OD features)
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


def rgb_to_od(rgb_image):
    """
    Convert RGB image to Optical Density (OD) space
    将RGB图像转换为光密度空间
    
    OD = -log10(I/I0), where I0 = 255 (white)
    """
    # Avoid log(0) by adding small epsilon
    rgb_norm = np.clip(rgb_image.astype(np.float32) / 255.0, 1e-6, 1.0)
    od = -np.log10(rgb_norm)
    return od


def extract_dab_channel(rgb_image):
    """
    Extract DAB channel from IHC image using color deconvolution
    使用颜色反卷积提取DAB通道（棕色阳性信号）
    
    Color deconvolution matrix for H-DAB staining
    """
    # H-DAB color deconvolution matrix (from Ruifrok & Johnston, 2001)
    # Rows: Hematoxylin, DAB, Residual
    M = np.array([
        [0.65, 0.70, 0.29],  # Hematoxylin (blue)
        [0.27, 0.57, 0.78],  # DAB (brown)
        [0.71, 0.42, 0.56]   # Residual
    ])
    
    # Convert to OD space
    od = rgb_to_od(rgb_image)
    
    # Reshape for matrix multiplication
    h, w, c = od.shape
    od_flat = od.reshape(-1, 3)
    
    # Deconvolve: OD = M * Stains => Stains = M^-1 * OD
    M_inv = np.linalg.inv(M)
    stains = np.dot(od_flat, M_inv.T)
    
    # Reshape back
    stains = stains.reshape(h, w, 3)
    
    # Return DAB channel (index 1)
    dab_channel = stains[:, :, 1]
    
    return dab_channel


def compute_cell_features(cell_mask, rgb_image):
    """
    Compute optical density and intensity features for a single cell
    计算单个细胞的光密度和强度特征
    
    Args:
        cell_mask: Binary mask of cell (uint8)
        rgb_image: RGB image of the region
    
    Returns:
        dict: Feature measurements
    """
    # Convert to grayscale (for general intensity)
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    
    # Extract DAB channel (for IHC positive signal)
    dab = extract_dab_channel(rgb_image)
    
    # Convert to OD space
    od = rgb_to_od(rgb_image)
    od_mean = np.mean(od, axis=2)  # Mean across RGB channels
    
    # Get cell pixels only
    cell_pixels_gray = gray[cell_mask > 0]
    cell_pixels_dab = dab[cell_mask > 0]
    cell_pixels_od = od_mean[cell_mask > 0]
    
    if len(cell_pixels_gray) == 0:
        return None
    
    # Compute features
    features = {
        # Basic intensity (grayscale)
        "intensity_mean": float(np.mean(cell_pixels_gray)),
        "intensity_max": float(np.max(cell_pixels_gray)),
        "intensity_min": float(np.min(cell_pixels_gray)),
        "intensity_std": float(np.std(cell_pixels_gray)),
        
        # Optical Density
        "od_mean": float(np.mean(cell_pixels_od)),
        "od_max": float(np.max(cell_pixels_od)),
        "od_min": float(np.min(cell_pixels_od)),
        "od_std": float(np.std(cell_pixels_od)),
        
        # DAB channel (IHC positive signal)
        "dab_mean": float(np.mean(cell_pixels_dab)),
        "dab_max": float(np.max(cell_pixels_dab)),
        "dab_min": float(np.min(cell_pixels_dab)),
        "dab_std": float(np.std(cell_pixels_dab)),
        
        # RGB channels
        "red_mean": float(np.mean(rgb_image[cell_mask > 0, 0])),
        "green_mean": float(np.mean(rgb_image[cell_mask > 0, 1])),
        "blue_mean": float(np.mean(rgb_image[cell_mask > 0, 2])),
        
        # Cell size
        "area_pixels": int(np.sum(cell_mask > 0)),
    }
    
    return features


def classify_staining_intensity(dab_mean, thresholds=(0.2, 0.4, 0.6)):
    """
    Classify staining intensity based on DAB value
    基于DAB值分类染色强度
    
    Args:
        dab_mean: Mean DAB optical density
        thresholds: (weak, moderate, strong) thresholds
    
    Returns:
        str: Classification (Negative/Weak/Moderate/Strong)
    """
    if dab_mean < thresholds[0]:
        return "Negative"
    elif dab_mean < thresholds[1]:
        return "Weak"
    elif dab_mean < thresholds[2]:
        return "Moderate"
    else:
        return "Strong"


def process_single_mask(args):
    """Convert single tile mask to GeoJSON with OD features"""
    mask_file, tile_info, tile_image_path, simplify_level, extract_od = args
    
    try:
        # Load mask
        masks = np.load(mask_file)
        cell_ids = np.unique(masks)
        cell_ids = cell_ids[cell_ids > 0]  # Exclude background
        
        # Load tile image (for OD extraction)
        tile_image = None
        if extract_od:
            tile_image = cv2.imread(str(tile_image_path))
            if tile_image is not None:
                tile_image = cv2.cvtColor(tile_image, cv2.COLOR_BGR2RGB)
        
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
            
            # Extract OD features if image is available
            properties = {
                "objectType": "detection",
                "tile_id": tile_info['tile_id'],
                "cell_id": int(cell_id)
            }
            
            if extract_od and tile_image is not None:
                # Extract cell region from image
                cell_image_roi = tile_image[y_min:y_max, x_min:x_max]
                
                # Compute features
                cell_features = compute_cell_features(cell_mask, cell_image_roi)
                
                if cell_features is not None:
                    properties.update(cell_features)
                    
                    # Add classification
                    properties["staining_intensity"] = classify_staining_intensity(
                        cell_features["dab_mean"]
                    )
                    
                    # Add positive/negative flag (for QuPath compatibility)
                    properties["isPositive"] = cell_features["dab_mean"] > 0.2
            
            # Create feature
            features.append({
                "type": "Feature",
                "id": str(uuid.uuid4()),
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [coords]
                },
                "properties": properties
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
                              simplify_level: int = 16, extract_od: bool = True):
    """Convert all masks to GeoJSON in parallel with OD extraction"""
    
    output_path = Path(output_dir)
    masks_dir = output_path / "masks"
    tiles_dir = output_path / "tiles"
    geojson_dir = output_path / "geojson_tiles_with_OD"
    geojson_dir.mkdir(exist_ok=True)
    
    logger.info("="*80)
    logger.info("STEP 3 ENHANCED: MASKS TO GEOJSON WITH OPTICAL DENSITY")
    logger.info("="*80)
    logger.info(f"Input masks: {masks_dir}")
    logger.info(f"Input tiles: {tiles_dir}")
    logger.info(f"Output: {geojson_dir}")
    logger.info(f"Workers: {n_workers}")
    logger.info(f"Simplification: 1/{simplify_level}")
    logger.info(f"Extract OD: {extract_od}")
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
        tile_image_path = tiles_dir / f"tile_{tile['tile_id']:04d}.png"
        
        if not mask_file.exists():
            logger.warning(f"Mask for tile {tile['tile_id']} not found, skipping")
            continue
        
        if extract_od and not tile_image_path.exists():
            logger.warning(f"Image for tile {tile['tile_id']} not found, OD extraction disabled")
            continue
        
        # Skip if already converted
        geojson_file = geojson_dir / f"tile_{tile['tile_id']:04d}.geojson"
        if geojson_file.exists():
            continue
        
        tasks.append((
            str(mask_file),
            tile,
            str(tile_image_path),
            simplify_level,
            extract_od
        ))
    
    logger.info(f"Tasks to process: {len(tasks)}")
    logger.info("")
    
    if len(tasks) == 0:
        logger.info("All tiles already converted!")
        return
    
    # Run parallel conversion
    logger.info(f"Converting masks to GeoJSON with OD ({n_workers} workers)...")
    start_time = time.time()
    
    results = []
    with Pool(processes=n_workers) as pool:
        for result in tqdm(
            pool.imap_unordered(process_single_mask, tasks),
            total=len(tasks),
            desc=f"Converting with OD ({n_workers} CPUs)",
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
                    }, f, indent=2)
    
    elapsed = time.time() - start_time
    
    # Save results
    results_file = output_path / "geojson_conversion_with_OD_results.json"
    
    # Don't save features in results (too large)
    results_summary = [
        {k: v for k, v in r.items() if k != 'features'}
        for r in results
    ]
    
    with open(results_file, 'w') as f:
        json.dump({
            'n_workers': n_workers,
            'simplify_level': simplify_level,
            'extract_od': extract_od,
            'processing_time': elapsed,
            'results': results_summary
        }, f, indent=2)
    
    # Summary
    success_count = sum(1 for r in results if r['success'])
    total_features = sum(r.get('n_features', 0) for r in results if r['success'])
    
    logger.info("")
    logger.info("="*80)
    logger.info("STEP 3 ENHANCED COMPLETE")
    logger.info("="*80)
    logger.info(f"Converted: {success_count}/{len(results)} tiles")
    logger.info(f"Total cells: {total_features:,}")
    logger.info(f"Processing time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    logger.info(f"Speed: {len(results)/elapsed:.2f} tiles/s")
    logger.info(f"Output: {geojson_dir}")
    logger.info(f"Results: {results_file}")
    logger.info("")
    logger.info("Features extracted per cell:")
    logger.info("  - Intensity (mean, max, min, std)")
    logger.info("  - Optical Density (mean, max, min, std)")
    logger.info("  - DAB channel (mean, max, min, std)")
    logger.info("  - RGB channels (mean)")
    logger.info("  - Staining intensity classification")
    logger.info("  - Positive/Negative flag")
    logger.info("="*80)


def main():
    parser = argparse.ArgumentParser(
        description='Step 3 Enhanced: Mask to GeoJSON with Optical Density features'
    )
    parser.add_argument('--output', required=True, help='Output directory (from step1)')
    parser.add_argument('--n-workers', type=int, default=32, 
                       help='Number of CPU workers (default: 32)')
    parser.add_argument('--simplify', type=int, default=16, 
                       help='Contour simplification level (default: 16)')
    parser.add_argument('--no-od', action='store_true',
                       help='Skip OD extraction (geometry only)')
    
    args = parser.parse_args()
    
    masks_to_geojson_parallel(
        output_dir=args.output,
        n_workers=args.n_workers,
        simplify_level=args.simplify,
        extract_od=not args.no_od
    )


if __name__ == '__main__':
    main()



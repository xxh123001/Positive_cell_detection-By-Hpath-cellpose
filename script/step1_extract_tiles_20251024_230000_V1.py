#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1: Extract Tiles from ROI
从ROI区域提取小图块（带重叠）

High-efficiency tile extraction with overlap for boundary fusion
高效切分小图，带重叠区域用于边界融合

Author: xiaohong xin
Date: 2025-10-24
Version: V1
"""

import numpy as np
import cv2
import json
import openslide
import argparse
from pathlib import Path
from tqdm import tqdm
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_roi_from_geojson(geojson_path: str) -> dict:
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


def create_tile_specs(roi: dict, tile_size: int = 2048, overlap: int = 256):
    """Create tile specifications with overlap"""
    tiles = []
    stride = tile_size - overlap
    
    n_cols = (roi['width'] + stride - 1) // stride
    n_rows = (roi['height'] + stride - 1) // stride
    
    logger.info(f"ROI size: {roi['width']} x {roi['height']}")
    logger.info(f"Tile grid: {n_cols} cols x {n_rows} rows")
    logger.info(f"Tile size: {tile_size}, Overlap: {overlap}, Stride: {stride}")
    
    for row in range(n_rows):
        for col in range(n_cols):
            x = col * stride
            y = row * stride
            
            # Clip to ROI bounds
            x_end = min(x + tile_size, roi['width'])
            y_end = min(y + tile_size, roi['height'])
            
            # Adjust start if we're at the edge
            actual_w = x_end - x
            actual_h = y_end - y
            
            tiles.append({
                'tile_id': len(tiles),
                'row': row,
                'col': col,
                'x': x,
                'y': y,
                'width': actual_w,
                'height': actual_h,
                'global_x': roi['x'] + x,
                'global_y': roi['y'] + y
            })
    
    return tiles


def extract_tiles(slide_path: str, roi_geojson: str, output_dir: str, 
                 tile_size: int = 2048, overlap: int = 256):
    """Extract tiles from slide based on ROI"""
    
    output_path = Path(output_dir)
    tiles_dir = output_path / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("="*80)
    logger.info("STEP 1: EXTRACT TILES FROM ROI")
    logger.info("="*80)
    logger.info(f"Slide: {slide_path}")
    logger.info(f"ROI: {roi_geojson}")
    logger.info(f"Output: {output_dir}")
    logger.info("")
    
    # Load ROI
    logger.info("Loading ROI...")
    roi = load_roi_from_geojson(roi_geojson)
    logger.info(f"  ROI: ({roi['x']}, {roi['y']}) + {roi['width']} x {roi['height']}")
    logger.info("")
    
    # Create tile specs
    logger.info("Creating tile specifications...")
    tiles = create_tile_specs(roi, tile_size, overlap)
    logger.info(f"  Total tiles: {len(tiles)}")
    logger.info("")
    
    # Save tile specs
    specs_file = output_path / "tile_specs.json"
    with open(specs_file, 'w') as f:
        json.dump({
            'roi': roi,
            'tile_size': tile_size,
            'overlap': overlap,
            'n_tiles': len(tiles),
            'tiles': tiles
        }, f, indent=2)
    logger.info(f"Saved tile specs: {specs_file}")
    logger.info("")
    
    # Extract tiles
    logger.info("Extracting tiles from slide...")
    start_time = time.time()
    
    slide = openslide.OpenSlide(slide_path)
    
    for tile in tqdm(tiles, desc="Extracting tiles", ncols=80):
        tile_path = tiles_dir / f"tile_{tile['tile_id']:04d}.png"
        
        # Skip if already exists
        if tile_path.exists():
            continue
        
        # Read region from slide
        region = slide.read_region(
            (tile['global_x'], tile['global_y']),
            0,
            (tile['width'], tile['height'])
        )
        
        # Convert to RGB and save
        img = np.array(region.convert('RGB'))
        cv2.imwrite(str(tile_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    slide.close()
    
    elapsed = time.time() - start_time
    logger.info(f"Extracted {len(tiles)} tiles in {elapsed:.1f}s")
    logger.info("")
    
    # Summary
    logger.info("="*80)
    logger.info("STEP 1 COMPLETE")
    logger.info("="*80)
    logger.info(f"Tiles directory: {tiles_dir}")
    logger.info(f"Tile specs: {specs_file}")
    logger.info(f"Total tiles: {len(tiles)}")
    logger.info("="*80)


def main():
    parser = argparse.ArgumentParser(description='Step 1: Extract tiles from ROI')
    parser.add_argument('--slide', required=True, help='Slide image (SVS/TIFF)')
    parser.add_argument('--roi', required=True, help='ROI GeoJSON file')
    parser.add_argument('--output', required=True, help='Output directory')
    parser.add_argument('--tile-size', type=int, default=2048, help='Tile size (default: 2048)')
    parser.add_argument('--overlap', type=int, default=256, help='Overlap size (default: 256)')
    
    args = parser.parse_args()
    
    extract_tiles(
        slide_path=args.slide,
        roi_geojson=args.roi,
        output_dir=args.output,
        tile_size=args.tile_size,
        overlap=args.overlap
    )


if __name__ == '__main__':
    main()


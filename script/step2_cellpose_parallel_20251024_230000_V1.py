#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2: Cellpose Segmentation (Parallel GPU)
并行GPU进行Cellpose细胞分割

Ultra-fast parallel Cellpose inference with multiple GPUs
超快速多GPU并行Cellpose推理

Author: xiaohong xin
Date: 2025-10-24
Version: V1
"""

import numpy as np
import cv2
import json
import torch
import argparse
from pathlib import Path
from tqdm import tqdm
import logging
import time
from multiprocessing import Pool, cpu_count
from cellpose import models

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def process_single_tile(args):
    """Process single tile with Cellpose on specific GPU"""
    tile_path, gpu_id, model_type, diameter, tile_id, masks_dir = args
    
    try:
        # Load image
        img = cv2.imread(str(tile_path))
        if img is None:
            return {'tile_id': tile_id, 'success': False, 'error': 'Failed to load image'}
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Initialize Cellpose model on specific GPU
        device = torch.device(f'cuda:{gpu_id}')
        model = models.Cellpose(gpu=True, model_type=model_type, device=device)
        
        # Run segmentation
        masks, flows, styles, diams = model.eval(
            img,
            diameter=diameter,
            channels=[0, 0],
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            normalize=True
        )
        
        # Save masks
        mask_file = Path(masks_dir) / f"tile_{tile_id:04d}_masks.npy"
        np.save(mask_file, masks)
        
        n_cells = len(np.unique(masks)) - 1  # Exclude background (0)
        
        return {
            'tile_id': tile_id,
            'success': True,
            'n_cells': n_cells,
            'mask_file': str(mask_file),
            'image_shape': img.shape[:2]
        }
        
    except Exception as e:
        logger.error(f"Tile {tile_id} failed: {e}")
        return {
            'tile_id': tile_id,
            'success': False,
            'error': str(e)
        }


def cellpose_parallel(output_dir: str, model_type: str = 'cyto2', 
                     diameter: float = 30, n_gpus: int = 2):
    """Run Cellpose on all tiles in parallel"""
    
    output_path = Path(output_dir)
    tiles_dir = output_path / "tiles"
    masks_dir = output_path / "masks"
    masks_dir.mkdir(exist_ok=True)
    
    logger.info("="*80)
    logger.info("STEP 2: CELLPOSE SEGMENTATION (PARALLEL GPU)")
    logger.info("="*80)
    logger.info(f"Input: {tiles_dir}")
    logger.info(f"Output: {masks_dir}")
    logger.info(f"Model: {model_type}")
    logger.info(f"Diameter: {diameter}")
    logger.info(f"GPUs: {n_gpus}")
    logger.info("")
    
    # Load tile specs
    specs_file = output_path / "tile_specs.json"
    if not specs_file.exists():
        raise FileNotFoundError(f"Tile specs not found: {specs_file}\nPlease run step1 first!")
    
    with open(specs_file) as f:
        specs = json.load(f)
    
    tiles = specs['tiles']
    logger.info(f"Loaded {len(tiles)} tile specifications")
    logger.info("")
    
    # Prepare arguments for parallel processing
    logger.info("Preparing parallel processing tasks...")
    tasks = []
    for tile in tiles:
        tile_path = tiles_dir / f"tile_{tile['tile_id']:04d}.png"
        
        # Skip if mask already exists
        mask_file = masks_dir / f"tile_{tile['tile_id']:04d}_masks.npy"
        if mask_file.exists():
            continue
        
        if not tile_path.exists():
            logger.warning(f"Tile {tile['tile_id']} image not found, skipping")
            continue
        
        # Distribute across GPUs
        gpu_id = tile['tile_id'] % n_gpus
        
        tasks.append((
            str(tile_path),
            gpu_id,
            model_type,
            diameter,
            tile['tile_id'],
            str(masks_dir)
        ))
    
    logger.info(f"Tasks to process: {len(tasks)}")
    logger.info("")
    
    if len(tasks) == 0:
        logger.info("All tiles already processed!")
        return
    
    # Run parallel processing
    logger.info(f"Running Cellpose on {n_gpus} GPUs...")
    start_time = time.time()
    
    results = []
    with Pool(processes=n_gpus) as pool:
        for result in tqdm(
            pool.imap_unordered(process_single_tile, tasks),
            total=len(tasks),
            desc=f"Cellpose ({n_gpus} GPUs)",
            ncols=80
        ):
            results.append(result)
    
    elapsed = time.time() - start_time
    
    # Save results
    results_file = output_path / "cellpose_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'model': model_type,
            'diameter': diameter,
            'n_gpus': n_gpus,
            'processing_time': elapsed,
            'results': results
        }, f, indent=2)
    
    # Summary
    success_count = sum(1 for r in results if r['success'])
    total_cells = sum(r.get('n_cells', 0) for r in results if r['success'])
    
    logger.info("")
    logger.info("="*80)
    logger.info("STEP 2 COMPLETE")
    logger.info("="*80)
    logger.info(f"Processed: {success_count}/{len(results)} tiles")
    logger.info(f"Total cells detected: {total_cells:,}")
    logger.info(f"Processing time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    logger.info(f"Speed: {len(results)/elapsed:.2f} tiles/s")
    logger.info(f"Results: {results_file}")
    logger.info("="*80)


def main():
    parser = argparse.ArgumentParser(description='Step 2: Cellpose parallel GPU segmentation')
    parser.add_argument('--output', required=True, help='Output directory (from step1)')
    parser.add_argument('--model', default='cyto2', help='Cellpose model (default: cyto2)')
    parser.add_argument('--diameter', type=float, default=30, help='Cell diameter (default: 30)')
    parser.add_argument('--n-gpus', type=int, default=2, help='Number of GPUs (default: 2)')
    
    args = parser.parse_args()
    
    cellpose_parallel(
        output_dir=args.output,
        model_type=args.model,
        diameter=args.diameter,
        n_gpus=args.n_gpus
    )


if __name__ == '__main__':
    main()


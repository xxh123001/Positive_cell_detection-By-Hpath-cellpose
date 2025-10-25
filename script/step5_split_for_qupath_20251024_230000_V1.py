#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 5: Split GeoJSON for QuPath Import
将GeoJSON分批以便QuPath导入

Split large GeoJSON into manageable batches for QuPath.
将大型GeoJSON分成可管理的批次供QuPath使用。

Author: xiaohong xin
Date: 2025-10-24
Version: V1
"""

import json
import argparse
import logging
from pathlib import Path
from tqdm import tqdm
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def polygon_area(coords):
    """Calculate polygon area using shoelace formula"""
    x = [p[0] for p in coords]
    y = [p[1] for p in coords]
    return 0.5 * abs(sum(x[i]*y[i+1] - x[i+1]*y[i] for i in range(-1, len(x)-1)))


def ensure_ccw(coords):
    """Ensure polygon coordinates are counter-clockwise for QuPath"""
    x = [p[0] for p in coords[:-1]]
    y = [p[1] for p in coords[:-1]]
    signed_area = sum(x[i]*y[i+1] - x[i+1]*y[i] for i in range(-1, len(x)-1))
    
    if signed_area < 0:
        coords_reversed = list(reversed(coords[:-1]))
        coords_reversed.append(coords_reversed[0])
        return coords_reversed
    
    return coords


def split_and_fix_geojson(output_dir: str, batch_size: int = 10000):
    """
    Split merged GeoJSON into batches and fix for QuPath compatibility
    """
    
    output_path = Path(output_dir)
    
    logger.info("="*80)
    logger.info("STEP 5: SPLIT GEOJSON FOR QUPATH")
    logger.info("="*80)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Batch size: {batch_size:,}")
    logger.info("")
    
    # Find merged GeoJSON
    merged_file = output_path / "merged_detections.geojson"
    if not merged_file.exists():
        raise FileNotFoundError(f"Merged GeoJSON not found: {merged_file}")
    
    logger.info(f"Input: {merged_file}")
    logger.info("")
    
    # Load GeoJSON
    logger.info("Loading GeoJSON...")
    with open(merged_file) as f:
        data = json.load(f)
    
    features = data.get('features', [])
    logger.info(f"  Total features: {len(features):,}")
    logger.info("")
    
    # Fix and validate features
    logger.info("Fixing and validating features for QuPath...")
    
    valid_features = []
    fixed_count = 0
    
    for feature in tqdm(features, desc="Processing", ncols=80):
        try:
            coords = feature['geometry']['coordinates'][0]
            
            # Skip invalid polygons
            if len(coords) < 4 or polygon_area(coords) < 1.0:
                continue
            
            # Ensure counter-clockwise
            coords_fixed = ensure_ccw(coords)
            if coords_fixed != coords:
                fixed_count += 1
                feature['geometry']['coordinates'][0] = coords_fixed
            
            # Add QuPath properties
            if 'properties' not in feature:
                feature['properties'] = {}
            
            feature['properties']['objectType'] = 'detection'
            
            if 'classification' not in feature['properties']:
                feature['properties']['classification'] = {
                    'name': 'Cell',
                    'colorRGB': -3670016
                }
            
            # Add area measurement
            area = polygon_area(coords_fixed)
            feature['properties']['measurements'] = [
                {
                    'name': 'Area µm^2',
                    'value': area * 0.137 * 0.137
                }
            ]
            
            valid_features.append(feature)
            
        except Exception:
            continue
    
    logger.info(f"  Valid features: {len(valid_features):,}")
    logger.info(f"  Orientation fixed: {fixed_count:,}")
    logger.info("")
    
    # Create batches directory
    batches_dir = output_path / "batches"
    batches_dir.mkdir(exist_ok=True)
    
    # Calculate number of batches
    n_batches = (len(valid_features) + batch_size - 1) // batch_size
    logger.info(f"Creating {n_batches} batches...")
    logger.info("")
    
    # Split into batches
    for batch_idx in range(n_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(valid_features))
        
        batch_features = valid_features[start_idx:end_idx]
        
        batch_data = {
            "type": "FeatureCollection",
            "features": batch_features
        }
        
        batch_file = batches_dir / f"batch_{batch_idx+1:03d}_of_{n_batches:03d}.geojson"
        with open(batch_file, 'w') as f:
            json.dump(batch_data, f)
        
        file_size = batch_file.stat().st_size / (1024**2)
        logger.info(f"  Batch {batch_idx+1}/{n_batches}: {len(batch_features):,} cells, {file_size:.2f} MB")
    
    logger.info("")
    
    # Create QuPath import script
    import_script = batches_dir / "import_all_batches.groovy"
    with open(import_script, 'w') as f:
        f.write("""/**
 * QuPath Script: Import All Cell Detection Batches
 * 批量导入所有细胞检测结果
 * 
 * Author: xiaohong xin
 * Date: 2025-10-24
 * 
 * Usage:
 * 1. Open your image in QuPath
 * 2. Automate -> Show script editor
 * 3. Run this script
 */

import qupath.lib.io.GsonTools
import qupath.lib.objects.PathObjects
import com.google.gson.reflect.TypeToken

// Batch files directory
def batchDir = new File('%s')

// Get all batch files
def batchFiles = batchDir.listFiles().findAll { 
    it.name.startsWith('batch_') && it.name.endsWith('.geojson')
}.sort()

println "="*60
println "Importing Cell Detections"
println "="*60
println "Found ${batchFiles.size()} batch files"
println "Total estimated cells: %d"
println ""

def totalImported = 0
def startTime = System.currentTimeMillis()

batchFiles.eachWithIndex { file, idx ->
    println "Batch ${idx+1}/${batchFiles.size()}: ${file.name}"
    
    try {
        def gson = GsonTools.getInstance(true)
        def geojson = gson.fromJson(file.text, Map.class)
        
        def features = geojson.features
        def detections = features.collect { feature ->
            def geom = gson.fromJson(
                gson.toJson(feature.geometry), 
                com.vividsolutions.jts.geom.Geometry.class
            )
            
            def detection = PathObjects.createDetectionObject(geom)
            
            // Set classification
            if (feature.properties?.classification) {
                def pathClass = getPathClass(feature.properties.classification.name)
                detection.setPathClass(pathClass)
            }
            
            return detection
        }
        
        addObjects(detections)
        totalImported += detections.size()
        
        println "  -> Imported ${detections.size()} cells (Total: ${totalImported})"
        
    } catch (Exception e) {
        println "  -> ERROR: ${e.message}"
    }
}

def elapsed = (System.currentTimeMillis() - startTime) / 1000.0

println ""
println "="*60
println "Import Complete!"
println "="*60
println "Total cells imported: ${totalImported}"
println "Time elapsed: ${elapsed} seconds"
println ""
println "Next step: Run Step 6 to convert to annotations"
println "="*60

fireHierarchyUpdate()
""" % (str(batches_dir), len(valid_features)))
    
    logger.info(f"Created import script: {import_script}")
    logger.info("")
    
    # Summary
    logger.info("="*80)
    logger.info("STEP 5 COMPLETE")
    logger.info("="*80)
    logger.info(f"Total cells: {len(valid_features):,}")
    logger.info(f"Batches created: {n_batches}")
    logger.info(f"Batch size: {batch_size:,}")
    logger.info(f"Output: {batches_dir}")
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Open QuPath and load your image")
    logger.info("  2. Automate -> Show script editor")
    logger.info(f"  3. Run: {import_script}")
    logger.info("  4. Then run Step 6 to convert to annotations")
    logger.info("="*80)


def main():
    parser = argparse.ArgumentParser(description='Step 5: Split GeoJSON for QuPath')
    parser.add_argument('--output', required=True, help='Output directory (from previous steps)')
    parser.add_argument('--batch-size', type=int, default=10000, help='Cells per batch (default: 10000)')
    
    args = parser.parse_args()
    
    split_and_fix_geojson(
        output_dir=args.output,
        batch_size=args.batch_size
    )


if __name__ == '__main__':
    main()


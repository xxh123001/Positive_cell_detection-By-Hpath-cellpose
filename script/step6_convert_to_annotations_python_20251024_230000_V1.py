#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 6: Convert to Annotations (Python Version)
将GeoJSON从detections转换为annotations（Python版本）

This script processes GeoJSON files to:
1. Remove any line geometries (Delaunay triangulation)
2. Convert detections to annotations
3. Create QuPath-compatible annotation files

Author: xiaohong xin
Date: 2025-10-24
Version: V1
"""

import json
import argparse
import logging
from pathlib import Path
from tqdm import tqdm
import shutil

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def is_line_geometry(geometry):
    """Check if geometry is a line (to be removed)"""
    geom_type = geometry.get('type', '')
    if geom_type == 'LineString':
        return True
    if geom_type == 'MultiLineString':
        return True
    return False


def convert_to_annotation(feature):
    """Convert detection feature to annotation feature"""
    # Change object type to annotation
    if 'properties' not in feature:
        feature['properties'] = {}
    
    feature['properties']['objectType'] = 'annotation'
    
    # Keep classification if exists
    if 'classification' not in feature['properties']:
        feature['properties']['classification'] = {
            'name': 'Cell',
            'colorRGB': -3670016  # Default red color
        }
    
    return feature


def process_geojson_file(input_file: Path, output_file: Path):
    """
    Process single GeoJSON file:
    - Remove line geometries
    - Convert detections to annotations
    """
    
    with open(input_file) as f:
        data = json.load(f)
    
    features = data.get('features', [])
    
    # Filter and convert
    processed_features = []
    lines_removed = 0
    
    for feature in features:
        geometry = feature.get('geometry', {})
        
        # Skip line geometries (Delaunay triangulation)
        if is_line_geometry(geometry):
            lines_removed += 1
            continue
        
        # Convert to annotation
        processed_feature = convert_to_annotation(feature)
        processed_features.append(processed_feature)
    
    # Create output GeoJSON
    output_data = {
        "type": "FeatureCollection",
        "features": processed_features
    }
    
    # Save
    with open(output_file, 'w') as f:
        json.dump(output_data, f)
    
    return len(processed_features), lines_removed


def process_all_batches(input_dir: Path, output_dir: Path):
    """Process all batch files in directory"""
    
    logger.info("="*80)
    logger.info("STEP 6: CONVERT TO ANNOTATIONS (PYTHON)")
    logger.info("="*80)
    logger.info(f"Input: {input_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info("")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all batch files
    batch_files = sorted(input_dir.glob("batch_*.geojson"))
    
    if not batch_files:
        logger.error("No batch files found!")
        return
    
    logger.info(f"Found {len(batch_files)} batch files")
    logger.info("")
    
    # Process each batch
    total_annotations = 0
    total_lines_removed = 0
    
    for batch_file in tqdm(batch_files, desc="Processing batches", ncols=80):
        output_file = output_dir / f"annotation_{batch_file.name}"
        
        n_annotations, n_lines = process_geojson_file(batch_file, output_file)
        
        total_annotations += n_annotations
        total_lines_removed += n_lines
    
    logger.info("")
    logger.info(f"Processed {len(batch_files)} batches")
    logger.info(f"  Total annotations: {total_annotations:,}")
    logger.info(f"  Lines removed: {total_lines_removed:,}")
    logger.info("")
    
    # Create QuPath import script for annotations
    import_script = output_dir / "import_annotations.groovy"
    with open(import_script, 'w') as f:
        f.write("""/**
 * QuPath Script: Import Annotation Batches
 * 导入标注批次（无Delaunay线条）
 * 
 * Author: xiaohong xin
 * Date: 2025-10-24
 * 
 * Usage:
 * 1. Open your image in QuPath
 * 2. Run this script in Script Editor
 */

import qupath.lib.io.GsonTools
import qupath.lib.objects.PathObjects

def annotDir = new File('%s')

def annotFiles = annotDir.listFiles().findAll { 
    it.name.startsWith('annotation_batch_') && it.name.endsWith('.geojson')
}.sort()

println "="*60
println "Importing Cell Annotations"
println "="*60
println "Found ${annotFiles.size()} annotation files"
println ""

def totalImported = 0

annotFiles.eachWithIndex { file, idx ->
    println "Importing ${idx+1}/${annotFiles.size()}: ${file.name}"
    
    try {
        def gson = GsonTools.getInstance(true)
        def geojson = gson.fromJson(file.text, Map.class)
        
        def features = geojson.features
        def annotations = features.collect { feature ->
            def geom = gson.fromJson(
                gson.toJson(feature.geometry), 
                com.vividsolutions.jts.geom.Geometry.class
            )
            
            def annotation = PathObjects.createAnnotationObject(geom)
            
            // Set classification
            if (feature.properties?.classification) {
                def pathClass = getPathClass(feature.properties.classification.name)
                annotation.setPathClass(pathClass)
            }
            
            return annotation
        }
        
        addObjects(annotations)
        totalImported += annotations.size()
        
        println "  -> Imported ${annotations.size()} cells (Total: ${totalImported})"
        
    } catch (Exception e) {
        println "  -> ERROR: ${e.message}"
    }
}

println ""
println "="*60
println "Import Complete!"
println "="*60
println "Total annotations imported: ${totalImported}"
println "Note: No Delaunay lines present"
println "="*60

fireHierarchyUpdate()
""" % str(output_dir))
    
    logger.info(f"Created import script: {import_script}")
    logger.info("")
    
    # Create merged annotation file
    logger.info("Creating merged annotation file...")
    
    all_features = []
    for batch_file in batch_files:
        output_file = output_dir / f"annotation_{batch_file.name}"
        with open(output_file) as f:
            data = json.load(f)
            all_features.extend(data.get('features', []))
    
    merged_file = output_dir / "merged_annotations.geojson"
    with open(merged_file, 'w') as f:
        json.dump({
            "type": "FeatureCollection",
            "features": all_features
        }, f)
    
    file_size = merged_file.stat().st_size / (1024**2)
    logger.info(f"  Saved: {merged_file}")
    logger.info(f"  File size: {file_size:.2f} MB")
    logger.info(f"  Features: {len(all_features):,}")
    logger.info("")
    
    # Summary
    logger.info("="*80)
    logger.info("STEP 6 COMPLETE")
    logger.info("="*80)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Annotation batches: {len(batch_files)}")
    logger.info(f"Total annotations: {total_annotations:,}")
    logger.info(f"Lines removed: {total_lines_removed:,}")
    logger.info("")
    logger.info("Files created:")
    logger.info(f"  - {len(batch_files)} annotation batch files")
    logger.info(f"  - merged_annotations.geojson ({file_size:.2f} MB)")
    logger.info(f"  - import_annotations.groovy (QuPath script)")
    logger.info("")
    logger.info("Import to QuPath:")
    logger.info(f"  Option 1: Run {import_script}")
    logger.info(f"  Option 2: Import {merged_file} directly")
    logger.info("="*80)


def main():
    parser = argparse.ArgumentParser(
        description='Step 6: Convert detections to annotations (Python)'
    )
    parser.add_argument('--input', required=True, help='Input batches directory')
    parser.add_argument('--output', required=True, help='Output annotations directory')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return
    
    process_all_batches(input_dir, output_dir)


if __name__ == '__main__':
    main()


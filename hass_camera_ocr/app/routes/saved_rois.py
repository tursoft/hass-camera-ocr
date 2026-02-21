"""Saved ROIs and OCR training routes."""

import os
import re
import json
import time
import base64
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from flask import jsonify, request, Response
from urllib.parse import unquote

from config import logger, ML_AVAILABLE, SAVED_ROIS_PATH
from services.ml_service import MLService


def register_saved_rois_routes(app, processor):

    @app.route('/api/saved-rois/<camera_name>', methods=['GET'])
    def get_saved_rois(camera_name):
        """Get saved ROIs for a camera."""
        rois = []
        roi_dir = Path(SAVED_ROIS_PATH) / camera_name
        if roi_dir.exists():
            for json_file in roi_dir.glob('*.json'):
                try:
                    with open(json_file, 'r') as f:
                        roi_data = json.load(f)
                        roi_data['id'] = json_file.stem
                        rois.append(roi_data)
                except Exception as e:
                    logger.error(f"Error loading ROI {json_file}: {e}")
        # Sort by timestamp descending
        rois.sort(key=lambda x: x.get('timestamp', 0), reverse=True)
        return jsonify(rois)

    @app.route('/api/saved-rois/<camera_name>', methods=['POST'])
    def save_roi(camera_name):
        """Save an ROI with screenshot."""
        data = request.json
        roi = data.get('roi', {})
        screenshot = data.get('screenshot', '')  # base64 image
        extracted_value = data.get('extracted_value')
        validated_value = data.get('validated_value')

        if not roi or not screenshot:
            return jsonify({'error': 'ROI and screenshot required'}), 400

        # Create camera ROI directory
        roi_dir = Path(SAVED_ROIS_PATH) / camera_name
        roi_dir.mkdir(parents=True, exist_ok=True)

        # Generate unique ID
        roi_id = f"roi_{int(time.time() * 1000)}"

        # Save screenshot
        img_data = base64.b64decode(screenshot)
        img_path = roi_dir / f"{roi_id}.png"
        with open(img_path, 'wb') as f:
            f.write(img_data)

        # Save ROI metadata
        roi_data = {
            'roi': roi,
            'timestamp': time.time(),
            'camera': camera_name,
            'extracted_value': extracted_value
        }

        # Add validated value if provided
        if validated_value is not None:
            roi_data['validated_value'] = validated_value
            roi_data['validated_at'] = time.time()

        json_path = roi_dir / f"{roi_id}.json"
        with open(json_path, 'w') as f:
            json.dump(roi_data, f)

        return jsonify({'success': True, 'id': roi_id})

    @app.route('/api/saved-rois/<camera_name>/<roi_id>', methods=['DELETE'])
    def delete_saved_roi(camera_name, roi_id):
        """Delete a saved ROI."""
        roi_dir = Path(SAVED_ROIS_PATH) / camera_name

        # Delete both JSON and image files
        json_path = roi_dir / f"{roi_id}.json"
        img_path = roi_dir / f"{roi_id}.png"

        deleted = False
        if json_path.exists():
            json_path.unlink()
            deleted = True
        if img_path.exists():
            img_path.unlink()
            deleted = True

        if deleted:
            return jsonify({'success': True})
        return jsonify({'error': 'ROI not found'}), 404

    @app.route('/api/saved-rois/<camera_name>/<roi_id>/image')
    def get_saved_roi_image(camera_name, roi_id):
        """Get saved ROI screenshot image."""
        img_path = Path(SAVED_ROIS_PATH) / camera_name / f"{roi_id}.png"
        if not img_path.exists():
            return jsonify({'error': 'Image not found'}), 404

        with open(img_path, 'rb') as f:
            return Response(f.read(), mimetype='image/png')

    @app.route('/api/saved-rois/<camera_name>/<roi_id>/validate', methods=['POST'])
    def validate_roi(camera_name, roi_id):
        """Save user-validated value for a saved ROI for OCR training."""
        camera_name = unquote(camera_name)
        roi_id = unquote(roi_id)

        data = request.json
        validated_value = data.get('value')

        logger.info(f"Validating ROI: camera={camera_name}, roi_id={roi_id}, value={validated_value}")

        if validated_value is None:
            return jsonify({'error': 'Value required'}), 400

        # Load the specific ROI JSON file
        roi_file = Path(SAVED_ROIS_PATH) / camera_name / f'{roi_id}.json'
        if not roi_file.exists():
            logger.warning(f"ROI file not found: {roi_file}")
            return jsonify({'error': f'ROI not found: {roi_id}'}), 404

        try:
            with open(roi_file, 'r') as f:
                roi_data = json.load(f)

            logger.info(f"Updating ROI {roi_id} with validated value: {validated_value}")

            # Update the ROI with validated value
            roi_data['validated_value'] = validated_value
            roi_data['validated_at'] = time.time()

            # Save updated ROI
            with open(roi_file, 'w') as f:
                json.dump(roi_data, f, indent=2)

            return jsonify({'success': True})
        except Exception as e:
            logger.error(f"Error validating ROI: {e}")
            return jsonify({'error': str(e)}), 500

    @app.route('/api/saved-rois/<camera_name>/train', methods=['POST'])
    def train_ocr(camera_name):
        """Run OCR training to find optimal preprocessing for validated ROIs."""
        camera_name = unquote(camera_name)

        # Load saved ROIs from individual files in camera directory
        roi_dir = Path(SAVED_ROIS_PATH) / camera_name
        logger.info(f"Training OCR for camera: {camera_name}, ROI dir: {roi_dir}")

        if not roi_dir.exists():
            logger.warning(f"ROI directory not found: {roi_dir}")
            return jsonify({'error': f'No saved ROIs found for camera "{camera_name}". Save some ROIs first.'}), 404

        try:
            # Load all ROIs from individual JSON files
            rois = []
            for json_file in roi_dir.glob('*.json'):
                try:
                    with open(json_file, 'r') as f:
                        roi_data = json.load(f)
                        roi_data['id'] = json_file.stem  # Add ID from filename
                        rois.append(roi_data)
                except Exception as e:
                    logger.error(f"Error loading ROI {json_file}: {e}")

            logger.info(f"Found {len(rois)} ROIs, checking for validated ones...")

            if len(rois) == 0:
                return jsonify({'error': f'No saved ROIs found for camera "{camera_name}". Save some ROIs first.'}), 404

            # Filter only validated ROIs
            validated_rois = [r for r in rois if r.get('validated_value') is not None]

            if len(validated_rois) == 0:
                return jsonify({'error': f'No validated ROIs found ({len(rois)} ROIs exist). Click on a saved ROI and use "Validate" to enter the correct value first.'}), 400

            # Test different preprocessing options on validated ROIs
            preprocessing_options = ['auto', 'threshold', 'adaptive', 'invert', 'none']
            psm_modes = [7, 8, 6, 13, 11]  # Single line, word, block, raw, sparse

            results = []
            best_config = {'preprocessing': 'auto', 'psm': 7, 'accuracy': 0}

            tested_rois = []
            for roi_data in validated_rois:
                roi_id = roi_data.get('id')
                expected_value = str(roi_data.get('validated_value'))

                # Load the ROI image
                img_path = os.path.join(SAVED_ROIS_PATH, camera_name, f'{roi_id}.png')
                logger.info(f"Training: Looking for ROI image at {img_path}")
                if not os.path.exists(img_path):
                    logger.warning(f"Training: ROI image not found: {img_path}")
                    continue

                img = cv2.imread(img_path)
                if img is None:
                    logger.warning(f"Training: Failed to load image: {img_path}")
                    continue

                logger.info(f"Training: Testing ROI {roi_id} with expected value '{expected_value}'")
                tested_rois.append({'id': roi_id, 'expected': expected_value})

                roi_results = {
                    'roi_id': roi_id,
                    'expected': expected_value,
                    'tests': []
                }

                for preproc in preprocessing_options:
                    for psm in psm_modes:
                        try:
                            # Process the image
                            processed = processor.preprocess_image(img, preproc)

                            # Run OCR with specific PSM mode
                            config = f'--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789.-'
                            text = pytesseract.image_to_string(processed, config=config).strip()

                            # Extract numeric value
                            numbers = re.findall(r'[-+]?\d*\.?\d+', text)
                            ocr_value = numbers[0] if numbers else ''

                            # Check if it matches expected (flexible numeric comparison)
                            match = False
                            if ocr_value and expected_value:
                                try:
                                    # Compare as floats to handle "72" vs "72.0" etc
                                    match = abs(float(ocr_value) - float(expected_value)) < 0.01
                                except ValueError:
                                    # Fall back to string comparison
                                    match = ocr_value.strip() == expected_value.strip()

                            roi_results['tests'].append({
                                'preprocessing': preproc,
                                'psm': psm,
                                'result': ocr_value,
                                'raw_text': text,
                                'match': match
                            })

                            if match:
                                logger.info(f"Training: MATCH found! preproc={preproc}, psm={psm}, ocr='{ocr_value}', expected='{expected_value}'")

                        except Exception as e:
                            logger.error(f"Training: Error testing preproc={preproc}, psm={psm}: {e}")

                results.append(roi_results)

            # Calculate accuracy for each config
            config_stats = {}
            for roi_result in results:
                for test in roi_result.get('tests', []):
                    key = f"{test['preprocessing']}_psm{test['psm']}"
                    if key not in config_stats:
                        config_stats[key] = {'matches': 0, 'total': 0, 'preprocessing': test['preprocessing'], 'psm': test['psm']}
                    config_stats[key]['total'] += 1
                    if test.get('match'):
                        config_stats[key]['matches'] += 1

            # Sort by accuracy
            ranked_configs = sorted(
                config_stats.values(),
                key=lambda x: x['matches'] / x['total'] if x['total'] > 0 else 0,
                reverse=True
            )

            # Get the best config
            if ranked_configs and ranked_configs[0]['matches'] > 0:
                best = ranked_configs[0]
                best_config = {
                    'preprocessing': best['preprocessing'],
                    'psm': best['psm'],
                    'accuracy': best['matches'] / best['total'] * 100,
                    'matches': best['matches'],
                    'total': best['total']
                }

            logger.info(f"Training complete: tested {len(tested_rois)} ROIs, best config: {best_config}")

            # Train ML models if available
            ml_training_result = None
            if ML_AVAILABLE:
                try:
                    logger.info("Training ML models...")

                    # Train ROI locator (Model 1)
                    roi_locator_result = MLService.train_roi_locator(camera_name, validated_rois)
                    logger.info(f"ROI Locator training: {roi_locator_result}")

                    # Train text extractor (Model 2)
                    text_extractor_result = MLService.train_text_extractor(camera_name, validated_rois)
                    logger.info(f"Text Extractor training: {text_extractor_result}")

                    ml_training_result = {
                        'roi_locator': roi_locator_result,
                        'text_extractor': text_extractor_result,
                        'success': True
                    }
                except Exception as e:
                    logger.error(f"ML training failed: {e}")
                    ml_training_result = {
                        'success': False,
                        'error': str(e)
                    }
            else:
                ml_training_result = {
                    'success': False,
                    'error': 'ML dependencies not available'
                }

            return jsonify({
                'success': True,
                'validated_count': len(validated_rois),
                'tested_count': len(tested_rois),
                'tested_rois': tested_rois,
                'best_config': best_config,
                'ranked_configs': ranked_configs[:5],  # Top 5 configs
                'detailed_results': results,
                'ml_training': ml_training_result
            })

        except Exception as e:
            logger.error(f"Error training OCR: {e}")
            return jsonify({'error': str(e)}), 500

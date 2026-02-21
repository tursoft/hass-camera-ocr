"""ML service routes."""

import base64

import cv2
import numpy as np

from flask import jsonify, request

from config import ML_AVAILABLE, logger
from services.ml_service import MLService


def register_ml_routes(app, processor):

    @app.route('/api/ml/status', methods=['GET'])
    def get_ml_status():
        """Get ML service status."""
        if ML_AVAILABLE:
            return jsonify(MLService.get_ml_status())
        return jsonify({
            'available': False,
            'error': 'ML dependencies not installed'
        })

    @app.route('/api/ml/test', methods=['POST'])
    def test_ml_extraction():
        """Test ML extraction on an image."""
        if not ML_AVAILABLE:
            return jsonify({'error': 'ML dependencies not available'}), 400

        data = request.json
        image_b64 = data.get('image')
        camera_name = data.get('camera_name')

        if not image_b64:
            return jsonify({'error': 'Image required'}), 400

        try:
            # Decode image
            img_data = base64.b64decode(image_b64)
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is None:
                return jsonify({'error': 'Failed to decode image'}), 400

            # Run ML extraction
            value, confidence = MLService.extract_text_trocr(img)

            return jsonify({
                'success': True,
                'value': value,
                'confidence': confidence,
                'provider': 'ml'
            })

        except Exception as e:
            logger.error(f"ML test extraction error: {e}")
            return jsonify({'error': str(e)}), 500

    @app.route('/api/ml/locate-roi', methods=['POST'])
    def ml_locate_roi():
        """Use ML to locate ROI in an image."""
        if not ML_AVAILABLE:
            return jsonify({'error': 'ML dependencies not available'}), 400

        data = request.json
        image_b64 = data.get('image')
        camera_name = data.get('camera_name')

        if not image_b64 or not camera_name:
            return jsonify({'error': 'Image and camera_name required'}), 400

        try:
            # Decode image
            img_data = base64.b64decode(image_b64)
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is None:
                return jsonify({'error': 'Failed to decode image'}), 400

            # Locate ROI
            roi = MLService.locate_roi(camera_name, img)

            if roi:
                return jsonify({
                    'success': True,
                    'roi': roi
                })
            else:
                return jsonify({
                    'success': False,
                    'error': 'No ROI found'
                })

        except Exception as e:
            logger.error(f"ML ROI location error: {e}")
            return jsonify({'error': str(e)}), 500

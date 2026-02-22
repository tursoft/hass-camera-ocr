"""AI configuration and testing routes."""

import base64

import cv2

from flask import jsonify, request

from models import AIProviderConfig, CameraConfig
from services.ai_services import AIService


def register_ai_routes(app, processor):

    @app.route('/api/ai-config', methods=['GET'])
    def get_ai_config():
        """Get AI configuration."""
        return jsonify(AIService.get_config())

    @app.route('/api/ai-config', methods=['POST'])
    def save_ai_config():
        """Save AI configuration."""
        data = request.json
        config = AIProviderConfig(
            provider=data.get('provider', 'none'),
            api_key=data.get('api_key', ''),
            api_url=data.get('api_url', ''),
            model=data.get('model', ''),
            region=data.get('region', ''),
            enabled_for_ocr=data.get('enabled_for_ocr', False),
            enabled_for_description=data.get('enabled_for_description', False)
        )
        AIService.save_config(config)
        return jsonify({'success': True})

    @app.route('/api/ai-test', methods=['POST'])
    def test_ai():
        """Test AI connection with a sample image or camera."""
        data = request.json
        camera_name = data.get('camera')
        image_base64 = data.get('image')

        # Get AI settings from request (passed from form)
        provider = data.get('provider')
        api_key = data.get('api_key')
        api_url = data.get('api_url')
        model = data.get('model')
        region = data.get('region')
        enable_ocr = data.get('enable_ocr', False)
        enable_description = data.get('enable_description', False)

        if not camera_name and not image_base64:
            return jsonify({'error': 'Camera name or image required'}), 400

        # Get image from camera if no uploaded image
        if not image_base64:
            camera_config = processor.cameras.get(camera_name)
            if not camera_config:
                return jsonify({'error': f'Camera not found: {camera_name}'}), 404

            # Capture frame
            frame, capture_error = processor.capture_frame(camera_config)
            if frame is None or capture_error:
                return jsonify({'error': capture_error or 'Failed to capture frame'}), 500

            # Extract ROI if defined
            if camera_config.roi_width > 0 and camera_config.roi_height > 0:
                x, y = camera_config.roi_x, camera_config.roi_y
                w, h = camera_config.roi_width, camera_config.roi_height
                img_h, img_w = frame.shape[:2]
                x = max(0, min(x, img_w - 1))
                y = max(0, min(y, img_h - 1))
                w = min(w, img_w - x)
                h = min(h, img_h - y)
                roi_frame = frame[y:y+h, x:x+w]
                _, buffer = cv2.imencode('.jpg', roi_frame)
                image_base64 = base64.b64encode(buffer).decode('utf-8')
            else:
                _, buffer = cv2.imencode('.jpg', frame)
                image_base64 = base64.b64encode(buffer).decode('utf-8')

        result = {'success': True}

        # Create a temporary camera config with the test AI settings
        # This allows testing without saving the config first
        if provider and provider != 'none':
            # Use existing camera's saved API key if not provided in request
            existing_camera = processor.cameras.get(camera_name) if camera_name else None
            effective_api_key = api_key if api_key else (existing_camera.ai_api_key if existing_camera else '')

            test_config = CameraConfig(
                name='_test_',
                stream_url='',
                ai_provider=provider,
                ai_api_key=effective_api_key,
                ai_api_url=api_url or '',
                ai_model=model or '',
                ai_region=region or '',
                ai_enabled_for_ocr=enable_ocr,
                ai_enabled_for_description=enable_description
            )

            # Test scene description
            if enable_description:
                try:
                    description = AIService.describe_scene(image_base64, test_config)
                    result['description'] = description
                except Exception as e:
                    result['description_error'] = str(e)

            # Test OCR
            if enable_ocr:
                try:
                    ocr_result = AIService.enhance_ocr(image_base64, camera=test_config)
                    result['ocr'] = ocr_result
                except Exception as e:
                    result['ocr_error'] = str(e)
        else:
            # Fallback to global config if no provider specified
            config = AIService.load_config()
            if config.enabled_for_description:
                try:
                    description = AIService.describe_scene(image_base64)
                    result['description'] = description
                except Exception as e:
                    result['description_error'] = str(e)

            if config.enabled_for_ocr:
                try:
                    ocr_result = AIService.enhance_ocr(image_base64)
                    result['ocr'] = ocr_result
                except Exception as e:
                    result['ocr_error'] = str(e)

        return jsonify(result)

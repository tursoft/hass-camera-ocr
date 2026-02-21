"""Camera CRUD routes."""

from dataclasses import asdict

from flask import jsonify, request

from config import logger


def register_cameras_routes(app, processor):

    @app.route('/api/cameras', methods=['GET'])
    def get_cameras():
        """Get camera configurations (with sensitive data masked)."""
        result = {}
        for name, cam in processor.cameras.items():
            cam_dict = asdict(cam)
            # Mask sensitive credentials
            if cam_dict.get('password'):
                cam_dict['password'] = '••••••••'
            if cam_dict.get('ai_api_key'):
                cam_dict['ai_api_key'] = '••••••••'
            # Mask API keys in provider_configs but add has_api_key flag
            provider_configs = cam_dict.get('provider_configs', {})
            if isinstance(provider_configs, dict):
                for provider, config in provider_configs.items():
                    if isinstance(config, dict) and config.get('api_key'):
                        config['has_api_key'] = True
                        config['api_key'] = '••••••••'  # Mask for security
            result[name] = cam_dict
        return jsonify(result)

    @app.route('/api/cameras', methods=['POST'])
    def add_camera():
        """Add a new camera."""
        data = request.get_json()

        if not data.get('name') or not data.get('stream_url'):
            return jsonify({'error': 'Name and stream_url are required'}), 400

        # Get current cameras
        cameras_list = [asdict(cam) for cam in processor.cameras.values()]

        # Check if name already exists
        if any(c['name'] == data['name'] for c in cameras_list):
            return jsonify({'error': 'Camera with this name already exists'}), 400

        # Add new camera
        cameras_list.append({
            'name': data['name'],
            'stream_url': data['stream_url'],
            'username': data.get('username', ''),
            'password': data.get('password', ''),
            'value_name': data.get('value_name', 'Value'),
            'unit': data.get('unit', ''),
            'roi_x': data.get('roi_x', 0),
            'roi_y': data.get('roi_y', 0),
            'roi_width': data.get('roi_width', 0),
            'roi_height': data.get('roi_height', 0),
            'roi_rotation': data.get('roi_rotation', 0),
            'preprocessing': data.get('preprocessing', 'auto'),
            'template_name': data.get('template_name', ''),
            'use_template_matching': data.get('use_template_matching', False),
            'min_value': data.get('min_value'),
            'max_value': data.get('max_value'),
            # AI configuration per camera (legacy single provider)
            'ai_provider': data.get('ai_provider', 'none'),
            'ai_api_key': data.get('ai_api_key', ''),
            'ai_api_url': data.get('ai_api_url', ''),
            'ai_model': data.get('ai_model', ''),
            'ai_region': data.get('ai_region', ''),
            'ai_enabled_for_ocr': data.get('ai_enabled_for_ocr', False),
            'ai_enabled_for_description': data.get('ai_enabled_for_description', False),
            # Multi-provider support
            'ocr_providers': data.get('ocr_providers', ['tesseract']),
            'provider_configs': data.get('provider_configs', {}),
            'use_ml_roi_locator': data.get('use_ml_roi_locator', False),
            'views': data.get('views', []),
        })

        if processor.save_config(cameras_list):
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to save configuration'}), 500

    @app.route('/api/cameras/<name>', methods=['PUT'])
    def update_camera(name):
        """Update a camera."""
        data = request.get_json()

        logger.info(f"Updating camera '{name}' with data keys: {list(data.keys())}")
        if 'ocr_providers' in data:
            logger.info(f"OCR providers received: {data.get('ocr_providers')}")
        if 'provider_configs' in data:
            # Log provider_configs without exposing API keys
            pc = data.get('provider_configs', {})
            pc_summary = {k: list(v.keys()) if isinstance(v, dict) else type(v).__name__ for k, v in pc.items()}
            logger.info(f"Provider configs received: {pc_summary}")

        if name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404

        cam = processor.cameras[name]

        # Build updated camera config, merging provider_configs API keys properly
        # If sent provider_configs has empty api_key but existing has one, preserve existing
        new_provider_configs = data.get('provider_configs', getattr(cam, 'provider_configs', {}))
        existing_configs = getattr(cam, 'provider_configs', {})

        # Merge: preserve existing API keys if new config doesn't provide them or sends masked value
        if isinstance(new_provider_configs, dict) and isinstance(existing_configs, dict):
            for provider, new_cfg in new_provider_configs.items():
                if isinstance(new_cfg, dict):
                    existing_cfg = existing_configs.get(provider, {})
                    if isinstance(existing_cfg, dict):
                        new_key = new_cfg.get('api_key', '')
                        existing_key = existing_cfg.get('api_key', '')
                        # Preserve existing key if: new key is empty, missing, or is the masked placeholder
                        if existing_key and (not new_key or new_key == '••••••••' or '•' in new_key):
                            new_provider_configs[provider]['api_key'] = existing_key
                            logger.debug(f"Preserved existing API key for provider '{provider}'")

        cameras_list = []
        for cam_name, cam_obj in processor.cameras.items():
            if cam_name == name:
                updated_cam = {
                    'name': data.get('name', cam.name),
                    'stream_url': data.get('stream_url', cam.stream_url),
                    'username': data.get('username', cam.username),
                    'password': data.get('password', cam.password),
                    'value_name': data.get('value_name', cam.value_name),
                    'unit': data.get('unit', cam.unit),
                    'roi_x': data.get('roi_x', cam.roi_x),
                    'roi_y': data.get('roi_y', cam.roi_y),
                    'roi_width': data.get('roi_width', cam.roi_width),
                    'roi_height': data.get('roi_height', cam.roi_height),
                    'roi_rotation': data.get('roi_rotation', getattr(cam, 'roi_rotation', 0)),
                    'preprocessing': data.get('preprocessing', cam.preprocessing),
                    'template_name': data.get('template_name', cam.template_name),
                    'use_template_matching': data.get('use_template_matching', cam.use_template_matching),
                    'min_value': data.get('min_value', cam.min_value),
                    'max_value': data.get('max_value', cam.max_value),
                    # AI configuration per camera (legacy single provider)
                    'ai_provider': data.get('ai_provider', cam.ai_provider),
                    'ai_api_key': data.get('ai_api_key', cam.ai_api_key),
                    'ai_api_url': data.get('ai_api_url', cam.ai_api_url),
                    'ai_model': data.get('ai_model', cam.ai_model),
                    'ai_region': data.get('ai_region', cam.ai_region),
                    'ai_enabled_for_ocr': data.get('ai_enabled_for_ocr', cam.ai_enabled_for_ocr),
                    'ai_enabled_for_description': data.get('ai_enabled_for_description', cam.ai_enabled_for_description),
                    # Multi-provider support
                    'ocr_providers': data.get('ocr_providers', getattr(cam, 'ocr_providers', ['tesseract'])),
                    'provider_configs': new_provider_configs,
                    'use_ml_roi_locator': data.get('use_ml_roi_locator', getattr(cam, 'use_ml_roi_locator', False)),
                    'views': data.get('views', getattr(cam, 'views', [])),
                }
                logger.info(f"Saving camera '{name}' with ocr_providers: {updated_cam['ocr_providers']}")
                cameras_list.append(updated_cam)
            else:
                cameras_list.append(asdict(cam_obj))

        if processor.save_config(cameras_list):
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to save configuration'}), 500

    @app.route('/api/cameras/<name>', methods=['DELETE'])
    def delete_camera(name):
        """Delete a camera."""
        if name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404

        cameras_list = [asdict(cam) for cam_name, cam in processor.cameras.items() if cam_name != name]

        if processor.save_config(cameras_list):
            # Remove from values
            if name in processor.values:
                del processor.values[name]
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to save configuration'}), 500

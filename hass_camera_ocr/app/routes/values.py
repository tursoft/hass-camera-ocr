"""Values and history routes."""

import re
from pathlib import Path
from dataclasses import asdict
from urllib.parse import unquote

from flask import jsonify, request, Response

from config import logger, HISTORY_IMAGES_PATH


def register_values_routes(app, processor):

    @app.route('/api/values')
    def get_values():
        """Get all extracted values."""
        result = {}
        for name, value in processor.values.items():
            camera = processor.cameras.get(name)
            result[name] = {
                **asdict(value),
                'unit': camera.unit if camera else '',
            }
        return jsonify(result)

    @app.route('/api/history')
    def get_history():
        """Get value history for all cameras."""
        return jsonify(processor.history)

    @app.route('/api/history/<camera_name>')
    def get_camera_history(camera_name):
        """Get value history for a specific camera."""
        history = processor.history.get(camera_name, [])
        return jsonify(history)

    @app.route('/api/history', methods=['DELETE'])
    def clear_all_history():
        """Clear all value history."""
        processor.history = {}
        processor._save_history()
        return jsonify({'status': 'ok', 'message': 'All history cleared'})

    @app.route('/api/history/<camera_name>', methods=['DELETE'])
    def clear_camera_history(camera_name):
        """Clear value history for a specific camera."""
        camera_name = unquote(camera_name)
        if camera_name in processor.history:
            del processor.history[camera_name]
            processor._save_history()
            return jsonify({'status': 'ok', 'message': f'History cleared for {camera_name}'})
        return jsonify({'status': 'ok', 'message': 'No history found for camera'})

    @app.route('/api/history/bulk-delete', methods=['POST'])
    def bulk_delete_history():
        """Bulk delete history entries by timestamps."""
        data = request.get_json()
        camera_name = data.get('camera_name')
        timestamps = data.get('timestamps', [])

        if not camera_name or not timestamps:
            return jsonify({'error': 'camera_name and timestamps required'}), 400

        if camera_name not in processor.history:
            return jsonify({'error': 'No history for camera'}), 404

        timestamps_set = set(timestamps)
        original_count = len(processor.history[camera_name])

        # Remove matching entries and clean up images
        remaining = []
        safe_name = re.sub(r'[^\w\-]', '_', camera_name)
        for entry in processor.history[camera_name]:
            if entry.get('timestamp') in timestamps_set:
                # Clean up image
                if entry.get('roi_image_id'):
                    try:
                        img_path = Path(HISTORY_IMAGES_PATH) / safe_name / f"{entry['roi_image_id']}.jpg"
                        if img_path.exists():
                            img_path.unlink()
                    except Exception:
                        pass
            else:
                remaining.append(entry)

        deleted_count = original_count - len(remaining)
        processor.history[camera_name] = remaining
        processor._save_history()

        return jsonify({'success': True, 'deleted': deleted_count})

    @app.route('/api/history-image/<camera_name>/<image_id>')
    def get_history_image(camera_name, image_id):
        """Get history ROI image."""
        safe_name = re.sub(r'[^\w\-]', '_', camera_name)
        img_path = Path(HISTORY_IMAGES_PATH) / safe_name / f"{image_id}.jpg"
        if not img_path.exists():
            return jsonify({'error': 'Image not found'}), 404

        with open(img_path, 'rb') as f:
            return Response(f.read(), mimetype='image/jpeg')

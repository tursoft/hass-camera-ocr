"""Template management routes."""

from pathlib import Path

from flask import jsonify, request, Response

from config import TEMPLATES_PATH


def register_templates_routes(app, processor):

    @app.route('/api/templates', methods=['GET'])
    def get_templates():
        """Get all templates."""
        return jsonify(processor.template_matcher.get_template_list())

    @app.route('/api/templates', methods=['POST'])
    def save_template():
        """Save a new template."""
        data = request.get_json()
        camera_name = data.get('camera_name')
        template_name = data.get('template_name')
        roi = data.get('roi', {})

        if not camera_name or not template_name:
            return jsonify({'error': 'camera_name and template_name are required'}), 400

        camera = processor.cameras.get(camera_name)
        if not camera:
            return jsonify({'error': 'Camera not found'}), 404

        frame, error = processor.capture_frame(camera)
        if error:
            return jsonify({'error': error}), 500

        if processor.template_matcher.save_template(template_name, frame, roi):
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to save template'}), 500

    @app.route('/api/templates/<name>', methods=['DELETE'])
    def delete_template(name):
        """Delete a template."""
        if processor.template_matcher.delete_template(name):
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to delete template'}), 500

    @app.route('/api/templates/<name>/image')
    def get_template_image(name):
        """Get template image."""
        img_path = Path(TEMPLATES_PATH) / f"{name}.png"
        if not img_path.exists():
            return jsonify({'error': 'Template not found'}), 404

        with open(img_path, 'rb') as f:
            return Response(f.read(), mimetype='image/png')

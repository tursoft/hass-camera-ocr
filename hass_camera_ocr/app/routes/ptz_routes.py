"""PTZ control routes."""

from flask import jsonify, request

from discovery.ptz_controller import PTZController


def register_ptz_routes(app, processor):

    @app.route('/api/ptz', methods=['POST'])
    def ptz_control():
        """Control PTZ camera movement."""
        data = request.json
        camera_name = data.get('camera')
        direction = data.get('direction')

        if not camera_name or not direction:
            return jsonify({'error': 'Camera name and direction required'}), 400

        if direction not in ['up', 'down', 'left', 'right', 'home']:
            return jsonify({'error': 'Invalid direction. Use: up, down, left, right, home'}), 400

        camera_config = processor.cameras.get(camera_name)
        if not camera_config:
            return jsonify({'error': f'Camera not found: {camera_name}'}), 404

        result = PTZController.move(camera_config, direction)
        if result.get('error'):
            return jsonify(result), 500

        return jsonify(result)

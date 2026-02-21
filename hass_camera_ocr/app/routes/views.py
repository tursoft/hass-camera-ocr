"""Camera views management routes (multi-view patrol mode)."""

import time
import base64
from dataclasses import asdict
from urllib.parse import unquote

import cv2
import numpy as np

from flask import jsonify, request, Response


def register_views_routes(app, processor):

    @app.route('/api/cameras/<camera_name>/views', methods=['GET'])
    def get_views(camera_name):
        """Get all views for a camera."""
        camera_name = unquote(camera_name)
        if camera_name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404
        camera = processor.cameras[camera_name]
        views = getattr(camera, 'views', []) or []
        # Add reference image availability info
        for view in views:
            ref_images = processor.view_matcher.get_reference_images(camera_name, view.get('id', ''))
            view['reference_status'] = [img is not None for img in ref_images]
        return jsonify(views)

    @app.route('/api/cameras/<camera_name>/views', methods=['POST'])
    def create_view(camera_name):
        """Create a new view for a camera."""
        camera_name = unquote(camera_name)
        if camera_name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404

        data = request.get_json()
        view_name = data.get('name', 'New View')

        view_id = f"view_{int(time.time() * 1000)}"
        new_view = {
            'id': view_id,
            'name': view_name,
            'match_threshold': data.get('match_threshold', 0.6),
            'rois': [],
        }

        camera = processor.cameras[camera_name]
        views = list(getattr(camera, 'views', []) or [])
        views.append(new_view)

        # Save via camera update
        cameras_list = []
        for cam_name, cam_obj in processor.cameras.items():
            cam_dict = asdict(cam_obj)
            if cam_name == camera_name:
                cam_dict['views'] = views
            cameras_list.append(cam_dict)

        if processor.save_config(cameras_list):
            return jsonify({'success': True, 'view': new_view})
        return jsonify({'error': 'Failed to save'}), 500

    @app.route('/api/cameras/<camera_name>/views/<view_id>', methods=['PUT'])
    def update_view(camera_name, view_id):
        """Update a view's settings."""
        camera_name = unquote(camera_name)
        if camera_name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404

        data = request.get_json()
        camera = processor.cameras[camera_name]
        views = list(getattr(camera, 'views', []) or [])

        view_found = False
        for view in views:
            if view.get('id') == view_id:
                if 'name' in data:
                    view['name'] = data['name']
                if 'match_threshold' in data:
                    view['match_threshold'] = data['match_threshold']
                if 'rois' in data:
                    view['rois'] = data['rois']
                view_found = True
                break

        if not view_found:
            return jsonify({'error': 'View not found'}), 404

        cameras_list = []
        for cam_name, cam_obj in processor.cameras.items():
            cam_dict = asdict(cam_obj)
            if cam_name == camera_name:
                cam_dict['views'] = views
            cameras_list.append(cam_dict)

        if processor.save_config(cameras_list):
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to save'}), 500

    @app.route('/api/cameras/<camera_name>/views/<view_id>', methods=['DELETE'])
    def delete_view(camera_name, view_id):
        """Delete a view and its reference images."""
        camera_name = unquote(camera_name)
        if camera_name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404

        camera = processor.cameras[camera_name]
        views = list(getattr(camera, 'views', []) or [])
        original_len = len(views)
        views = [v for v in views if v.get('id') != view_id]

        if len(views) == original_len:
            return jsonify({'error': 'View not found'}), 404

        # Delete reference images
        processor.view_matcher.delete_view_images(camera_name, view_id)

        cameras_list = []
        for cam_name, cam_obj in processor.cameras.items():
            cam_dict = asdict(cam_obj)
            if cam_name == camera_name:
                cam_dict['views'] = views
            cameras_list.append(cam_dict)

        if processor.save_config(cameras_list):
            return jsonify({'success': True})
        return jsonify({'error': 'Failed to save'}), 500

    @app.route('/api/cameras/<camera_name>/views/<view_id>/reference', methods=['POST'])
    def capture_view_reference(camera_name, view_id):
        """Capture current frame as a reference image for a view."""
        camera_name = unquote(camera_name)
        if camera_name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404

        data = request.get_json()
        index = data.get('index', 0)
        if index < 0 or index > 2:
            return jsonify({'error': 'Index must be 0, 1, or 2'}), 400

        # Check if image data is provided directly (base64)
        image_data = data.get('image')
        if image_data:
            # Decode base64 image
            img_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({'error': 'Failed to decode image'}), 400
        else:
            # Capture from camera
            camera = processor.cameras[camera_name]
            frame, error = processor.capture_frame(camera)
            if error:
                return jsonify({'error': f'Failed to capture frame: {error}'}), 500

        filename = processor.view_matcher.save_reference_image(camera_name, view_id, frame, index)
        return jsonify({'success': True, 'filename': filename, 'index': index})

    @app.route('/api/cameras/<camera_name>/views/<view_id>/reference/<int:index>', methods=['DELETE'])
    def delete_view_reference(camera_name, view_id, index):
        """Delete a specific reference image."""
        camera_name = unquote(camera_name)
        if processor.view_matcher.delete_reference_image(camera_name, view_id, index):
            return jsonify({'success': True})
        return jsonify({'error': 'Image not found'}), 404

    @app.route('/api/cameras/<camera_name>/views/<view_id>/reference/<int:index>/image')
    def get_view_reference_image(camera_name, view_id, index):
        """Get a reference image for a view."""
        camera_name = unquote(camera_name)
        ref_images = processor.view_matcher.get_reference_images(camera_name, view_id)
        if index < 0 or index > 2 or ref_images[index] is None:
            return jsonify({'error': 'Image not found'}), 404
        with open(ref_images[index], 'rb') as f:
            return Response(f.read(), mimetype='image/png')

    @app.route('/api/cameras/<camera_name>/views/<view_id>/match', methods=['POST'])
    def test_view_match(camera_name, view_id):
        """Test if current frame matches a specific view."""
        camera_name = unquote(camera_name)
        if camera_name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404

        data = request.get_json() or {}
        image_data = data.get('image')

        if image_data:
            img_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({'error': 'Failed to decode image'}), 400
        else:
            camera = processor.cameras[camera_name]
            frame, error = processor.capture_frame(camera)
            if error:
                return jsonify({'error': f'Failed to capture: {error}'}), 500

        result = processor.view_matcher.test_match(frame, camera_name, view_id)
        return jsonify(result)

    @app.route('/api/cameras/<camera_name>/views/match-current', methods=['POST'])
    def match_current_view(camera_name):
        """Test which view matches the current frame."""
        camera_name = unquote(camera_name)
        if camera_name not in processor.cameras:
            return jsonify({'error': 'Camera not found'}), 404

        camera = processor.cameras[camera_name]
        views = getattr(camera, 'views', []) or []

        data = request.get_json() or {}
        image_data = data.get('image')

        if image_data:
            img_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({'error': 'Failed to decode image'}), 400
        else:
            frame, error = processor.capture_frame(camera)
            if error:
                return jsonify({'error': f'Failed to capture: {error}'}), 500

        match = processor.view_matcher.match_view(frame, camera_name, views)
        if match:
            # Find view name
            for v in views:
                if v.get('id') == match['view_id']:
                    match['view_name'] = v.get('name', 'Unknown')
                    break
            return jsonify({'matched': True, **match})
        return jsonify({'matched': False})

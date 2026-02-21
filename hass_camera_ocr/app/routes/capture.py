"""Capture and test extraction routes."""

import json
import base64
from dataclasses import asdict

import cv2

from flask import jsonify, request, Response

from config import logger
from models import ProviderResult, CameraConfig


def register_capture_routes(app, processor):

    @app.route('/api/capture/<camera_name>')
    def capture_frame_api(camera_name):
        """Capture a frame from a camera."""
        camera = processor.cameras.get(camera_name)
        if not camera:
            return jsonify({'error': 'Camera not found'}), 404

        frame, error = processor.capture_frame(camera)
        if error:
            return jsonify({'error': error}), 500

        # Don't draw ROI on frame - canvas handles ROI drawing with mode-specific styling
        _, buffer = cv2.imencode('.png', frame)
        frame_b64 = base64.b64encode(buffer).decode('utf-8')

        h, w = frame.shape[:2]
        return jsonify({
            'success': True,
            'frame': frame_b64,
            'width': w,
            'height': h,
        })

    @app.route('/api/test-extraction', methods=['POST'])
    def test_extraction():
        """Test extraction with given ROI using camera's configured OCR providers."""
        data = request.get_json()
        camera_name = data.get('camera_name')
        roi = data.get('roi', {})
        preprocessing = data.get('preprocessing', 'auto')
        template_name = data.get('template_name')

        camera = processor.cameras.get(camera_name)
        if not camera:
            return jsonify({'success': False, 'error': 'Camera not found'}), 404

        frame, error = processor.capture_frame(camera)
        if error:
            return jsonify({'success': False, 'error': error})

        # Pass the camera object so extract_from_frame uses its OCR providers
        result = processor.extract_from_frame(frame, roi, preprocessing, template_name, camera=camera)

        # Add cropped ROI preview to result
        if roi.get('width', 0) > 0 and roi.get('height', 0) > 0:
            x, y, w, h = roi.get('x', 0), roi.get('y', 0), roi.get('width', 0), roi.get('height', 0)
            img_h, img_w = frame.shape[:2]
            x = max(0, min(x, img_w - 1))
            y = max(0, min(y, img_h - 1))
            w = min(w, img_w - x)
            h = min(h, img_h - y)

            roi_crop = frame[y:y+h, x:x+w]
            if roi_crop.size > 0:
                # Scale up if too small
                if roi_crop.shape[0] < 50 or roi_crop.shape[1] < 50:
                    scale = max(100 / roi_crop.shape[0], 100 / roi_crop.shape[1], 2)
                    roi_crop = cv2.resize(roi_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

                _, buffer = cv2.imencode('.png', roi_crop)
                result['roi_preview'] = base64.b64encode(buffer).decode('utf-8')

        return jsonify(result)

    @app.route('/api/test-extraction-stream', methods=['POST'])
    def test_extraction_stream():
        """Stream test extraction results per provider via Server-Sent Events."""
        data = request.get_json()
        camera_name = data.get('camera_name')
        roi = data.get('roi', {})
        preprocessing = data.get('preprocessing', 'auto')
        template_name = data.get('template_name')

        camera = processor.cameras.get(camera_name)
        if not camera:
            def error_stream():
                yield f"data: {json.dumps({'type': 'error', 'error': 'Camera not found'})}\n\n"
            return Response(error_stream(), mimetype='text/event-stream')

        frame, error = processor.capture_frame(camera)
        if error:
            def error_stream():
                yield f"data: {json.dumps({'type': 'error', 'error': error})}\n\n"
            return Response(error_stream(), mimetype='text/event-stream')

        def generate():
            try:
                roi_x = roi.get('x', 0)
                roi_y = roi.get('y', 0)
                roi_width = roi.get('width', 0)
                roi_height = roi.get('height', 0)
                roi_rotation = roi.get('rotation', 0) or (getattr(camera, 'roi_rotation', 0) if camera else 0)
                matched_roi = None

                if template_name:
                    match = processor.template_matcher.find_template(frame, template_name)
                    if match and match['confidence'] > 0.6:
                        roi_x, roi_y = match['x'], match['y']
                        roi_width, roi_height = match['width'], match['height']
                        matched_roi = match

                if roi_width > 0 and roi_height > 0:
                    img_h, img_w = frame.shape[:2]
                    x = max(0, min(roi_x, img_w - 1))
                    y = max(0, min(roi_y, img_h - 1))
                    w = min(roi_width, img_w - x)
                    h = min(roi_height, img_h - y)
                    roi_frame = frame[y:y+h, x:x+w]
                else:
                    roi_frame = frame

                if roi_rotation != 0:
                    roi_frame = processor._rotate_image(roi_frame, roi_rotation)

                providers = list(camera.ocr_providers) if camera.ocr_providers else ['tesseract']
                if camera.ai_enabled_for_ocr and camera.ai_provider != 'none':
                    if camera.ai_provider not in providers:
                        providers.append(camera.ai_provider)

                # Send provider list so client knows what to expect
                yield f"data: {json.dumps({'type': 'providers', 'providers': providers})}\n\n"

                # Send ROI preview
                roi_preview_b64 = None
                if roi.get('width', 0) > 0 and roi.get('height', 0) > 0:
                    rx, ry = roi.get('x', 0), roi.get('y', 0)
                    rw, rh = roi.get('width', 0), roi.get('height', 0)
                    fh, fw = frame.shape[:2]
                    rx = max(0, min(rx, fw - 1))
                    ry = max(0, min(ry, fh - 1))
                    rw = min(rw, fw - rx)
                    rh = min(rh, fh - ry)
                    roi_crop = frame[ry:ry+rh, rx:rx+rw]
                    if roi_crop.size > 0:
                        if roi_crop.shape[0] < 50 or roi_crop.shape[1] < 50:
                            scale = max(100 / roi_crop.shape[0], 100 / roi_crop.shape[1], 2)
                            roi_crop = cv2.resize(roi_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                        _, buf = cv2.imencode('.png', roi_crop)
                        roi_preview_b64 = base64.b64encode(buf).decode('utf-8')

                # Run each provider and stream results
                provider_results = []
                for provider in providers:
                    provider_config = camera.provider_configs.get(provider, {}) if camera else {}
                    result = processor._run_provider(provider, roi_frame, camera, provider_config)
                    result_dict = asdict(result)
                    provider_results.append(result_dict)
                    yield f"data: {json.dumps({'type': 'provider_result', 'result': result_dict})}\n\n"

                # Select best result
                result_objects = [ProviderResult(**r) for r in provider_results]
                best_result, selected_provider = processor._select_best_result(result_objects, camera)

                processed = processor.preprocess_image(roi_frame, preprocessing)
                _, buffer = cv2.imencode('.png', processed)
                processed_b64 = base64.b64encode(buffer).decode('utf-8')

                if best_result and best_result.value is not None:
                    try:
                        value = round(abs(float(best_result.value)), 2)
                    except (ValueError, TypeError):
                        value = None
                else:
                    value = None

                final = {
                    'type': 'complete',
                    'success': True,
                    'value': value,
                    'raw_text': best_result.raw_text if best_result else '',
                    'confidence': best_result.confidence if best_result else 0,
                    'processed_image': processed_b64,
                    'selected_provider': selected_provider,
                    'provider_results': provider_results,
                    'roi': {'x': roi_x, 'y': roi_y, 'width': roi_width, 'height': roi_height, 'rotation': roi_rotation},
                    'matched_roi': matched_roi,
                    'roi_preview': roi_preview_b64
                }
                yield f"data: {json.dumps(final)}\n\n"

            except Exception as e:
                logger.error(f"Stream extraction error: {e}")
                yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

        return Response(generate(), mimetype='text/event-stream',
                        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

    @app.route('/api/test-capture', methods=['POST'])
    def test_capture():
        """Test capture from a URL (for discovery preview)."""
        data = request.get_json()
        url = data.get('url', '')
        username = data.get('username', '')
        password = data.get('password', '')

        if not url:
            return jsonify({'success': False, 'error': 'URL is required'}), 400

        frame, error = processor.capture_frame_from_url(url, username, password)
        if error:
            return jsonify({'success': False, 'error': error})

        # Resize for thumbnail
        h, w = frame.shape[:2]
        max_size = 400
        if w > max_size or h > max_size:
            scale = max_size / max(w, h)
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_b64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            'success': True,
            'frame': frame_b64,
            'width': frame.shape[1],
            'height': frame.shape[0]
        })

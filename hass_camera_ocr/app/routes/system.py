"""System routes: health, reload, index, OCR providers list."""

from flask import jsonify, render_template

from config import VERSION, ML_AVAILABLE, EASYOCR_AVAILABLE, PADDLEOCR_AVAILABLE


def register_system_routes(app, processor):

    @app.route('/')
    def index():
        """Serve web UI."""
        return render_template('index.html', version=VERSION)

    @app.route('/api/health')
    def health():
        """Health check endpoint."""
        return jsonify({'status': 'ok', 'cameras': len(processor.cameras)})

    @app.route('/api/reload', methods=['POST'])
    def reload_config():
        """Reload configuration."""
        processor.load_config()
        return jsonify({'success': True, 'cameras': len(processor.cameras)})

    @app.route('/api/ocr/providers', methods=['GET'])
    def get_ocr_providers():
        """Get available OCR providers and their status."""
        providers = {
            'tesseract': {
                'available': True,
                'name': 'Tesseract OCR',
                'description': 'Classic OCR engine, good for clean text',
                'local': True
            },
            'ml': {
                'available': ML_AVAILABLE,
                'name': 'ML (TrOCR)',
                'description': 'Deep learning OCR using Microsoft TrOCR model',
                'local': True,
                'error': None if ML_AVAILABLE else 'ML dependencies not installed (torch, transformers)'
            },
            'easyocr': {
                'available': EASYOCR_AVAILABLE,
                'name': 'EasyOCR',
                'description': 'Deep learning OCR with multi-language support',
                'local': True,
                'error': None if EASYOCR_AVAILABLE else 'EasyOCR not installed'
            },
            'paddleocr': {
                'available': PADDLEOCR_AVAILABLE,
                'name': 'PaddleOCR',
                'description': 'High accuracy OCR by Baidu, excellent for structured text',
                'local': True,
                'error': None if PADDLEOCR_AVAILABLE else 'PaddleOCR not installed'
            },
            'opencv-segments': {
                'available': True,
                'name': 'OpenCV 7-Segment',
                'description': 'Contour-based 7-segment display recognition using pure OpenCV',
                'local': True
            },
            'gemini-flash': {
                'available': True,
                'name': 'Gemini Flash API',
                'description': 'Google Gemini Flash model for fast, low-cost OCR extraction',
                'local': False
            },
            'ocr-space': {
                'available': True,
                'name': 'OCR.space',
                'description': 'Free/paid cloud OCR API with multiple engines, good for displays and meters',
                'local': False
            },
            'mindee': {
                'available': True,
                'name': 'Mindee',
                'description': 'Document parsing API with powerful OCR, good for structured text and numbers',
                'local': False
            }
        }
        return jsonify(providers)

#!/usr/bin/env python3
"""Camera OCR Add-on Server - Entry Point.

This is the main entry point for the Camera OCR add-on.
It creates the Flask app, processor, and registers all routes.
"""

from flask import Flask
from flask_cors import CORS

from config import logger
from processor import CameraProcessor
from routes import register_routes


# Create Flask app
app = Flask(__name__)
CORS(app)

# Create processor
processor = CameraProcessor()

# Register all routes
register_routes(app, processor)


if __name__ == '__main__':
    logger.info("Starting Camera OCR Add-on")
    processor.start()
    app.run(host='0.0.0.0', port=5000, threaded=True)

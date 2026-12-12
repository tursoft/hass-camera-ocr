"""Configuration, constants, paths, logging setup, and feature flags."""

import os
import logging
from pathlib import Path

VERSION = "1.2.62"

# Configure logging early so it's available for optional imports
log_level = os.environ.get('LOG_LEVEL', 'info').upper()
logging.basicConfig(
    level=getattr(logging, log_level, logging.INFO),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
logger_ml = logging.getLogger('ml_service')

# ML dependencies (optional - loaded on demand)
ML_AVAILABLE = False
try:
    import torch
    from PIL import Image
    ML_AVAILABLE = True
    logger_ml.info("ML dependencies (torch, PIL) available")
except ImportError:
    logger_ml.warning("ML dependencies not available. Install torch, transformers, Pillow for ML features.")

# EasyOCR dependency (optional)
EASYOCR_AVAILABLE = False
easyocr_reader = None
try:
    import easyocr
    EASYOCR_AVAILABLE = True
    logger.info("EasyOCR is available")
except ImportError:
    logger.info("EasyOCR not available. Install easyocr for EasyOCR support.")

# PaddleOCR dependency (optional)
PADDLEOCR_AVAILABLE = False
paddleocr_engine = None
try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
    logger.info("PaddleOCR is available")
except ImportError:
    logger.info("PaddleOCR not available. Install paddleocr for PaddleOCR support.")

# Paths - Use /config for persistent storage across reinstalls
OPTIONS_PATH = os.environ.get('OPTIONS_PATH', '/data/options.json')
DATA_PATH = os.environ.get('DATA_PATH', '/data')
CONFIG_PATH = os.environ.get('CONFIG_PATH', '/config/hass_camera_ocr')
CAMERAS_PATH = os.path.join(CONFIG_PATH, 'cameras.json')
TEMPLATES_PATH = os.path.join(CONFIG_PATH, 'templates')
HISTORY_PATH = os.path.join(CONFIG_PATH, 'history.json')
SAVED_ROIS_PATH = os.path.join(CONFIG_PATH, 'saved_rois')
HISTORY_IMAGES_PATH = os.path.join(CONFIG_PATH, 'history_images')
ML_MODELS_PATH = os.path.join(CONFIG_PATH, 'ml_models')
VIEWS_PATH = os.path.join(CONFIG_PATH, 'views')

# Ensure directories exist
Path(CONFIG_PATH).mkdir(parents=True, exist_ok=True)
Path(TEMPLATES_PATH).mkdir(parents=True, exist_ok=True)
Path(DATA_PATH).mkdir(parents=True, exist_ok=True)
Path(SAVED_ROIS_PATH).mkdir(parents=True, exist_ok=True)
Path(HISTORY_IMAGES_PATH).mkdir(parents=True, exist_ok=True)
Path(ML_MODELS_PATH).mkdir(parents=True, exist_ok=True)
Path(VIEWS_PATH).mkdir(parents=True, exist_ok=True)

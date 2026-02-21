#!/usr/bin/env python3
"""Camera OCR Add-on Server with Full Admin Interface and Template Matching."""

VERSION = "1.2.57"

import os
import json
import logging
import base64
import time
import threading
import socket
import struct
import re
import uuid
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Any, Optional, Tuple
from urllib.parse import urlparse

import requests
import cv2
import numpy as np
import pytesseract
from flask import Flask, jsonify, request, render_template, Response
from flask_cors import CORS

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

app = Flask(__name__)
CORS(app)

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


@dataclass
class CameraConfig:
    """Camera configuration."""
    name: str
    stream_url: str
    username: str = ""
    password: str = ""
    value_name: str = "Value"
    unit: str = ""
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0
    roi_rotation: int = 0  # ROI rotation in degrees (0, 90, 180, 270 or any angle)
    preprocessing: str = "auto"
    template_name: str = ""
    use_template_matching: bool = False
    min_value: Optional[float] = None  # Expected minimum value (for filtering bad OCR)
    max_value: Optional[float] = None  # Expected maximum value (for filtering bad OCR)
    # AI configuration per camera (legacy single provider)
    ai_provider: str = "none"  # none, openai, anthropic, google, ollama, custom, google-vision, azure-ocr, aws-textract, ml
    ai_api_key: str = ""
    ai_api_url: str = ""  # For Ollama, custom endpoints
    ai_model: str = ""
    ai_region: str = ""  # AWS region for Textract
    ai_enabled_for_ocr: bool = False
    ai_enabled_for_description: bool = False
    # Multi-provider support - enabled providers and their configs
    ocr_providers: list = field(default_factory=list)  # List of enabled providers: ['tesseract', 'ml', 'google-vision', etc.]
    provider_configs: dict = field(default_factory=dict)  # Provider-specific configs: {'google-vision': {'api_key': '...'}, ...}
    use_ml_roi_locator: bool = False  # Use ML to auto-locate ROI in frames
    views: list = field(default_factory=list)  # List of view dicts for patrol camera support


@dataclass
class ProviderResult:
    """Result from a single OCR provider."""
    provider: str
    value: Optional[str]
    raw_text: str
    confidence: float
    error: Optional[str] = None


@dataclass
class ExtractedValue:
    """Extracted value from camera."""
    camera_name: str
    value: Optional[float]
    raw_text: str
    confidence: float
    timestamp: float
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0
    roi_rotation: int = 0  # ROI rotation in degrees
    error: Optional[str] = None
    video_description: str = ""  # AI-generated scene description
    provider_results: list = field(default_factory=list)  # List of ProviderResult from all providers
    selected_provider: str = "tesseract"  # Provider that provided the best result


@dataclass
class DiscoveredCamera:
    """Discovered camera from network scan."""
    ip: str
    port: int
    manufacturer: str = ""
    model: str = ""
    name: str = ""
    stream_url: str = ""


@dataclass
class AIProviderConfig:
    """AI provider configuration."""
    provider: str = "none"  # none, openai, anthropic, google, ollama, custom, google-vision, azure-ocr, aws-textract
    api_key: str = ""
    api_url: str = ""  # For Ollama, custom endpoints, or cloud OCR endpoints
    model: str = ""  # Model name
    region: str = ""  # AWS region for Textract
    enabled_for_ocr: bool = False
    enabled_for_description: bool = False


class TemplateMatcher:
    """Template matching for ROI tracking across rotations and movements."""

    def __init__(self, templates_path: str):
        self.templates_path = Path(templates_path)
        self.templates: dict[str, dict] = {}
        self.load_templates()

    def load_templates(self):
        """Load all saved templates."""
        self.templates = {}
        for template_file in self.templates_path.glob("*.json"):
            try:
                with open(template_file, 'r') as f:
                    data = json.load(f)
                name = template_file.stem
                # Load the template image
                img_path = self.templates_path / f"{name}.png"
                if img_path.exists():
                    data['image'] = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    self.templates[name] = data
                    logger.info(f"Loaded template: {name}")
            except Exception as e:
                logger.error(f"Error loading template {template_file}: {e}")

    def save_template(self, name: str, frame: np.ndarray, roi: dict) -> bool:
        """Save a template for matching."""
        try:
            x, y, w, h = roi['x'], roi['y'], roi['width'], roi['height']

            # Extract ROI from frame
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

            template_img = gray[y:y+h, x:x+w].copy()

            # Save template image
            img_path = self.templates_path / f"{name}.png"
            cv2.imwrite(str(img_path), template_img)

            # Save template metadata
            data = {
                'name': name,
                'original_roi': roi,
                'frame_size': {'width': frame.shape[1], 'height': frame.shape[0]},
                'created': time.time()
            }

            json_path = self.templates_path / f"{name}.json"
            with open(json_path, 'w') as f:
                json.dump(data, f, indent=2)

            # Add to memory
            data['image'] = template_img
            self.templates[name] = data

            logger.info(f"Saved template: {name}")
            return True
        except Exception as e:
            logger.error(f"Error saving template {name}: {e}")
            return False

    def delete_template(self, name: str) -> bool:
        """Delete a template."""
        try:
            img_path = self.templates_path / f"{name}.png"
            json_path = self.templates_path / f"{name}.json"

            if img_path.exists():
                img_path.unlink()
            if json_path.exists():
                json_path.unlink()

            if name in self.templates:
                del self.templates[name]

            logger.info(f"Deleted template: {name}")
            return True
        except Exception as e:
            logger.error(f"Error deleting template {name}: {e}")
            return False

    def find_template(self, frame: np.ndarray, template_name: str,
                      scales: list = None, rotations: list = None) -> Optional[dict]:
        """Find template in frame with scale and rotation invariance."""
        if template_name not in self.templates:
            return None

        template_data = self.templates[template_name]
        template_img = template_data.get('image')
        if template_img is None:
            return None

        # Convert frame to grayscale
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        # Default scales and rotations
        if scales is None:
            scales = [0.5, 0.75, 1.0, 1.25, 1.5]
        if rotations is None:
            rotations = [0, -5, 5, -10, 10, -15, 15, -30, 30, -45, 45, -90, 90, 180]

        best_match = None
        best_score = 0.0
        threshold = 0.6  # Minimum match threshold

        for scale in scales:
            for angle in rotations:
                try:
                    # Scale template
                    th, tw = template_img.shape[:2]
                    new_w = int(tw * scale)
                    new_h = int(th * scale)
                    if new_w < 10 or new_h < 10:
                        continue

                    scaled_template = cv2.resize(template_img, (new_w, new_h))

                    # Rotate template
                    if angle != 0:
                        center = (new_w // 2, new_h // 2)
                        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

                        # Calculate new bounds
                        cos = np.abs(rotation_matrix[0, 0])
                        sin = np.abs(rotation_matrix[0, 1])
                        new_w_rot = int(new_h * sin + new_w * cos)
                        new_h_rot = int(new_h * cos + new_w * sin)

                        rotation_matrix[0, 2] += (new_w_rot - new_w) / 2
                        rotation_matrix[1, 2] += (new_h_rot - new_h) / 2

                        rotated_template = cv2.warpAffine(scaled_template, rotation_matrix,
                                                          (new_w_rot, new_h_rot))
                    else:
                        rotated_template = scaled_template
                        new_w_rot, new_h_rot = new_w, new_h

                    # Skip if template is larger than image
                    if rotated_template.shape[0] > gray.shape[0] or \
                       rotated_template.shape[1] > gray.shape[1]:
                        continue

                    # Template matching
                    result = cv2.matchTemplate(gray, rotated_template, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(result)

                    if max_val > best_score and max_val >= threshold:
                        best_score = max_val
                        best_match = {
                            'x': max_loc[0],
                            'y': max_loc[1],
                            'width': rotated_template.shape[1],
                            'height': rotated_template.shape[0],
                            'confidence': float(max_val),
                            'scale': scale,
                            'rotation': angle
                        }

                except Exception as e:
                    logger.debug(f"Template match error at scale={scale}, angle={angle}: {e}")
                    continue

        return best_match

    def get_template_list(self) -> list:
        """Get list of all templates."""
        result = []
        for name, data in self.templates.items():
            result.append({
                'name': name,
                'original_roi': data.get('original_roi', {}),
                'created': data.get('created', 0)
            })
        return result


class ViewMatcher:
    """Match camera frames against stored reference images to detect which view is active."""

    def __init__(self, views_path: str):
        self.views_path = Path(views_path)
        self._last_match: dict[str, str] = {}  # camera_name -> last matched view_id

    def get_view_dir(self, camera_name: str, view_id: str) -> Path:
        """Get directory for a view's reference images."""
        safe_name = re.sub(r'[^\w\-]', '_', camera_name)
        return self.views_path / safe_name / view_id

    def save_reference_image(self, camera_name: str, view_id: str, frame: np.ndarray, index: int) -> str:
        """Save a reference image for a view. Index 0-2 for up to 3 reference images."""
        view_dir = self.get_view_dir(camera_name, view_id)
        view_dir.mkdir(parents=True, exist_ok=True)

        filename = f"ref_{index}.png"
        img_path = view_dir / filename
        cv2.imwrite(str(img_path), frame)
        logger.info(f"Saved reference image {index} for view {view_id} of camera {camera_name}")
        return filename

    def delete_reference_image(self, camera_name: str, view_id: str, index: int) -> bool:
        """Delete a specific reference image."""
        view_dir = self.get_view_dir(camera_name, view_id)
        img_path = view_dir / f"ref_{index}.png"
        if img_path.exists():
            img_path.unlink()
            return True
        return False

    def delete_view_images(self, camera_name: str, view_id: str):
        """Delete all reference images for a view."""
        view_dir = self.get_view_dir(camera_name, view_id)
        if view_dir.exists():
            import shutil
            shutil.rmtree(str(view_dir), ignore_errors=True)

    def get_reference_images(self, camera_name: str, view_id: str) -> list:
        """Get list of reference image paths for a view."""
        view_dir = self.get_view_dir(camera_name, view_id)
        images = []
        for i in range(3):
            img_path = view_dir / f"ref_{i}.png"
            if img_path.exists():
                images.append(str(img_path))
            else:
                images.append(None)
        return images

    def _compare_frames(self, frame: np.ndarray, reference_path: str) -> float:
        """Compare a frame against a reference image using normalized cross-correlation.
        Returns similarity score 0.0-1.0."""
        try:
            ref_img = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
            if ref_img is None:
                return 0.0

            # Convert frame to grayscale
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame.copy()

            # Resize both to same dimensions for comparison (smaller for speed)
            target_size = (320, 240)
            gray_resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
            ref_resized = cv2.resize(ref_img, target_size, interpolation=cv2.INTER_AREA)

            # Normalized cross-correlation
            result = cv2.matchTemplate(gray_resized, ref_resized, cv2.TM_CCOEFF_NORMED)
            score = float(result[0][0])

            return max(0.0, score)
        except Exception as e:
            logger.debug(f"Frame comparison error: {e}")
            return 0.0

    def match_view(self, frame: np.ndarray, camera_name: str, views: list) -> Optional[dict]:
        """Determine which view (if any) matches the current frame.
        Returns {'view_id': ..., 'confidence': ...} or None."""
        if not views:
            return None

        best_view_id = None
        best_score = 0.0

        for view in views:
            view_id = view.get('id', '')
            threshold = view.get('match_threshold', 0.6)
            ref_images = self.get_reference_images(camera_name, view_id)

            # Compare against all reference images, take the best score
            view_best_score = 0.0
            for ref_path in ref_images:
                if ref_path is None:
                    continue
                score = self._compare_frames(frame, ref_path)
                view_best_score = max(view_best_score, score)

            if view_best_score >= threshold and view_best_score > best_score:
                best_score = view_best_score
                best_view_id = view_id

        if best_view_id:
            self._last_match[camera_name] = best_view_id
            return {'view_id': best_view_id, 'confidence': best_score}

        return None

    def test_match(self, frame: np.ndarray, camera_name: str, view_id: str) -> dict:
        """Test if a frame matches a specific view. Returns score details."""
        ref_images = self.get_reference_images(camera_name, view_id)
        scores = []
        for i, ref_path in enumerate(ref_images):
            if ref_path is None:
                scores.append({'index': i, 'score': 0.0, 'has_image': False})
            else:
                score = self._compare_frames(frame, ref_path)
                scores.append({'index': i, 'score': round(score, 4), 'has_image': True})

        best_score = max((s['score'] for s in scores), default=0.0)
        return {'scores': scores, 'best_score': round(best_score, 4)}


class ONVIFDiscovery:
    """ONVIF WS-Discovery for cameras."""

    MULTICAST_IP = "239.255.255.250"
    MULTICAST_PORT = 3702
    ONVIF_PORTS = [80, 8080, 8000, 8899, 2020, 5000]  # Common ONVIF ports

    WS_DISCOVERY_PROBE = '''<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
    xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
    xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
    xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
    <e:Header>
        <w:MessageID>uuid:{uuid}</w:MessageID>
        <w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
        <w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
    </e:Header>
    <e:Body>
        <d:Probe>
            <d:Types>dn:NetworkVideoTransmitter</d:Types>
        </d:Probe>
    </e:Body>
</e:Envelope>'''

    # ONVIF GetDeviceInformation for direct probe
    DEVICE_INFO_REQUEST = '''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
    <s:Body xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:xsd="http://www.w3.org/2001/XMLSchema">
        <GetDeviceInformation xmlns="http://www.onvif.org/ver10/device/wsdl"/>
    </s:Body>
</s:Envelope>'''

    @classmethod
    def discover(cls, timeout: float = 5.0) -> list:
        """Discover ONVIF cameras on the network using WS-Discovery."""
        cameras = []

        try:
            # Get local IP to determine network
            local_ip = cls._get_local_ip()
            logger.info(f"Local IP: {local_ip}")

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 4)
            sock.settimeout(1.0)  # Short timeout for each recv

            # Bind to local IP if available
            if local_ip:
                try:
                    sock.bind((local_ip, 0))
                except:
                    sock.bind(('', 0))
            else:
                sock.bind(('', 0))

            # Send probe multiple times for better reliability
            probe = cls.WS_DISCOVERY_PROBE.format(uuid=str(uuid.uuid4()))
            for _ in range(3):
                sock.sendto(probe.encode(), (cls.MULTICAST_IP, cls.MULTICAST_PORT))
                time.sleep(0.1)

            # Collect responses
            end_time = time.time() + timeout
            seen_ips = set()

            while time.time() < end_time:
                try:
                    data, addr = sock.recvfrom(65535)
                    ip = addr[0]

                    if ip in seen_ips:
                        continue
                    seen_ips.add(ip)

                    # Parse response
                    response = data.decode('utf-8', errors='ignore')
                    logger.debug(f"WS-Discovery response from {ip}")
                    camera = cls._parse_response(response, ip)
                    if camera:
                        cameras.append(camera)

                except socket.timeout:
                    continue
                except Exception as e:
                    logger.debug(f"Error receiving discovery response: {e}")
                    continue

            sock.close()

        except Exception as e:
            logger.error(f"WS-Discovery error: {e}")

        logger.info(f"WS-Discovery found {len(cameras)} cameras")
        return cameras

    @classmethod
    def probe_direct(cls, ips_to_probe: list, timeout: float = 2.0) -> list:
        """Directly probe IPs for ONVIF devices by trying GetDeviceInformation."""
        cameras = []
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def probe_ip(ip):
            for port in cls.ONVIF_PORTS:
                try:
                    url = f"http://{ip}:{port}/onvif/device_service"
                    response = requests.post(
                        url,
                        data=cls.DEVICE_INFO_REQUEST,
                        headers={'Content-Type': 'application/soap+xml; charset=utf-8'},
                        timeout=timeout,
                        auth=None
                    )
                    if response.status_code in [200, 401, 403]:
                        # 401/403 means ONVIF is there but needs auth
                        logger.info(f"ONVIF device found at {ip}:{port}")
                        return cls._parse_device_info(response.text, ip, port)
                except requests.exceptions.RequestException:
                    continue
                except Exception as e:
                    logger.debug(f"Probe error {ip}:{port}: {e}")
                    continue
            return None

        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = {executor.submit(probe_ip, ip): ip for ip in ips_to_probe}
            for future in as_completed(futures, timeout=30):
                try:
                    result = future.result()
                    if result:
                        cameras.append(result)
                except:
                    pass

        logger.info(f"Direct probe found {len(cameras)} ONVIF cameras")
        return cameras

    @classmethod
    def _parse_device_info(cls, response: str, ip: str, port: int) -> Optional[dict]:
        """Parse ONVIF GetDeviceInformation response."""
        manufacturer = ""
        model = ""

        # Try to extract manufacturer
        mfr_match = re.search(r'<[^>]*Manufacturer[^>]*>([^<]+)<', response)
        if mfr_match:
            manufacturer = mfr_match.group(1).strip()

        # Try to extract model
        model_match = re.search(r'<[^>]*Model[^>]*>([^<]+)<', response)
        if model_match:
            model = model_match.group(1).strip()

        # Detect by common patterns if not found
        if not manufacturer:
            if "Hikvision" in response or "hikvision" in response:
                manufacturer = "Hikvision"
            elif "Dahua" in response or "dahua" in response:
                manufacturer = "Dahua"
            elif "Tapo" in response or "TP-Link" in response:
                manufacturer = "TP-Link Tapo"
            elif "Reolink" in response or "reolink" in response:
                manufacturer = "Reolink"
            elif "Amcrest" in response:
                manufacturer = "Amcrest"

        rtsp_url = cls._generate_rtsp_url(ip, manufacturer)

        return {
            'ip': ip,
            'port': 554,
            'onvif_port': port,
            'manufacturer': manufacturer,
            'model': model,
            'name': f"{manufacturer or 'Camera'} @ {ip}" + (f" ({model})" if model else ""),
            'stream_url': rtsp_url
        }

    @classmethod
    def _get_local_ip(cls) -> Optional[str]:
        """Get the local IP address."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
            return local_ip
        except:
            return None

    @classmethod
    def _parse_response(cls, response: str, ip: str) -> Optional[dict]:
        """Parse WS-Discovery response."""
        try:
            # Extract XAddrs (service addresses)
            xaddrs_match = re.search(r'<[^>]*XAddrs[^>]*>([^<]+)<', response)

            # Try to extract manufacturer/model
            manufacturer = ""
            model = ""

            # Common patterns in responses
            if "Hikvision" in response or "hikvision" in response:
                manufacturer = "Hikvision"
            elif "Dahua" in response or "dahua" in response:
                manufacturer = "Dahua"
            elif "Tapo" in response or "TP-Link" in response:
                manufacturer = "TP-Link Tapo"
            elif "Reolink" in response or "reolink" in response:
                manufacturer = "Reolink"
            elif "Amcrest" in response:
                manufacturer = "Amcrest"

            # Generate RTSP URL based on manufacturer
            rtsp_url = cls._generate_rtsp_url(ip, manufacturer)

            return {
                'ip': ip,
                'port': 554,
                'manufacturer': manufacturer,
                'model': model,
                'name': f"{manufacturer or 'Camera'} @ {ip}",
                'stream_url': rtsp_url
            }

        except Exception as e:
            logger.debug(f"Error parsing response from {ip}: {e}")
            return None

    @staticmethod
    def _generate_rtsp_url(ip: str, manufacturer: str) -> str:
        """Generate RTSP URL based on manufacturer."""
        templates = {
            'Hikvision': f'rtsp://{{user}}:{{pass}}@{ip}:554/Streaming/Channels/101',
            'Dahua': f'rtsp://{{user}}:{{pass}}@{ip}:554/cam/realmonitor?channel=1&subtype=0',
            'TP-Link Tapo': f'rtsp://{{user}}:{{pass}}@{ip}:554/stream1',
            'Reolink': f'rtsp://{{user}}:{{pass}}@{ip}:554/h264Preview_01_main',
            'Amcrest': f'rtsp://{{user}}:{{pass}}@{ip}:554/cam/realmonitor?channel=1&subtype=0',
        }
        return templates.get(manufacturer, f'rtsp://{{user}}:{{pass}}@{ip}:554/stream1')


class PortScanner:
    """Scan network for cameras by checking common RTSP/HTTP ports."""

    # Common camera ports
    RTSP_PORTS = [554, 8554, 10554]
    HTTP_PORTS = [80, 8080, 8000, 8888, 443, 8443]
    CAMERA_PORTS = [2020, 1935]  # 2020 is Tapo, 1935 is RTMP

    # Camera detection keywords in HTTP responses
    CAMERA_KEYWORDS = ['camera', 'ipcam', 'nvr', 'dvr', 'hikvision', 'dahua', 'tapo',
                       'reolink', 'amcrest', 'foscam', 'onvif', 'rtsp', 'streaming',
                       'video', 'webcam', 'tp-link', 'tplink', 'surveillance']

    @classmethod
    def scan_network(cls, timeout: float = 0.5) -> list:
        """Scan local network for cameras by port scanning and HTTP detection."""
        cameras = []

        # Get local network range
        try:
            # Get local IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()

            # Calculate network range (assume /24)
            ip_parts = local_ip.split('.')
            base_ip = '.'.join(ip_parts[:3])
            logger.info(f"Scanning network {base_ip}.0/24 for cameras...")

            all_ports = cls.RTSP_PORTS + cls.HTTP_PORTS + cls.CAMERA_PORTS

            # Scan common IP ranges for cameras
            def check_ip(ip):
                open_ports = []
                for port in all_ports:
                    try:
                        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        sock.settimeout(timeout)
                        result = sock.connect_ex((ip, port))
                        sock.close()

                        if result == 0:
                            open_ports.append(port)
                    except:
                        pass
                return {'ip': ip, 'ports': open_ports} if open_ports else None

            # Scan in parallel using threads
            from concurrent.futures import ThreadPoolExecutor, as_completed

            ips_to_scan = [f"{base_ip}.{i}" for i in range(1, 255)]
            found = []

            with ThreadPoolExecutor(max_workers=100) as executor:
                futures = {executor.submit(check_ip, ip): ip for ip in ips_to_scan}
                for future in as_completed(futures, timeout=60):
                    try:
                        result = future.result()
                        if result and result['ports']:
                            found.append(result)
                            logger.debug(f"Found open ports on {result['ip']}: {result['ports']}")
                    except:
                        pass

            logger.info(f"Port scan found {len(found)} devices with open ports")

            # Analyze found devices to identify cameras
            def identify_camera(item):
                ip = item['ip']
                ports = item['ports']

                # Check if any RTSP port is open - likely a camera
                rtsp_port = next((p for p in ports if p in cls.RTSP_PORTS), None)

                # Check HTTP for camera indicators
                http_port = next((p for p in ports if p in cls.HTTP_PORTS), None)
                manufacturer = ""
                is_camera = rtsp_port is not None

                if http_port and not is_camera:
                    # Try to detect camera by HTTP response
                    try:
                        url = f"http://{ip}:{http_port}/"
                        response = requests.get(url, timeout=2, allow_redirects=True)
                        content = response.text.lower()
                        headers = str(response.headers).lower()

                        # Check for camera keywords
                        for keyword in cls.CAMERA_KEYWORDS:
                            if keyword in content or keyword in headers:
                                is_camera = True
                                break

                        # Detect manufacturer
                        if 'tapo' in content or 'tp-link' in content or 'tplink' in headers:
                            manufacturer = "TP-Link Tapo"
                            is_camera = True
                        elif 'hikvision' in content or 'hikvision' in headers:
                            manufacturer = "Hikvision"
                            is_camera = True
                        elif 'dahua' in content or 'dahua' in headers:
                            manufacturer = "Dahua"
                            is_camera = True
                        elif 'reolink' in content or 'reolink' in headers:
                            manufacturer = "Reolink"
                            is_camera = True
                        elif 'amcrest' in content or 'amcrest' in headers:
                            manufacturer = "Amcrest"
                            is_camera = True
                        elif 'foscam' in content:
                            manufacturer = "Foscam"
                            is_camera = True

                    except:
                        pass

                # Also check for Tapo-specific port 2020
                if 2020 in ports:
                    manufacturer = "TP-Link Tapo"
                    is_camera = True

                if is_camera:
                    return {
                        'ip': ip,
                        'ports': ports,
                        'rtsp_port': rtsp_port or 554,
                        'http_port': http_port,
                        'manufacturer': manufacturer
                    }
                return None

            # Identify cameras in parallel
            with ThreadPoolExecutor(max_workers=20) as executor:
                futures = {executor.submit(identify_camera, item): item for item in found}
                for future in as_completed(futures, timeout=30):
                    try:
                        result = future.result()
                        if result:
                            ip = result['ip']
                            if ip == local_ip:
                                continue

                            manufacturer = result['manufacturer']
                            rtsp_port = result['rtsp_port']
                            rtsp_url = ONVIFDiscovery._generate_rtsp_url(ip, manufacturer)

                            cameras.append({
                                'ip': ip,
                                'port': rtsp_port,
                                'http_port': result.get('http_port'),
                                'manufacturer': manufacturer or 'Unknown',
                                'model': '',
                                'name': f"{manufacturer or 'Camera'} @ {ip}",
                                'stream_url': rtsp_url
                            })
                            logger.info(f"Identified camera at {ip} ({manufacturer or 'Unknown'})")
                    except:
                        pass

            logger.info(f"Port scan identified {len(cameras)} cameras")

        except Exception as e:
            logger.error(f"Port scan error: {e}")

        return cameras


class PTZController:
    """ONVIF PTZ control for cameras."""

    # PTZ SOAP templates
    PTZ_CONTINUOUS_MOVE = '''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
    <s:Body>
        <ContinuousMove xmlns="http://www.onvif.org/ver20/ptz/wsdl">
            <ProfileToken>{profile}</ProfileToken>
            <Velocity>
                <PanTilt xmlns="http://www.onvif.org/ver10/schema" x="{pan}" y="{tilt}"/>
            </Velocity>
        </ContinuousMove>
    </s:Body>
</s:Envelope>'''

    PTZ_STOP = '''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
    <s:Body>
        <Stop xmlns="http://www.onvif.org/ver20/ptz/wsdl">
            <ProfileToken>{profile}</ProfileToken>
            <PanTilt>true</PanTilt>
            <Zoom>true</Zoom>
        </Stop>
    </s:Body>
</s:Envelope>'''

    PTZ_GOTO_HOME = '''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
    <s:Body>
        <GotoHomePosition xmlns="http://www.onvif.org/ver20/ptz/wsdl">
            <ProfileToken>{profile}</ProfileToken>
        </GotoHomePosition>
    </s:Body>
</s:Envelope>'''

    # Common profile token names used by different camera manufacturers
    PROFILE_TOKENS = ['Profile_1', 'profile_1', 'MainStream', 'Profile1', '000', '001', 'token']

    # Common ONVIF HTTP ports to try
    ONVIF_PORTS = [80, 8080, 8000, 8899, 2020, 8081, 8088]

    @classmethod
    def move(cls, camera_config: 'CameraConfig', direction: str, speed: float = 0.5, duration: float = 0.3) -> dict:
        """Send PTZ command to camera."""
        try:
            # Parse stream URL to get camera IP and credentials
            parsed = urlparse(camera_config.stream_url)
            host = parsed.hostname
            username = camera_config.username or parsed.username or ''
            password = camera_config.password or parsed.password or ''

            if not host:
                return {'error': 'Could not determine camera IP from stream URL'}

            # Build comprehensive list of ONVIF PTZ URLs to try
            # RTSP streams use port 554, but ONVIF is on HTTP ports
            ptz_urls = []
            for port in cls.ONVIF_PORTS:
                # Standard ONVIF PTZ paths
                ptz_urls.append(f"http://{host}:{port}/onvif/PTZ")
                ptz_urls.append(f"http://{host}:{port}/onvif/ptz_service")
                ptz_urls.append(f"http://{host}:{port}/onvif/PTZ_service")
                # Some cameras use device_service for PTZ
                ptz_urls.append(f"http://{host}:{port}/onvif/device_service")
            # Also try without explicit port (uses 80)
            ptz_urls.append(f"http://{host}/onvif/PTZ")
            ptz_urls.append(f"http://{host}/onvif/ptz_service")

            logger.debug(f"PTZ: Will try {len(ptz_urls)} URLs for host {host}")

            # Determine pan/tilt values based on direction
            pan = 0.0
            tilt = 0.0
            if direction == 'left':
                pan = -speed
            elif direction == 'right':
                pan = speed
            elif direction == 'up':
                tilt = speed
            elif direction == 'down':
                tilt = -speed
            elif direction == 'home':
                for ptz_url in ptz_urls:
                    for profile in cls.PROFILE_TOKENS:
                        result = cls._goto_home(ptz_url, username, password, profile)
                        if result.get('success'):
                            return result
                return {'error': 'PTZ home command failed on all endpoints'}

            # Try different URLs and profiles
            last_error = None
            for ptz_url in ptz_urls:
                for profile in cls.PROFILE_TOKENS:
                    logger.debug(f"Trying PTZ: URL={ptz_url}, profile={profile}")
                    move_result = cls._send_ptz_command(
                        ptz_url, username, password,
                        cls.PTZ_CONTINUOUS_MOVE.format(profile=profile, pan=pan, tilt=tilt)
                    )

                    if move_result.get('success'):
                        # Wait for movement
                        time.sleep(duration)

                        # Stop movement
                        cls._send_ptz_command(
                            ptz_url, username, password,
                            cls.PTZ_STOP.format(profile=profile)
                        )

                        logger.info(f"PTZ success: URL={ptz_url}, profile={profile}")
                        return {'success': True, 'direction': direction}

                    last_error = move_result.get('error')
                    # Don't try more profiles if it's a connection error
                    if 'Connection failed' in str(last_error):
                        break

            return {'error': f'PTZ command failed: {last_error}'}

        except Exception as e:
            logger.error(f"PTZ error: {e}")
            return {'error': str(e)}

    @classmethod
    def _goto_home(cls, ptz_url: str, username: str, password: str, profile: str = 'Profile_1') -> dict:
        """Go to home position."""
        return cls._send_ptz_command(
            ptz_url, username, password,
            cls.PTZ_GOTO_HOME.format(profile=profile)
        )

    @classmethod
    def _send_ptz_command(cls, url: str, username: str, password: str, soap_body: str) -> dict:
        """Send ONVIF PTZ SOAP command."""
        import urllib.request
        import urllib.error

        try:
            headers = {
                'Content-Type': 'application/soap+xml; charset=utf-8',
            }

            req = urllib.request.Request(url, data=soap_body.encode('utf-8'), headers=headers, method='POST')

            # Add basic auth if credentials provided
            if username and password:
                import base64
                credentials = base64.b64encode(f"{username}:{password}".encode()).decode()
                req.add_header('Authorization', f'Basic {credentials}')

            with urllib.request.urlopen(req, timeout=5) as response:
                response.read()
                return {'success': True}

        except urllib.error.HTTPError as e:
            logger.warning(f"PTZ HTTP error: {e.code} - {e.reason}")
            # Try digest auth fallback or return error
            if e.code == 401:
                return {'error': 'Authentication failed. Check camera credentials.'}
            return {'error': f'HTTP {e.code}: {e.reason}'}
        except urllib.error.URLError as e:
            logger.warning(f"PTZ URL error: {e.reason}")
            return {'error': f'Connection failed: {e.reason}'}
        except Exception as e:
            logger.error(f"PTZ command error: {e}")
            return {'error': str(e)}


class AIService:
    """AI service for OCR enhancement and scene description."""

    # Storage path for AI config
    AI_CONFIG_PATH = os.path.join(CONFIG_PATH, 'ai_config.json')

    # Default models for each provider
    DEFAULT_MODELS = {
        'openai': 'gpt-4o',
        'anthropic': 'claude-sonnet-4-20250514',
        'google': 'gemini-1.5-flash',
        'ollama': 'llava',
        'google-vision': 'document-text-detection',
        'google-docai': 'ocr-processor',
        'azure-ocr': 'read',
        'aws-textract': 'detect-document-text',
        'mistral-ocr': 'mistral-ocr-latest',
        'huggingface': 'zai-org/GLM-4.5V',
        'openrouter': 'google/gemini-2.0-flash-001',
        'gemini-flash': 'gemini-2.0-flash'
    }

    _config: Optional[AIProviderConfig] = None

    @classmethod
    def load_config(cls) -> AIProviderConfig:
        """Load AI configuration."""
        if cls._config is not None:
            return cls._config

        try:
            if os.path.exists(cls.AI_CONFIG_PATH):
                with open(cls.AI_CONFIG_PATH, 'r') as f:
                    data = json.load(f)
                    cls._config = AIProviderConfig(**data)
            else:
                cls._config = AIProviderConfig()
        except Exception as e:
            logger.error(f"Error loading AI config: {e}")
            cls._config = AIProviderConfig()

        return cls._config

    @classmethod
    def save_config(cls, config: AIProviderConfig):
        """Save AI configuration."""
        cls._config = config
        try:
            with open(cls.AI_CONFIG_PATH, 'w') as f:
                json.dump(asdict(config), f, indent=2)
        except Exception as e:
            logger.error(f"Error saving AI config: {e}")

    @classmethod
    def get_config(cls) -> dict:
        """Get AI configuration as dict (hide API key)."""
        config = cls.load_config()
        return {
            'provider': config.provider,
            'api_url': config.api_url,
            'model': config.model,
            'region': config.region,
            'enabled_for_ocr': config.enabled_for_ocr,
            'enabled_for_description': config.enabled_for_description,
            'has_api_key': bool(config.api_key)
        }

    @classmethod
    def describe_scene(cls, image_base64: str, camera: CameraConfig = None) -> str:
        """Generate scene description using AI."""
        # Use camera-specific config if provided, otherwise fall back to global
        if camera and camera.ai_provider != 'none':
            provider = camera.ai_provider
            enabled = camera.ai_enabled_for_description
            api_key = camera.ai_api_key
            api_url = camera.ai_api_url
            model = camera.ai_model
            region = camera.ai_region
        else:
            config = cls.load_config()
            provider = config.provider
            enabled = config.enabled_for_description
            api_key = config.api_key
            api_url = config.api_url
            model = config.model
            region = config.region

        if not enabled or provider == 'none':
            return ""

        try:
            if provider == 'openai' or provider == 'custom':
                return cls._call_openai(image_base64, "scene", api_key, api_url, model)
            elif provider == 'anthropic':
                return cls._call_anthropic(image_base64, "scene", api_key, model)
            elif provider == 'google':
                return cls._call_google(image_base64, "scene", api_key, model)
            elif provider == 'ollama':
                return cls._call_ollama(image_base64, "scene", api_url, model)
        except Exception as e:
            logger.error(f"AI scene description error: {e}")
            return f"Error: {str(e)}"

        return ""

    @classmethod
    def enhance_ocr(cls, image_base64: str, roi_image_base64: str = None, camera: CameraConfig = None) -> Optional[str]:
        """Use AI to extract/verify OCR value."""
        # Use camera-specific config if provided, otherwise fall back to global
        if camera and camera.ai_provider != 'none':
            provider = camera.ai_provider
            enabled = camera.ai_enabled_for_ocr
            api_key = camera.ai_api_key
            api_url = camera.ai_api_url
            model = camera.ai_model
            region = camera.ai_region
        else:
            config = cls.load_config()
            provider = config.provider
            enabled = config.enabled_for_ocr
            api_key = config.api_key
            api_url = config.api_url
            model = config.model
            region = config.region

        if not enabled or provider == 'none':
            return None

        image_to_use = roi_image_base64 or image_base64

        try:
            if provider == 'openai' or provider == 'custom':
                return cls._call_openai(image_to_use, "ocr", api_key, api_url, model)
            elif provider == 'anthropic':
                return cls._call_anthropic(image_to_use, "ocr", api_key, model)
            elif provider == 'google':
                return cls._call_google(image_to_use, "ocr", api_key, model)
            elif provider == 'ollama':
                return cls._call_ollama(image_to_use, "ocr", api_url, model)
            elif provider == 'google-vision':
                return cls._call_google_vision(image_to_use, api_key)
            elif provider == 'google-docai':
                return cls._call_google_docai(image_to_use, api_key, api_url)
            elif provider == 'azure-ocr':
                return cls._call_azure_ocr(image_to_use, api_key, api_url)
            elif provider == 'aws-textract':
                return cls._call_aws_textract(image_to_use, api_key, region)
        except Exception as e:
            logger.error(f"AI OCR error: {e}")

        return None

    @classmethod
    def _get_prompt(cls, task: str) -> str:
        """Get prompt for task."""
        if task == "scene":
            return "Describe this camera scene in one concise sentence. Include: location type, weather/lighting, time of day if visible, any people or activities, and notable objects. Be factual and brief."
        elif task == "ocr":
            return "Extract the numeric value shown in this image. Return ONLY the number (with decimal point if present). If no number is visible, return 'none'."
        return ""

    @classmethod
    def _call_openai(cls, image_base64: str, task: str, api_key: str = None, api_url: str = None, model: str = None) -> str:
        """Call OpenAI API or OpenAI-compatible custom endpoint."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['openai']

        # Use custom URL if provided, otherwise use OpenAI default
        if api_url:
            api_url = api_url.rstrip('/')
            if not api_url.endswith('/chat/completions'):
                api_url = f'{api_url}/chat/completions'
        else:
            api_url = 'https://api.openai.com/v1/chat/completions'

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}'
        }

        data = {
            'model': model,
            'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': cls._get_prompt(task)},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{image_base64}'}}
                ]
            }],
            'max_tokens': 300
        }

        req = urllib.request.Request(
            api_url,
            data=json.dumps(data).encode('utf-8'),
            headers=headers,
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result['choices'][0]['message']['content'].strip()

    @classmethod
    def _call_anthropic(cls, image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
        """Call Anthropic API."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['anthropic']

        headers = {
            'Content-Type': 'application/json',
            'x-api-key': api_key,
            'anthropic-version': '2023-06-01'
        }

        data = {
            'model': model,
            'max_tokens': 300,
            'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': image_base64}},
                    {'type': 'text', 'text': cls._get_prompt(task)}
                ]
            }]
        }

        req = urllib.request.Request(
            'https://api.anthropic.com/v1/messages',
            data=json.dumps(data).encode('utf-8'),
            headers=headers,
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result['content'][0]['text'].strip()

    @classmethod
    def _call_google(cls, image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
        """Call Google Gemini API."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['google']

        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'

        data = {
            'contents': [{
                'parts': [
                    {'text': cls._get_prompt(task)},
                    {'inline_data': {'mime_type': 'image/jpeg', 'data': image_base64}}
                ]
            }]
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result['candidates'][0]['content']['parts'][0]['text'].strip()

    @classmethod
    def _call_gemini_flash(cls, image_base64: str, api_key: str = None, model: str = None) -> str:
        """Call Google Gemini Flash API for OCR extraction with retry on rate limit."""
        import urllib.request
        import urllib.error

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['gemini-flash']

        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'

        data = {
            'contents': [{
                'parts': [
                    {'text': cls._get_prompt('ocr')},
                    {'inline_data': {'mime_type': 'image/jpeg', 'data': image_base64}}
                ]
            }],
            'generationConfig': {
                'maxOutputTokens': 100,
                'temperature': 0.0
            }
        }

        max_retries = 3
        for attempt in range(max_retries):
            req = urllib.request.Request(
                url,
                data=json.dumps(data).encode('utf-8'),
                headers={'Content-Type': 'application/json'},
                method='POST'
            )

            try:
                with urllib.request.urlopen(req, timeout=30) as response:
                    result = json.loads(response.read().decode('utf-8'))
                    return result['candidates'][0]['content']['parts'][0]['text'].strip()
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < max_retries - 1:
                    wait = (attempt + 1) * 2  # 2s, 4s
                    logger.warning(f"Gemini Flash rate limited (429), retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                    continue
                raise

    @classmethod
    def _call_ollama(cls, image_base64: str, task: str, api_url: str = None, model: str = None) -> str:
        """Call Ollama API (local)."""
        import urllib.request

        if not api_url:
            config = cls.load_config()
            api_url = config.api_url
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['ollama']
        api_url = api_url or 'http://localhost:11434'

        data = {
            'model': model,
            'prompt': cls._get_prompt(task),
            'images': [image_base64],
            'stream': False
        }

        req = urllib.request.Request(
            f'{api_url}/api/generate',
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=60) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result.get('response', '').strip()

    @classmethod
    def _call_google_vision(cls, image_base64: str, api_key: str = None) -> str:
        """Call Google Cloud Vision API for OCR."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key

        url = f'https://vision.googleapis.com/v1/images:annotate?key={api_key}'

        data = {
            'requests': [{
                'image': {'content': image_base64},
                'features': [{'type': 'TEXT_DETECTION', 'maxResults': 10}]
            }]
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            annotations = result.get('responses', [{}])[0].get('textAnnotations', [])
            if annotations:
                # First annotation contains the full text
                full_text = annotations[0].get('description', '').strip()
                # Extract numeric value from the text
                numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
                if numbers:
                    return numbers[0]
            return 'none'

    @classmethod
    def _call_google_docai(cls, image_base64: str, api_key: str = None, api_url: str = None) -> str:
        """Call Google Document AI API for OCR."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url

        # Document AI requires project ID and processor ID in the URL
        # Format: api_url should be like: projects/PROJECT_ID/locations/LOCATION/processors/PROCESSOR_ID
        processor_path = api_url or ''
        if not processor_path:
            logger.error("Google Document AI requires processor path in API URL field")
            return 'none'

        url = f'https://documentai.googleapis.com/v1/{processor_path}:process'

        # Prepare the request
        image_data = base64.b64decode(image_base64)

        data = {
            'rawDocument': {
                'content': image_base64,
                'mimeType': 'image/jpeg'
            }
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {config.api_key}'
            },
            method='POST'
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode('utf-8'))
                # Extract text from Document AI response
                document = result.get('document', {})
                full_text = document.get('text', '').strip()
                # Extract numeric value from the text
                numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
                if numbers:
                    return numbers[0]
                return 'none'
        except Exception as e:
            logger.error(f"Google Document AI error: {e}")
            return 'none'

    @classmethod
    def _call_azure_ocr(cls, image_base64: str, api_key: str = None, api_url: str = None) -> str:
        """Call Azure Computer Vision API for OCR."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url

        endpoint = api_url or 'https://westus.api.cognitive.microsoft.com'
        endpoint = endpoint.rstrip('/')

        # First, submit the read request
        url = f'{endpoint}/vision/v3.2/read/analyze'

        image_data = base64.b64decode(image_base64)

        req = urllib.request.Request(
            url,
            data=image_data,
            headers={
                'Content-Type': 'application/octet-stream',
                'Ocp-Apim-Subscription-Key': api_key
            },
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            operation_location = response.headers.get('Operation-Location')

        if not operation_location:
            return 'none'

        # Poll for results
        for _ in range(10):
            time.sleep(1)
            req = urllib.request.Request(
                operation_location,
                headers={'Ocp-Apim-Subscription-Key': config.api_key},
                method='GET'
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode('utf-8'))
                status = result.get('status')
                if status == 'succeeded':
                    text_lines = []
                    for read_result in result.get('analyzeResult', {}).get('readResults', []):
                        for line in read_result.get('lines', []):
                            text_lines.append(line.get('text', ''))
                    full_text = ' '.join(text_lines)
                    # Extract numeric value
                    numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
                    if numbers:
                        return numbers[0]
                    return 'none'
                elif status == 'failed':
                    return 'none'

        return 'none'

    @classmethod
    def _call_aws_textract(cls, image_base64: str, api_key: str = None, region: str = None) -> str:
        """Call AWS Textract API for OCR."""
        import urllib.request
        import hashlib
        import hmac
        from datetime import datetime

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            region = region or config.region

        region = region or 'us-east-1'

        # AWS Textract requires signature v4 authentication
        # For simplicity, we'll use boto3 if available, otherwise basic API
        try:
            import boto3
            client = boto3.client(
                'textract',
                region_name=region,
                aws_access_key_id=api_key.split(':')[0] if ':' in api_key else api_key,
                aws_secret_access_key=api_key.split(':')[1] if ':' in api_key else ''
            )

            image_data = base64.b64decode(image_base64)
            response = client.detect_document_text(Document={'Bytes': image_data})

            text_lines = []
            for block in response.get('Blocks', []):
                if block['BlockType'] == 'LINE':
                    text_lines.append(block.get('Text', ''))

            full_text = ' '.join(text_lines)
            # Extract numeric value
            numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
            if numbers:
                return numbers[0]
            return 'none'
        except ImportError:
            logger.error("boto3 not installed. Install with: pip install boto3")
            return 'none'
        except Exception as e:
            logger.error(f"AWS Textract error: {e}")
            return 'none'

    @classmethod
    def _call_mistral_ocr(cls, image_base64: str, api_key: str = None) -> str:
        """Call Mistral OCR API (dedicated OCR endpoint)."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key

        url = 'https://api.mistral.ai/v1/ocr'

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}'
        }

        data = {
            'model': cls.DEFAULT_MODELS['mistral-ocr'],
            'document': {
                'type': 'image_url',
                'image_url': f'data:image/jpeg;base64,{image_base64}'
            }
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers=headers,
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            # Extract text from pages[].markdown
            pages = result.get('pages', [])
            full_text = ' '.join(p.get('markdown', '') for p in pages).strip()
            # Extract numeric value from the text
            numbers = re.findall(r'[-+]?\d*\.?\d+', full_text)
            if numbers:
                return numbers[0]
            return 'none'

    @classmethod
    def _call_huggingface(cls, image_base64: str, task: str, api_key: str = None, api_url: str = None, model: str = None) -> str:
        """Call Hugging Face Inference API (OpenAI-compatible chat completion with vision)."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            api_url = api_url or config.api_url
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['huggingface']

        # Support custom Inference Endpoints or default HF Inference API
        if api_url:
            api_url = api_url.rstrip('/')
            if not api_url.endswith('/v1/chat/completions'):
                api_url = f'{api_url}/v1/chat/completions'
        else:
            api_url = f'https://api-inference.huggingface.co/models/{model}/v1/chat/completions'

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}'
        }

        data = {
            'model': model,
            'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': cls._get_prompt(task)},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{image_base64}'}}
                ]
            }],
            'max_tokens': 300
        }

        req = urllib.request.Request(
            api_url,
            data=json.dumps(data).encode('utf-8'),
            headers=headers,
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=60) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result['choices'][0]['message']['content'].strip()

    @classmethod
    def _call_openrouter(cls, image_base64: str, task: str, api_key: str = None, model: str = None) -> str:
        """Call OpenRouter API (OpenAI-compatible, aggregates many AI models)."""
        import urllib.request

        if not api_key:
            config = cls.load_config()
            api_key = config.api_key
            model = model or config.model

        model = model or cls.DEFAULT_MODELS['openrouter']

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
            'HTTP-Referer': 'https://github.com/tursoft/hass-camera-ocr',
            'X-Title': 'Camera OCR'
        }

        data = {
            'model': model,
            'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': cls._get_prompt(task)},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{image_base64}'}}
                ]
            }],
            'max_tokens': 300
        }

        req = urllib.request.Request(
            'https://openrouter.ai/api/v1/chat/completions',
            data=json.dumps(data).encode('utf-8'),
            headers=headers,
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result['choices'][0]['message']['content'].strip()


class MLService:
    """ML-based OCR service using HuggingFace models.

    Model 1 (ROI Locator): Uses CLIP embeddings for finding similar ROI regions
    Model 2 (Text Extractor): Uses TrOCR for text extraction from ROI images
    """

    # Model names from HuggingFace
    CLIP_MODEL = "openai/clip-vit-base-patch32"  # For ROI feature matching
    TROCR_MODEL = "microsoft/trocr-small-printed"  # For text extraction

    # Singleton instances
    _clip_model = None
    _clip_processor = None
    _trocr_model = None
    _trocr_processor = None
    _roi_embeddings = {}  # Camera -> list of (embedding, roi_data)
    _lock = threading.Lock()

    @classmethod
    def is_available(cls) -> bool:
        """Check if ML dependencies are available."""
        return ML_AVAILABLE

    @classmethod
    def _load_clip_model(cls):
        """Load CLIP model for ROI feature extraction."""
        if not ML_AVAILABLE:
            raise RuntimeError("ML dependencies not available")

        if cls._clip_model is None:
            with cls._lock:
                if cls._clip_model is None:
                    try:
                        from transformers import CLIPProcessor, CLIPModel
                        logger_ml.info(f"Loading CLIP model: {cls.CLIP_MODEL}")
                        cls._clip_processor = CLIPProcessor.from_pretrained(
                            cls.CLIP_MODEL,
                            cache_dir=ML_MODELS_PATH
                        )
                        cls._clip_model = CLIPModel.from_pretrained(
                            cls.CLIP_MODEL,
                            cache_dir=ML_MODELS_PATH
                        )
                        cls._clip_model.eval()
                        logger_ml.info("CLIP model loaded successfully")
                    except Exception as e:
                        logger_ml.error(f"Failed to load CLIP model: {e}")
                        raise

        return cls._clip_model, cls._clip_processor

    @classmethod
    def _load_trocr_model(cls):
        """Load TrOCR model for text extraction."""
        if not ML_AVAILABLE:
            raise RuntimeError("ML dependencies not available")

        if cls._trocr_model is None:
            with cls._lock:
                if cls._trocr_model is None:
                    try:
                        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                        logger_ml.info(f"Loading TrOCR model: {cls.TROCR_MODEL}")
                        cls._trocr_processor = TrOCRProcessor.from_pretrained(
                            cls.TROCR_MODEL,
                            cache_dir=ML_MODELS_PATH
                        )
                        cls._trocr_model = VisionEncoderDecoderModel.from_pretrained(
                            cls.TROCR_MODEL,
                            cache_dir=ML_MODELS_PATH
                        )
                        cls._trocr_model.eval()
                        logger_ml.info("TrOCR model loaded successfully")
                    except Exception as e:
                        logger_ml.error(f"Failed to load TrOCR model: {e}")
                        raise

        return cls._trocr_model, cls._trocr_processor

    @classmethod
    def get_image_embedding(cls, image: np.ndarray) -> np.ndarray:
        """Get CLIP embedding for an image (for ROI matching)."""
        model, processor = cls._load_clip_model()

        # Convert OpenCV image (BGR) to PIL (RGB)
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # Process and get embedding
        with torch.no_grad():
            inputs = processor(images=pil_image, return_tensors="pt")
            features = model.get_image_features(**inputs)
            # Normalize embedding
            embedding = features / features.norm(dim=-1, keepdim=True)
            return embedding.numpy().flatten()

    @classmethod
    def compute_similarity(cls, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        return float(np.dot(embedding1, embedding2))

    @classmethod
    def train_roi_locator(cls, camera_name: str, validated_rois: list) -> dict:
        """Train ROI locator by computing embeddings for validated ROIs.

        Args:
            camera_name: Name of the camera
            validated_rois: List of validated ROI data with images

        Returns:
            Training results dict
        """
        if not ML_AVAILABLE:
            return {'success': False, 'error': 'ML dependencies not available'}

        logger_ml.info(f"Training ROI locator for camera: {camera_name}, {len(validated_rois)} ROIs")

        embeddings = []
        trained_count = 0

        for roi_data in validated_rois:
            roi_id = roi_data.get('id')
            img_path = os.path.join(SAVED_ROIS_PATH, camera_name, f'{roi_id}.png')

            if not os.path.exists(img_path):
                logger_ml.warning(f"ROI image not found: {img_path}")
                continue

            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue

                embedding = cls.get_image_embedding(img)
                embeddings.append({
                    'embedding': embedding.tolist(),
                    'roi_id': roi_id,
                    'validated_value': roi_data.get('validated_value'),
                    'roi': roi_data.get('roi')
                })
                trained_count += 1
                logger_ml.info(f"Computed embedding for ROI {roi_id}")

            except Exception as e:
                logger_ml.error(f"Error computing embedding for ROI {roi_id}: {e}")

        # Save embeddings to disk
        embeddings_file = os.path.join(ML_MODELS_PATH, f'{camera_name}_roi_embeddings.json')
        with open(embeddings_file, 'w') as f:
            json.dump(embeddings, f)

        # Update in-memory cache
        cls._roi_embeddings[camera_name] = embeddings

        logger_ml.info(f"ROI locator trained with {trained_count} embeddings")

        return {
            'success': True,
            'trained_count': trained_count,
            'message': f'Trained ROI locator with {trained_count} examples'
        }

    @classmethod
    def load_roi_embeddings(cls, camera_name: str) -> list:
        """Load ROI embeddings from disk."""
        if camera_name in cls._roi_embeddings:
            return cls._roi_embeddings[camera_name]

        embeddings_file = os.path.join(ML_MODELS_PATH, f'{camera_name}_roi_embeddings.json')
        if os.path.exists(embeddings_file):
            with open(embeddings_file, 'r') as f:
                embeddings = json.load(f)
                # Convert embedding lists back to numpy arrays
                for emb in embeddings:
                    emb['embedding'] = np.array(emb['embedding'])
                cls._roi_embeddings[camera_name] = embeddings
                return embeddings

        return []

    @classmethod
    def locate_roi(cls, camera_name: str, frame: np.ndarray,
                   search_region: tuple = None, threshold: float = 0.7) -> Optional[dict]:
        """Locate ROI in a frame using trained embeddings.

        Args:
            camera_name: Name of the camera
            frame: Full frame image
            search_region: Optional (x, y, width, height) to limit search area
            threshold: Minimum similarity threshold

        Returns:
            Best matching ROI location or None
        """
        embeddings = cls.load_roi_embeddings(camera_name)
        if not embeddings:
            logger_ml.warning(f"No ROI embeddings found for camera: {camera_name}")
            return None

        # Get reference ROI info for sliding window
        ref_roi = embeddings[0].get('roi', {})
        roi_width = ref_roi.get('width', 100)
        roi_height = ref_roi.get('height', 50)

        # Define search area
        h, w = frame.shape[:2]
        if search_region:
            sx, sy, sw, sh = search_region
        else:
            sx, sy, sw, sh = 0, 0, w, h

        # Sliding window search (with stride for efficiency)
        stride = max(10, min(roi_width, roi_height) // 4)
        best_match = None
        best_similarity = threshold

        # Calculate average reference embedding
        ref_embeddings = np.array([np.array(e['embedding']) for e in embeddings])
        avg_ref_embedding = np.mean(ref_embeddings, axis=0)
        avg_ref_embedding = avg_ref_embedding / np.linalg.norm(avg_ref_embedding)

        logger_ml.info(f"Searching for ROI in frame {w}x{h}, window {roi_width}x{roi_height}")

        for y in range(sy, min(sy + sh - roi_height, h - roi_height), stride):
            for x in range(sx, min(sx + sw - roi_width, w - roi_width), stride):
                # Extract window
                window = frame[y:y+roi_height, x:x+roi_width]

                try:
                    # Get embedding for this window
                    window_embedding = cls.get_image_embedding(window)

                    # Compare with average reference
                    similarity = cls.compute_similarity(window_embedding, avg_ref_embedding)

                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_match = {
                            'x': x, 'y': y,
                            'width': roi_width, 'height': roi_height,
                            'similarity': similarity
                        }
                        logger_ml.debug(f"New best match at ({x}, {y}) with similarity {similarity:.3f}")

                except Exception as e:
                    continue

        if best_match:
            logger_ml.info(f"Found ROI at ({best_match['x']}, {best_match['y']}) "
                          f"with similarity {best_match['similarity']:.3f}")
        else:
            logger_ml.info("No ROI match found above threshold")

        return best_match

    @classmethod
    def extract_text_trocr(cls, image: np.ndarray) -> Tuple[str, float]:
        """Extract text from image using TrOCR.

        Args:
            image: ROI image (BGR format)

        Returns:
            Tuple of (extracted_text, confidence)
        """
        model, processor = cls._load_trocr_model()

        # Convert to PIL
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # Preprocess - resize if too small
        min_size = 32
        w, h = pil_image.size
        if w < min_size or h < min_size:
            scale = max(min_size / w, min_size / h)
            pil_image = pil_image.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

        # Process
        with torch.no_grad():
            pixel_values = processor(images=pil_image, return_tensors="pt").pixel_values

            # Generate text with beam search
            generated_ids = model.generate(
                pixel_values,
                max_length=20,
                num_beams=3,
                early_stopping=True
            )

            # Decode
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # Extract numeric value - always return positive values
        numbers = re.findall(r'[-+]?\d*\.?\d+', generated_text)
        if numbers:
            try:
                extracted_value = str(abs(float(numbers[0])))
            except ValueError:
                extracted_value = numbers[0].lstrip('-+')
        else:
            extracted_value = generated_text.strip()

        # Confidence estimation (based on text clarity)
        # TrOCR doesn't provide confidence directly, estimate from output
        confidence = 80.0 if numbers else 50.0

        logger_ml.info(f"TrOCR extracted: '{generated_text}' -> '{extracted_value}'")

        return extracted_value, confidence

    @classmethod
    def train_text_extractor(cls, camera_name: str, validated_rois: list) -> dict:
        """Fine-tune TrOCR on validated ROIs (simplified version).

        For full fine-tuning, we would need more data and GPU resources.
        This version stores validation data for few-shot learning.

        Args:
            camera_name: Camera name
            validated_rois: List of ROIs with validated values

        Returns:
            Training results
        """
        if not ML_AVAILABLE:
            return {'success': False, 'error': 'ML dependencies not available'}

        logger_ml.info(f"Training text extractor for camera: {camera_name}")

        # For now, we just ensure the model is loaded and cache examples
        # Full fine-tuning would require GPU and more complex training loop

        training_data = []
        for roi_data in validated_rois:
            roi_id = roi_data.get('id')
            validated_value = roi_data.get('validated_value')

            if validated_value is not None:
                img_path = os.path.join(SAVED_ROIS_PATH, camera_name, f'{roi_id}.png')
                if os.path.exists(img_path):
                    training_data.append({
                        'roi_id': roi_id,
                        'validated_value': str(validated_value),
                        'image_path': img_path
                    })

        # Save training data reference
        training_file = os.path.join(ML_MODELS_PATH, f'{camera_name}_training_data.json')
        with open(training_file, 'w') as f:
            json.dump(training_data, f)

        # Load model to ensure it's ready
        try:
            cls._load_trocr_model()
            model_ready = True
        except Exception as e:
            logger_ml.error(f"Failed to load TrOCR model: {e}")
            model_ready = False

        return {
            'success': True,
            'trained_count': len(training_data),
            'model_ready': model_ready,
            'message': f'Prepared {len(training_data)} examples for ML extraction'
        }

    @classmethod
    def get_ml_status(cls) -> dict:
        """Get ML service status."""
        return {
            'available': ML_AVAILABLE,
            'clip_loaded': cls._clip_model is not None,
            'trocr_loaded': cls._trocr_model is not None,
            'cameras_with_embeddings': list(cls._roi_embeddings.keys()),
            'models_path': ML_MODELS_PATH
        }


class HomeAssistantIntegration:
    """Integration with Home Assistant to expose sensor entities."""

    # Supervisor API endpoint
    SUPERVISOR_API = "http://supervisor/core/api"

    @classmethod
    def _get_headers(cls) -> dict:
        """Get authentication headers for Supervisor API."""
        token = os.environ.get('SUPERVISOR_TOKEN', '')
        return {
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json'
        }

    @classmethod
    def _sanitize_name(cls, name: str) -> str:
        """Sanitize camera name for use in entity IDs."""
        # Convert to lowercase, replace spaces and special chars with underscores
        sanitized = re.sub(r'[^a-z0-9]', '_', name.lower())
        # Remove consecutive underscores
        sanitized = re.sub(r'_+', '_', sanitized)
        # Remove leading/trailing underscores
        return sanitized.strip('_')

    @classmethod
    def update_sensor(cls, camera_name: str, value: Optional[float], raw_text: str,
                      confidence: float, unit: str = "", error: str = "",
                      video_description: str = "") -> bool:
        """Update Home Assistant sensor entities for a camera."""
        import urllib.request
        import urllib.error

        token = os.environ.get('SUPERVISOR_TOKEN', '')
        if not token:
            logger.debug("SUPERVISOR_TOKEN not available, skipping HA integration")
            return False

        sanitized_name = cls._sanitize_name(camera_name)
        headers = cls._get_headers()

        try:
            # Update numeric value sensor
            value_entity_id = f"sensor.camera_ocr_{sanitized_name}_value"
            value_state = str(value) if value is not None else "unknown"
            value_data = {
                'state': value_state,
                'attributes': {
                    'friendly_name': f"{camera_name} OCR Value",
                    'unit_of_measurement': unit,
                    'device_class': 'measurement' if unit else None,
                    'confidence': round(confidence, 1) if confidence else 0,
                    'raw_text': raw_text,
                    'camera_name': camera_name,
                    'error': error,
                    'video_description': video_description,
                    'icon': 'mdi:numeric'
                }
            }

            req = urllib.request.Request(
                f"{cls.SUPERVISOR_API}/states/{value_entity_id}",
                data=json.dumps(value_data).encode('utf-8'),
                headers=headers,
                method='POST'
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                response.read()

            # Update text sensor (raw OCR text)
            text_entity_id = f"sensor.camera_ocr_{sanitized_name}_text"
            text_data = {
                'state': raw_text[:255] if raw_text else "unknown",  # HA state max 255 chars
                'attributes': {
                    'friendly_name': f"{camera_name} OCR Text",
                    'camera_name': camera_name,
                    'full_text': raw_text,
                    'numeric_value': value,
                    'confidence': round(confidence, 1) if confidence else 0,
                    'icon': 'mdi:text-recognition'
                }
            }

            req = urllib.request.Request(
                f"{cls.SUPERVISOR_API}/states/{text_entity_id}",
                data=json.dumps(text_data).encode('utf-8'),
                headers=headers,
                method='POST'
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                response.read()

            # Update confidence sensor
            conf_entity_id = f"sensor.camera_ocr_{sanitized_name}_confidence"
            conf_data = {
                'state': str(round(confidence, 1)) if confidence else "0",
                'attributes': {
                    'friendly_name': f"{camera_name} OCR Confidence",
                    'unit_of_measurement': '%',
                    'camera_name': camera_name,
                    'icon': 'mdi:percent'
                }
            }

            req = urllib.request.Request(
                f"{cls.SUPERVISOR_API}/states/{conf_entity_id}",
                data=json.dumps(conf_data).encode('utf-8'),
                headers=headers,
                method='POST'
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                response.read()

            logger.debug(f"Updated HA sensors for {camera_name}")
            return True

        except urllib.error.HTTPError as e:
            logger.warning(f"HA API HTTP error for {camera_name}: {e.code} - {e.reason}")
            return False
        except urllib.error.URLError as e:
            logger.warning(f"HA API connection error: {e.reason}")
            return False
        except Exception as e:
            logger.error(f"HA integration error: {e}")
            return False

    @classmethod
    def remove_sensor(cls, camera_name: str) -> bool:
        """Remove Home Assistant sensor entities for a camera."""
        import urllib.request
        import urllib.error

        token = os.environ.get('SUPERVISOR_TOKEN', '')
        if not token:
            return False

        sanitized_name = cls._sanitize_name(camera_name)
        headers = cls._get_headers()

        entity_ids = [
            f"sensor.camera_ocr_{sanitized_name}_value",
            f"sensor.camera_ocr_{sanitized_name}_text",
            f"sensor.camera_ocr_{sanitized_name}_confidence"
        ]

        for entity_id in entity_ids:
            try:
                # Set state to unavailable to indicate removal
                data = {'state': 'unavailable', 'attributes': {'friendly_name': 'Removed'}}
                req = urllib.request.Request(
                    f"{cls.SUPERVISOR_API}/states/{entity_id}",
                    data=json.dumps(data).encode('utf-8'),
                    headers=headers,
                    method='POST'
                )
                with urllib.request.urlopen(req, timeout=5) as response:
                    response.read()
            except Exception as e:
                logger.debug(f"Could not remove entity {entity_id}: {e}")

        return True


def recognize_7segment_digits(image: np.ndarray) -> tuple:
    """Recognize digits from a 7-segment display using OpenCV contour detection.

    Detects digit bounding boxes via contour analysis, checks pixel density in
    7 segment zones of each digit, and maps active segment patterns to digits 0-9.
    Includes decimal point detection and fuzzy matching for noisy images.

    Args:
        image: Preprocessed binary image (white digits on black background preferred)

    Returns:
        Tuple of (value_string_or_None, raw_text, confidence_0_to_100)
    """
    # Ensure binary image
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find external contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = binary.shape[:2]
    if img_h == 0 or img_w == 0:
        return None, '', 0

    # Filter contours to digit-sized bounding boxes
    min_digit_h = img_h * 0.25
    max_digit_h = img_h * 0.95
    min_digit_w = img_w * 0.02
    max_digit_w = img_w * 0.40

    digit_boxes = []
    dot_boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w == 0 or h == 0:
            continue
        aspect = w / h

        # Check if this is a digit-sized contour
        if min_digit_h <= h <= max_digit_h and min_digit_w <= w <= max_digit_w and 0.15 <= aspect <= 0.85:
            digit_boxes.append((x, y, w, h))
        # Check if this is a decimal point (small, roughly square)
        elif h < min_digit_h and w < img_w * 0.08 and h < img_h * 0.15 and 0.5 <= aspect <= 2.0:
            if w >= img_w * 0.01 and h >= img_h * 0.01:
                dot_boxes.append((x, y, w, h))

    if not digit_boxes:
        return None, '', 0

    # Sort digit boxes left to right
    digit_boxes.sort(key=lambda b: b[0])

    # 7-segment layout:
    #    _      <- segment 0 (top horizontal)
    #   |_|     <- segments 1 (top-left), 2 (top-right), 3 (middle horizontal)
    #   |_|     <- segments 4 (bottom-left), 5 (bottom-right), 6 (bottom horizontal)
    #
    # Each region defined as (y_start_ratio, y_end_ratio, x_start_ratio, x_end_ratio)
    SEGMENT_REGIONS = {
        0: (0.00, 0.15, 0.15, 0.85),  # Top horizontal
        1: (0.05, 0.45, 0.00, 0.25),  # Top-left vertical
        2: (0.05, 0.45, 0.75, 1.00),  # Top-right vertical
        3: (0.40, 0.60, 0.15, 0.85),  # Middle horizontal
        4: (0.55, 0.95, 0.00, 0.25),  # Bottom-left vertical
        5: (0.55, 0.95, 0.75, 1.00),  # Bottom-right vertical
        6: (0.85, 1.00, 0.15, 0.85),  # Bottom horizontal
    }

    # Mapping of active segment tuples to digit characters
    SEGMENT_TO_DIGIT = {
        (0, 1, 2, 4, 5, 6):    '0',
        (2, 5):                  '1',
        (0, 2, 3, 4, 6):        '2',
        (0, 2, 3, 5, 6):        '3',
        (1, 2, 3, 5):           '4',
        (0, 1, 3, 5, 6):        '5',
        (0, 1, 3, 4, 5, 6):     '6',
        (0, 2, 5):              '7',
        (0, 1, 2, 3, 4, 5, 6):  '8',
        (0, 1, 2, 3, 5, 6):     '9',
    }

    DENSITY_THRESHOLD = 0.25  # 25% of region must be white to count as active

    recognized_digits = []
    segment_confidences = []

    for (bx, by, bw, bh) in digit_boxes:
        digit_roi = binary[by:by+bh, bx:bx+bw]
        active_segments = []
        seg_densities = []

        for seg_id in range(7):
            y1r, y2r, x1r, x2r = SEGMENT_REGIONS[seg_id]
            y1 = max(0, int(y1r * bh))
            y2 = min(bh, int(y2r * bh))
            x1 = max(0, int(x1r * bw))
            x2 = min(bw, int(x2r * bw))

            if y2 <= y1 or x2 <= x1:
                seg_densities.append(0)
                continue

            region = digit_roi[y1:y2, x1:x2]
            density = np.mean(region) / 255.0
            seg_densities.append(density)

            if density > DENSITY_THRESHOLD:
                active_segments.append(seg_id)

        active_tuple = tuple(sorted(active_segments))

        # Try exact match first
        digit = SEGMENT_TO_DIGIT.get(active_tuple)

        if digit is not None:
            # Confidence based on separation between on/off segment densities
            on_densities = [seg_densities[s] for s in active_segments]
            off_segments = [s for s in range(7) if s not in active_segments]
            off_densities = [seg_densities[s] for s in off_segments]
            avg_on = np.mean(on_densities) if on_densities else 0
            avg_off = np.mean(off_densities) if off_densities else 0
            separation = avg_on - avg_off
            segment_confidences.append(min(max(separation * 100, 30), 100))
            recognized_digits.append(digit)
        else:
            # Fuzzy match: find closest digit by Hamming distance
            best_digit = None
            best_distance = 8
            for known_segs, d in SEGMENT_TO_DIGIT.items():
                distance = len(set(known_segs).symmetric_difference(set(active_segments)))
                if distance < best_distance:
                    best_distance = distance
                    best_digit = d

            if best_digit is not None and best_distance <= 2:
                recognized_digits.append(best_digit)
                segment_confidences.append(max(50 - best_distance * 15, 10))
            else:
                recognized_digits.append('?')
                segment_confidences.append(0)

    raw_digits = ''.join(recognized_digits)

    # Insert decimal points at correct spatial positions
    if dot_boxes and digit_boxes:
        result_chars = list(raw_digits)
        dot_positions = []
        for (dx, dy, dw, dh) in dot_boxes:
            dot_cx = dx + dw // 2
            insert_after = -1
            for i, (bx, by, bw, bh) in enumerate(digit_boxes):
                digit_right = bx + bw
                if bx <= dot_cx <= digit_right + bw * 0.5:
                    insert_after = i
            if 0 <= insert_after < len(result_chars):
                dot_positions.append(insert_after + 1)

        # Insert from right to left to maintain correct indices
        for pos in sorted(set(dot_positions), reverse=True):
            if pos <= len(result_chars):
                result_chars.insert(pos, '.')

        raw_text = ''.join(result_chars)
    else:
        raw_text = raw_digits

    # Extract numeric value from raw text
    clean_text = raw_text.replace('?', '')
    numbers = re.findall(r'\d+\.?\d*', clean_text)
    value = numbers[0] if numbers else None

    avg_confidence = sum(segment_confidences) / len(segment_confidences) if segment_confidences else 0

    return value, raw_text, avg_confidence


class CameraProcessor:
    """Process camera streams and extract values with template matching support."""

    def __init__(self):
        self.cameras: dict[str, CameraConfig] = {}
        self.values: dict[str, ExtractedValue] = {}
        self.history: dict[str, list] = {}  # Store last 20 values per camera
        self.template_matcher = TemplateMatcher(TEMPLATES_PATH)
        self.view_matcher = ViewMatcher(VIEWS_PATH)
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.MAX_HISTORY = 20
        self._load_history()  # Load history from persistent storage

    def _load_history(self):
        """Load history from persistent storage."""
        try:
            if os.path.exists(HISTORY_PATH):
                with open(HISTORY_PATH, 'r') as f:
                    self.history = json.load(f)
                logger.info(f"Loaded history for {len(self.history)} cameras from {HISTORY_PATH}")
        except Exception as e:
            logger.error(f"Error loading history: {e}")
            self.history = {}

    def _save_history(self):
        """Save history to persistent storage."""
        try:
            with open(HISTORY_PATH, 'w') as f:
                json.dump(self.history, f)
        except Exception as e:
            logger.error(f"Error saving history: {e}")

    def load_config(self) -> int:
        """Load configuration - first from persistent storage, then from options.json."""
        try:
            cameras_data = []
            scan_interval = 30

            # First try to load from persistent storage (survives reinstalls)
            if os.path.exists(CAMERAS_PATH):
                logger.info(f"Loading cameras from persistent storage: {CAMERAS_PATH}")
                with open(CAMERAS_PATH, 'r') as f:
                    persistent_config = json.load(f)
                cameras_data = persistent_config.get('cameras', [])
                scan_interval = persistent_config.get('scan_interval', 30)

            # If no persistent config, try options.json and migrate
            elif os.path.exists(OPTIONS_PATH):
                logger.info(f"Loading cameras from options.json (first run)")
                with open(OPTIONS_PATH, 'r') as f:
                    options = json.load(f)
                cameras_data = options.get('cameras', [])
                scan_interval = options.get('scan_interval', 30)

                # Migrate to persistent storage
                if cameras_data:
                    self._save_to_persistent({'cameras': cameras_data, 'scan_interval': scan_interval})

            self.cameras.clear()
            for cam_config in cameras_data:
                camera = CameraConfig(
                    name=cam_config.get('name', 'Camera'),
                    stream_url=cam_config.get('stream_url', ''),
                    username=cam_config.get('username', ''),
                    password=cam_config.get('password', ''),
                    value_name=cam_config.get('value_name', 'Value'),
                    unit=cam_config.get('unit', ''),
                    roi_x=cam_config.get('roi_x', 0),
                    roi_y=cam_config.get('roi_y', 0),
                    roi_width=cam_config.get('roi_width', 0),
                    roi_height=cam_config.get('roi_height', 0),
                    roi_rotation=cam_config.get('roi_rotation', 0),
                    preprocessing=cam_config.get('preprocessing', 'auto'),
                    template_name=cam_config.get('template_name', ''),
                    use_template_matching=cam_config.get('use_template_matching', False),
                    min_value=cam_config.get('min_value'),
                    max_value=cam_config.get('max_value'),
                    ai_provider=cam_config.get('ai_provider', 'none'),
                    ai_api_key=cam_config.get('ai_api_key', ''),
                    ai_api_url=cam_config.get('ai_api_url', ''),
                    ai_model=cam_config.get('ai_model', ''),
                    ai_region=cam_config.get('ai_region', ''),
                    ai_enabled_for_ocr=cam_config.get('ai_enabled_for_ocr', False),
                    ai_enabled_for_description=cam_config.get('ai_enabled_for_description', False),
                    ocr_providers=cam_config.get('ocr_providers', ['tesseract']),
                    provider_configs=cam_config.get('provider_configs', {}),
                    use_ml_roi_locator=cam_config.get('use_ml_roi_locator', False),
                    views=cam_config.get('views', []),
                )
                self.cameras[camera.name] = camera
                # Log OCR config for debugging
                pc_keys = {k: list(v.keys()) if isinstance(v, dict) else type(v).__name__ for k, v in camera.provider_configs.items()}
                logger.info(f"Loaded camera: {camera.name}, ocr_providers={camera.ocr_providers}, provider_configs_keys={pc_keys}")

            return scan_interval

        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return 30

    def _save_to_persistent(self, config: dict):
        """Save to persistent storage in /config directory."""
        try:
            with open(CAMERAS_PATH, 'w') as f:
                json.dump(config, f, indent=2)
            logger.info(f"Configuration saved to persistent storage: {CAMERAS_PATH}")
        except Exception as e:
            logger.error(f"Error saving to persistent storage: {e}")

    def save_config(self, cameras_list: list = None, settings: dict = None):
        """Save configuration to persistent storage."""
        try:
            # Load existing persistent config
            if os.path.exists(CAMERAS_PATH):
                with open(CAMERAS_PATH, 'r') as f:
                    config = json.load(f)
            else:
                config = {'cameras': [], 'scan_interval': 30, 'log_level': 'info'}

            # Update cameras if provided
            if cameras_list is not None:
                config['cameras'] = cameras_list
                # Log OCR config for each camera being saved
                for cam in cameras_list:
                    cam_name = cam.get('name', 'unknown')
                    ocr_providers = cam.get('ocr_providers', [])
                    provider_configs = cam.get('provider_configs', {})
                    pc_summary = {k: list(v.keys()) if isinstance(v, dict) else type(v).__name__ for k, v in provider_configs.items()}
                    logger.debug(f"Saving camera '{cam_name}': ocr_providers={ocr_providers}, provider_configs_keys={pc_summary}")

            # Update settings if provided
            if settings:
                config.update(settings)

            # Save to persistent storage (survives reinstalls)
            self._save_to_persistent(config)

            # Also update options.json for HA add-on config interface
            try:
                if os.path.exists(OPTIONS_PATH):
                    with open(OPTIONS_PATH, 'r') as f:
                        options = json.load(f)
                    options['cameras'] = config.get('cameras', [])
                    options['scan_interval'] = config.get('scan_interval', 30)
                    with open(OPTIONS_PATH, 'w') as f:
                        json.dump(options, f, indent=2)
            except Exception as e:
                logger.warning(f"Could not update options.json: {e}")

            # Reload config
            self.load_config()

            logger.info("Configuration saved successfully")
            return True
        except Exception as e:
            logger.error(f"Error saving config: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def get_authenticated_url(self, camera: CameraConfig) -> str:
        """Build authenticated stream URL."""
        url = camera.stream_url

        if not camera.username or not camera.password:
            return url

        if "@" in url:
            return url

        if "://" in url:
            protocol, rest = url.split("://", 1)
            return f"{protocol}://{camera.username}:{camera.password}@{rest}"

        return url

    def _is_static_image_url(self, url: str) -> bool:
        """Check if URL points to a static image file."""
        parsed = urlparse(url.lower())
        path = parsed.path
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp')
        return path.endswith(image_extensions)

    def _capture_http_image(self, url: str, username: str = "", password: str = "") -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Capture an image from HTTP URL using requests (for static images and some MJPEG streams)."""
        try:
            auth = None
            if username and password:
                auth = (username, password)

            # Remove embedded credentials from URL if using auth parameter
            clean_url = url
            if auth and '@' in url:
                # URL has embedded credentials, extract clean URL
                parsed = urlparse(url)
                clean_url = f"{parsed.scheme}://{parsed.hostname}"
                if parsed.port:
                    clean_url += f":{parsed.port}"
                clean_url += parsed.path
                if parsed.query:
                    clean_url += f"?{parsed.query}"

            logger.info(f"Fetching HTTP image: {clean_url[:50]}...")

            response = requests.get(
                url,
                auth=auth,
                timeout=15,
                stream=True,
                headers={'Accept': 'image/*,*/*'}
            )
            response.raise_for_status()

            # Read image data
            image_data = response.content
            if not image_data:
                return None, "Empty response from server"

            # Decode image
            nparr = np.frombuffer(image_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                return None, "Failed to decode image data"

            logger.info(f"Successfully captured HTTP image: {frame.shape}")
            return frame, None

        except requests.exceptions.Timeout:
            return None, "Connection timeout - server did not respond"
        except requests.exceptions.ConnectionError as e:
            return None, f"Connection failed: {str(e)}"
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response else 'unknown'
            if status == 401:
                return None, "Authentication failed - check username/password"
            elif status == 403:
                return None, "Access forbidden - check credentials and permissions"
            elif status == 404:
                return None, "URL not found - check the camera URL path"
            return None, f"HTTP error {status}: {str(e)}"
        except Exception as e:
            logger.exception(f"Error fetching HTTP image: {e}")
            return None, str(e)

    def _open_video_capture(self, url: str) -> cv2.VideoCapture:
        """Open video capture with proper backend and options for RTSP."""
        # Set FFmpeg options for RTSP streams
        if url.lower().startswith('rtsp://'):
            # Use FFmpeg backend with TCP transport (more reliable than UDP)
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|analyzeduration;5000000|probesize;5000000'
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        elif url.lower().startswith('http://') or url.lower().startswith('https://'):
            # Use FFmpeg backend for HTTP streams (MJPEG, etc.)
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'analyzeduration;5000000|probesize;5000000'
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(url)

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Set timeout (in milliseconds)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)

        return cap

    def capture_frame(self, camera: CameraConfig) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Capture a frame from camera."""
        try:
            url = self.get_authenticated_url(camera)
            logger.info(f"Capturing frame from: {url[:50]}...")

            # For HTTP URLs, try HTTP image capture first (works for static images and some MJPEG)
            if url.lower().startswith('http://') or url.lower().startswith('https://'):
                # Try HTTP capture first (handles static images and auth better)
                frame, error = self._capture_http_image(url, camera.username, camera.password)
                if frame is not None:
                    return frame, None
                # If HTTP capture failed and URL looks like a static image, don't try VideoCapture
                if self._is_static_image_url(url):
                    return None, error or "Failed to fetch image from URL"
                # For stream URLs, fall through to VideoCapture
                logger.info(f"HTTP capture failed, trying VideoCapture: {error}")

            cap = self._open_video_capture(url)

            if not cap.isOpened():
                logger.error(f"Failed to open stream: {url[:50]}...")
                return None, "Failed to open stream. Check URL, credentials and network connectivity."

            # Read a few frames to get latest
            frame = None
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None:
                    break

            cap.release()

            if not ret or frame is None:
                logger.error(f"Failed to read frame from: {url[:50]}...")
                return None, "Stream opened but failed to read frame"

            logger.info(f"Successfully captured frame: {frame.shape}")
            return frame, None

        except Exception as e:
            logger.exception(f"Error capturing frame: {e}")
            return None, str(e)

    def capture_frame_from_url(self, url: str, username: str = "", password: str = "") -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Capture a frame from any URL."""
        try:
            full_url = url
            if username and password and "@" not in url and "://" in url:
                protocol, rest = url.split("://", 1)
                full_url = f"{protocol}://{username}:{password}@{rest}"

            logger.info(f"Capturing frame from URL: {full_url[:50]}...")

            # For HTTP URLs, try HTTP image capture first (works for static images and some MJPEG)
            if full_url.lower().startswith('http://') or full_url.lower().startswith('https://'):
                # Try HTTP capture first (handles static images and auth better)
                frame, error = self._capture_http_image(full_url, username, password)
                if frame is not None:
                    return frame, None
                # If HTTP capture failed and URL looks like a static image, don't try VideoCapture
                if self._is_static_image_url(full_url):
                    return None, error or "Failed to fetch image from URL"
                # For stream URLs, fall through to VideoCapture
                logger.info(f"HTTP capture failed, trying VideoCapture: {error}")

            cap = self._open_video_capture(full_url)

            if not cap.isOpened():
                logger.error(f"Failed to open stream: {full_url[:50]}...")
                return None, "Failed to open stream. Check URL, credentials and network connectivity."

            frame = None
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None:
                    break

            cap.release()

            if not ret or frame is None:
                logger.error(f"Failed to read frame from: {full_url[:50]}...")
                return None, "Stream opened but failed to read frame"

            logger.info(f"Successfully captured frame: {frame.shape}")
            return frame, None

        except Exception as e:
            logger.exception(f"Error capturing frame: {e}")
            return None, str(e)

    def _rotate_image(self, image: np.ndarray, angle: int) -> np.ndarray:
        """Rotate image by specified angle.

        Args:
            image: Input image (BGR or grayscale)
            angle: Rotation angle in degrees (positive = counter-clockwise)

        Returns:
            Rotated image
        """
        if angle == 0:
            return image

        # Handle common angles efficiently with cv2.rotate
        if angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif angle == -90 or angle == 270:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180 or angle == -180:
            return cv2.rotate(image, cv2.ROTATE_180)
        else:
            # Arbitrary angle rotation
            h, w = image.shape[:2]
            center = (w // 2, h // 2)

            # Get rotation matrix
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

            # Calculate new bounding box size
            cos = abs(rotation_matrix[0, 0])
            sin = abs(rotation_matrix[0, 1])
            new_w = int(h * sin + w * cos)
            new_h = int(h * cos + w * sin)

            # Adjust rotation matrix for new center
            rotation_matrix[0, 2] += (new_w - w) / 2
            rotation_matrix[1, 2] += (new_h - h) / 2

            # Perform rotation
            rotated = cv2.warpAffine(image, rotation_matrix, (new_w, new_h),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=(255, 255, 255) if len(image.shape) == 3 else 255)
            return rotated

    def preprocess_image(self, image: np.ndarray, method: str) -> np.ndarray:
        """Preprocess image for OCR, optimized for 7-segment digital displays."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Add padding to prevent digit cutoff at edges
        pad = 15
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

        # Scale up small images significantly for better OCR
        h, w = gray.shape[:2]
        if h < 60 or w < 60:
            scale = max(250 / h, 250 / w, 5)
        elif h < 120 or w < 120:
            scale = max(200 / h, 200 / w, 4)
        else:
            scale = 3
        # INTER_LANCZOS4 produces sharper edges than INTER_CUBIC, better for 7-segment digits
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

        # Enhance contrast for digital displays
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

        if method == "none":
            return gray
        elif method == "threshold":
            _, processed = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # Morphological cleanup: close gaps in 7-segment digits then dilate to thicken
            kernel_close = np.ones((3, 3), np.uint8)
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel_close)
            kernel_dilate = np.ones((2, 2), np.uint8)
            processed = cv2.dilate(processed, kernel_dilate, iterations=1)
            return processed
        elif method == "adaptive":
            processed = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 15, 3)
            kernel_close = np.ones((3, 3), np.uint8)
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel_close)
            return processed
        elif method == "invert":
            _, processed = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            processed = cv2.bitwise_not(processed)
            kernel_close = np.ones((3, 3), np.uint8)
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel_close)
            kernel_dilate = np.ones((2, 2), np.uint8)
            processed = cv2.dilate(processed, kernel_dilate, iterations=1)
            return processed
        else:  # auto - optimized for 7-segment digital displays
            # Apply CLAHE with higher clip limit for digital displays with bright segments
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
            enhanced = clahe.apply(gray)

            # Denoise while preserving edges (digit segment boundaries)
            denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)

            # Sharpen to enhance digit segment edges
            kernel_sharpen = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(denoised, -1, kernel_sharpen)

            # Otsu's threshold for clean binary image
            blurred = cv2.GaussianBlur(sharpened, (3, 3), 0)
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Morphological close with larger kernel to bridge 7-segment gaps
            kernel_close = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

            # Dilate slightly to thicken thin segments for better OCR recognition
            kernel_dilate = np.ones((2, 2), np.uint8)
            binary = cv2.dilate(binary, kernel_dilate, iterations=1)

            # Determine if we need to invert: for digital displays, digits are
            # typically bright on dark background. Check the border region vs center.
            border = np.concatenate([binary[0,:], binary[-1,:], binary[:,0], binary[:,-1]])
            center_h, center_w = binary.shape[0]//2, binary.shape[1]//2
            quarter_h, quarter_w = binary.shape[0]//4, binary.shape[1]//4
            center_region = binary[center_h-quarter_h:center_h+quarter_h, center_w-quarter_w:center_w+quarter_w]
            border_mean = np.mean(border)
            center_mean = np.mean(center_region) if center_region.size > 0 else np.mean(binary)

            # If border is brighter than center, digits are dark on light = already correct
            # If center is brighter than border, digits are bright on dark = need invert
            if border_mean > center_mean + 30:
                return binary
            elif center_mean > border_mean + 30:
                return cv2.bitwise_not(binary)
            # Fallback: use overall mean
            elif np.mean(sharpened) < 127:
                return cv2.bitwise_not(binary)
            return binary

    def try_multiple_preprocessing(self, image: np.ndarray) -> list:
        """Try multiple preprocessing methods and return all results."""
        methods = ['auto', 'threshold', 'adaptive', 'invert']
        results = []
        for method in methods:
            try:
                processed = self.preprocess_image(image, method)
                results.append((method, processed))
            except:
                pass
        return results

    def _ocr_single(self, processed: np.ndarray, psm: int = 7) -> tuple:
        """Run OCR on a single preprocessed image."""
        config = f"--oem 3 --psm {psm} --dpi 300 -c tessedit_char_whitelist=0123456789.-"
        raw_text = pytesseract.image_to_string(processed, config=config).strip()

        # Get confidence
        data = pytesseract.image_to_data(processed, config=config, output_type=pytesseract.Output.DICT)
        confidences = [int(c) for c in data["conf"] if str(c).isdigit() and int(c) > 0]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0

        # Parse value - always return positive values (remove minus signs)
        value = None
        for pattern in [r"-?\d+\.\d+", r"-?\d+,\d+", r"-?\d+"]:
            match = re.search(pattern, raw_text)
            if match:
                try:
                    value = abs(float(match.group().replace(",", ".")))
                    break
                except ValueError:
                    continue

        return value, raw_text, avg_confidence

    def _run_provider(self, provider: str, roi_frame: np.ndarray, camera: CameraConfig,
                      provider_config: dict = None) -> ProviderResult:
        """Run extraction with a single provider.

        Args:
            provider: Provider name (tesseract, ml, google-vision, azure-ocr, aws-textract, openai, anthropic, google, ollama, custom)
            roi_frame: ROI image to extract from
            camera: Camera configuration
            provider_config: Provider-specific configuration (API keys, etc.)

        Returns:
            ProviderResult with extraction results
        """
        try:
            if provider == 'tesseract':
                # Run Tesseract OCR with multiple preprocessing methods + inversions
                best_result = (None, "", 0)
                methods = ['auto', 'threshold', 'adaptive', 'invert'] if camera.preprocessing == 'auto' else [camera.preprocessing]
                psm_modes = [7, 8, 6, 13]

                for method in methods:
                    processed = self.preprocess_image(roi_frame, method)
                    # Try both normal and inverted for each method (7-segment displays
                    # can be bright-on-dark or dark-on-light depending on preprocessing)
                    variants = [processed, cv2.bitwise_not(processed)]
                    for variant in variants:
                        for psm in psm_modes:
                            try:
                                value, raw_text, confidence = self._ocr_single(variant, psm)
                                if value is not None and confidence > best_result[2]:
                                    best_result = (value, raw_text, confidence)
                                if confidence > 90 and value is not None:
                                    break
                            except:
                                continue
                        if best_result[2] > 90:
                            break
                    if best_result[2] > 90:
                        break

                return ProviderResult(
                    provider='tesseract',
                    value=str(best_result[0]) if best_result[0] is not None else None,
                    raw_text=best_result[1],
                    confidence=best_result[2]
                )

            elif provider == 'ml':
                # ML-based OCR using TrOCR
                if not ML_AVAILABLE:
                    return ProviderResult(provider='ml', value=None, raw_text='',
                                         confidence=0, error='ML dependencies not available')

                try:
                    value, confidence = MLService.extract_text_trocr(roi_frame)
                    return ProviderResult(
                        provider='ml',
                        value=value,
                        raw_text=value,
                        confidence=confidence
                    )
                except Exception as e:
                    return ProviderResult(provider='ml', value=None, raw_text='',
                                         confidence=0, error=str(e))

            elif provider == 'easyocr':
                # EasyOCR - try multiple preprocessing methods for best results
                global easyocr_reader
                if not EASYOCR_AVAILABLE:
                    return ProviderResult(provider='easyocr', value=None, raw_text='',
                                         confidence=0, error='EasyOCR not available. Install easyocr package.')

                try:
                    # Initialize reader on first use (lazy loading)
                    if easyocr_reader is None:
                        logger.info("Initializing EasyOCR reader...")
                        easyocr_reader = easyocr.Reader(['en'], gpu=False)
                        logger.info("EasyOCR reader initialized")

                    best_value, best_raw, best_conf = None, '', 0
                    methods = ['auto', 'threshold', 'invert'] if (camera.preprocessing or 'auto') == 'auto' else [camera.preprocessing]

                    for method in methods:
                        processed = self.preprocess_image(roi_frame, method)
                        # Try both normal and inverted
                        for variant in [processed, cv2.bitwise_not(processed)]:
                            try:
                                results = easyocr_reader.readtext(
                                    variant,
                                    allowlist='0123456789.-',
                                    text_threshold=0.3,
                                    low_text=0.3
                                )
                                if results:
                                    raw_texts = [r[1] for r in results]
                                    confidences = [r[2] for r in results]
                                    raw_text = ' '.join(raw_texts)
                                    avg_confidence = sum(confidences) / len(confidences) * 100

                                    numbers = re.findall(r'[-+]?\d*\.?\d+', raw_text)
                                    value = str(abs(float(numbers[0]))) if numbers else None

                                    if value is not None and avg_confidence > best_conf:
                                        best_value, best_raw, best_conf = value, raw_text, avg_confidence
                                    if best_conf > 90:
                                        break
                            except:
                                continue
                        if best_conf > 90:
                            break

                    if best_value is not None:
                        return ProviderResult(
                            provider='easyocr',
                            value=best_value,
                            raw_text=best_raw,
                            confidence=best_conf
                        )
                    return ProviderResult(provider='easyocr', value=None, raw_text='',
                                         confidence=0, error='No text detected')

                except Exception as e:
                    logger.error(f"EasyOCR error: {e}")
                    return ProviderResult(provider='easyocr', value=None, raw_text='',
                                         confidence=0, error=str(e))

            elif provider == 'paddleocr':
                # PaddleOCR - try multiple preprocessing methods for best results
                global paddleocr_engine
                if not PADDLEOCR_AVAILABLE:
                    return ProviderResult(provider='paddleocr', value=None, raw_text='',
                                         confidence=0, error='PaddleOCR not available. Install paddleocr package.')

                try:
                    # Initialize PaddleOCR on first use (lazy loading)
                    if paddleocr_engine is None:
                        logger.info("Initializing PaddleOCR engine...")
                        paddleocr_engine = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=False, show_log=False)
                        logger.info("PaddleOCR engine initialized")

                    best_value, best_raw, best_conf = None, '', 0
                    methods = ['auto', 'threshold', 'invert'] if (camera.preprocessing or 'auto') == 'auto' else [camera.preprocessing]

                    for method in methods:
                        processed = self.preprocess_image(roi_frame, method)
                        # Try both normal and inverted
                        for variant in [processed, cv2.bitwise_not(processed)]:
                            try:
                                results = paddleocr_engine.ocr(variant, cls=True)
                                if results and results[0]:
                                    raw_texts = []
                                    confidences = []
                                    for line in results[0]:
                                        if line and len(line) >= 2:
                                            text_info = line[1]
                                            if isinstance(text_info, tuple) and len(text_info) >= 2:
                                                text = text_info[0]
                                                numeric_text = re.sub(r'[^0-9.\-]', '', text)
                                                if numeric_text:
                                                    raw_texts.append(numeric_text)
                                                    confidences.append(text_info[1])

                                    if raw_texts:
                                        raw_text = ' '.join(raw_texts)
                                        avg_confidence = sum(confidences) / len(confidences) * 100
                                        numbers = re.findall(r'[-+]?\d*\.?\d+', raw_text)
                                        value = str(abs(float(numbers[0]))) if numbers else None

                                        if value is not None and avg_confidence > best_conf:
                                            best_value, best_raw, best_conf = value, raw_text, avg_confidence
                                        if best_conf > 90:
                                            break
                            except:
                                continue
                        if best_conf > 90:
                            break

                    if best_value is not None:
                        return ProviderResult(
                            provider='paddleocr',
                            value=best_value,
                            raw_text=best_raw,
                            confidence=best_conf
                        )
                    return ProviderResult(provider='paddleocr', value=None, raw_text='',
                                         confidence=0, error='No text detected')

                except Exception as e:
                    logger.error(f"PaddleOCR error: {e}")
                    return ProviderResult(provider='paddleocr', value=None, raw_text='',
                                         confidence=0, error=str(e))

            elif provider == 'opencv-segments':
                # OpenCV 7-segment display recognition - no external dependencies
                try:
                    best_value, best_raw, best_conf = None, '', 0
                    methods = ['auto', 'threshold', 'invert'] if (camera.preprocessing or 'auto') == 'auto' else [camera.preprocessing]

                    for method in methods:
                        processed = self.preprocess_image(roi_frame, method)
                        # Try both normal and inverted
                        for variant in [processed, cv2.bitwise_not(processed)]:
                            try:
                                value, raw_text, confidence = recognize_7segment_digits(variant)
                                if value is not None and confidence > best_conf:
                                    best_value, best_raw, best_conf = value, raw_text, confidence
                                if best_conf > 80:
                                    break
                            except:
                                continue
                        if best_conf > 80:
                            break

                    if best_value is not None:
                        return ProviderResult(
                            provider='opencv-segments',
                            value=best_value,
                            raw_text=best_raw,
                            confidence=best_conf
                        )
                    return ProviderResult(provider='opencv-segments', value=None, raw_text='',
                                         confidence=0, error='No digits detected')

                except Exception as e:
                    logger.error(f"OpenCV segments error: {e}")
                    return ProviderResult(provider='opencv-segments', value=None, raw_text='',
                                         confidence=0, error=str(e))

            elif provider in ['google-vision', 'azure-ocr', 'aws-textract', 'mistral-ocr', 'gemini-flash']:
                # Cloud OCR providers
                _, buffer = cv2.imencode('.jpg', roi_frame)
                image_base64 = base64.b64encode(buffer).decode('utf-8')

                config = provider_config or {}
                api_key = config.get('api_key', camera.ai_api_key)

                if provider == 'google-vision':
                    result = AIService._call_google_vision_ocr(image_base64, api_key)
                elif provider == 'azure-ocr':
                    endpoint = config.get('endpoint', camera.ai_api_url)
                    result = AIService._call_azure_ocr(image_base64, api_key, endpoint)
                elif provider == 'aws-textract':
                    region = config.get('region', camera.ai_region)
                    result = AIService._call_aws_textract(image_base64, api_key, config.get('secret_key', ''), region)
                elif provider == 'mistral-ocr':
                    result = AIService._call_mistral_ocr(image_base64, api_key)
                elif provider == 'gemini-flash':
                    model = config.get('model', '')
                    result = AIService._call_gemini_flash(image_base64, api_key, model or None)

                if result and result != 'none':
                    # Extract numeric value - always positive
                    numbers = re.findall(r'[-+]?\d*\.?\d+', result)
                    value = str(abs(float(numbers[0]))) if numbers else None
                    return ProviderResult(provider=provider, value=value, raw_text=result, confidence=85.0)
                else:
                    return ProviderResult(provider=provider, value=None, raw_text='', confidence=0, error='No text extracted')

            elif provider in ['openai', 'anthropic', 'google', 'ollama', 'custom', 'huggingface', 'openrouter']:
                # AI vision providers
                _, buffer = cv2.imencode('.jpg', roi_frame)
                image_base64 = base64.b64encode(buffer).decode('utf-8')

                config = provider_config or {}
                api_key = config.get('api_key', camera.ai_api_key)
                api_url = config.get('api_url', camera.ai_api_url)
                model = config.get('model', camera.ai_model)

                if provider == 'huggingface':
                    result = AIService._call_huggingface(image_base64, 'ocr', api_key, api_url, model)
                elif provider == 'openrouter':
                    result = AIService._call_openrouter(image_base64, 'ocr', api_key, model)
                else:
                    result = AIService.enhance_ocr(image_base64, "extract numeric value only, respond with just the number", camera)

                if result and result != 'none':
                    # Extract numeric value - always positive
                    numbers = re.findall(r'[-+]?\d*\.?\d+', result)
                    value = str(abs(float(numbers[0]))) if numbers else None
                    return ProviderResult(provider=provider, value=value, raw_text=result, confidence=90.0)
                else:
                    return ProviderResult(provider=provider, value=None, raw_text='', confidence=0, error='No value extracted')

            else:
                return ProviderResult(provider=provider, value=None, raw_text='',
                                     confidence=0, error=f'Unknown provider: {provider}')

        except Exception as e:
            logger.error(f"Provider {provider} error: {e}")
            return ProviderResult(provider=provider, value=None, raw_text='', confidence=0, error=str(e))

    def _is_value_in_range(self, value_str, min_val, max_val):
        """Check if a value string falls within the expected range."""
        if value_str is None:
            return False
        try:
            v = abs(float(value_str))
            if min_val is not None and v < min_val:
                return False
            if max_val is not None and v > max_val:
                return False
            return True
        except (ValueError, TypeError):
            return False

    def _select_best_result(self, results: list, camera=None) -> tuple:
        """Select the best result from multiple provider results.

        Prefers results within the camera's expected value range (min_value/max_value).
        Falls back to highest confidence if no in-range results exist.

        Args:
            results: List of ProviderResult objects
            camera: Optional CameraConfig with min_value/max_value for range filtering

        Returns:
            Tuple of (best_result, selected_provider)
        """
        min_val = getattr(camera, 'min_value', None) if camera else None
        max_val = getattr(camera, 'max_value', None) if camera else None
        has_range = min_val is not None or max_val is not None

        best_in_range = None
        best_in_range_conf = 0
        best_any = None
        best_any_conf = 0

        for result in results:
            if result.value is not None:
                if result.confidence > best_any_conf:
                    best_any = result
                    best_any_conf = result.confidence
                if has_range and self._is_value_in_range(result.value, min_val, max_val):
                    if result.confidence > best_in_range_conf:
                        best_in_range = result
                        best_in_range_conf = result.confidence

        # Prefer in-range result, fall back to any result
        if best_in_range is not None:
            if best_any and best_any != best_in_range:
                logger.debug(f"Range filter: chose {best_in_range.value} "
                    f"({best_in_range.provider}, {best_in_range.confidence:.0f}%) over "
                    f"{best_any.value} ({best_any.provider}, {best_any.confidence:.0f}%) "
                    f"- in range [{min_val}-{max_val}]")
            return best_in_range, best_in_range.provider

        if best_any is not None:
            return best_any, best_any.provider

        if results:
            # Return first result with any value
            for result in results:
                if result.value is not None:
                    return result, result.provider
            # Return first result even if no value
            return results[0], results[0].provider

        return None, 'none'

    def extract_value(self, camera: CameraConfig, frame: np.ndarray) -> ExtractedValue:
        """Extract numeric value from frame with optional template matching and multi-provider support."""
        try:
            roi_x, roi_y, roi_width, roi_height = camera.roi_x, camera.roi_y, camera.roi_width, camera.roi_height

            # Use ML ROI locator if enabled
            if camera.use_ml_roi_locator and ML_AVAILABLE:
                try:
                    ml_roi = MLService.locate_roi(camera.name, frame)
                    if ml_roi:
                        roi_x = ml_roi['x']
                        roi_y = ml_roi['y']
                        roi_width = ml_roi['width']
                        roi_height = ml_roi['height']
                        logger.debug(f"ML ROI located at ({roi_x}, {roi_y}) with similarity {ml_roi.get('similarity', 0):.2f}")
                except Exception as e:
                    logger.warning(f"ML ROI locator failed: {e}")

            # Use template matching if enabled (fallback after ML)
            elif camera.use_template_matching and camera.template_name:
                match = self.template_matcher.find_template(frame, camera.template_name)
                if match and match['confidence'] > 0.6:
                    roi_x = match['x']
                    roi_y = match['y']
                    roi_width = match['width']
                    roi_height = match['height']
                    logger.debug(f"Template matched at ({roi_x}, {roi_y}) with confidence {match['confidence']:.2f}")

            # Apply ROI if specified
            if roi_width > 0 and roi_height > 0:
                img_h, img_w = frame.shape[:2]
                x = max(0, min(roi_x, img_w - 1))
                y = max(0, min(roi_y, img_h - 1))
                w = min(roi_width, img_w - x)
                h = min(roi_height, img_h - y)
                roi_frame = frame[y:y+h, x:x+w]
            else:
                roi_frame = frame
                roi_x, roi_y = 0, 0
                roi_height, roi_width = frame.shape[:2]

            # Apply ROI rotation if specified
            roi_rotation = getattr(camera, 'roi_rotation', 0)
            if roi_rotation != 0:
                roi_frame = self._rotate_image(roi_frame, roi_rotation)
                logger.debug(f"Applied ROI rotation: {roi_rotation} degrees")

            # Determine which providers to use (in order)
            providers = camera.ocr_providers if camera.ocr_providers else ['tesseract']

            # If legacy ai_provider is set and enabled, add it if not in list
            if camera.ai_enabled_for_ocr and camera.ai_provider != 'none':
                if camera.ai_provider not in providers:
                    providers.append(camera.ai_provider)

            logger.debug(f"Running OCR with providers: {providers}")

            # Run all providers and collect results
            provider_results = []
            for provider in providers:
                provider_config = camera.provider_configs.get(provider, {})
                result = self._run_provider(provider, roi_frame, camera, provider_config)
                provider_results.append(result)
                logger.debug(f"Provider {provider}: value={result.value}, confidence={result.confidence}")

            # Select best result (range-aware if camera has min/max configured)
            best_result, selected_provider = self._select_best_result(provider_results, camera)

            if best_result:
                # Convert value to float - always positive
                final_value = None
                if best_result.value is not None:
                    try:
                        final_value = abs(float(best_result.value))
                    except (ValueError, TypeError):
                        final_value = None

                return ExtractedValue(
                    camera_name=camera.name,
                    value=round(final_value, 2) if final_value is not None else None,
                    raw_text=best_result.raw_text,
                    confidence=best_result.confidence,
                    timestamp=time.time(),
                    roi_x=roi_x,
                    roi_y=roi_y,
                    roi_width=roi_width,
                    roi_height=roi_height,
                    roi_rotation=getattr(camera, 'roi_rotation', 0),
                    provider_results=[asdict(r) for r in provider_results],
                    selected_provider=selected_provider
                )
            else:
                return ExtractedValue(
                    camera_name=camera.name,
                    value=None,
                    raw_text="",
                    confidence=0,
                    timestamp=time.time(),
                    roi_x=roi_x,
                    roi_y=roi_y,
                    roi_width=roi_width,
                    roi_height=roi_height,
                    roi_rotation=getattr(camera, 'roi_rotation', 0),
                    provider_results=[asdict(r) for r in provider_results],
                    error="No valid result from any provider"
                )

        except Exception as e:
            return ExtractedValue(
                camera_name=camera.name,
                value=None,
                raw_text="",
                confidence=0,
                timestamp=time.time(),
                error=str(e),
            )

    def extract_from_frame(self, frame: np.ndarray, roi: dict, preprocessing: str = "auto",
                           template_name: str = None, camera: CameraConfig = None) -> dict:
        """Extract value from a frame with given ROI or template, using camera's OCR providers."""
        try:
            roi_x, roi_y, roi_width, roi_height = roi.get('x', 0), roi.get('y', 0), roi.get('width', 0), roi.get('height', 0)
            roi_rotation = roi.get('rotation', 0) or (getattr(camera, 'roi_rotation', 0) if camera else 0)
            matched_roi = None

            # Use template matching if specified
            if template_name:
                match = self.template_matcher.find_template(frame, template_name)
                if match and match['confidence'] > 0.6:
                    roi_x = match['x']
                    roi_y = match['y']
                    roi_width = match['width']
                    roi_height = match['height']
                    matched_roi = match

            # Apply ROI
            if roi_width > 0 and roi_height > 0:
                img_h, img_w = frame.shape[:2]
                x = max(0, min(roi_x, img_w - 1))
                y = max(0, min(roi_y, img_h - 1))
                w = min(roi_width, img_w - x)
                h = min(roi_height, img_h - y)
                roi_frame = frame[y:y+h, x:x+w]
            else:
                roi_frame = frame

            # Apply ROI rotation if specified
            if roi_rotation != 0:
                roi_frame = self._rotate_image(roi_frame, roi_rotation)

            # Determine which providers to use
            if camera and camera.ocr_providers:
                providers = camera.ocr_providers
            else:
                providers = ['tesseract']  # Default to tesseract

            # If camera has legacy AI provider enabled, add it
            if camera and camera.ai_enabled_for_ocr and camera.ai_provider != 'none':
                if camera.ai_provider not in providers:
                    providers.append(camera.ai_provider)

            logger.debug(f"Test extraction using providers: {providers}")

            # Run all providers and collect results
            provider_results = []
            for provider in providers:
                provider_config = camera.provider_configs.get(provider, {}) if camera else {}
                result = self._run_provider(provider, roi_frame, camera or CameraConfig(name='_test_', stream_url='', preprocessing=preprocessing), provider_config)
                provider_results.append(result)

            # Select best result (range-aware if camera has min/max configured)
            best_result, selected_provider = self._select_best_result(provider_results, camera)

            # Encode processed image for preview (use grayscale preprocessed version)
            processed = self.preprocess_image(roi_frame, preprocessing)
            _, buffer = cv2.imencode('.png', processed)
            processed_b64 = base64.b64encode(buffer).decode('utf-8')

            if best_result and best_result.value is not None:
                try:
                    value = abs(float(best_result.value))  # Always positive
                except (ValueError, TypeError):
                    value = None
            else:
                value = None

            return {
                'success': True,
                'value': round(value, 2) if value is not None else None,
                'raw_text': best_result.raw_text if best_result else '',
                'confidence': best_result.confidence if best_result else 0,
                'processed_image': processed_b64,
                'roi': {
                    'x': roi_x,
                    'y': roi_y,
                    'width': roi_width,
                    'height': roi_height,
                    'rotation': roi_rotation
                },
                'matched_roi': matched_roi,
                'selected_provider': selected_provider,
                'provider_results': [asdict(r) for r in provider_results]
            }

        except Exception as e:
            logger.error(f"Extract from frame error: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def draw_roi_on_frame(self, frame: np.ndarray, roi: dict, value: any = None,
                          unit: str = "", confidence: float = 0) -> np.ndarray:
        """Draw ROI rectangle and value on frame."""
        result = frame.copy()

        x, y, w, h = roi.get('x', 0), roi.get('y', 0), roi.get('width', 0), roi.get('height', 0)

        if w > 0 and h > 0:
            # Draw rectangle
            color = (0, 255, 0) if confidence > 50 else (0, 165, 255) if confidence > 30 else (0, 0, 255)
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)

            # Draw value label
            if value is not None:
                label = f"{value}{unit}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8
                thickness = 2

                # Get text size
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

                # Draw background
                label_y = y - 10 if y > 30 else y + h + 25
                cv2.rectangle(result, (x, label_y - text_h - 5), (x + text_w + 10, label_y + 5), color, -1)

                # Draw text
                cv2.putText(result, label, (x + 5, label_y), font, font_scale, (255, 255, 255), thickness)

                # Draw confidence
                conf_label = f"{confidence:.0f}%"
                cv2.putText(result, conf_label, (x + w + 5, y + 15), font, 0.5, color, 1)

        return result

    def _add_to_history(self, camera_name: str, result: ExtractedValue, frame: np.ndarray,
                         roi_x: int = 0, roi_y: int = 0, roi_w: int = 0, roi_h: int = 0,
                         view_id: str = None, view_name: str = None):
        """Add an extraction result to history with optional view info."""
        if camera_name not in self.history:
            self.history[camera_name] = []

        history_id = f"{int(result.timestamp * 1000)}"
        roi_image_id = None
        try:
            if roi_w > 0 and roi_h > 0:
                img_h, img_w = frame.shape[:2]
                x = max(0, min(roi_x, img_w - 1))
                y = max(0, min(roi_y, img_h - 1))
                w = min(roi_w, img_w - x)
                h = min(roi_h, img_h - y)
                roi_frame = frame[y:y+h, x:x+w]
            else:
                roi_frame = frame

            max_dim = 200
            rh, rw = roi_frame.shape[:2]
            if rw > max_dim or rh > max_dim:
                scale = max_dim / max(rw, rh)
                roi_frame = cv2.resize(roi_frame, (int(rw * scale), int(rh * scale)))

            safe_name = re.sub(r'[^\w\-]', '_', camera_name)
            camera_img_path = Path(HISTORY_IMAGES_PATH) / safe_name
            camera_img_path.mkdir(parents=True, exist_ok=True)
            img_path = camera_img_path / f"{history_id}.jpg"
            cv2.imwrite(str(img_path), roi_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            roi_image_id = history_id
        except Exception as e:
            logger.debug(f"Failed to save history ROI image: {e}")

        entry = {
            'value': result.value,
            'timestamp': result.timestamp,
            'confidence': result.confidence,
            'raw_text': result.raw_text,
            'error': result.error,
            'video_description': result.video_description,
            'roi_image_id': roi_image_id,
            'ocr_provider': result.selected_provider,
            'provider_results': result.provider_results,
            'roi_x': result.roi_x,
            'roi_y': result.roi_y,
            'roi_width': result.roi_width,
            'roi_height': result.roi_height,
            'roi_rotation': result.roi_rotation,
        }
        if view_id:
            entry['view_id'] = view_id
            entry['view_name'] = view_name or ''

        self.history[camera_name].append(entry)

        # Keep only last MAX_HISTORY entries and clean up old images
        if len(self.history[camera_name]) > self.MAX_HISTORY:
            old_entries = self.history[camera_name][:-self.MAX_HISTORY]
            self.history[camera_name] = self.history[camera_name][-self.MAX_HISTORY:]
            safe_name = re.sub(r'[^\w\-]', '_', camera_name)
            for old_entry in old_entries:
                if old_entry.get('roi_image_id'):
                    try:
                        old_img = Path(HISTORY_IMAGES_PATH) / safe_name / f"{old_entry['roi_image_id']}.jpg"
                        if old_img.exists():
                            old_img.unlink()
                    except Exception:
                        pass

    def _process_single_extraction(self, camera: CameraConfig, frame: np.ndarray,
                                    view_id: str = None, view_name: str = None):
        """Extract value from frame and record result. Used for both legacy and multi-view modes."""
        result = self.extract_value(camera, frame)

        # Filter out values outside expected range
        if result.value is not None:
            out_of_range = False
            if camera.min_value is not None and result.value < camera.min_value:
                logger.info(f"{camera.name}: Value {result.value} below min {camera.min_value}, ignoring")
                out_of_range = True
            if camera.max_value is not None and result.value > camera.max_value:
                logger.info(f"{camera.name}: Value {result.value} above max {camera.max_value}, ignoring")
                out_of_range = True
            if out_of_range:
                result.error = f"Value {result.value} out of expected range ({camera.min_value or '-∞'} to {camera.max_value or '+∞'})"
                result.value = None

        # Generate AI scene description if enabled
        if camera.ai_enabled_for_description or (camera.ai_provider == 'none' and AIService.load_config().enabled_for_description):
            try:
                _, buffer = cv2.imencode('.jpg', frame)
                image_base64 = base64.b64encode(buffer).decode('utf-8')
                result.video_description = AIService.describe_scene(image_base64, camera)
            except Exception as e:
                logger.error(f"AI scene description error: {e}")

        self.values[camera.name] = result

        # Update Home Assistant sensors
        HomeAssistantIntegration.update_sensor(
            camera_name=camera.name,
            value=result.value,
            raw_text=result.raw_text,
            confidence=result.confidence,
            unit=camera.unit,
            error=result.error or "",
            video_description=result.video_description
        )

        # Add to history
        self._add_to_history(
            camera.name, result, frame,
            camera.roi_x, camera.roi_y, camera.roi_width, camera.roi_height,
            view_id=view_id, view_name=view_name
        )
        self._save_history()

        if result.value is not None:
            logger.info(f"{camera.name}: {result.value} {camera.unit} (confidence: {result.confidence:.1f}%){' [view: ' + (view_name or view_id) + ']' if view_id else ''}")
        else:
            logger.warning(f"{camera.name}: Failed to extract value - {result.error or result.raw_text}")

        return result

    def process_camera(self, camera: CameraConfig):
        """Process a single camera (supports multi-view patrol mode)."""
        frame, error = self.capture_frame(camera)

        if error:
            self.values[camera.name] = ExtractedValue(
                camera_name=camera.name,
                value=None,
                raw_text="",
                confidence=0,
                timestamp=time.time(),
                error=error,
            )
            HomeAssistantIntegration.update_sensor(
                camera_name=camera.name,
                value=None,
                raw_text="",
                confidence=0,
                unit=camera.unit,
                error=error
            )
            return

        views = getattr(camera, 'views', []) or []

        if views:
            # Multi-view mode: detect which view is active
            match = self.view_matcher.match_view(frame, camera.name, views)
            if not match:
                logger.debug(f"{camera.name}: No view matched current frame, skipping extraction")
                return

            matched_view_id = match['view_id']
            matched_view = None
            for v in views:
                if v.get('id') == matched_view_id:
                    matched_view = v
                    break

            if not matched_view:
                return

            view_name = matched_view.get('name', matched_view_id)
            view_rois = matched_view.get('rois', [])
            logger.info(f"{camera.name}: Matched view '{view_name}' (confidence: {match['confidence']:.2f}), {len(view_rois)} ROIs")

            if not view_rois:
                logger.debug(f"{camera.name}: View '{view_name}' has no ROIs defined")
                return

            # Process each ROI in the matched view
            for roi_def in view_rois:
                # Create a temporary camera config with the view's ROI
                temp_camera = CameraConfig(
                    name=camera.name,
                    stream_url=camera.stream_url,
                    username=camera.username,
                    password=camera.password,
                    value_name=roi_def.get('value_name', camera.value_name),
                    unit=roi_def.get('unit', camera.unit),
                    roi_x=roi_def.get('x', 0),
                    roi_y=roi_def.get('y', 0),
                    roi_width=roi_def.get('width', 0),
                    roi_height=roi_def.get('height', 0),
                    roi_rotation=roi_def.get('rotation', 0),
                    preprocessing=roi_def.get('preprocessing', camera.preprocessing),
                    min_value=roi_def.get('min_value', camera.min_value),
                    max_value=roi_def.get('max_value', camera.max_value),
                    ocr_providers=camera.ocr_providers,
                    provider_configs=camera.provider_configs,
                    ai_provider=camera.ai_provider,
                    ai_api_key=camera.ai_api_key,
                    ai_api_url=camera.ai_api_url,
                    ai_model=camera.ai_model,
                    ai_region=camera.ai_region,
                    ai_enabled_for_ocr=camera.ai_enabled_for_ocr,
                    ai_enabled_for_description=camera.ai_enabled_for_description,
                )
                self._process_single_extraction(
                    temp_camera, frame,
                    view_id=matched_view_id, view_name=view_name
                )
        else:
            # Legacy single-view mode
            self._process_single_extraction(camera, frame)

    def run_loop(self, scan_interval: int):
        """Run the processing loop."""
        self._running = True
        while self._running:
            for camera in list(self.cameras.values()):
                if not self._running:
                    break
                try:
                    self.process_camera(camera)
                except Exception as e:
                    logger.error(f"Error processing {camera.name}: {e}")

            # Wait for next scan
            for _ in range(scan_interval * 10):
                if not self._running:
                    break
                time.sleep(0.1)

    def start(self):
        """Start the processor."""
        scan_interval = self.load_config()
        self._thread = threading.Thread(target=self.run_loop, args=(scan_interval,), daemon=True)
        self._thread.start()
        logger.info(f"Started camera processor with {len(self.cameras)} cameras, interval: {scan_interval}s")

    def stop(self):
        """Stop the processor."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)


# Global processor instance
processor = CameraProcessor()




# ============================================================================
# API Routes
# ============================================================================

@app.route('/')
def index():
    """Serve web UI."""
    return render_template('index.html', version=VERSION)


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
    from urllib.parse import unquote
    camera_name = unquote(camera_name)
    if camera_name in processor.history:
        del processor.history[camera_name]
        processor._save_history()
        return jsonify({'status': 'ok', 'message': f'History cleared for {camera_name}'})
    return jsonify({'status': 'ok', 'message': 'No history found for camera'})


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


@app.route('/api/saved-rois/<camera_name>', methods=['GET'])
def get_saved_rois(camera_name):
    """Get saved ROIs for a camera."""
    rois = []
    roi_dir = Path(SAVED_ROIS_PATH) / camera_name
    if roi_dir.exists():
        for json_file in roi_dir.glob('*.json'):
            try:
                with open(json_file, 'r') as f:
                    roi_data = json.load(f)
                    roi_data['id'] = json_file.stem
                    rois.append(roi_data)
            except Exception as e:
                logger.error(f"Error loading ROI {json_file}: {e}")
    # Sort by timestamp descending
    rois.sort(key=lambda x: x.get('timestamp', 0), reverse=True)
    return jsonify(rois)


@app.route('/api/saved-rois/<camera_name>', methods=['POST'])
def save_roi(camera_name):
    """Save an ROI with screenshot."""
    data = request.json
    roi = data.get('roi', {})
    screenshot = data.get('screenshot', '')  # base64 image
    extracted_value = data.get('extracted_value')
    validated_value = data.get('validated_value')

    if not roi or not screenshot:
        return jsonify({'error': 'ROI and screenshot required'}), 400

    # Create camera ROI directory
    roi_dir = Path(SAVED_ROIS_PATH) / camera_name
    roi_dir.mkdir(parents=True, exist_ok=True)

    # Generate unique ID
    roi_id = f"roi_{int(time.time() * 1000)}"

    # Save screenshot
    img_data = base64.b64decode(screenshot)
    img_path = roi_dir / f"{roi_id}.png"
    with open(img_path, 'wb') as f:
        f.write(img_data)

    # Save ROI metadata
    roi_data = {
        'roi': roi,
        'timestamp': time.time(),
        'camera': camera_name,
        'extracted_value': extracted_value
    }

    # Add validated value if provided
    if validated_value is not None:
        roi_data['validated_value'] = validated_value
        roi_data['validated_at'] = time.time()

    json_path = roi_dir / f"{roi_id}.json"
    with open(json_path, 'w') as f:
        json.dump(roi_data, f)

    return jsonify({'success': True, 'id': roi_id})


@app.route('/api/saved-rois/<camera_name>/<roi_id>', methods=['DELETE'])
def delete_saved_roi(camera_name, roi_id):
    """Delete a saved ROI."""
    roi_dir = Path(SAVED_ROIS_PATH) / camera_name

    # Delete both JSON and image files
    json_path = roi_dir / f"{roi_id}.json"
    img_path = roi_dir / f"{roi_id}.png"

    deleted = False
    if json_path.exists():
        json_path.unlink()
        deleted = True
    if img_path.exists():
        img_path.unlink()
        deleted = True

    if deleted:
        return jsonify({'success': True})
    return jsonify({'error': 'ROI not found'}), 404


@app.route('/api/saved-rois/<camera_name>/<roi_id>/image')
def get_saved_roi_image(camera_name, roi_id):
    """Get saved ROI screenshot image."""
    img_path = Path(SAVED_ROIS_PATH) / camera_name / f"{roi_id}.png"
    if not img_path.exists():
        return jsonify({'error': 'Image not found'}), 404

    with open(img_path, 'rb') as f:
        return Response(f.read(), mimetype='image/png')


@app.route('/api/history-image/<camera_name>/<image_id>')
def get_history_image(camera_name, image_id):
    """Get history ROI image."""
    safe_name = re.sub(r'[^\w\-]', '_', camera_name)
    img_path = Path(HISTORY_IMAGES_PATH) / safe_name / f"{image_id}.jpg"
    if not img_path.exists():
        return jsonify({'error': 'Image not found'}), 404

    with open(img_path, 'rb') as f:
        return Response(f.read(), mimetype='image/jpeg')


@app.route('/api/discover', methods=['POST'])
def discover_cameras():
    """Discover cameras on the network using ONVIF, direct probing, and port scanning."""
    cameras = []
    seen_ips = set()

    # Try ONVIF WS-Discovery first
    logger.info("Starting ONVIF WS-Discovery...")
    onvif_cameras = ONVIFDiscovery.discover(timeout=5.0)
    for cam in onvif_cameras:
        if cam['ip'] not in seen_ips:
            cameras.append(cam)
            seen_ips.add(cam['ip'])
    logger.info(f"WS-Discovery found {len(onvif_cameras)} cameras")

    # Also try port scanning to find potential cameras
    logger.info("Starting port scan discovery...")
    port_cameras = PortScanner.scan_network(timeout=0.3)

    # Collect IPs that have camera-like ports open but weren't found by WS-Discovery
    ips_to_probe = []
    for cam in port_cameras:
        if cam['ip'] not in seen_ips:
            ips_to_probe.append(cam['ip'])
            # Add port-scanned cameras to the list
            cameras.append(cam)
            seen_ips.add(cam['ip'])

    # Try direct ONVIF probe on IPs found by port scanning
    if ips_to_probe:
        logger.info(f"Probing {len(ips_to_probe)} IPs for ONVIF devices...")
        direct_cameras = ONVIFDiscovery.probe_direct(ips_to_probe, timeout=2.0)

        # Update existing entries with ONVIF info if found
        for direct_cam in direct_cameras:
            # Find and update the existing entry
            for i, cam in enumerate(cameras):
                if cam['ip'] == direct_cam['ip']:
                    cameras[i] = direct_cam  # Replace with more detailed info
                    break

    logger.info(f"Total cameras discovered: {len(cameras)}")
    return jsonify(cameras)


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


@app.route('/api/saved-rois/<camera_name>/<roi_id>/validate', methods=['POST'])
def validate_roi(camera_name, roi_id):
    """Save user-validated value for a saved ROI for OCR training."""
    from urllib.parse import unquote
    camera_name = unquote(camera_name)
    roi_id = unquote(roi_id)

    data = request.json
    validated_value = data.get('value')

    logger.info(f"Validating ROI: camera={camera_name}, roi_id={roi_id}, value={validated_value}")

    if validated_value is None:
        return jsonify({'error': 'Value required'}), 400

    # Load the specific ROI JSON file
    roi_file = Path(SAVED_ROIS_PATH) / camera_name / f'{roi_id}.json'
    if not roi_file.exists():
        logger.warning(f"ROI file not found: {roi_file}")
        return jsonify({'error': f'ROI not found: {roi_id}'}), 404

    try:
        with open(roi_file, 'r') as f:
            roi_data = json.load(f)

        logger.info(f"Updating ROI {roi_id} with validated value: {validated_value}")

        # Update the ROI with validated value
        roi_data['validated_value'] = validated_value
        roi_data['validated_at'] = time.time()

        # Save updated ROI
        with open(roi_file, 'w') as f:
            json.dump(roi_data, f, indent=2)

        return jsonify({'success': True})
    except Exception as e:
        logger.error(f"Error validating ROI: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/saved-rois/<camera_name>/train', methods=['POST'])
def train_ocr(camera_name):
    """Run OCR training to find optimal preprocessing for validated ROIs."""
    from urllib.parse import unquote
    camera_name = unquote(camera_name)

    # Load saved ROIs from individual files in camera directory
    roi_dir = Path(SAVED_ROIS_PATH) / camera_name
    logger.info(f"Training OCR for camera: {camera_name}, ROI dir: {roi_dir}")

    if not roi_dir.exists():
        logger.warning(f"ROI directory not found: {roi_dir}")
        return jsonify({'error': f'No saved ROIs found for camera "{camera_name}". Save some ROIs first.'}), 404

    try:
        # Load all ROIs from individual JSON files
        rois = []
        for json_file in roi_dir.glob('*.json'):
            try:
                with open(json_file, 'r') as f:
                    roi_data = json.load(f)
                    roi_data['id'] = json_file.stem  # Add ID from filename
                    rois.append(roi_data)
            except Exception as e:
                logger.error(f"Error loading ROI {json_file}: {e}")

        logger.info(f"Found {len(rois)} ROIs, checking for validated ones...")

        if len(rois) == 0:
            return jsonify({'error': f'No saved ROIs found for camera "{camera_name}". Save some ROIs first.'}), 404

        # Filter only validated ROIs
        validated_rois = [r for r in rois if r.get('validated_value') is not None]

        if len(validated_rois) == 0:
            return jsonify({'error': f'No validated ROIs found ({len(rois)} ROIs exist). Click on a saved ROI and use "Validate" to enter the correct value first.'}), 400

        # Test different preprocessing options on validated ROIs
        preprocessing_options = ['auto', 'threshold', 'adaptive', 'invert', 'none']
        psm_modes = [7, 8, 6, 13, 11]  # Single line, word, block, raw, sparse

        results = []
        best_config = {'preprocessing': 'auto', 'psm': 7, 'accuracy': 0}

        tested_rois = []
        for roi_data in validated_rois:
            roi_id = roi_data.get('id')
            expected_value = str(roi_data.get('validated_value'))

            # Load the ROI image
            img_path = os.path.join(SAVED_ROIS_PATH, camera_name, f'{roi_id}.png')
            logger.info(f"Training: Looking for ROI image at {img_path}")
            if not os.path.exists(img_path):
                logger.warning(f"Training: ROI image not found: {img_path}")
                continue

            img = cv2.imread(img_path)
            if img is None:
                logger.warning(f"Training: Failed to load image: {img_path}")
                continue

            logger.info(f"Training: Testing ROI {roi_id} with expected value '{expected_value}'")
            tested_rois.append({'id': roi_id, 'expected': expected_value})

            roi_results = {
                'roi_id': roi_id,
                'expected': expected_value,
                'tests': []
            }

            for preproc in preprocessing_options:
                for psm in psm_modes:
                    try:
                        # Process the image
                        processed = processor._preprocess_image(img, preproc)

                        # Run OCR with specific PSM mode
                        config = f'--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789.-'
                        text = pytesseract.image_to_string(processed, config=config).strip()

                        # Extract numeric value
                        numbers = re.findall(r'[-+]?\d*\.?\d+', text)
                        ocr_value = numbers[0] if numbers else ''

                        # Check if it matches expected (flexible numeric comparison)
                        match = False
                        if ocr_value and expected_value:
                            try:
                                # Compare as floats to handle "72" vs "72.0" etc
                                match = abs(float(ocr_value) - float(expected_value)) < 0.01
                            except ValueError:
                                # Fall back to string comparison
                                match = ocr_value.strip() == expected_value.strip()

                        roi_results['tests'].append({
                            'preprocessing': preproc,
                            'psm': psm,
                            'result': ocr_value,
                            'raw_text': text,
                            'match': match
                        })

                        if match:
                            logger.info(f"Training: MATCH found! preproc={preproc}, psm={psm}, ocr='{ocr_value}', expected='{expected_value}'")

                    except Exception as e:
                        logger.error(f"Training: Error testing preproc={preproc}, psm={psm}: {e}")

            results.append(roi_results)

        # Calculate accuracy for each config
        config_stats = {}
        for roi_result in results:
            for test in roi_result.get('tests', []):
                key = f"{test['preprocessing']}_psm{test['psm']}"
                if key not in config_stats:
                    config_stats[key] = {'matches': 0, 'total': 0, 'preprocessing': test['preprocessing'], 'psm': test['psm']}
                config_stats[key]['total'] += 1
                if test.get('match'):
                    config_stats[key]['matches'] += 1

        # Sort by accuracy
        ranked_configs = sorted(
            config_stats.values(),
            key=lambda x: x['matches'] / x['total'] if x['total'] > 0 else 0,
            reverse=True
        )

        # Get the best config
        if ranked_configs and ranked_configs[0]['matches'] > 0:
            best = ranked_configs[0]
            best_config = {
                'preprocessing': best['preprocessing'],
                'psm': best['psm'],
                'accuracy': best['matches'] / best['total'] * 100,
                'matches': best['matches'],
                'total': best['total']
            }

        logger.info(f"Training complete: tested {len(tested_rois)} ROIs, best config: {best_config}")

        # Train ML models if available
        ml_training_result = None
        if ML_AVAILABLE:
            try:
                logger.info("Training ML models...")

                # Train ROI locator (Model 1)
                roi_locator_result = MLService.train_roi_locator(camera_name, validated_rois)
                logger.info(f"ROI Locator training: {roi_locator_result}")

                # Train text extractor (Model 2)
                text_extractor_result = MLService.train_text_extractor(camera_name, validated_rois)
                logger.info(f"Text Extractor training: {text_extractor_result}")

                ml_training_result = {
                    'roi_locator': roi_locator_result,
                    'text_extractor': text_extractor_result,
                    'success': True
                }
            except Exception as e:
                logger.error(f"ML training failed: {e}")
                ml_training_result = {
                    'success': False,
                    'error': str(e)
                }
        else:
            ml_training_result = {
                'success': False,
                'error': 'ML dependencies not available'
            }

        return jsonify({
            'success': True,
            'validated_count': len(validated_rois),
            'tested_count': len(tested_rois),
            'tested_rois': tested_rois,
            'best_config': best_config,
            'ranked_configs': ranked_configs[:5],  # Top 5 configs
            'detailed_results': results,
            'ml_training': ml_training_result
        })

    except Exception as e:
        logger.error(f"Error training OCR: {e}")
        return jsonify({'error': str(e)}), 500


# === View Management API Endpoints ===

@app.route('/api/cameras/<camera_name>/views', methods=['GET'])
def get_views(camera_name):
    """Get all views for a camera."""
    from urllib.parse import unquote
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
    from urllib.parse import unquote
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
    from urllib.parse import unquote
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
    from urllib.parse import unquote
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
    from urllib.parse import unquote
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
    from urllib.parse import unquote
    camera_name = unquote(camera_name)
    if processor.view_matcher.delete_reference_image(camera_name, view_id, index):
        return jsonify({'success': True})
    return jsonify({'error': 'Image not found'}), 404


@app.route('/api/cameras/<camera_name>/views/<view_id>/reference/<int:index>/image')
def get_view_reference_image(camera_name, view_id, index):
    """Get a reference image for a view."""
    from urllib.parse import unquote
    camera_name = unquote(camera_name)
    ref_images = processor.view_matcher.get_reference_images(camera_name, view_id)
    if index < 0 or index > 2 or ref_images[index] is None:
        return jsonify({'error': 'Image not found'}), 404
    with open(ref_images[index], 'rb') as f:
        return Response(f.read(), mimetype='image/png')


@app.route('/api/cameras/<camera_name>/views/<view_id>/match', methods=['POST'])
def test_view_match(camera_name, view_id):
    """Test if current frame matches a specific view."""
    from urllib.parse import unquote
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
    from urllib.parse import unquote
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


# === Bulk Delete History ===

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


@app.route('/api/ml/status', methods=['GET'])
def get_ml_status():
    """Get ML service status."""
    if ML_AVAILABLE:
        return jsonify(MLService.get_ml_status())
    return jsonify({
        'available': False,
        'error': 'ML dependencies not installed'
    })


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
        }
    }
    return jsonify(providers)


@app.route('/api/ml/test', methods=['POST'])
def test_ml_extraction():
    """Test ML extraction on an image."""
    if not ML_AVAILABLE:
        return jsonify({'error': 'ML dependencies not available'}), 400

    data = request.json
    image_b64 = data.get('image')
    camera_name = data.get('camera_name')

    if not image_b64:
        return jsonify({'error': 'Image required'}), 400

    try:
        # Decode image
        img_data = base64.b64decode(image_b64)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Failed to decode image'}), 400

        # Run ML extraction
        value, confidence = MLService.extract_text_trocr(img)

        return jsonify({
            'success': True,
            'value': value,
            'confidence': confidence,
            'provider': 'ml'
        })

    except Exception as e:
        logger.error(f"ML test extraction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/ml/locate-roi', methods=['POST'])
def ml_locate_roi():
    """Use ML to locate ROI in an image."""
    if not ML_AVAILABLE:
        return jsonify({'error': 'ML dependencies not available'}), 400

    data = request.json
    image_b64 = data.get('image')
    camera_name = data.get('camera_name')

    if not image_b64 or not camera_name:
        return jsonify({'error': 'Image and camera_name required'}), 400

    try:
        # Decode image
        img_data = base64.b64decode(image_b64)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Failed to decode image'}), 400

        # Locate ROI
        roi = MLService.locate_roi(camera_name, img)

        if roi:
            return jsonify({
                'success': True,
                'roi': roi
            })
        else:
            return jsonify({
                'success': False,
                'error': 'No ROI found'
            })

    except Exception as e:
        logger.error(f"ML ROI location error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/reload', methods=['POST'])
def reload_config():
    """Reload configuration."""
    processor.load_config()
    return jsonify({'success': True, 'cameras': len(processor.cameras)})


@app.route('/api/health')
def health():
    """Health check endpoint."""
    return jsonify({'status': 'ok', 'cameras': len(processor.cameras)})


if __name__ == '__main__':
    logger.info("Starting Camera OCR Add-on")
    processor.start()
    app.run(host='0.0.0.0', port=5000, threaded=True)

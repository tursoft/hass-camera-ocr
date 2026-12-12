"""Camera processor - core processing loop, capture, and OCR extraction."""

import os
import re
import json
import time
import base64
import threading
from pathlib import Path
from dataclasses import asdict
from typing import Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
import pytesseract

from config import (
    logger, ML_AVAILABLE,
    OPTIONS_PATH, CAMERAS_PATH, HISTORY_PATH, SAVED_ROIS_PATH,
    HISTORY_IMAGES_PATH, TEMPLATES_PATH, VIEWS_PATH
)
from models import CameraConfig, ProviderResult, ExtractedValue
from services.template_matcher import TemplateMatcher
from services.view_matcher import ViewMatcher
from services.ai_services import AIService
from services.ml_service import MLService
from services.ha_integration import HomeAssistantIntegration
from ocr_providers import PROVIDER_REGISTRY


def redact_url(url: str) -> str:
    """Return `url` with any `user:password@` part masked, for logging."""
    return re.sub(r'(?<=://)[^/@\s]+@', '***@', url or '')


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
        """Capture an image from HTTP URL."""
        try:
            auth = None
            if username and password:
                auth = (username, password)

            # Remove embedded credentials from URL if using auth parameter
            clean_url = url
            if auth and '@' in url:
                parsed = urlparse(url)
                clean_url = f"{parsed.scheme}://{parsed.hostname}"
                if parsed.port:
                    clean_url += f":{parsed.port}"
                clean_url += parsed.path
                if parsed.query:
                    clean_url += f"?{parsed.query}"

            logger.info(f"Fetching HTTP image: {redact_url(clean_url)[:80]}...")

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
            # A failed Response is falsy, so compare with None to keep the real status code
            status = e.response.status_code if e.response is not None else 'unknown'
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
        if url.lower().startswith('rtsp://'):
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|analyzeduration;5000000|probesize;5000000'
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        elif url.lower().startswith('http://') or url.lower().startswith('https://'):
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'analyzeduration;5000000|probesize;5000000'
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(url)

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)

        return cap

    def capture_frame(self, camera: CameraConfig) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Capture a frame from camera."""
        try:
            url = self.get_authenticated_url(camera)
            logger.info(f"Capturing frame from: {redact_url(url)[:80]}...")

            if url.lower().startswith('http://') or url.lower().startswith('https://'):
                frame, error = self._capture_http_image(url, camera.username, camera.password)
                if frame is not None:
                    return frame, None
                if self._is_static_image_url(url):
                    return None, error or "Failed to fetch image from URL"
                logger.info(f"HTTP capture failed, trying VideoCapture: {error}")

            cap = self._open_video_capture(url)

            if not cap.isOpened():
                logger.error(f"Failed to open stream: {redact_url(url)[:80]}...")
                return None, "Failed to open stream. Check URL, credentials and network connectivity."

            frame = None
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None:
                    break

            cap.release()

            if not ret or frame is None:
                logger.error(f"Failed to read frame from: {redact_url(url)[:80]}...")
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

            logger.info(f"Capturing frame from URL: {redact_url(full_url)[:80]}...")

            if full_url.lower().startswith('http://') or full_url.lower().startswith('https://'):
                frame, error = self._capture_http_image(full_url, username, password)
                if frame is not None:
                    return frame, None
                if self._is_static_image_url(full_url):
                    return None, error or "Failed to fetch image from URL"
                logger.info(f"HTTP capture failed, trying VideoCapture: {error}")

            cap = self._open_video_capture(full_url)

            if not cap.isOpened():
                logger.error(f"Failed to open stream: {redact_url(full_url)[:80]}...")
                return None, "Failed to open stream. Check URL, credentials and network connectivity."

            frame = None
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None:
                    break

            cap.release()

            if not ret or frame is None:
                logger.error(f"Failed to read frame from: {redact_url(full_url)[:80]}...")
                return None, "Stream opened but failed to read frame"

            logger.info(f"Successfully captured frame: {frame.shape}")
            return frame, None

        except Exception as e:
            logger.exception(f"Error capturing frame: {e}")
            return None, str(e)

    def _rotate_image(self, image: np.ndarray, angle: int) -> np.ndarray:
        """Rotate image by specified angle."""
        if angle == 0:
            return image

        if angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif angle == -90 or angle == 270:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180 or angle == -180:
            return cv2.rotate(image, cv2.ROTATE_180)
        else:
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            cos = abs(rotation_matrix[0, 0])
            sin = abs(rotation_matrix[0, 1])
            new_w = int(h * sin + w * cos)
            new_h = int(h * cos + w * sin)
            rotation_matrix[0, 2] += (new_w - w) / 2
            rotation_matrix[1, 2] += (new_h - h) / 2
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

        # Add padding to prevent digit cutoff at edges. Replicate the edge instead of painting it
        # white: a white frame around a dark display swallows its digits in contour detection,
        # and whatever sits on the ROI edge (panel, bezel, artefacts) stays connected to the
        # border, where the 7-segment reader discards it.
        pad = 15
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

        # Scale up small images significantly for better OCR
        h, w = gray.shape[:2]
        if h < 60 or w < 60:
            scale = max(250 / h, 250 / w, 5)
        elif h < 120 or w < 120:
            scale = max(200 / h, 200 / w, 4)
        else:
            scale = 3
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

        # Enhance contrast for digital displays
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

        if method == "none":
            return gray
        elif method == "threshold":
            _, processed = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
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
        else:  # auto
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
            enhanced = clahe.apply(gray)
            denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
            kernel_sharpen = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(denoised, -1, kernel_sharpen)
            blurred = cv2.GaussianBlur(sharpened, (3, 3), 0)
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel_close = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
            kernel_dilate = np.ones((2, 2), np.uint8)
            binary = cv2.dilate(binary, kernel_dilate, iterations=1)

            border = np.concatenate([binary[0,:], binary[-1,:], binary[:,0], binary[:,-1]])
            center_h, center_w = binary.shape[0]//2, binary.shape[1]//2
            quarter_h, quarter_w = binary.shape[0]//4, binary.shape[1]//4
            center_region = binary[center_h-quarter_h:center_h+quarter_h, center_w-quarter_w:center_w+quarter_w]
            border_mean = np.mean(border)
            center_mean = np.mean(center_region) if center_region.size > 0 else np.mean(binary)

            if border_mean > center_mean + 30:
                return binary
            elif center_mean > border_mean + 30:
                return cv2.bitwise_not(binary)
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

    def _run_provider(self, provider: str, roi_frame: np.ndarray, camera: CameraConfig,
                      provider_config: dict = None) -> ProviderResult:
        """Run extraction with a single provider using the provider registry."""
        try:
            run_fn = PROVIDER_REGISTRY.get(provider)
            if run_fn is None:
                return ProviderResult(provider=provider, value=None, raw_text='',
                                     confidence=0, error=f'Unknown provider: {provider}')
            return run_fn(roi_frame, camera, provider_config or {}, self.preprocess_image)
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
        """Select the best result from multiple provider results."""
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
            for result in results:
                if result.value is not None:
                    return result, result.provider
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

            # Determine which providers to use (copy: never mutate the camera's own list)
            providers = list(camera.ocr_providers) if camera.ocr_providers else ['tesseract']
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

            # Select best result
            best_result, selected_provider = self._select_best_result(provider_results, camera)

            if best_result:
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

            if template_name:
                match = self.template_matcher.find_template(frame, template_name)
                if match and match['confidence'] > 0.6:
                    roi_x = match['x']
                    roi_y = match['y']
                    roi_width = match['width']
                    roi_height = match['height']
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
                roi_frame = self._rotate_image(roi_frame, roi_rotation)

            if camera and camera.ocr_providers:
                providers = list(camera.ocr_providers)
            else:
                providers = ['tesseract']

            if camera and camera.ai_enabled_for_ocr and camera.ai_provider != 'none':
                if camera.ai_provider not in providers:
                    providers.append(camera.ai_provider)

            logger.debug(f"Test extraction using providers: {providers}")

            provider_results = []
            for provider in providers:
                provider_config = camera.provider_configs.get(provider, {}) if camera else {}
                result = self._run_provider(provider, roi_frame, camera or CameraConfig(name='_test_', stream_url='', preprocessing=preprocessing), provider_config)
                provider_results.append(result)

            best_result, selected_provider = self._select_best_result(provider_results, camera)

            processed = self.preprocess_image(roi_frame, preprocessing)
            _, buffer = cv2.imencode('.png', processed)
            processed_b64 = base64.b64encode(buffer).decode('utf-8')

            if best_result and best_result.value is not None:
                try:
                    value = abs(float(best_result.value))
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

    def draw_roi_on_frame(self, frame: np.ndarray, roi: dict, value=None,
                          unit: str = "", confidence: float = 0) -> np.ndarray:
        """Draw ROI rectangle and value on frame."""
        result = frame.copy()
        x, y, w, h = roi.get('x', 0), roi.get('y', 0), roi.get('width', 0), roi.get('height', 0)

        if w > 0 and h > 0:
            color = (0, 255, 0) if confidence > 50 else (0, 165, 255) if confidence > 30 else (0, 0, 255)
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)

            if value is not None:
                label = f"{value}{unit}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8
                thickness = 2
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                label_y = y - 10 if y > 30 else y + h + 25
                cv2.rectangle(result, (x, label_y - text_h - 5), (x + text_w + 10, label_y + 5), color, -1)
                cv2.putText(result, label, (x + 5, label_y), font, font_scale, (255, 255, 255), thickness)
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
        """Extract value from frame and record result."""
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
            # Multi-view mode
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

            for roi_def in view_rois:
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

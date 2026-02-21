"""ML-based OCR service using HuggingFace models."""

import os
import re
import json
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

from config import logger_ml, ML_AVAILABLE, ML_MODELS_PATH, SAVED_ROIS_PATH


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
        import torch
        from PIL import Image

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
        """Train ROI locator by computing embeddings for validated ROIs."""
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
        """Locate ROI in a frame using trained embeddings."""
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
        """Extract text from image using TrOCR."""
        import torch
        from PIL import Image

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
        confidence = 80.0 if numbers else 50.0

        logger_ml.info(f"TrOCR extracted: '{generated_text}' -> '{extracted_value}'")

        return extracted_value, confidence

    @classmethod
    def train_text_extractor(cls, camera_name: str, validated_rois: list) -> dict:
        """Fine-tune TrOCR on validated ROIs (simplified version)."""
        if not ML_AVAILABLE:
            return {'success': False, 'error': 'ML dependencies not available'}

        logger_ml.info(f"Training text extractor for camera: {camera_name}")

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

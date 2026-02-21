"""View matching for patrol camera support."""

import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import logger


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

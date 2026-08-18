import cv2
import numpy as np
from PIL import Image
from core.config import settings

def is_blurry(pil_image: Image.Image, threshold: float = 100.0) -> bool:
    """
    Returns True if the image is too blurry to analyze reliably.
    Uses Laplacian variance — lower = blurrier.
    """
    gray = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold      # tune this if needed

def check_file_size(file_bytes: bytes, is_video: bool = False) -> str | None:
    """
    Returns an error string if file is too large, else None.
    """
    size_mb = len(file_bytes) / (1024 * 1024)
    limit = settings.MAX_VIDEO_MB if is_video else settings.MAX_IMAGE_MB
    if size_mb > limit:
        return f"File too large: {size_mb:.1f} MB (limit: {limit} MB)"
    return None

def preprocess_image(pil_image: Image.Image) -> Image.Image:
    """
    Resize large images to max 1920px on the longest side.
    Keeps aspect ratio. Does NOT crop.
    """
    max_dim = 1920
    w, h = pil_image.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)
    return pil_image
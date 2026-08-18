import numpy as np
import cv2
from PIL import Image

# Standard target landmark positions for a 224x224 output
# These are where we WANT the eyes/nose/mouth to land
TARGET_LANDMARKS = np.array([
    [72.0, 90.0],   # left eye
    [152.0, 90.0],  # right eye
    [112.0, 130.0], # nose tip
    [80.0, 170.0],  # left mouth corner
    [144.0, 170.0], # right mouth corner
], dtype=np.float32)

def align_face(pil_image: Image.Image, landmarks: list) -> Image.Image:
    """
    Input:  PIL image + 5 landmark points [[x,y], ...]
    Output: aligned + cropped PIL image at 224x224
    """
    img_array = np.array(pil_image)          # PIL → numpy
    src_pts = np.array(landmarks, dtype=np.float32)

    # Compute the affine transform that maps src landmarks → target positions
    transform_matrix, _ = cv2.estimateAffinePartial2D(
        src_pts, TARGET_LANDMARKS
    )

    if transform_matrix is None:
        # Fallback: just resize without alignment
        return pil_image.resize((224, 224))

    # Apply the warp to the full image
    aligned = cv2.warpAffine(
        img_array,
        transform_matrix,
        (224, 224),
        flags=cv2.INTER_LINEAR
    )

    return Image.fromarray(aligned)          # numpy → PIL


def crop_face(pil_image: Image.Image, box: list) -> Image.Image:
    """
    Fallback: simple bbox crop + resize when landmarks not available.
    box = [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    # Add 10% padding around the face
    w, h = x2 - x1, y2 - y1
    pad_x, pad_y = int(w * 0.1), int(h * 0.1)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(pil_image.width, x2 + pad_x)
    y2 = min(pil_image.height, y2 + pad_y)

    cropped = pil_image.crop((x1, y1, x2, y2))
    return cropped.resize((224, 224))
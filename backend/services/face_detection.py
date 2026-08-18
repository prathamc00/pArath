from facenet_pytorch import MTCNN
from PIL import Image
import numpy as np
from core.device import DEVICE

mtcnn = MTCNN(
    keep_all=True,        # detect ALL faces, not just the largest
    min_face_size=20,     # ignore faces smaller than 20px (noise)
    thresholds=[0.6, 0.7, 0.7],  # P-Net, R-Net, O-Net confidence gates
    device=DEVICE
)

def detect_faces(pil_image: Image.Image) -> dict:
    """
    Input:  PIL image (RGB)
    Output: dict with boxes, landmarks, probs — or error
    """
    boxes, probs, landmarks = mtcnn.detect(pil_image, landmarks=True)

    if boxes is None:
        return {"error": "No face detected in the image"}

    # Filter out low-confidence detections
    results = []
    for i, (box, prob, lm) in enumerate(zip(boxes, probs, landmarks)):
        if prob < 0.90:          # skip weak detections
            continue
        results.append({
            "box": box.tolist(),       # [x1, y1, x2, y2]
            "prob": float(prob),
            "landmarks": lm.tolist()   # [[x,y] x5]
        })

    if not results:
        return {"error": "No face detected in the image"}

    return {"faces": results}
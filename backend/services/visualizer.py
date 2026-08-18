from PIL import Image, ImageDraw, ImageFont

COLOR_MAP = {
    "Real": "#22c55e",       # green
    "Fake": "#ef4444",       # red
    "Uncertain": "#f59e0b",  # amber
    "Detected": "#3b82f6",   # blue (before model runs)
}

def draw_results(pil_image: Image.Image, faces: list) -> Image.Image:
    """
    faces = list of dicts with keys: box, prediction (optional), confidence (optional)
    Draws bounding boxes + labels onto a copy of the image.
    """
    img = pil_image.copy()
    draw = ImageDraw.Draw(img)

    for face in faces:
        x1, y1, x2, y2 = [int(v) for v in face["box"]]
        label = face.get("prediction", "Detected")
        conf  = face.get("confidence", None)
        color = COLOR_MAP.get(label, "#3b82f6")

        # Draw bounding box (3px thick)
        for offset in range(3):
            draw.rectangle(
                [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                outline=color
            )

        # Draw label background + text
        text = f"{label} {conf:.0%}" if conf else label
        text_bbox = draw.textbbox((x1, y1 - 20), text)
        draw.rectangle(text_bbox, fill=color)
        draw.text((x1, y1 - 20), text, fill="white")

    return img
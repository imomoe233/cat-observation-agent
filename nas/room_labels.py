"""Render configured room labels with a local font, including non-ASCII titles."""
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=32)
def title_mask(text, font_path, height):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_path, int(height * .6))
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=255)
    return np.asarray(image)


def draw_room(canvas, text, height, font_path=None, fallback=None):
    x = height // 4
    if font_path:
        mask = title_mask(text, font_path, height)
        h, w = mask.shape
        y = (height - h) // 2
        if y >= 0 and x + w < canvas.shape[1]:
            canvas[y:y+h, x:x+w] = 20 + mask[:, :, None].astype(np.uint16) * 225 // 255
            return w + 2 * x
    name = text if text.isascii() else fallback or "Camera"
    scale = height / 60
    cv2.putText(canvas, name, (x, height * 2 // 3), 0, scale, (245, 245, 245), 2, cv2.LINE_AA)
    return cv2.getTextSize(name, 0, scale, 2)[0][0] + 2 * x

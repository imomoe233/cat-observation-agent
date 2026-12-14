"""Stable identity colors in OpenCV BGR order."""

from hashlib import sha256
import os


PALETTE = ((48, 219, 255), (88, 53, 252), (232, 85, 173), (164, 164, 164),
           (255, 174, 60), (92, 200, 53))
CALICO_ID = os.getenv("CAT_CALICO_IDENTITY")
CALICO_COLORS = ((0, 0, 0), (40, 139, 255), (255, 255, 255))


def cat_color(label, playback_seconds):
    if label != CALICO_ID:
        return PALETTE[int.from_bytes(sha256(label.encode()).digest()[:4], "big") % len(PALETTE)]
    step, elapsed = divmod(playback_seconds, 5)
    current = CALICO_COLORS[int(step) % len(CALICO_COLORS)]
    following = CALICO_COLORS[(int(step) + 1) % len(CALICO_COLORS)]
    return tuple(round(a + (b - a) * elapsed / 5) for a, b in zip(current, following))



def text_on_color(color):
    b, g, r = color
    return (0, 0, 0) if .114 * b + .587 * g + .299 * r >= 145 else (255, 255, 255)

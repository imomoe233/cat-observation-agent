"""Run NAS object and cat identity inference on a tar stream of saved frames."""

import argparse
import json
from pathlib import Path
import sys
import tarfile

import cv2
import numpy as np

from realtime_locator import FrameModels, load_config


def classify_cat_crop(models, image, box, confidence):
    """Use a real identity only when the prediction passes the review threshold."""
    identity, score = models.classify(image, box)
    return {
        "cat_id": identity if identity not in {None, "unknown", "uncertain"} and score >= confidence else "uncertain",
        "identity_confidence": round(score, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)

    models = FrameModels(args.config, config)
    confidence = float(config.get("detection_confidence", 0.20))
    identity_min = max(0.70, float(config.get("identity_confidence", 0.55)))
    frames = {}
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        for member in archive:
            if not member.isfile() or Path(member.name).name != member.name or member.name in frames:
                raise ValueError(f"Invalid or repeated frame: {member.name}")
            with archive.extractfile(member) as source:
                image = cv2.imdecode(np.frombuffer(source.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable frame: {member.name}")
            detections = models.objects(image, confidence)
            for item in detections:
                if item["class_name"] == "cat":
                    item.update(classify_cat_crop(models, image, item["xyxy"], identity_min))
            frames[member.name] = detections
    print(json.dumps({"model_version": config.get("model_version"), "identity_version": config.get("identity_version"),
                      "identity_prelabels": True, "frames": frames}))


if __name__ == "__main__":
    main()

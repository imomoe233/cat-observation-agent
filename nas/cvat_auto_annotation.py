"""Expose local detector and tracker functions using the CVAT Community lambda gateway contract."""

from base64 import b64decode
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import ip_address, ip_network
import json
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import cv2
import numpy as np

from cvat_tracking import track_rectangles
from prelabel_frames import classify_cat_crop

MODEL_ID = "cat-furniture-new"
TRACKER_ID = "cat-furniture-track-new"
MAX_BODY = 24 * 1024 * 1024


def start_cvat_annotation(locator, config):
    options = config["cvat_annotation"]
    network = ip_network(options["network"])
    host = options["host"]
    if not ip_address(host).is_private or ip_address(host) not in network:
        raise ValueError("CVAT annotation must bind to its private Docker bridge")
    entries = json.loads(Path(options["classes"]).read_text(encoding="utf-8"))["classes"]
    by_name = {entry["name"]: entry for entry in entries}
    labels = []
    models = locator.models
    for index, name in enumerate(models.object_names):
        entry = by_name[name]
        label = {"id": index, "name": entry.get("cvat_name", name)}
        if name == "cat":
            identity = next(attr for attr in entry["attributes"] if attr["name"] == "cat_id")
            label["attributes"] = [{"name": "cat_id", "input_type": "select", "values": identity["values"]}]
        labels.append(label)
    cvat_names = dict(zip(models.object_names, (label["name"] for label in labels), strict=True))
    recognition = "猫检测及家具分割" if models.split else "猫与家具分割"
    versions = (f"{recognition} {config.get('model_version', 'custom')} / "
                f"猫身份分类 {config.get('identity_version', 'custom')}")
    functions = {
        MODEL_ID: {
            "metadata": {"name": MODEL_ID, "annotations": {
                "name": "小猫与家具预标注", "type": "detector",
                "spec": json.dumps(labels, ensure_ascii=False),
            }},
            "spec": {"description": versions},
            "status": {"state": "ready"},
        },
        TRACKER_ID: {
            "metadata": {"name": TRACKER_ID, "annotations": {
                "name": "小猫与家具追踪", "type": "tracker", "supported_shape_types": "rectangle",
            }},
            "spec": {"description": versions},
            "status": {"state": "ready"},
        },
    }

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            if ip_address(self.client_address[0]) in network:
                return True
            self.reply(403, {"error": "CVAT Docker network only"})
            return False

        def do_GET(self):
            if not self.authorized():
                return
            path = urlsplit(self.path).path
            if path == "/api/functions":
                self.reply(200, functions)
            elif path.startswith("/api/functions/") and path.rsplit("/", 1)[-1] in functions:
                self.reply(200, functions[path.rsplit("/", 1)[-1]])
            else:
                self.reply(404, {"error": "Unknown function"})

        def do_POST(self):
            if not self.authorized():
                return
            function_id = self.headers.get("X-Nuclio-Function-Name")
            if urlsplit(self.path).path != "/api/function_invocations" or function_id not in functions:
                self.reply(404, {"error": "Unknown function"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    raise ValueError("Invalid annotation image size")
                payload = json.loads(self.rfile.read(size))
                raw = b64decode(payload["image"], validate=True)
                threshold = float(payload.get("threshold", locator.detection_confidence))
                if not 0 <= threshold <= 1:
                    raise ValueError("Invalid confidence threshold")
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Invalid annotation image")
            except (ValueError, TypeError, KeyError) as error:
                self.reply(400, {"error": str(error)})
                return
            with locator.inference_lock:
                detections = models.objects(image, threshold, furniture_confidence=threshold if "threshold" in payload else None)
                for detection in detections:
                    if detection["class_name"] == "cat":
                        detection.update(classify_cat_crop(
                            models, image, detection["xyxy"], max(0.70, locator.identity_confidence),
                        ))
            if function_id == TRACKER_ID:
                try:
                    tracked = track_rectangles(payload["shapes"], payload["states"], detections)
                except (ValueError, KeyError) as error:
                    self.reply(400, {"error": str(error)})
                    return
                self.reply(200, tracked)
                return
            shapes = []
            for detection in detections:
                name = detection["class_name"]
                is_cat = name == "cat"
                shapes.append({
                    "label": cvat_names[name],
                    "type": "rectangle" if is_cat else "polygon",
                    "points": detection["xyxy"] if is_cat else [
                        coordinate for point in detection["polygon"] for coordinate in point
                    ],
                    "confidence": str(detection["confidence"]),
                    "attributes": [{"name": "cat_id", "value": detection["cat_id"]}] if is_cat else [],
                })
            self.reply(200, shapes)

        def setup(self):
            self.request.settimeout(15)
            super().setup()

        def log_message(self, *_args):
            pass

    server = HTTPServer((host, int(options["port"])), Handler)
    Thread(target=server.serve_forever, name="cvat-annotation", daemon=True).start()
    return server

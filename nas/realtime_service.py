"""只读实时猫咪定位 HTTP 服务，供 Hermes 的 MCP Tool 调用。"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from realtime_locator import FrameModels, RealtimeCatLocator, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="摄像头、模型路径和阈值配置")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，NAS 上默认供 Hermes 调用")
    parser.add_argument("--port", type=int, default=8787, help="监听端口，默认 8787")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    if not config.get("snapshot_base_url") or not config.get("streams"):
        parser.error("Fill snapshot_base_url and streams in the NAS configuration.")
    models = FrameModels(arguments.config, config)
    locator = RealtimeCatLocator(
        models=models,
        snapshot_base_url=config["snapshot_base_url"], streams=config["streams"],
        detection_confidence=float(config.get("detection_confidence", 0.20)),
        identity_confidence=float(config.get("identity_confidence", 0.55)),
        timeout_seconds=float(config.get("timeout_seconds", 8.0)),
        source_streams=config.get("source_streams"),
        timezone=config.get("timezone", "UTC"), camera_rotations=config.get("camera_rotations"),
    )

    if config.get("cvat_annotation"):
        from cvat_auto_annotation import start_cvat_annotation

        options = config["cvat_annotation"]
        options["classes"] = arguments.config.resolve().parent / options["classes"]
        start_cvat_annotation(locator, config)

    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._json(200, {"status": "ok", "service": "cat-realtime-locator",
                                 "model_version": config.get("model_version", "custom"),
                                 "identity_version": config.get("identity_version"),
                                 "pipeline": "split" if models.split else "combined",
                                 "primary_classes": list(models.object_names)})
                return
            if parsed.path != "/locate":
                self._json(404, {"status": "error", "message": "not found"})
                return
            cat_name = parse_qs(parsed.query).get("cat_name", [None])[0]
            try:
                self._json(200, locator.locate(cat_name))
            except ValueError as error:
                self._json(400, {"status": "error", "message": str(error)})
            except Exception as error:
                self._json(500, {"status": "error", "message": str(error)})

        def log_message(self, format: str, *args) -> None:
            return

    ThreadingHTTPServer((arguments.host, arguments.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

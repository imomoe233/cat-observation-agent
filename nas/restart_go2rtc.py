"""Restart go2rtc through its local API and verify configured camera snapshots."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.client import RemoteDisconnected
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener
from cat_observer.recordings import TZ

CONFIG = Path(__file__).resolve().parents[1] / "config/realtime.json"
open_local = build_opener(ProxyHandler({})).open


def log(message: str) -> None:
    print(datetime.now(TZ).isoformat(timespec="seconds"), message, flush=True)


def check_frame(base: str, stream: str) -> bool:
    url = base + "/api/frame.jpeg?" + urlencode({"src": stream})
    try:
        with open_local(url, timeout=14) as response:
            image = response.read()
            return response.status == 200 and image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9")
    except OSError:
        return False


def restart_and_check(config) -> int:
    base = config["snapshot_base_url"].rstrip("/")
    try:
        with open_local(Request(base + "/api/restart", data=b"", method="POST"), timeout=8):
            pass
    except (RemoteDisconnected, ConnectionResetError):
        # go2rtc can close the request when it replaces its process.
        pass
    except OSError as error:
        log(f"go2rtc restart request failed: {error}")
        return 1

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        time.sleep(1)
        try:
            with open_local(base + "/api/streams", timeout=2) as response:
                if response.status == 200:
                    break
        except OSError:
            continue
    else:
        log("go2rtc stream API did not become ready.")
        return 1

    return check_configured_snapshots(config)


def check_configured_snapshots(config):
    names = config.get("source_streams", {})
    streams = [names.get(key, key) for key in config["streams"]]
    return check_snapshots(config["snapshot_base_url"].rstrip("/"), streams)


def check_snapshots(base: str, streams: list[str]) -> int:
    ready = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for attempt in range(3):
            pending = [stream for stream in streams if stream not in ready]
            if not pending:
                break
            if attempt:
                time.sleep(4)
            checks = pool.map(lambda stream: check_frame(base, stream), pending)
            ready.update(stream for stream, valid in zip(pending, checks, strict=True) if valid)
    for stream in streams:
        log(f"{stream}: {'valid JPEG' if stream in ready else 'snapshot failed'}")
    log(f"go2rtc snapshot check: {len(ready)}/{len(streams)}")
    return 0 if streams and len(ready) == len(streams) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="只检查 JPEG，不重启 go2rtc")
    action.add_argument("--restart", action="store_true", help="主动重启 go2rtc，再检查每一路 JPEG")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not config.get("snapshot_base_url") or not config.get("streams"):
        parser.error("请先配置 snapshot_base_url 和 streams")
    return restart_and_check(config) if args.restart else check_configured_snapshots(config)


if __name__ == "__main__":
    raise SystemExit(main())

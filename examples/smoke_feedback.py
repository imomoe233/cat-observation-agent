"""Exercise the private-chat plugin and both CVAT queues with synthetic inputs."""

import asyncio
from datetime import date, timedelta
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nas"))

from cat_observer.camera_health import load_config, room_names
from cat_observer.recordings import recording_summary
from frame_review_round import pending_batch
from prepare_recordings import discover
from restart_go2rtc import check_configured_snapshots
from trajectory_hard_samples import daily
from trajectory_render import recordings


def feedback(root, config):
    settings = {"CAT_OBSERVER_ROOT": str(ROOT), "CAT_OBSERVER_CONFIG": str(config),
                "CAT_OBSERVER_PRIVATE": str(root), "CAT_OBSERVER_WEIXIN_DM": "demo"}
    with patch.dict(os.environ, settings):
        plugin = runpy.run_path(str(ROOT / "plugins/cat-identity-feedback/__init__.py"))
        private, names, module = plugin["settings"]()
        store = module.FeedbackStore(private / "identity-feedback", names)
        jpeg = BytesIO()
        Image.new("RGB", (80, 80)).save(jpeg, format="JPEG")
        samples = [{"xyxy": (10, 10, 50, 50), "identity": key, "det_conf": .9, "id_conf": .8}
                   for key in ("cat_b", None, "cat_b")]
        _, numbers = store.add_frame(camera="camera_1", captured_at="2026-01-01T00:00:00",
                                     video_id="demo", jpeg=jpeg.getvalue(), detections=samples,
                                     include_frame_number=True)
        assert numbers == [1001, 1002, 1003]

        def reply(text, chat="demo"):
            return asyncio.run(plugin["confirm_from_wechat"](
                platform="weixin", source={"chat_type": "dm", "chat_id": chat}, text=text))

        assert reply("1001", "other") is None
        assert len(reply("help")["reply"].splitlines()) == 12
        assert "格式" in reply("1001 1002 invalid")["reply"]
        assert "未确定" in reply("1002")["reply"]
        assert reply("1001 1002 小圆 1003")["reply"].count("已存为") == 3
        assert "更正" in reply("1001 xiaoyuan")["reply"]
        assert "已保存过" in reply("1001")["reply"]
        assert "原图已保存" in reply("F1001")["reply"]
        data = BytesIO()
        store.export(data)
        with ZipFile(data) as archive:
            rows = json.loads(archive.read("manifest.json"))["items"]
            assert [row["identity"] for row in rows] == ["cat_a", "cat_a", "cat_b"]
            assert rows[0]["model_identity"] == "cat_b"
            assert len(archive.namelist()) == 4


def check_queues(root, config):
    day = date(2026, 1, 1)
    review = root / "frame-review"
    source = root / "recordings"
    clip = source / "dev_demo/cam_new/20260101/20260101000000-3.mp4"
    clip.parent.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=160x90:r=30:d=3",
                    "-c:v", "libx264", str(clip)], check=True)
    aliases = config["recording_aliases"]
    assert room_names(config)["cam_demo"] == "示例房间"
    with patch("restart_go2rtc.check_frame", return_value=True) as probe:
        assert check_configured_snapshots(config) == 0
        probe.assert_called_once_with("http://127.0.0.1:1984", "live_1")
    assert set(recording_summary(source, day, aliases)["cameras"]) == {"cam_demo"}
    assert set(recordings(source, day, aliases)) == {"cam_demo"}
    assert set(discover(source, "20260101", [], [], [], None, aliases)) == {"cam_demo"}
    index = root / "index"
    folder = index / day.isoformat() / "00"
    folder.mkdir(parents=True)
    (folder / "cam_demo.csv").write_text(
        "slot,label,render_eligible,center_x,center_y,identity_conf,det_conf\n"
        "30,cat_a,1,100,100,0.8,0.9\n", encoding="utf-8")
    (folder / "furniture.csv").write_text("slot\n20\n30\n40\n", encoding="utf-8")
    stat = clip.stat()
    receipt = {"analyzed_frames": 3, "furniture_csv": "furniture.csv", "rotation": 0,
               "clips": [[clip.name, stat.st_size, stat.st_mtime_ns]]}
    today = day + timedelta(days=1)
    assert daily(index, review, source, today=today, aliases=aliases)["status"] == "waiting"
    for hour in range(24):
        target = folder.parent / f"{hour:02d}"
        target.mkdir(exist_ok=True)
        ready = {"timeline_fps": 30, "cameras": {"cam_demo": receipt} if hour == 0 else {}}
        (target / "ready.json").write_text(json.dumps(ready), encoding="utf-8")
    assert daily(index, review, source, today=today, aliases=aliases)["images"] == 3
    assert daily(index, review, source, today=today, aliases=aliases)["status"] == "up_to_date"
    rounds = root / "rounds"
    rounds.mkdir()
    for queue, count in (("frames", 1), ("hard", 3)):
        manifest = pending_batch(review, rounds, queue)
        assert json.loads(manifest.read_text(encoding="utf-8"))["image_count"] == count


def main():
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        config = root / "realtime.json"
        config.write_text(json.dumps({
            "streams": {"camera_1": "示例房间"}, "recording_ids": {"camera_1": "cam_demo"},
            "snapshot_base_url": "http://127.0.0.1:1984", "source_streams": {"camera_1": "live_1"},
            "recording_aliases": {"dev_demo/cam_new": "cam_demo"},
            "classifier_names": ["cat_a", "cat_b"], "identity_aliases": {"小圆": "cat_a"},
        }), encoding="utf-8")
        feedback(root, config)
        check_queues(root, load_config(config))
    print("Synthetic feedback, camera mapping, daily hard samples and CVAT staging passed")


if __name__ == "__main__":
    main()

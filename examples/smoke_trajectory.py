"""Generate eight seconds of fake video and check hourly indexing, counting and replay."""

from datetime import date, datetime
from pathlib import Path
import csv
from contextlib import redirect_stdout
from io import StringIO
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nas"))

from trajectory_index import render_cached, write_hour
from trajectory_job import (default_request, event, fetch_ready_trajectory, overview, publish,
                            ready_date_page, reconcile_notifications, write_state)
from trajectory_outbox import read_events
from trajectory_litter import daily_visits, write_daily_visits
from trajectory_qq import pending


def main():
    day = date(2026, 1, 1)
    calls = 0

    def fake_detector(_, image, thresholds):
        nonlocal calls
        calls += 1
        x = 10 if calls <= 3 or calls > 32 else 50
        return {
            0: [{"xyxy": (x, 40, x + 12, 58), "confidence": .9}],
            1: [{"xyxy": (46, 35, 80, 65)}],
        }

    with TemporaryDirectory() as temporary:
        output = Path(temporary)
        recordings = output / "recordings"
        clip = recordings / "source/cam_demo/20260101/20260101000000-8.mp4"
        clip.parent.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=blue:s=160x90:r=30:d=8", "-c:v", "libx264", str(clip)], check=True)
        index = output / "jobs" / "index"
        with patch("trajectory_index.detect_classes", fake_detector):
            write_hour(index, day, 0, recordings, "ffmpeg", lambda: (None, lambda image: ("cat_a", .95)),
                       lambda: ["detector", "classifier"], lambda **_: None, ("cat", "litter_box"))
        hourly = index / "2026-01-01/00"
        counts = json.loads((hourly / "ready.json").read_text(encoding="utf-8"))["cameras"]["cam_demo"]
        assert counts["sampled_frames"] == 80
        assert 29 < calls < 80
        with (hourly / "cam_demo.csv").open(newline="", encoding="utf-8") as file:
            ticks = [int(row["slot"]) for row in csv.DictReader(file) if row["in_litter_box"] == "1"]
        assert len(ticks) == 29 and all(b - a == 3 for a, b in zip(ticks, ticks[1:]))
        report = daily_visits(index, day, ("cat_a", "cat_b"))
        assert report["cats"]["cat_a"]["entries"] == 1
        assert report["cats"]["cat_a"]["over_5_seconds"] == 0
        assert report["cats"]["cat_a"]["in_litter_frames"] > 0
        assert report["cats"]["cat_b"]["entries"] == 0 and report["incomplete"]
        request = dict(default_request(day), end=8, labels=["cat_a"])
        job = publish(output / "jobs", request)
        rendered = render_cached(index, day, recordings, job, "ffmpeg", request,
                                 {}, lambda **_: None, lambda: None)["cam_demo"]
        assert rendered["kept_frames"] == calls and rendered["missing_selected_frames"] == 0
        assert (job / rendered["file"]).is_file()
        assert (job / rendered["mobile_file"]).is_file()
        for name, dimensions in [(rendered["file"], "1152,700,60/1"), (rendered["mobile_file"], "576,350,30/1")]:
            info = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                            "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(job / name)])
            assert info.decode().strip() == dimensions
        daily_request = default_request(day)
        daily_job = publish(output / "jobs", daily_request)
        video = daily_job / rendered["file"]
        (job / rendered["file"]).replace(video)
        (job / rendered["mobile_file"]).replace(daily_job / rendered["mobile_file"])
        (index / ".next-date").write_text("2026-01-02", encoding="utf-8")
        write_daily_visits(index, day, ("cat_a", "cat_b"))
        write_state(daily_job, status="complete", phase="finished", source="recordings-hourly",
                    request=daily_request, completed={"cam_demo": rendered})
        jobs = output / "jobs"
        since = datetime.fromisoformat("2026-01-01T00:00:00+00:00")
        assert not list(pending(jobs, since))
        assert len(reconcile_notifications(jobs)) == 1
        assert not reconcile_notifications(jobs)
        assert len(read_events(jobs)) == 1
        notices = dict(pending(jobs, since))
        receipts = output / "receipts"
        receipts.mkdir()
        (receipts / "2026-01-01.json").write_text("{}", encoding="utf-8")
        assert not list(pending(jobs, since, receipts=receipts))
        (index / "2026-01-01/litter-visits.json").unlink()
        assert dict(pending(jobs, since)) == notices
        (index / ".next-hour").write_text("2026-01-02T00:00:00+00:00", encoding="utf-8")
        event(jobs, "worker", "idle")
        now = datetime.fromisoformat("2026-01-02T00:30:00+00:00")
        health = overview(jobs, now=now)
        assert health["pending_hours"] == 0 and health["yesterday"]["videos"] == [video.name]
        assert "hourly_index_behind" not in health["alerts"]
        health = overview(jobs, now=now.replace(hour=2))
        assert health["pending_hours"] == 2 and "hourly_index_behind" in health["alerts"]
        assert "cat_a · 盆内 29 帧 · 停留超过 5 秒 0 次" in notices["2026-01-01"]
        assert video.name in notices["2026-01-01"]
        assert ready_date_page(output / "jobs", day)["items"][0]["date"] == day.isoformat()
        with redirect_stdout(StringIO()) as response:
            fetch_ready_trajectory(output / "jobs", day, mobile_only=True)
        assert response.getvalue().splitlines()[1:] == [f"MEDIA:{daily_job / rendered['mobile_file']}"]

        class DemoModels:
            def objects(self, image, confidence):
                return [{"class_name": "cat", "xyxy": (50, 40, 62, 58), "confidence": .9},
                        {"class_name": "litter_box", "xyxy": (46, 35, 80, 65), "confidence": .9,
                         "polygon": [[46, 35], [80, 35], [80, 65], [46, 65]]}]

            def classify(self, image, box):
                return "cat_a", .95

        split_index = output / "split" / "index"
        write_hour(split_index, day, 0, recordings, "ffmpeg", DemoModels, lambda: ["split"], lambda **_: None,
                   (), config={"cat_detector": "demo", "furniture_segmenter_names": ["litter_box"],
                               "camera_rotations": {"cam_demo": 180}})
        hour = split_index / "2026-01-01/00"
        receipt = json.loads((hour / "ready.json").read_text(encoding="utf-8"))["cameras"]["cam_demo"]
        assert receipt["rotation"] == 180 and receipt["analyzed_frames"] == 80
        with (hour / receipt["furniture_csv"]).open(newline="", encoding="utf-8") as file:
            assert json.loads(next(csv.DictReader(file))["objects"])[0]["class_name"] == "litter_box"
        split_report = daily_visits(split_index, day, ("cat_a",))
        assert split_report["cats"]["cat_a"]["over_5_seconds"] == 1
        split_job = publish(output / "split", request)
        with patch.object(DemoModels, "objects", side_effect=AssertionError("render must use the index")):
            rendered = render_cached(split_index, day, recordings, split_job, "ffmpeg", request,
                                     {}, lambda **_: None, lambda: None)["cam_demo"]
        assert rendered["kept_frames"] == 80 and (split_job / rendered["file"]).is_file()
    print("Synthetic 10 Hz litter detection, CSV counts, cached video replay and QQ preview passed")


if __name__ == "__main__":
    main()

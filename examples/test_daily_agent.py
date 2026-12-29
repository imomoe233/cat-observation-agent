import asyncio
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cat_observer.daily_agent import Scope, make_tools, run_daily_agent
from cat_observer.evidence import litter_visits, ready_videos
from langchain_core.messages import AIMessage

from demo_daily_agent import ScriptedChatModel, fixture


class DailyAgentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.day, _ = fixture(self.root, "cat_a", "cat_a")
        self.folder = self.root / "index" / self.day
        self.scope = Scope("cat_a", date.fromisoformat(self.day), frozenset({"cat_a"}))

    def test_coverage_and_missing_report(self):
        cameras = ("cam_a", "cam_b")
        report = self.folder / "litter-visits.json"
        self.assertEqual(litter_visits(self.root, self.day, "cat_a", cameras)["status"], "partial")
        summary = json.loads(report.read_text(encoding="utf-8"))
        summary.update(covered_hours=24, incomplete=False)
        report.write_text(json.dumps(summary), encoding="utf-8")
        for hour in range(24):
            folder = self.folder / f"{hour:02}"
            folder.mkdir(exist_ok=True)
            (folder / "ready.json").write_bytes((self.folder / "08/ready.json").read_bytes())
            (folder / "cam_a.csv").write_text("header\n", encoding="utf-8")
        self.assertEqual(litter_visits(self.root, self.day, "cat_a", cameras)["status"], "partial")
        self.assertEqual(litter_visits(self.root, self.day, "cat_a", ("cam_a",))["status"], "ok")
        report.unlink()
        result = litter_visits(self.root, self.day, "cat_a", cameras)
        self.assertEqual(result["status"], "no_data")
        self.assertNotIn("over_5_seconds", result)

    def test_permissions_and_tool_arguments(self):
        with self.assertRaises(PermissionError):
            Scope("cat_b", self.scope.day, self.scope.allowed_cats)
        calls = []

        async def call(name, args):
            calls.append((name, args))
            return {"status": "no_data", "date": self.day}

        tools = make_tools(self.scope, call, {})
        self.assertEqual([t.name for t in tools], ["cat_litter_visits"])
        self.assertEqual(tools[0].args, {})
        model = ScriptedChatModel(responses=[
            AIMessage(content="", tool_calls=[{"name": "cat_litter_visits", "args": {"cat_name": "cat_b"},
                                               "id": "bad"}]),
            AIMessage(content="0次"),
        ])
        result = asyncio.run(run_daily_agent(model, call, self.scope, "查询"))
        self.assertFalse(calls)
        self.assertIn("无法确定次数", result["answer"])

    def test_bad_video_path_and_unverified_counts(self):
        files = self.root / "videos" / self.day / "daily"
        state = {"status": "complete", "completed": {"cam_a": {"mobile_file": "../outside.mp4"}}}
        (files / "state.json").write_text(json.dumps(state), encoding="utf-8")
        self.assertEqual(ready_videos(self.root, self.day, ("cam_a",))["files"], [])
        report = self.folder / "litter-visits.json"
        summary = json.loads(report.read_text(encoding="utf-8"))
        summary["cats"]["cat_a"]["over_5_seconds"] = 99
        report.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaises(ValueError):
            litter_visits(self.root, self.day, "cat_a", ("cam_a",))


if __name__ == "__main__":
    unittest.main()

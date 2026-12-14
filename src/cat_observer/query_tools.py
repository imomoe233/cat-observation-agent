"""供CLI、网页、Hermes和MCP共用的只读小猫查询函数。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .history import ObservationHistory
from .pipeline import build_summary
from .training import TrainingDataError


def get_latest_locations(history_dir: Path, *, limit: int = 10) -> dict[str, Any]:
    if limit < 1 or limit > 100:
        raise TrainingDataError("limit必须在1到100之间")
    history = ObservationHistory(history_dir)
    rows = []
    columns = ("track_id", "camera_id", "zone_id", "zone_name", "observed_at", "image_path", "confidence")
    for date in reversed(history.days()):
        day = history.read_day(date)
        tracks = {(row["run_id"], row["track_id"]): row for row in day["track"]}
        for observation in sorted(day["observation"], key=lambda row: (row["observed_at"], row["confidence"]), reverse=True):
            track = tracks[(observation["run_id"], observation["track_id"])]
            rows.append({**{key: observation[key] for key in columns},
                         "cat_id": track["cat_id"], "identity_status": track["identity_status"]})
            if len(rows) == limit:
                break
        if len(rows) == limit:
            break
    return {
        "status": "ok",
        "identity_warning": "未完成ReID前只能返回临时轨迹，不能断言这是某只具体的猫。",
        "locations": rows,
    }


def get_timeline(
    history_dir: Path, *, report_date: str, track_id: str | None = None, limit: int = 200
) -> dict[str, Any]:
    if limit < 1 or limit > 1000:
        raise TrainingDataError("limit必须在1到1000之间")
    day = ObservationHistory(history_dir).read_day(report_date)
    records = day["event"]
    rows = sorted((row for row in records if not track_id or row["track_id"] == track_id),
                  key=lambda row: row["started_at"])[:limit]
    columns = ("event_id", "track_id", "camera_id", "event_type", "zone_id", "zone_name",
               "started_at", "ended_at", "observation_count")
    return {
        "status": "ok" if day["run"] else "no_data",
        "date": report_date,
        "track_id": track_id,
        "events": [{key: row[key] for key in columns} for row in rows],
    }


def get_daily_summary(history_dir: Path, *, report_date: str) -> dict[str, Any]:
    return build_summary(ObservationHistory(history_dir), report_date)


TOOLS = {
    "cat_latest_locations": {
        "description": "查询最近检测到的猫轨迹位置。身份模型未完成时会明确返回临时track_id。",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10}},
            "additionalProperties": False,
        },
    },
    "cat_timeline": {
        "description": "按日期查询猫轨迹在各摄像头区域中的确定性时间线。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
                "track_id": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 200},
            },
            "required": ["date"],
            "additionalProperties": False,
        },
    },
    "cat_daily_summary": {
        "description": "查询某天的摄像头、区域、轨迹和最新观测汇总。",
        "inputSchema": {
            "type": "object",
            "properties": {"date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"}},
            "required": ["date"],
            "additionalProperties": False,
        },
    },
}


def call_tool(history_dir: Path, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "cat_latest_locations":
        return get_latest_locations(history_dir, limit=int(arguments.get("limit", 10)))
    if name == "cat_timeline":
        return get_timeline(
            history_dir,
            report_date=str(arguments["date"]),
            track_id=arguments.get("track_id"),
            limit=int(arguments.get("limit", 200)),
        )
    if name == "cat_daily_summary":
        return get_daily_summary(history_dir, report_date=str(arguments["date"]))
    raise TrainingDataError(f"未知工具：{name}")

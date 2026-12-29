"""Send one QQ private text reminder when a daily trajectory job finishes."""

import argparse
import asyncio
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import re

from trajectory_job import CONFIG, JOB_ROOT, PROJECT, default_request, event, request_path, video_diagnostics
from trajectory_outbox import DAILY_READY, read_events
from cat_observer.camera_health import load_config, room_names
from trajectory_litter import LONG_STAY_SECONDS, REPORT_NAME, REPORT_VERSION


def check_latest_hour(jobs, config, review):
    """Check new hourly results once, independently of daily messages."""
    cursor = jobs / "index/.next-hour"
    if not config or not cursor.is_file():
        return
    hour = datetime.fromisoformat(cursor.read_text().strip()) - timedelta(hours=1)
    day = hour.date().isoformat()
    receipt = jobs / "index" / day / f"{hour.hour:02d}" / "ready.json"
    if not receipt.is_file():
        return
    report = jobs / "logs/last-camera-check.json"
    if report.is_file() and json.loads(report.read_text(encoding="utf-8")).get("hour") == hour.isoformat():
        return
    cameras = json.loads(receipt.read_text(encoding="utf-8"))["cameras"]
    observed = {cam: {"indexed_frames": row.get("sampled_frames", 0)} for cam, row in cameras.items()}
    diagnostics = video_diagnostics(config, day, observed, review)
    report.parent.mkdir(exist_ok=True)
    staged = report.with_suffix(".tmp")
    staged.write_text(json.dumps({"hour": hour.isoformat(), "diagnostics": diagnostics}, ensure_ascii=False),
                      encoding="utf-8")
    staged.replace(report)


def pending(jobs, since, display_root=None, *, config=None, review=None, receipts=None):
    """Read the producer's outbox without modifying it or re-running recognition."""
    for entry in sorted(read_events(jobs), key=lambda item: item["recording_date"]):
        if entry["kind"] != DAILY_READY or datetime.fromisoformat(entry["completed_at"]) < since:
            continue
        day = date.fromisoformat(entry["recording_date"])
        if receipts and any((receipts / f"{day}{suffix}.json").exists() for suffix in ("", "__trail-v4")):
            continue
        job = request_path(jobs, default_request(day))
        if entry["directory"] != job.relative_to(jobs).as_posix():
            continue
        videos = [job / name for name in entry["files"] if re.fullmatch(r"cam_[a-zA-Z0-9_-]+\.mp4", name)]
        if not videos or len(videos) != len(entry["files"]) or not all(p.is_file() and p.stat().st_size for p in videos):
            continue
        report = jobs / "index" / day.isoformat() / REPORT_NAME
        visits = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None
        if not visits or visits.get("schema_version") != REPORT_VERSION:
            visits = entry.get("litter")
        cameras = {video.stem: {"file": video.name} for video in videos}
        diagnostics = video_diagnostics(config, day.isoformat(), cameras, review)
        status = "partial" if diagnostics else entry["status"]
        message = reminder(day, (display_root or jobs) / job.relative_to(jobs), videos, status, visits, config)
        yield day.isoformat(), "\n".join([message, *diagnostics])


def reminder(day, job, videos, status, visits, config=None):
    rooms = room_names(config)
    outcome = "已生成" if status == "complete" else "部分生成"
    lines = [f"{day} 小猫全天轨迹{outcome}（{len(videos)} 路）",
             f"NAS 保存位置\n{job.as_posix()}/",
             "文件\n" + "\n".join(f"{rooms[path.stem]} · {path.name}" if path.stem in rooms else path.name for path in videos)]
    if visits and visits.get("schema_version") != REPORT_VERSION:
        lines.append("请用小时索引重新生成新版猫砂盆统计。")
    elif not visits or not visits["covered_hours"]:
        lines.append("猫砂盆统计暂无可用识别记录。")
    else:
        lines.append(f"猫砂盆记录（覆盖 {visits['covered_hours']}/24 小时）")
        if visits["incomplete"]:
            lines.append("统计仅覆盖已记录的录像。")
        for label, cat in visits["cats"].items():
            lines.append(f"{label} · 盆内 {cat['in_litter_frames']} 帧 · 停留超过 {LONG_STAY_SECONDS} 秒 {cat['over_5_seconds']} 次")
    return "\n".join(lines)


def verify_private_chat(hermes_home, openid):
    directory = json.loads((hermes_home / "channel_directory.json").read_text(encoding="utf-8"))
    entries = directory.get("platforms", directory).get("qqbot", [])
    types = {entry.get("type") for entry in entries if entry.get("id") == openid}
    if types != {"dm"}:
        raise ValueError("指定 OpenID 未匹配 Hermes 已知的 QQ 私聊")


def qq_settings(hermes_home, openid):
    from dotenv import dotenv_values
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.plugins import discover_plugins

    verify_private_chat(hermes_home, openid)
    discover_plugins()
    config = load_gateway_config().platforms[Platform("qqbot")]
    extra = config.extra or {}
    env = dotenv_values(hermes_home / ".env", interpolate=False)
    app_id = extra.get("app_id") or os.getenv("QQ_APP_ID") or env.get("QQ_APP_ID")
    secret = config.token or extra.get("client_secret") or os.getenv("QQ_CLIENT_SECRET") or env.get("QQ_CLIENT_SECRET")
    if not app_id or not secret:
        raise ValueError("Hermes QQ 机器人发件配置不完整")

    return app_id, secret


async def deliver(jobs, since, openid, hermes_home, display_root=None, *, config=None, review=None):
    import fcntl
    import httpx

    app_id, secret = qq_settings(hermes_home, openid)
    receipts = hermes_home / "cron" / "cat-trajectory-qq" / openid
    receipts.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (receipts / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            event(jobs, "qq", "check_skipped_busy")
            return 0
        try:
            check_latest_hour(jobs, config, review)
        except (OSError, ValueError, KeyError):
            event(jobs, "qq", "camera_check_failed")
            print("小时机位检查失败，原因未知", flush=True)
        notices = list(pending(jobs, since, display_root, config=config, review=review, receipts=receipts))
        if not notices:
            event(jobs, "qq", "check_finished", pending=0)
            return 0
        async with httpx.AsyncClient(timeout=20) as client:
            token = await client.post("https://bots.qq.com/app/getAppAccessToken",
                                      json={"appId": str(app_id), "clientSecret": str(secret)})
            token.raise_for_status()
            headers = {"Authorization": "QQBot " + token.json()["access_token"]}
            failures = 0
            for day, content in notices:
                event_id = f"daily-trajectory/{day}"
                try:
                    response = await client.post(f"https://api.sgroup.qq.com/v2/users/{openid}/messages",
                                                 headers=headers, json={"msg_type": 0, "content": content})
                    response.raise_for_status()
                    message_id = response.json().get("id")
                    if not message_id:
                        raise ValueError("QQ 未返回消息回执")
                    receipt = receipts / f"{day}.json"
                    staged = receipt.with_suffix(".tmp")
                    staged.write_text(json.dumps({"message_id": message_id, "event_id": event_id}) + "\n",
                                      encoding="utf-8")
                    staged.replace(receipt)
                except (OSError, ValueError, httpx.HTTPError) as error:
                    failures += 1
                    status = getattr(getattr(error, "response", None), "status_code", None)
                    event(jobs, "qq", "notification_failed", recording_date=day, event_id=event_id,
                          error_type=type(error).__name__, http_status=status)
                    print(f"{day} QQ 私聊投递未确认，下一轮重试", flush=True)
                    continue
                event(jobs, "qq", "notification_delivered", recording_date=day, event_id=event_id)
                print(f"{day} QQ 私聊已接受完成提醒", flush=True)
            event(jobs, "qq", "check_finished", pending=len(notices), delivered=len(notices) - failures,
                  failed=failures)
            return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, default=JOB_ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--review-dir", type=Path, default=PROJECT / "private/frame-review")
    parser.add_argument("--display-root", type=Path, help="在提醒中显示的 NAS 目录")
    parser.add_argument("--since", type=datetime.fromisoformat, required=True)
    parser.add_argument("--openid")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true", help="检查私聊目标及发件配置，无网络发送")
    args = parser.parse_args()
    if args.since.tzinfo is None:
        parser.error("--since 必须包含时区偏移")
    if args.dry_run:
        for _, content in pending(args.jobs, args.since, args.display_root, config=load_config(args.config), review=args.review_dir):
            print(content, end="\n\n")
        return
    if not re.fullmatch(r"[0-9a-zA-Z_-]{16,128}", args.openid or ""):
        parser.error("--openid 需要使用已核实的 QQ 私聊 OpenID")
    from hermes_cli.config import get_hermes_home
    hermes_home = get_hermes_home()
    if args.check:
        qq_settings(hermes_home, args.openid)
        print("QQ 私聊目标及发件配置检查通过")
        return
    try:
        return asyncio.run(deliver(args.jobs, args.since, args.openid, hermes_home, args.display_root,
                            config=load_config(args.config), review=args.review_dir))
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        print(f"QQ 私聊投递未确认，提醒仍待发送（{type(error).__name__}{f' HTTP {status}' if status else ''}）")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

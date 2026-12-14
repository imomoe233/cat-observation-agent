"""Send one QQ private text reminder when a daily trajectory job finishes."""

import argparse
import asyncio
from datetime import date, datetime
import json
import os
from pathlib import Path
import re

from trajectory_job import JOB_ROOT, default_request, job_date, request_path
from trajectory_litter import LONG_STAY_SECONDS, REPORT_NAME, REPORT_VERSION


def pending(jobs, since, display_root=None):
    daily_cursor = jobs / "index" / ".next-date"
    if not daily_cursor.is_file():
        return
    scheduled_before = date.fromisoformat(daily_cursor.read_text().strip())
    candidates = [*jobs.glob("20??-??-??__trail-v4/state.json"),
                  *jobs.glob("videos/20??-??-??/daily/state.json")]
    for status_path in sorted(candidates, key=lambda path: job_date(path.parent)):
        job = status_path.parent
        day = job_date(job)
        request = default_request(day)
        if day >= scheduled_before or job != request_path(jobs, request):
            continue
        state = json.loads(status_path.read_text(encoding="utf-8"))
        if (state.get("source") != "recordings-hourly" or state.get("phase") != "finished"
                or state.get("status") not in {"complete", "partial"}
                or state.get("request") != request
                or datetime.fromisoformat(state["updated_at"]) < since):
            continue
        filenames = [result["file"] for result in state["completed"].values() if result.get("file")]
        videos = sorted(job / name for name in filenames if re.fullmatch(r"cam_[a-zA-Z0-9]+\.mp4", name))
        if videos and len(videos) == len(filenames) and all(p.is_file() and p.stat().st_size for p in videos):
            report = jobs / "index" / day.isoformat() / REPORT_NAME
            visits = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None
            yield day.isoformat(), reminder(day, (display_root or jobs) / job.relative_to(jobs), videos, state["status"], visits)


def reminder(day, job, videos, status, visits):
    outcome = "已生成" if status == "complete" else "部分生成"
    lines = [f"{day} 小猫全天轨迹{outcome}（{len(videos)} 路）",
             f"NAS 保存位置\n{job.as_posix()}/",
             "文件\n" + "\n".join(path.name for path in videos)]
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


async def deliver(jobs, since, openid, hermes_home, display_root=None):
    import fcntl
    import httpx

    app_id, secret = qq_settings(hermes_home, openid)
    receipts = hermes_home / "cron" / "cat-trajectory-qq" / openid
    receipts.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (receipts / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        notices = [(day, content) for day, content in pending(jobs, since, display_root)
                   if not (receipts / f"{day}.json").exists()
                   and not (receipts / f"{day}__trail-v4.json").exists()]
        if not notices:
            return
        async with httpx.AsyncClient(timeout=20) as client:
            token = await client.post("https://bots.qq.com/app/getAppAccessToken",
                                      json={"appId": str(app_id), "clientSecret": str(secret)})
            token.raise_for_status()
            headers = {"Authorization": "QQBot " + token.json()["access_token"]}
            for job, content in notices:
                response = await client.post(f"https://api.sgroup.qq.com/v2/users/{openid}/messages",
                                             headers=headers, json={"msg_type": 0, "content": content})
                response.raise_for_status()
                message_id = response.json().get("id")
                if not message_id:
                    raise ValueError("QQ 未返回消息回执")
                receipt = receipts / f"{job}.json"
                staged = receipt.with_suffix(".tmp")
                staged.write_text(json.dumps({"message_id": message_id}) + "\n", encoding="utf-8")
                staged.replace(receipt)
                print(f"{job} QQ 私聊已接受完成提醒", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, default=JOB_ROOT)
    parser.add_argument("--display-root", type=Path, help="在提醒中显示的 NAS 目录")
    parser.add_argument("--since", type=datetime.fromisoformat, required=True)
    parser.add_argument("--openid")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true", help="检查私聊目标及发件配置，无网络发送")
    args = parser.parse_args()
    if args.since.tzinfo is None:
        parser.error("--since 必须包含时区偏移")
    if args.dry_run:
        for _, content in pending(args.jobs, args.since, args.display_root):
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
        asyncio.run(deliver(args.jobs, args.since, args.openid, hermes_home, args.display_root))
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        print(f"QQ 私聊投递未确认，提醒仍待发送（{type(error).__name__}{f' HTTP {status}' if status else ''}）")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

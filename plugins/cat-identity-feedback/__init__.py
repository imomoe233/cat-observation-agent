"""Route the cat command menu and consume catwatch confirmations."""

import asyncio
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from time import monotonic
import unicodedata

def settings():
    import importlib.util

    project = Path(os.environ["CAT_OBSERVER_ROOT"]).resolve()
    private = Path(os.getenv("CAT_OBSERVER_PRIVATE", str(project / "private"))).resolve()
    key = "cat_observer_identity_feedback"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, project / "nas/identity_feedback.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(key)
            raise
    config = Path(os.getenv("CAT_OBSERVER_CONFIG", str(project / "config/realtime.json")))
    identities = sys.modules[key].configured_names(json.loads(config.read_text(encoding="utf-8")))
    return private, identities, sys.modules[key]

HELP_WORDS = {"help", "帮助", "指令", "小猫帮助", "小猫指令"}
MENU_OPEN_UNTIL = {}
MENU_ACTIONS = {
    "1": "查看所有小猫的实时位置。",
    "2": "查询指定小猫的实时位置。缺少猫名时询问猫名。",
    "3": "检索小猫历史位置和轨迹。缺少日期时询问日期。",
    "4": "查看指定日期的小猫活动汇总。缺少日期时询问日期。",
    "5": "办理帧补充。缺少 F 开头的整图编号时询问编号。",
    "6": "执行随机抽帧任务，缺少帧数时先询问帧数。按小猫项目说明执行。",
    "7": "办理实体补充。缺少猫框编号时询问编号。",
    "8": "查看各路摄像头当前画面，并发送完整合图。",
    "9": "普通帧补充。",
    "10": "查看已生成的轨迹。",
    "11": "离散点补充。",
    "12": "分别创建普通帧和离散点任务。",
}


def normalized(text):
    return unicodedata.normalize("NFKC", text or "").strip()


def menu_text():
    skill = (Path(os.environ["CAT_OBSERVER_ROOT"]) / "skills/cat-observation-agent/SKILL.md").read_text(encoding="utf-8")
    section = skill.split("## 对话指令", 1)[1].split("\n## ", 1)[0]
    lines = re.findall(r"(?m)^(\d+)\. .+$", section)
    if lines != list(MENU_ACTIONS):
        raise ValueError("小猫指令菜单与路由不一致")
    return "\n".join(re.findall(r"(?m)^\d+\. .+$", section))


def recipient():
    return os.getenv("CAT_OBSERVER_WEIXIN_DM") if os.getenv("CAT_OBSERVER_ROOT") else None


def route_menu_selection(*, event, **kwargs):
    source = event.source
    if getattr(source.platform, "value", source.platform) != "weixin" or source.chat_type != "dm":
        return None
    match = re.fullmatch(r"(\d+)(?:[.、\s]+(.*))?", normalized(event.text))
    chat = source.chat_id
    if not match or MENU_OPEN_UNTIL.get(chat, 0) <= monotonic() or chat != recipient():
        return None
    if match[1] not in MENU_ACTIONS or match[1] in {"7", "9", "11", "12"}:
        return None
    if match[1] == "10":
        MENU_OPEN_UNTIL.pop(chat, None)
    _, _, feedback = settings()
    choice, argument = match[1], (match[2] or "").strip()
    if choice == "5" and feedback.frame_confirmation_number(argument) is not None:
        text = f"保存整图 {argument}"
    else:
        text = MENU_ACTIONS[choice]
        if argument:
            text += f" 我提供的参数是：{argument}"
    return {"action": "rewrite", "text": text}


async def confirm_from_wechat(*, platform, source, text, **kwargs):
    if platform != "weixin" or source.get("chat_type") != "dm":
        return None
    if normalized(text).casefold() in HELP_WORDS:
        chat = source.get("chat_id")
        if chat and chat == recipient():
            reply = menu_text()
            MENU_OPEN_UNTIL[chat] = monotonic() + 600
            return {"action": "handled", "reply": reply}
        return None
    target = recipient()
    if not target or source.get("chat_id") != target:
        return None
    value = normalized(text)
    if MENU_OPEN_UNTIL.get(target, 0) > monotonic():
        if value in {"9", "11", "12", "9+11", "11+9"}:
            queue = {"9": "frames", "11": "hard"}.get(value, "both")
            token = os.getenv("CAT_OBSERVER_CVAT_TOKEN_FILE")
            if not token:
                return {"action": "handled", "reply": "请先配置 CAT_OBSERVER_CVAT_TOKEN_FILE。"}
            root = Path(os.environ["CAT_OBSERVER_ROOT"])
            private = Path(os.getenv("CAT_OBSERVER_PRIVATE", str(root / "private")))
            command = [sys.executable, str(root / "nas/frame_review_round.py"), "create-pending",
                       "--queue", queue, "--token-file", token, "--review", str(private / "frame-review"),
                       "--rounds", str(private / "CVAT/share/rounds"),
                       "--config", os.getenv("CAT_OBSERVER_CONFIG", str(root / "config/realtime.json")),
                       "--url", os.getenv("CAT_OBSERVER_CVAT_URL", "http://127.0.0.1:8080"),
                       "--user", os.getenv("CAT_OBSERVER_CVAT_USER", "admin")]
            try:
                result = await asyncio.to_thread(subprocess.run, command, capture_output=True, text=True, encoding="utf-8")
            except OSError:
                return {"action": "handled", "reply": "无法启动 CVAT 建批程序。"}
            return {"action": "handled", "reply": result.stdout.strip() or "请检查 CVAT 配置。"}
        if value == "7" or value.startswith("7 "):
            text = value[1:].strip()
            if not text:
                return {"action": "handled", "reply": "请回复编号或编号加猫名。"}
    try:
        private, identities, feedback = settings()
        photo = feedback.frame_confirmation_number(text)
        if photo is None:
            try:
                requests = feedback.identity_reply(text, identities)
            except ValueError as error:
                return {"action": "handled", "reply": str(error)}
            if not requests:
                return None
        store = feedback.FeedbackStore(private / "identity-feedback", identities)
        if photo is not None:
            status = await asyncio.to_thread(store.save_review_frame, photo, private / "frame-review")
            detail = {"saved": "原图已保存到 NAS 待标注目录", "duplicate": "原图已保存过",
                      "missing": "没有找到这个整图编号", "expired": "编号已超过 24 小时"}[status]
            return {"action": "handled", "reply": f"F{photo} {detail}"}
        results = await asyncio.to_thread(store.confirm_batch, requests)
    except (OSError, RuntimeError, ValueError, sqlite3.Error):
        return {"action": "handled", "reply": "暂时无法保存猫咪样本，请稍后重试。"}
    messages = []
    for item in results:
        detail = {
            "saved": f"已存为「{item.identity}」的身份样本",
            "corrected": f"已更正为「{item.identity}」",
            "duplicate": f"已保存过（{item.identity}）",
            "missing": "没有找到这个巡检编号",
            "expired": "超过 24 小时，原始画面已失效",
            "unknown": "模型未确定身份，请回复编号和猫名",
            "too_small": "裁剪区域过小",
        }[item.status]
        messages.append(f"#{item.number} {detail}")
    return {"action": "handled", "reply": "\n".join(messages)}


def register(ctx):
    ctx.register_hook("pre_gateway_dispatch", route_menu_selection)
    ctx.register_hook("post_gateway_admission", confirm_from_wechat)

"""Route the cat command menu and consume catwatch confirmations."""

import asyncio
import json
import os
from pathlib import Path
import re
import sqlite3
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
    identities = json.loads(config.read_text(encoding="utf-8"))["classifier_names"]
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
    "9": "把待补帧样本创建成带预标注的 CVAT Task。按小猫项目说明执行。",
}


def normalized(text):
    return unicodedata.normalize("NFKC", text or "").strip()


def menu_text():
    skill = (Path(os.environ["CAT_OBSERVER_ROOT"]) / "skills/cat-observation-agent/SKILL.md").read_text(encoding="utf-8")
    section = skill.split("## 对话指令", 1)[1].split("\n## ", 1)[0]
    lines = re.findall(r"(?m)^([1-9])\. .+$", section)
    if lines != list(MENU_ACTIONS):
        raise ValueError("小猫指令菜单与路由不一致")
    return "\n".join(re.findall(r"(?m)^[1-9]\. .+$", section))


def recipient():
    return os.getenv("CAT_OBSERVER_WEIXIN_DM") if os.getenv("CAT_OBSERVER_ROOT") else None


def route_menu_selection(*, event, **kwargs):
    source = event.source
    if getattr(source.platform, "value", source.platform) != "weixin" or source.chat_type != "dm":
        return None
    match = re.fullmatch(r"([1-9])(?:[.、\s]+(.*))?", normalized(event.text))
    chat = source.chat_id
    if not match or MENU_OPEN_UNTIL.get(chat, 0) <= monotonic() or chat != recipient():
        return None
    _, _, feedback = settings()
    choice, argument = match[1], (match[2] or "").strip()
    if choice == "5" and feedback.frame_confirmation_number(argument) is not None:
        text = f"保存整图 {argument}"
    elif choice == "7" and feedback.confirmation_numbers(argument):
        text = "确认 " + " ".join(map(str, feedback.confirmation_numbers(argument)))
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
    if not re.match(r"^(?:确认|保存整图|[Ff#0-9])", normalized(text)):
        return None
    try:
        private, identities, feedback = settings()
        numbers = feedback.confirmation_numbers(text)
        photo = feedback.frame_confirmation_number(text)
        if not numbers and photo is None:
            return None
        store = feedback.FeedbackStore(private / "identity-feedback", identities)
        if photo is not None:
            status = await asyncio.to_thread(store.save_review_frame, photo, private / "frame-review")
            detail = {"saved": "原图已保存到 NAS 待标注目录", "duplicate": "原图已保存过",
                      "missing": "没有找到这个整图编号", "expired": "编号已超过 24 小时"}[status]
            return {"action": "handled", "reply": f"F{photo} {detail}"}
        results = await asyncio.to_thread(store.confirm, numbers)
    except (OSError, RuntimeError, ValueError, sqlite3.Error):
        return {"action": "handled", "reply": "暂时无法保存猫咪样本，请稍后重试。"}
    if all(item.status == "missing" for item in results) and not text.strip().startswith("确认"):
        return None
    messages = []
    for item in results:
        detail = {
            "saved": f"已存为「{item.identity}」的身份样本",
            "duplicate": f"已保存过（{item.identity}）",
            "missing": "没有找到这个巡检编号",
            "expired": "超过 24 小时，原始画面已失效",
            "unknown": "模型未确定身份，无法按当前结果确认",
            "too_small": "裁剪区域过小",
        }[item.status]
        messages.append(f"#{item.number} {detail}")
    return {"action": "handled", "reply": "\n".join(messages)}


def register(ctx):
    ctx.register_hook("pre_gateway_dispatch", route_menu_selection)
    ctx.register_hook("post_gateway_admission", confirm_from_wechat)

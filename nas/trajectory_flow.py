"""Resume a trajectory request across Hermes restarts. The NAS worker owns rendering."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import trajectory_job as jobs_api
from cat_observer.camera_health import load_config


class FlowState(TypedDict, total=False):
    request: dict
    job: str
    status: str
    attachments: list[str]


def thread_id(request):
    normalized = json.dumps(request, sort_keys=True, separators=(",", ":"))
    return sha256(normalized.encode()).hexdigest()[:24]


def build_graph(jobs, saver):
    def submit(state):
        # Replaying this node after a crash reuses the same atomic request directory.
        job = jobs_api.publish(jobs, state["request"])
        return {"job": job.relative_to(jobs).as_posix()}

    def inspect(state):
        job = jobs / state["job"]
        result = jobs_api.status(job)
        return {"status": result["status"]}

    def pause(state):
        interrupt({"job": state["job"], "status": state["status"]})
        return {}

    def prepare(state):
        job = jobs / state["job"]
        result = jobs_api.status(job)
        attachments = []
        if result["status"] in {"complete", "partial"}:
            for item in result.get("completed", {}).values():
                path = jobs_api.attachment(job, item, mobile_only=True)
                if path:
                    attachments.append(path.name)
        return {"status": result["status"], "attachments": attachments}

    graph = StateGraph(FlowState)
    graph.add_node("submit", submit)
    graph.add_node("inspect", inspect)
    graph.add_node("pause", pause)
    graph.add_node("prepare", prepare)
    graph.add_edge(START, "submit")
    graph.add_edge("submit", "inspect")
    graph.add_conditional_edges("inspect", lambda s: "pause" if s["status"] in {"queued", "running"} else "prepare",
                                ["pause", "prepare"])
    graph.add_edge("pause", "inspect")
    graph.add_edge("prepare", END)
    return graph.compile(checkpointer=saver)


@contextmanager
def checkpoint(jobs, identifier):
    if not re.fullmatch(r"[a-f0-9]{24}", identifier):
        raise ValueError("无效的轨迹任务编号")
    folder = jobs / ".workflows"
    folder.mkdir(mode=0o2770, parents=True, exist_ok=True)
    database = folder / f"{identifier}.sqlite"
    with database.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with SqliteSaver.from_conn_string(str(database)) as saver:
            yield build_graph(jobs, saver)


def advance(jobs, identifier, request=None):
    """Advance at most once. Waiting polls leave the checkpoint untouched."""
    config = {"configurable": {"thread_id": identifier}}
    with checkpoint(jobs, identifier) as graph:
        saved = graph.get_state(config)
        pending = jobs / ".workflows" / f"{identifier}.pending"
        if not saved.values:
            if request is None and pending.exists():
                request = json.loads(pending.read_text(encoding="utf-8"))
            if request is None or thread_id(request) != identifier:
                raise ValueError("找不到此轨迹任务的检查点")
            # Cover the gap before LangGraph has written its first checkpoint.
            staged = pending.with_suffix(".tmp")
            staged.write_text(json.dumps(request), encoding="utf-8")
            staged.replace(pending)
            graph.invoke({"request": request}, config, durability="sync")
        elif saved.next and not saved.interrupts:
            graph.invoke(None, config, durability="sync")
        elif saved.interrupts:
            current = jobs_api.status(jobs / saved.values["job"])
            if current["status"] not in {"queued", "running"}:
                graph.invoke(Command(resume=True), config, durability="sync")
        else:
            # An explicit retry may have requeued a previously failed worker job.
            current = jobs_api.status(jobs / saved.values["job"])
            if current["status"] != saved.values["status"]:
                pending.write_text(json.dumps(saved.values["request"]), encoding="utf-8")
                graph.invoke({"request": saved.values["request"]}, config, durability="sync")
        state = graph.get_state(config).values
        if state["status"] not in {"queued", "running"}:
            pending.unlink(missing_ok=True)
        return state


def worker_warning(jobs):
    worker = jobs_api.read_json(jobs / "logs/worker-current.json")
    if not worker:
        return "缺少渲染服务心跳，已保存任务，可稍后恢复"
    if worker["phase"] == "unavailable":
        return "渲染服务暂不可用，已保存任务，可稍后恢复"
    age = datetime.now(jobs_api.ZONE) - datetime.fromisoformat(worker["at"])
    minutes = 3 if worker["phase"] == "idle" else 30
    if age > timedelta(minutes=minutes):
        return f"渲染服务心跳超过 {minutes} 分钟未更新，已保存任务，请核对服务状态"
    return None


def run(jobs, request, command, mobile_only, config, review):
    identifier = thread_id(request)
    if command in {"wait", "status"}:
        try:
            jobs_api.request_path(jobs, request).stat()
        except FileNotFoundError:
            print(json.dumps({"status": "not_requested", "thread_id": identifier,
                              "message": "未找到已提交的轨迹任务"}, ensure_ascii=False))
            return
    state = advance(jobs, identifier, request)
    if command == "submit":
        jobs_api.event(jobs, "requests", "workflow_submitted", job=state["job"], thread_id=identifier)
    warning = None
    while command == "wait" and state["status"] in {"queued", "running"}:
        warning = worker_warning(jobs)
        if warning:
            break
        time.sleep(15)
        state = advance(jobs, identifier)
    job = jobs / state["job"]
    result = jobs_api.status(job)
    result["thread_id"] = identifier
    if warning and result["status"] in {"queued", "running"}:
        result["workflow_warning"] = warning
    jobs_api.output(job, result, mobile_only=mobile_only, config=config, review=review)


def recover(jobs):
    """Reconcile saved workflows locally, without sending any channel messages."""
    failures = 0
    for marker in sorted((jobs / ".workflows").glob("*.pending")):
        try:
            state = advance(jobs, marker.stem)
            print(json.dumps({"thread_id": marker.stem, "status": state["status"]}))
        except Exception as error:
            failures += 1
            jobs_api.event(jobs, "hermes", "workflow_recovery_failed", thread_id=marker.stem,
                           error_type=type(error).__name__)
    return int(bool(failures))


def main():
    if len(sys.argv) > 1 and sys.argv[1] in {"resume", "recover"}:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("command", choices=["resume", "recover"])
        parser.add_argument("thread_id", nargs="?")
        parser.add_argument("--jobs", type=Path, default=jobs_api.JOB_ROOT)
        parser.add_argument("--config", type=Path, default=jobs_api.CONFIG)
        parser.add_argument("--review-dir", type=Path, default=jobs_api.PROJECT / "private/frame-review")
        args = parser.parse_args()
        if args.command == "recover":
            return recover(args.jobs)
        if not args.thread_id:
            parser.error("请提供轨迹任务编号")
        try:
            state = advance(args.jobs, args.thread_id)
            job = args.jobs / state["job"]
            jobs_api.output(job, dict(jobs_api.status(job), thread_id=args.thread_id), mobile_only=True,
                            config=load_config(args.config), review=args.review_dir)
        except PermissionError:
            return blocked(args.thread_id)
        except ValueError as error:
            print(json.dumps({"status": "error", "message": str(error)}, ensure_ascii=False))
            return 1
        return 0

    def handle(jobs, request, command, mobile_only, config, review):
        try:
            run(jobs, request, command, mobile_only, config, review)
        except PermissionError:
            raise SystemExit(blocked(thread_id(request))) from None

    jobs_api.main(workflow=handle)
    return 0


def blocked(identifier):
    print(json.dumps({"status": "blocked", "thread_id": identifier,
                      "message": "Hermes 运行账号无法访问轨迹任务或检查点目录，请核对目录权限"},
                     ensure_ascii=False))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

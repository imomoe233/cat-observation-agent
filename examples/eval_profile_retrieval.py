"""Reproducible synthetic benchmark for cat profile retrieval. No private profile is read."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from cat_observer.bge import BgeRanker
from cat_observer.knowledge import rank, retrieve

RECORDS = [
    ("特点", "午后经常在窗台晒太阳"),
    ("特点", "听到门铃声就会躲到沙发下面"),
    ("特点", "最喜欢追逐羽毛玩具"),
    ("特点", "陌生人来时不愿意接近"),
    ("健康", "近期排便间隔较长"),
    ("健康", "夜间偶尔打喷嚏"),
    ("特点", "喝水时偏好流动的水源"),
    ("特点", "睡觉时常蜷缩成一团"),
    ("特点", "经常在凌晨跑动"),
    ("特点", "听见开罐头的声音会冲到食盆附近"),
    ("特点", "喜欢在纸箱里休息"),
    ("特点", "喜欢跟随主人在房间里走动"),
]
CASES = [
    ("平时在哪晒太阳", {1}),
    ("有人上门会有什么反应", {2, 4}),
    ("什么玩具最能吸引它", {3}),
    ("最近上厕所是否规律", {5}),
    ("晚上有没有喷嚏", {6}),
    ("饮水偏好", {7}),
    ("睡姿是怎样的", {8}),
    ("什么时候运动最活跃", {9}),
    ("对食物声音的反应", {10}),
    ("平时在哪里睡觉", {11}),
    ("会跟着人走吗", {12}),
    ("午后和夜间的活动", {1, 9}),
]


def evaluate(folder, cat, ranker):
    hits, recalls = [], []
    for query, wanted in CASES:
        result = retrieve(folder, cat, query=query, as_of="2026-01-01", limit=3, ranker=ranker)
        found = {int(row["source"].split(":")[-1]) for row in result["records"]}
        assert all(row["date"] <= "2026-01-01" and row["source"].startswith(cat + ".jsonl:")
                   for row in result["records"])
        hits.append(int(bool(wanted & found)))
        recalls.append(len(wanted & found) / len(wanted))
    return {"cases": len(CASES), "hit_at_3": round(sum(hits) / len(hits), 4),
            "recall_at_3": round(sum(recalls) / len(recalls), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bge-dir", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cat = "cat_a"
        rows = [{"date": "2026-01-01", "category": category, "text": text} for category, text in RECORDS]
        rows.append({"date": "2026-01-02", "category": "特点", "text": "午后晒太阳"})
        (folder / f"{cat}.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        (folder / "other.jsonl").write_text(json.dumps(rows[0]), encoding="utf-8")
        results = {"tfidf": evaluate(folder, cat, rank), "bge": evaluate(folder, cat, BgeRanker(args.bge_dir))}
        print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()

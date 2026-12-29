"""本地猫咪档案检索。每行是一条可独立引用的事实。"""

from collections import Counter
from datetime import date, datetime
import json
from math import log, sqrt
from pathlib import Path
import re

from .recordings import TZ


CATEGORIES = {"特点", "疫苗", "绝育", "健康", "用药", "其他"}


def parse_day(value: str) -> date:
    day = date.fromisoformat(value)
    if day.isoformat() != value:
        raise ValueError("日期须为 YYYY-MM-DD")
    return day


def terms(text: str) -> Counter:
    """中文双字词和英文单词构成稀疏向量，无需下载模型。"""
    tokens = Counter()
    for word in re.findall(r"[一-鿿]+|[a-z0-9]+", text.lower()):
        if "一" <= word[0] <= "鿿" and len(word) > 1:
            tokens.update(word[i:i + 2] for i in range(len(word) - 1))
        else:
            tokens[word] += 1
    return tokens


def rank(records: list[dict], query: str) -> list[dict]:
    """按同一只猫在查询范围内的 TF-IDF 余弦相似度排序。"""
    words = terms(query)
    documents = [terms(record["category"] + " " + record["text"]) for record in records]
    frequency = Counter(term for doc in documents for term in doc)
    weights = {term: 1 + log((len(documents) + 1) / (count + 1))
               for term, count in frequency.items()}
    query_norm = sqrt(sum((count * weights.get(term, 1 + log(len(documents) + 1))) ** 2
                          for term, count in words.items()))
    scored = []
    for record, doc in zip(records, documents):
        overlap = words.keys() & doc.keys()
        if not overlap:
            continue
        dot = sum(words[term] * doc[term] * weights[term] ** 2 for term in overlap)
        norm = sqrt(sum((count * weights[term]) ** 2 for term, count in doc.items()))
        scored.append((dot / (query_norm * norm), record))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [record for _, record in scored]


def retrieve(directory: Path, cat_name: str, *, query: str = "", category: str | None = None,
             start_date: str | None = None, as_of: str | None = None, limit: int = 5, ranker=rank) -> dict:
    """按身份和时间过滤，返回原文及行号。空查询按时间倒序。"""
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", cat_name) or (category is not None and category not in CATEGORIES):
        raise ValueError("请指定已知猫名和有效类别")
    if not 1 <= limit <= 10 or len(query) > 200:
        raise ValueError("limit 为 1–10，query 最多 200 字")
    end = parse_day(as_of) if as_of else datetime.now(TZ).date()
    start = parse_day(start_date) if start_date else date.min
    if start > end:
        raise ValueError("起始日期晚于查询截止日期")
    source = directory / f"{cat_name}.jsonl"
    records = []
    if source.is_symlink():
        raise ValueError("档案文件须为普通文件")
    if source.is_file():
        with source.open(encoding="utf-8-sig") as lines:
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    kind, text = row["category"], row["text"]
                    day = parse_day(row["date"])
                    if kind not in CATEGORIES or not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
                        raise ValueError
                except (ValueError, TypeError, KeyError):
                    raise ValueError(f"{source.name} 第 {number} 行格式错误") from None
                if start <= day <= end and (category is None or kind == category):
                    records.append({"date": day.isoformat(), "category": kind, "text": text.strip(),
                                    "source": f"{source.name}:{number}"})
    records.sort(key=lambda row: row["date"], reverse=True)
    if query.strip():
        records = ranker(records, query)
    return {"cat_name": cat_name, "as_of": end.isoformat(), "status": "ok" if records else "no_data",
            "records": records[:limit]}

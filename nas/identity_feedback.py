"""Persist numbered WeChat detections and export human-confirmed identity crops."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
import time
import unicodedata
from zipfile import ZipFile


FORMAT_HINT = "用空格分隔编号，名字紧跟对应编号，例如 1001 1002 cat_a 1003。"
NUMBER_OFFSET = 1000
CONFIRM_WINDOW = 24 * 3600


def confirmation_numbers(text):
    text = unicodedata.normalize("NFKC", text).strip()
    explicit = text.startswith("确认")
    if explicit:
        text = text.removeprefix("确认").lstrip(" :")
    if not re.fullmatch(r"#?[1-9][0-9]{3,11}(?:[\s,、]+#?[1-9][0-9]{3,11}){0,19}", text):
        return []
    return list(dict.fromkeys(int(value) for value in re.findall(r"[0-9]+", text)))


def frame_confirmation_number(text):
    normalized = unicodedata.normalize("NFKC", text).strip()
    match = re.fullmatch(r"(?:保存整图\s*[:：]?\s*)?#?F([1-9][0-9]{3,11})", normalized, re.I)
    return int(match[1]) if match else None


def configured_names(config):
    """配置中的分类 ID 为唯一落盘名，别名只用于输入。"""
    names = {key: key for key in config["classifier_names"]}
    aliases = dict(config.get("identity_aliases", {}))
    for alias, key in aliases.copy().items():
        if re.search(r"[\u4e00-\u9fff]", alias):
            try:
                from pypinyin import lazy_pinyin
            except ImportError as error:
                raise RuntimeError("请安装项目的 feedback 依赖以启用中文别名") from error
            aliases.setdefault("".join(lazy_pinyin(alias)), key)
    for alias, key in aliases.items():
        alias = unicodedata.normalize("NFKC", alias).strip().casefold()
        if key not in names or not alias or len(alias.split()) != 1 or alias.isdigit() or names.get(alias, key) != key:
            raise ValueError("身份别名冲突或分类 ID 无效")
        names[alias] = key
    return names


def identity_reply(text, names):
    text = unicodedata.normalize("NFKC", text).strip()
    numbers = confirmation_numbers(text)
    if numbers:
        return dict.fromkeys(numbers)
    if not re.match(r"^[1-9][0-9]{3,11} ", text):
        if re.match(r"^#?[0-9]{4,}(?![-/年])", text) or re.fullmatch(r"\S+\s*#?[0-9]{4,}", text):
            raise ValueError(FORMAT_HINT)
        return None
    requests, current = {}, None
    for token in text.split(" "):
        if re.fullmatch(r"[1-9][0-9]{3,11}", token):
            current = int(token)
            requests.setdefault(current, None)
            continue
        name = names.get(token.casefold())
        if current is None or not name or requests[current] not in (None, name):
            raise ValueError(f"标签未知、格式错误或编号冲突。{FORMAT_HINT}")
        requests[current] = name
        current = None
    if len(requests) > 20:
        raise ValueError("一次最多处理 20 个编号。")
    return requests


@dataclass(frozen=True)
class Confirmation:
    number: int
    status: str
    identity: str | None = None


class FeedbackStore:
    def __init__(self, root, identities=()):
        self.identities = dict(identities) if isinstance(identities, dict) else {name: name for name in identities}
        if any(not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", name) for name in self.identities.values()):
            raise ValueError("Invalid identity id")
        self.root = Path(root)

    @contextmanager
    def _open(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.root / "feedback.sqlite3", timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY, camera TEXT NOT NULL, captured_at TEXT NOT NULL,
                    video_id TEXT NOT NULL, expires_at REAL NOT NULL, jpeg BLOB
                );
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER NOT NULL REFERENCES frames(id),
                    identity TEXT, id_conf REAL NOT NULL, det_conf REAL NOT NULL, box TEXT NOT NULL,
                    crop TEXT
                );
            """)
            with db:
                yield db

    def add_frame(self, *, camera, captured_at, video_id, jpeg, detections, include_frame_number=False):
        with self._open() as db:
            frame = db.execute(
                "INSERT INTO frames(camera,captured_at,video_id,expires_at,jpeg) VALUES (?,?,?,?,?)",
                (camera, captured_at, video_id, time.time() + CONFIRM_WINDOW, jpeg),
            ).lastrowid
            numbers = []
            for item in detections:
                box = [int(value) for value in item["xyxy"]]
                identity = self.identities.get(item["identity"])
                number = db.execute(
                    "INSERT INTO detections(frame_id,identity,id_conf,det_conf,box) VALUES (?,?,?,?,?)",
                    (frame, identity, item["id_conf"], item["det_conf"], json.dumps(box)),
                ).lastrowid
                numbers.append(number + NUMBER_OFFSET)
            return (frame + NUMBER_OFFSET, numbers) if include_frame_number else numbers

    def save_review_frame(self, number, directory):
        """Persist the camera JPEG without the numbering and detector overlays."""
        directory = Path(directory)
        stem = f"wechat-frame-F{number}"
        image = directory / "images" / (stem + ".jpg")
        manifest = directory / "images" / (stem + ".json")
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            if image.is_file() and manifest.is_file():
                return "duplicate"
            row = db.execute("SELECT * FROM frames WHERE id=?", (number - NUMBER_OFFSET,)).fetchone()
            if row is None:
                return "missing"
            if row["jpeg"] is None or row["expires_at"] <= time.time():
                return "expired"
            image.parent.mkdir(parents=True, exist_ok=True)
            tmp = image.with_suffix(".jpg.tmp")
            tmp.write_bytes(row["jpeg"])
            tmp.replace(image)
            tmp = manifest.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({
                "label": f"F{number}", "image": image.name, "camera": row["camera"],
                "captured_at": row["captured_at"], "video_id": row["video_id"],
                "sha256": sha256(row["jpeg"]).hexdigest(),
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(manifest)
            return "saved"

    def prune(self):
        with self._open() as db:
            db.execute("UPDATE frames SET jpeg=NULL WHERE expires_at <= ? AND jpeg IS NOT NULL", (time.time(),))

    def confirm(self, numbers, identity=None):
        if identity is not None and len(numbers) != 1:
            raise ValueError(FORMAT_HINT)
        return self.confirm_batch(dict.fromkeys(numbers, identity))

    def confirm_batch(self, requests):
        """同一条消息中每个编号独立取模型身份或人工指定身份。"""
        resolved = {}
        for number, name in requests.items():
            resolved[number] = self.identities.get(name) if name is not None else None
            if name is not None and resolved[number] is None:
                raise ValueError(FORMAT_HINT)
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            results = []
            for number, identity in resolved.items():
                item = db.execute(
                    """SELECT d.*, f.jpeg, f.expires_at FROM detections d
                       JOIN frames f ON f.id=d.frame_id WHERE d.id=?""",
                    (number - NUMBER_OFFSET,),
                ).fetchone()
                if item is None:
                    result = Confirmation(number, "missing")
                elif item["crop"] and (identity is None or identity == Path(item["crop"]).parent.name):
                    result = Confirmation(number, "duplicate", Path(item["crop"]).parent.name)
                elif item["expires_at"] <= time.time() or item["jpeg"] is None:
                    result = Confirmation(number, "expired")
                elif identity is None and not item["identity"]:
                    result = Confirmation(number, "unknown")
                else:
                    name = identity or item["identity"]
                    relative = Path("confirmed") / name / f"identity__wechat__{number}.jpg"
                    target = self.root / relative
                    if item["crop"]:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        previous = self.root / item["crop"]
                        db.execute("UPDATE detections SET crop=? WHERE id=?", (relative.as_posix(), item["id"]))
                        previous.replace(target)
                        try:
                            db.commit()
                        except sqlite3.Error:
                            target.replace(previous)
                            raise
                        result = Confirmation(number, "corrected", name)
                    elif self._crop(item, target):
                        db.execute("UPDATE detections SET crop=? WHERE id=?", (relative.as_posix(), item["id"]))
                        result = Confirmation(number, "saved", name)
                    else:
                        result = Confirmation(number, "too_small")
                results.append(result)
            return results

    @staticmethod
    def _crop(item, path):
        from PIL import Image

        with Image.open(BytesIO(item["jpeg"])) as image:
            x1, y1, x2, y2 = json.loads(item["box"])
            dx, dy = (x2 - x1) * .12, (y2 - y1) * .12
            box = (max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                   min(image.width, int(x2 + dx)), min(image.height, int(y2 + dy)))
            if min(box[2] - box[0], box[3] - box[1]) < 10:
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            image.convert("RGB").crop(box).save(temporary, format="JPEG", quality=95)
            temporary.replace(path)
            return True

    def export(self, output):
        with self._open() as db, ZipFile(output, "w") as archive:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                """SELECT d.id, d.identity, d.crop, d.id_conf, d.det_conf,
                          f.camera, f.captured_at, f.video_id FROM detections d
                   JOIN frames f ON f.id=d.frame_id WHERE d.crop IS NOT NULL ORDER BY d.id"""
            ).fetchall()
            manifest = []
            for row in rows:
                at = datetime.fromisoformat(row["captured_at"])
                number = row["id"] + NUMBER_OFFSET
                archive.write(self.root / row["crop"], row["crop"])
                manifest.append({
                    "image": row["crop"], "identity": Path(row["crop"]).parent.name, "model_identity": row["identity"], "video_id": row["video_id"],
                    "sample_source": f"wechat-{row['camera']}-{at:%Y%m%d}-{number}",
                    "camera": row["camera"], "captured_at": row["captured_at"], "number": number,
                    "id_confidence": row["id_conf"], "det_confidence": row["det_conf"],
                })
            archive.writestr("manifest.json", json.dumps({"items": manifest}, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    options = parser.parse_args()
    FeedbackStore(options.directory).export(sys.stdout.buffer)

"""加载配置并强制执行录像只读、结果目录隔离。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib


class ConfigurationError(ValueError):
    """配置不安全或不完整。"""


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class AppConfig:
    surveillance_root: Path
    workspace_root: Path
    database_path: Path
    extensions: tuple[str, ...]
    minimum_file_age_seconds: int
    probe_timeout_seconds: int
    timezone: str

    def validate(self) -> "AppConfig":
        source = self.surveillance_root.resolve(strict=False)
        workspace = self.workspace_root.resolve(strict=False)
        database = self.database_path.resolve(strict=False)

        if source == workspace:
            raise ConfigurationError("录像目录和工作目录不能相同")
        if _is_relative_to(workspace, source):
            raise ConfigurationError("工作目录不能位于原始录像目录内")
        if not _is_relative_to(database, workspace):
            raise ConfigurationError("数据库必须位于小猫 Agent 工作目录内")
        if self.minimum_file_age_seconds < 0:
            raise ConfigurationError("minimum_file_age_seconds 不能为负数")
        if self.probe_timeout_seconds <= 0:
            raise ConfigurationError("probe_timeout_seconds 必须大于0")
        if not self.extensions:
            raise ConfigurationError("至少需要一种录像扩展名")
        return self


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    paths = raw.get("paths") or {}
    scan = raw.get("scan") or {}
    try:
        source = Path(paths["surveillance_root"]).expanduser()
        workspace = Path(paths["workspace_root"]).expanduser()
    except KeyError as error:
        raise ConfigurationError(f"缺少配置字段：paths.{error.args[0]}") from error

    database_raw = Path(paths.get("database", "data/cat-observer.sqlite3"))
    database = database_raw if database_raw.is_absolute() else workspace / database_raw
    extensions = tuple(
        sorted(
            {
                value.lower() if str(value).startswith(".") else f".{str(value).lower()}"
                for value in scan.get("extensions", [".mp4"])
            }
        )
    )
    return AppConfig(
        surveillance_root=source,
        workspace_root=workspace,
        database_path=database,
        extensions=extensions,
        minimum_file_age_seconds=int(scan.get("minimum_file_age_seconds", 90)),
        probe_timeout_seconds=int(scan.get("probe_timeout_seconds", 30)),
        timezone=str(scan.get("timezone", "Asia/Hong_Kong")),
    ).validate()


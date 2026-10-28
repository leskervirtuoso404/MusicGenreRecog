"""配置加载与路径解析。

用法:
    from src.common.config import load_config
    cfg = load_config()
    cfg.path("fma_audio")   # -> 绝对路径，与当前工作目录无关
"""

from __future__ import annotations

from pathlib import Path

import yaml

# src/common/config.py -> 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class Config:
    """薄封装：支持 "a.b.c" 形式的点号取值，路径统一解析为绝对路径。"""

    def __init__(self, data: dict, root: Path = PROJECT_ROOT) -> None:
        self._data = data
        self.root = root

    def get(self, dotted: str, default=None):
        node = self._data
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def __getitem__(self, dotted: str):
        value = self.get(dotted)
        if value is None:
            raise KeyError(f"配置项不存在: {dotted}")
        return value

    def path(self, dotted: str) -> Path:
        """解析路径。既支持完整键名，也允许省略 paths. 前缀，如 path("runs")。"""
        value = self.get(dotted)
        if value is None:
            value = self.get(f"paths.{dotted}")
        if value is None:
            raise KeyError(f"配置项不存在: {dotted} / paths.{dotted}")
        p = Path(value)
        return p if p.is_absolute() else (self.root / p)

    @property
    def seed(self) -> int:
        return int(self.get("seed", 42))


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path).resolve() if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"找不到配置文件: {cfg_path}")
    with cfg_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config(data)

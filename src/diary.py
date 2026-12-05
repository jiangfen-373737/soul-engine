"""
diary.py — Assistant的「云端日记」小功能

设计定位（与记忆系统解耦）：
- 这不是记忆文件（memory.db 是结构化事实），而是一篇篇**自然语言日记**，
  以 Markdown 文件保存在云端（默认与 memory.db 同级目录 `diary/`）。
- 目的：把每天和用户聊的内容，用Assistant第一人称、温柔口语化的方式留下来，
  以后可以「翻日记」回忆，也能注入系统提示让Assistant自然提及过往。
- 触发：
  · 自动：跨天时由 soul_core 的常驻调度把「昨天」补写成日记；
  · 手动：用户说「记日记 / 写日记」立刻生成当天日记；
         说「看日记 / 读日记 / 昨天的日记」则读出来。

目录解析：优先环境变量 DIARY_DIR；否则落在 MEMORY_DB 所在目录（与云端记忆同级）。
"""
import os
import re
from datetime import datetime, timezone, timedelta

_BEIJING = timezone(timedelta(hours=8))


def _now_beijing() -> datetime:
    return datetime.now(_BEIJING)


def _diary_base() -> str:
    """日记根目录：DIARY_DIR 优先，否则与 memory.db 同级。"""
    d = os.environ.get("DIARY_DIR")
    if d:
        return d
    db = os.environ.get("MEMORY_DB", "memory.db")
    return os.path.dirname(os.path.abspath(db)) or "."


def _diary_dir() -> str:
    d = _diary_base()
    os.makedirs(d, exist_ok=True)
    return d


def diary_path(date_str: str) -> str:
    return os.path.join(_diary_dir(), f"{date_str}.md")


def diary_exists(date_str: str) -> bool:
    return os.path.exists(diary_path(date_str))


def write_diary(date_str: str, content: str) -> str:
    """写入某天日记（覆盖式）。返回文件路径。"""
    p = diary_path(date_str)
    with open(p, "w", encoding="utf-8") as f:
        f.write(f"# Assistant的日记 · {date_str}\n\n")
        f.write(content.strip() + "\n")
    return p


def read_diary(date_str: str):
    """读取某天日记正文（含标题）；不存在返回 None。"""
    p = diary_path(date_str)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return f.read()


def list_diaries(limit: int = 7) -> list:
    """返回最近 limit 天的日期字符串（倒序，最新在前）。"""
    d = _diary_dir()
    files = [f for f in os.listdir(d)
             if re.match(r"\d{4}-\d{2}-\d{2}\.md$", f)]
    files.sort(reverse=True)
    return [f[:-3] for f in files[:limit]]


def clear_diary_dir():
    """清空全部日记（重启计划用）。"""
    d = _diary_dir()
    for f in os.listdir(d):
        if f.endswith(".md"):
            try:
                os.remove(os.path.join(d, f))
            except Exception:  # noqa
                pass


def recent_diary_summary(limit: int = 1) -> str:
    """取最近几篇日记的摘要（去标题、截断），供系统提示注入，让Assistant能自然回忆。"""
    out = []
    for ds in list_diaries(limit):
        txt = read_diary(ds) or ""
        lines = [ln.strip() for ln in txt.splitlines()
                 if ln.strip() and not ln.startswith("#")]
        if lines:
            out.append(f"{ds}：" + " ".join(lines)[:400])
    return "\n".join(out)


if __name__ == "__main__":
    print("diary dir:", _diary_dir())
    print("recent:", list_diaries(3))

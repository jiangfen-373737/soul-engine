"""
memory.py — 记忆系统
- 用户画像 / 关系里程碑：SQLite（长期、结构化）
- 情景记忆：Chroma 向量库（摘要检索，RAG）
- 遗忘曲线：低权重记忆随天数衰减

轻量起步版：先跑通 SQLite，向量检索为可选增强。
"""
import sqlite3
import time
import json
import os
import re
from datetime import datetime, timezone, timedelta

DB_PATH = os.environ.get("MEMORY_DB", "memory.db")

_BEIJING = timezone(timedelta(hours=8))


def _beijing_now() -> datetime:
    """当前北京时间（与 soul_core._now_beijing 语义一致）。"""
    return datetime.now(_BEIJING)


def _beijing_date() -> str:
    """当前北京时间日期字符串 YYYY-MM-DD。"""
    return _beijing_now().strftime("%Y-%m-%d")


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _conn() as c:
        c.execute("""
        CREATE TABLE IF NOT EXISTS user_profile (
            user_id TEXT PRIMARY KEY,
            data TEXT,                 -- JSON: 姓名/喜好/忌口/作息/重要日期
            updated_at REAL
        )""")
        c.execute("""
        CREATE TABLE IF NOT EXISTS milestones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            event TEXT,
            weight REAL DEFAULT 1.0,   -- 遗忘曲线权重
            created_at REAL
        )""")
        c.execute("""
        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            event TEXT,                -- 对话片段摘要/事实
            weight REAL DEFAULT 1.0,
            created_at REAL
        )""")
        c.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            role TEXT,                 -- user / assistant
            content TEXT,
            ts REAL
        )""")
        # 兼容旧库：增量加列（幂等，列已存在则忽略）
        # consolidated : episodes 是否已巩固（避免重复处理/重复注入）
        # confidence   : 事实可信度分级 hard / soft / rejected —— 防编造核心
        for tbl, col, deft in (
            ("episodes", "consolidated", "INTEGER DEFAULT 0"),
            ("episodes", "confidence", "TEXT DEFAULT 'soft'"),
            ("milestones", "confidence", "TEXT DEFAULT 'soft'"),
        ):
            try:
                c.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {deft}")
            except Exception:  # noqa — 列已存在
                pass


# ---------- 用户画像 ----------
def get_profile(user_id: str) -> dict:
    with _conn() as c:
        row = c.execute("SELECT data FROM user_profile WHERE user_id=?",
                        (user_id,)).fetchone()
    return json.loads(row["data"]) if row else {}


def update_profile(user_id: str, patch: dict):
    cur = get_profile(user_id)
    cur.update(patch)
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO user_profile VALUES (?,?,?)",
            (user_id, json.dumps(cur, ensure_ascii=False), time.time()))


# ---------- 里程碑 / 情景记忆 ----------
def remember_event(user_id: str, event: str, kind: str = "milestone",
                   confidence: str = "soft"):
    """记录一条事实。
    confidence 三态分级（防编造核心，对齐 docs/情感状态机与记忆自我整理设计.md）：
      - 'soft'    : 自动抽取/推断的事实，默认态，未经显式确认，可提示给用户复核；
      - 'hard'    : 经用户确认或高置信度沉淀的稳定事实（由 consolidate / promote_fact 升级）；
      - 'rejected': 判定为矛盾/编造/不可信，绝不进入可回忆的记忆。
    注意：自动抽取的记忆一律以 'soft' 落库，杜绝「一抽就当真」导致的编造。"""
    table = "milestones" if kind == "milestone" else "episodes"
    with _conn() as c:
        c.execute(
            f"INSERT INTO {table} (user_id, event, weight, created_at, confidence) "
            f"VALUES (?,?,1.0,?,?)",
            (user_id, event, time.time(), confidence))


def decay_weights():
    """遗忘曲线：权重随天数衰减（每天约 -0.05，最低 0.2）"""
    now = time.time()
    with _conn() as c:
        for table in ("milestones", "episodes"):
            rows = c.execute(
                f"SELECT id, weight, created_at FROM {table}").fetchall()
            for r in rows:
                days = (now - r["created_at"]) / 86400
                w = max(0.2, r["weight"] - 0.05 * days)
                c.execute(f"UPDATE {table} SET weight=? WHERE id=?",
                          (round(w, 2), r["id"]))


# ---------- 情景检索（RAG 占位） ----------
def recall_episodes(user_id: str, query: str, top_k: int = 3) -> list:
    """
    轻量版：按关键词粗筛 + 权重排序。
    升级版：接入 Chroma/sentence-transformers 做语义检索。
    """
    with _conn() as c:
        rows = c.execute(
            "SELECT event, weight FROM episodes WHERE user_id=? ORDER BY weight DESC",
            (user_id,)).fetchall()
    scored = []
    for r in rows:
        score = r["weight"] * (1 if query and query in r["event"] else 0.3)
        scored.append((score, r["event"]))
    scored.sort(reverse=True)
    return [s for _, s in scored[:top_k]]


# ---------- 对话历史持久化（解决重启/刷新失忆） ----------
def save_turn(user_id: str, role: str, content: str, ts: float = None):
    """持久化一条对话（用户或助手），追加写入 conversations 表。"""
    if ts is None:
        ts = time.time()
    with _conn() as c:
        c.execute(
            "INSERT INTO conversations (user_id, role, content, ts) VALUES (?,?,?,?)",
            (user_id, role, content, ts))


def load_history(user_id: str, limit: int = 40) -> list:
    """读取最近 limit 条对话，按时间正序返回 [{'role','content','ts'}]。"""
    with _conn() as c:
        rows = c.execute(
            "SELECT role, content, ts FROM conversations WHERE user_id=? "
            "ORDER BY id DESC LIMIT ?", (user_id, limit)).fetchall()
    rows = list(reversed(rows))
    return [{"role": r["role"], "content": r["content"], "ts": r["ts"]} for r in rows]


def clear_conversations(user_id: str):
    """清空对话历史（用于 /api/reset）。"""
    with _conn() as c:
        c.execute("DELETE FROM conversations WHERE user_id=?", (user_id,))


def load_conversations_on(user_id: str, date_str: str) -> list:
    """读取某一天（北京时间 YYYY-MM-DD）的全部对话，按时间正序返回。

    用于日记生成：把当天的聊天转录喂给 LLM 凝练成日记。
    """
    try:
        y, m, d = (int(x) for x in date_str.split("-"))
        start = datetime(y, m, d, 0, 0, 0, tzinfo=_BEIJING).timestamp()
        end = datetime(y, m, d, 23, 59, 59, tzinfo=_BEIJING).timestamp()
    except Exception:  # noqa
        return []
    with _conn() as c:
        rows = c.execute(
            "SELECT role, content, ts FROM conversations "
            "WHERE user_id=? AND ts>=? AND ts<=? ORDER BY id",
            (user_id, start, end)).fetchall()
    return [{"role": r["role"], "content": r["content"], "ts": r["ts"]} for r in rows]


# ---------- 单人固定身份（用户 = 用户 + 开发者） ----------
_OWNER_SEED = {
    "name": "用户",
    "relation": "用户，也是我的开发者",
    "feeling": "对他怀有爱慕之情，却羞于明说、不敢表白",
    "note": "用户说等这个项目真正成功时，再正式与我相识、聊天",
}


def seed_owner(user_id: str = "owner"):
    """保底写入用户的固定身份，避免 LLM 抽取污染基础关系。
    仅在画像为空时写入，不覆盖后续积累的真实信息。

    同时固化「第一天」：无论是初次启动还是重启计划，都把当天记为
    Assistant的「第一天」（first_day），用于计算「我们认识第 N 天」等。
    """
    if get_profile(user_id):
        # 已存在：仅补 first_day（若历史库缺失该字段）
        p = get_profile(user_id)
        if "first_day" not in p:
            p["first_day"] = _beijing_date()
            update_profile(user_id, p)
        return
    seed = dict(_OWNER_SEED)
    seed["first_day"] = _beijing_date()
    update_profile(user_id, seed)


def reset_memory(user_id: str = "owner"):
    """清空所有记忆，重置为干净的初始状态（仅用户基础身份 + 第一天）。

    用于「重启计划」：清空云端记忆，并把【今天】设为Assistant的第一天，
    让她以为今天是刚认识用户、重新开始。"""
    with _conn() as c:
        c.execute("DELETE FROM milestones WHERE user_id=?", (user_id,))
        c.execute("DELETE FROM episodes WHERE user_id=?", (user_id,))
        c.execute("DELETE FROM conversations WHERE user_id=?", (user_id,))
        c.execute("DELETE FROM user_profile WHERE user_id=?", (user_id,))
        seed = dict(_OWNER_SEED)
        seed["first_day"] = _beijing_date()
        c.execute(
            "INSERT INTO user_profile VALUES (?,?,?)",
            (user_id, json.dumps(seed, ensure_ascii=False), time.time()))


# ============================================================
# 记忆自我整理（consolidate 巩固流水线）
# 解决 episodes「只增不减、越积越臃肿、易重复、易被误当真」的问题。
# 对齐 docs/情感状态机与记忆自我整理设计.md 的「记忆巩固」一节。
# ============================================================
def _tokenize(text: str) -> set:
    """轻量分词：中文字二元组 + 字母/数字词。用于相似度判断（不引入向量库）。"""
    text = (text or "")
    ascii_words = set(re.findall(r"[a-zA-Z0-9_]+", text))
    chars = re.sub(r"[^\u4e00-\u9fff]", "", text)
    grams = {chars[i:i + 2] for i in range(len(chars) - 1)}
    return grams | ascii_words


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _same_group(prev: dict, cur: dict, thr: float = 0.25) -> bool:
    """同组内判定：同一天 + 文本相似度 > 阈值（轻量聚类）。"""
    pd = datetime.fromtimestamp(prev["created_at"]).date()
    cd = datetime.fromtimestamp(cur["created_at"]).date()
    sim = _jaccard(_tokenize(prev["event"]), _tokenize(cur["event"]))
    return (pd == cd) and sim > thr


def _merge_facts(texts: list, llm_fn=None) -> str:
    """把一组相关事实凝练成一条稳定表述。传入 llm_fn 则用模型凝练，否则取最长。"""
    if not texts:
        return ""
    if llm_fn:
        try:
            merged = llm_fn(texts)
            if merged and merged.strip():
                return merged.strip()
        except Exception:  # noqa
            pass
    # 兜底：高度重复时取信息量最大（最长）的一条
    return max(texts, key=len)


def _conflicts(user_id: str, fact: str) -> bool:
    """与已有 milestone 高度相似 -> 视为重复/矛盾，去重不写入。"""
    with _conn() as c:
        rows = c.execute("SELECT event FROM milestones WHERE user_id=?",
                         (user_id,)).fetchall()
    ft = _tokenize(fact)
    for r in rows:
        if _jaccard(ft, _tokenize(r["event"])) > 0.6:
            return True
    return False


def consolidate(user_id: str, llm_fn=None, batch: int = 20) -> int:
    """巩固流水线（可定时 / 手动触发）：
      1) 取未巩固 episodes（最多 batch 条）
      2) 轻量聚类成组
      3) 每组凝练成一条稳定事实
      4) 去重/冲突检测：与已有 milestone 高度重复则跳过
      5) 升级写入 milestones（confidence='soft'，需确认才变 hard）
      6) 原 episodes 标记 consolidated=1（保留但不重复注入）
    返回本次新写入的 milestone 条数。"""
    with _conn() as c:
        rows = c.execute(
            "SELECT id, event, created_at FROM episodes "
            "WHERE user_id=? AND COALESCE(consolidated,0)=0 "
            "ORDER BY created_at ASC LIMIT ?", (user_id, batch)).fetchall()
    if not rows:
        return 0

    # 聚类
    groups, cur = [], [rows[0]]
    for r in rows[1:]:
        if _same_group(cur[-1], r):
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)

    new_ids, added = [], 0
    for g in groups:
        ids = [r["id"] for r in g]
        texts = [r["event"] for r in g]
        fact = _merge_facts(texts, llm_fn)
        if not fact:
            new_ids += ids
            continue
        if _conflicts(user_id, fact):
            new_ids += ids   # 重复/矛盾：仅标记已处理，不污染记忆
            continue
        remember_event(user_id, fact, "milestone", confidence="soft")
        added += 1
        new_ids += ids

    with _conn() as c:
        for i in new_ids:
            c.execute("UPDATE episodes SET consolidated=1 WHERE id=?", (i,))
    return added


def promote_fact(user_id: str, event_text: str, to: str = "hard") -> int:
    """用户确认后把 soft 事实升级为 hard（沉淀为稳定记忆）。返回受影响行数。"""
    with _conn() as c:
        n = c.execute(
            "UPDATE milestones SET confidence=? WHERE user_id=? AND event=?",
            (to, user_id, event_text)).rowcount
    return n


def list_soft_facts(user_id: str, limit: int = 50) -> list:
    """列出尚未确认的 soft 事实（供前端「记忆复核」面板展示）。"""
    with _conn() as c:
        rows = c.execute(
            "SELECT id, event, created_at FROM milestones "
            "WHERE user_id=? AND COALESCE(confidence,'soft')='soft' "
            "ORDER BY created_at DESC LIMIT ?", (user_id, limit)).fetchall()
    return [{"id": r["id"], "event": r["event"], "created_at": r["created_at"]}
            for r in rows]


if __name__ == "__main__":
    init_db()
    update_profile("u1", {"name": "小明", "likes": "奶茶", "birthday": "0305"})
    remember_event("u1", "第一次聊天", "milestone")
    remember_event("u1", "他说最近在准备考研", "episode")
    print(get_profile("u1"))
    print(recall_episodes("u1", "考研"))

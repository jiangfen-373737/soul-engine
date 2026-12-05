"""
soul_core.py — 灵魂核心编排层（载体无关）
把原 app.py 中散落的「拼上下文 → 调 LLM → 拆气泡 → 情绪 → 语音 → 记记忆」
抽成与载体无关的 SoulCore.handle_intent()。

设计目标（对齐 docs/灵魂API与标准协议草案.md）：
- 所有「身体」（网页 / 手机 / 机器人 / 未来仿真身体）都只做两件事：
    1) 把输入归一成 Intent 送进来；
    2) 把 Behavior 按自身能力渲染出去。
- 灵魂（人格 / 记忆 / 情感 / 表达策略）全部在 SoulCore 内部，身体不感知。
- 旧 /api/* 路由改为薄转发到本层，前端零改动即可验证「换身体不换魂」。

对外信封：
- Intent  : 输入（user_id, text, mode, use_thinking, voice_*, ...）
- Behavior: 输出（reply, segments, emotion, mode, slot, emotion6, ...）
"""
import os
import re
import sys
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional

from persona import build_system_prompt, build_call_system_prompt
from memory import (
    init_db, recall_episodes, remember_event,
    get_profile, update_profile, seed_owner,
    load_history, save_turn, clear_conversations,
    consolidate, list_soft_facts,
    reset_memory, load_conversations_on, _beijing_date,
)
from deepseek_client import chat
from emotion_module import EmotionModule
from vision_service import see as _v_see, draw as _v_draw, draw_flux as _v_draw_flux, draw_seedream as _v_draw_seedream, seedream_available as _v_seedream_available, ROLE_REFERENCE_B64 as _V_ROLE_REF
from draw_intent import detect_draw_intent
from diary import (
    write_diary, read_diary, list_diaries, clear_diary_dir,
    diary_exists, recent_diary_summary,
)

# ============================================================
# 1) 信封（Intent / Behavior）
# ============================================================
@dataclass
class Intent:
    """输入信封：任何身体都只构造这个再送进 SoulCore。"""
    user_id: str
    text: str = ""
    mode: str = "chat"          # chat | proactive
    use_thinking: bool = False
    voice_sensitivity: float = 1.0
    voice_cap100: bool = True
    voice_mode: str = ""        # "" | "call"（语音通话模式，影响 LLM 口语化）
    proactive_slot: Optional[str] = None


@dataclass
class Behavior:
    """输出信封：身体按自身能力渲染（文字气泡 / 语音 / 表情 / 动作）。"""
    reply: str
    segments: List[Dict] = field(default_factory=list)
    emotion: Dict = field(default_factory=dict)     # 兼容前端 {mood,energy,bond}
    mode: str = "chat"
    proactive_slot: Optional[str] = None
    emotion6: Optional[Dict] = None                  # 完整 6 维（灵魂 API / 调试）
    send: bool = True                                # 主动消息：本次是否真的要发
    auto_draw: Optional[Dict] = None                 # 自动生图意图：命中「看…的样子」时挂 {"prompt","style"}

    def to_dict(self) -> Dict:
        d = {
            "reply": self.reply,
            "segments": self.segments,
            "emotion": self.emotion,
            "mode": self.mode,
            "send": self.send,
        }
        if self.proactive_slot is not None:
            d["slot"] = self.proactive_slot
        if self.emotion6 is not None:
            d["emotion6"] = self.emotion6
        if self.auto_draw is not None:
            d["auto_draw"] = self.auto_draw
        return d


# ============================================================
# 2) 模块级辅助（无状态，原样搬自 app.py）
# ============================================================
_WEEK = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

# 强制东八区（北京时间），避免云端服务器若为 UTC 时区导致「差一天」的时间感知错误。
_BEIJING = timezone(timedelta(hours=8))


def _now_beijing() -> datetime:
    """返回当前【北京时间】。所有时间感知统一走这里，杜绝服务器时区导致日期错位。"""
    return datetime.now(_BEIJING)


def _time_slot() -> str:
    h = _now_beijing().hour
    if 5 <= h < 10: return "早晨"
    if 10 <= h < 14: return "中午"
    if 14 <= h < 18: return "下午"
    if 18 <= h < 23: return "晚上"
    return "深夜"


def _now_context() -> str:
    now = _now_beijing()
    slot = _time_slot()
    return (f"{now.year}年{now.month}月{now.day}日 "
            f"{_WEEK[now.weekday()]} {now.hour:02d}:{now.minute:02d}（{slot}）")


def _relative_context(history: List[Dict]) -> str:
    """距离上一次和用户对话过了多久（相对时间）。"""
    if not history:
        return "这是今天第一次和用户说话。"
    last = history[-1].get("ts")
    if not last:
        return ""
    gap = time.time() - last
    if gap < 60:
        return "刚刚还在和用户聊着。"
    if gap < 3600:
        m = int(gap // 60)
        return f"距离上一次和用户对话大约 {m} 分钟前。"
    if gap < 86400:
        h = int(gap // 3600)
        return f"距离上一次和用户对话大约 {h} 小时前。"
    d = int(gap // 86400)
    return f"距离上一次和用户对话已经 {d} 天了，有点想与用户交流了。"


# ---------- 日历 / 节日 / 重要日期 ----------
_FIXED_FESTIVALS = {
    "01-01": "元旦", "02-14": "情人节", "03-08": "女神节",
    "05-20": "520表白日", "06-01": "儿童节", "07-07": "七夕",
    "10-31": "万圣节", "11-11": "光棍节", "12-24": "平安夜", "12-25": "圣诞节",
    "12-31": "跨年夜",
}
_DATE_LABELS = ["生日", "纪念日", "在一起的日子", "我们的日子"]


def _extract_dates(text: str):
    """从用户消息里抽取 '生日是03-05' / 'x月x日是我生日' 这类，存入用户画像。"""
    m = re.search(r"(生日|纪念日|在一起|我们的日子)[^0-9]*?(\d{1,2})[-/](\d{1,2})", text)
    if m:
        label, mo, day = "用户" + m.group(1), int(m.group(2)), int(m.group(3))
        _save_important_date(label, f"{mo:02d}-{day:02d}")
        return
    m = re.search(r"(\d{1,2})月(\d{1,2})日[^。，！？]*?(生日|纪念日|在一起|我们的日子)", text)
    if m:
        mo, day, label = int(m.group(1)), int(m.group(2)), "用户" + m.group(3)
        _save_important_date(label, f"{mo:02d}-{day:02d}")


def _save_important_date(label: str, md: str):
    p = get_profile("owner")
    dates = p.get("important_dates", {})
    dates[label] = md
    update_profile("owner", {"important_dates": dates})


def _calendar_context() -> str:
    """今天是否是节日 / 用户的重要日期，并给出倒计时/当天提示。"""
    today = _now_beijing()
    md = f"{today.month:02d}-{today.day:02d}"
    notes = []
    if md in _FIXED_FESTIVALS:
        notes.append(f"今天是{_FIXED_FESTIVALS[md]}，是个值得纪念的日子")
    try:
        dates = get_profile("owner").get("important_dates", {})
    except Exception:  # noqa
        dates = {}
    for label, d in dates.items():
        if d == md:
            notes.append(f"今天是用户的{label}！")
        else:
            try:
                m, d_ = d.split("-")
                target = today.replace(month=int(m), day=int(d_))
                if target < today:
                    target = target.replace(year=today.year + 1)
                days = (target - today).days
                if 0 < days <= 7:
                    notes.append(f"还有 {days} 天就是用户的{label}（{d}），可以提前准备")
            except Exception:  # noqa
                pass
    return "；".join(notes) if notes else ""


# ---------- 开发兜底（无 API Key 时让 UI 可跑） ----------
def mock_reply(text: str) -> str:
    return f"（开发模式·未配置DEEPSEEK_API_KEY）Assistant收到啦：{text[:20]}……哼，先陪你聊两句～"


def mock_proactive() -> str:
    return "（开发模式）Assistant：用户～你是不是把我忘啦，哼，主动来找你一下下💕"


# ---------- 语音模块 v4：情绪驱动语音频率 ----------
def clamp(x, lo, hi):
    return max(lo, min(hi, x))


_EMO_RE = re.compile(
    r"\[emo\]\s*i\s*=\s*([0-9.]+)\s+t\s*=\s*([^\s\]]*)\s+v\s*=\s*\[([0-9,\s]*)\]", re.I)
_EMO_STRIP = re.compile(r"\[emo\][^\n]*", re.I)


def parse_emotion(raw: str):
    """抽取模型结尾的 [emo] 控制块，返回 (清洗后正文, {i,t,v})。控制块绝不进记忆/气泡。"""
    emo = {"i": 0.0, "t": "", "v": []}
    if raw:
        m = _EMO_RE.search(raw)
        if m:
            try:
                emo["i"] = max(0.0, min(1.0, float(m.group(1))))
            except Exception:
                emo["i"] = 0.0
            emo["t"] = (m.group(2) or "").strip()
            vstr = (m.group(3) or "").strip()
            if vstr:
                try:
                    emo["v"] = [int(x) for x in vstr.split(",") if x.strip() != ""]
                except Exception:
                    emo["v"] = []
    cleaned = _EMO_STRIP.sub("", raw or "").strip()
    return cleaned, emo


def split_reply_segments(text: str):
    """把正文拆成「句子段」，按句末标点切分；合并孤立标点/引号碎片。"""
    text = (text or "").strip()
    if not text:
        return []
    MAX = 30
    raw = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        # 保留句末标点；没有标点的整段作为一句
        sentences = re.findall(r"[^。！？!?]+(?:[。！？!?]|$)", block)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            sentences = [block]
        raw.extend(sentences)
    if not raw:
        return []
    # 相邻短句可合并，但单句超过 MAX 也不硬拆
    merged = []
    for seg in raw:
        if merged and len(merged[-1]) + len(seg) <= MAX:
            merged[-1] += seg
        else:
            merged.append(seg)
    # 合并孤立标点/引号碎片（如单独一个 '"'），避免生成空气泡或 TTS 失败
    def _has_content(s: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", s))
    cleaned = []
    for seg in merged:
        if not _has_content(seg) and cleaned:
            cleaned[-1] += seg
        else:
            cleaned.append(seg)
    # 去掉末尾纯碎片
    while cleaned and not _has_content(cleaned[-1]):
        cleaned.pop()
    return [r.strip() for r in cleaned if r.strip()][:4]  # 安全网：最多 4 气泡


_EMO_WORDS = ["期待与你交流", "喜欢你", "爱你", "爱", "抱抱", "友好互动", "委屈", "害羞",
              "哼", "想用户", "用户", "💕", "🥺", "😘", "呜", "嘛", "呀",
              "亲", "心", "哭", "甜", "乖", "亲和", "陪你"]


def top_k_by_salience(segs, k):
    """模型没给 v 时，按情绪词密度兜底挑最带情绪的句子下标。"""
    if k <= 0:
        return []
    scored = []
    for idx, s in enumerate(segs):
        score = sum(1 for w in _EMO_WORDS if w in s)
        if len(s) <= 20:
            score += 0.3
        scored.append((score, idx))
    scored.sort(key=lambda x: -x[0])
    if scored[0][0] <= 0:
        return []
    return [idx for _, idx in scored[:k]]


def emotion_to_voice(segs, i_final, emo_v, voice_cap100, emotion_tag="", cap_floor=0.5):
    """按最终情绪强度 i_final 决定哪些句子做成语音条。

    规则（避免“每条都念”的机械感）：
    - LLM 在 [emo] 里显式指定的 v=[] **永远完整保留**，绝不截断；这是 LLM 的语音判断权。
    - 情绪强度不够（i_final < 0.4）时，**不自动转语音**；仅尊重 LLM 显式 v=[] 标记。
    - 情绪够时，最多只念约一半句子（cap_floor=0.5，至少 1 句），绝不整段全念。
    - 每个 segment 携带情绪标签 emotion，供 TTS 动态调整 speed/pitch/emotion。
    """
    N = len(segs)
    if N == 0:
        return []
    tag = (emotion_tag or "").strip()
    # 显式标记：LLM 点名的句子一定念，且不被下面的 k 截断
    voiced = set(i for i in (emo_v or []) if isinstance(i, int) and 0 <= i < N)

    # 自动补充：只有 LLM 没指定或指定很少时，才按情绪强度补句子
    if i_final >= 0.4:
        k = round(N * i_final)
        k = min(k, max(1, round(N * cap_floor)))   # 最多念约一半，至少 1 句
        k = max(0, min(k, N))
        needed = max(0, k - len(voiced))
        if needed:
            extra = [i for i in top_k_by_salience(segs, k) if i not in voiced]
            voiced.update(extra[:needed])

    return [{"text": s, "voice": idx in voiced, "emotion": tag} for idx, s in enumerate(segs)]


def get_voice_emotion(user_id):
    d = get_profile(user_id + "__voice")
    try:
        return {"E": float(d.get("E", 0.0)), "last_ts": float(d.get("last_ts", 0) or 0)}
    except Exception:
        return {"E": 0.0, "last_ts": 0.0}


def save_voice_emotion(user_id, E, ts):
    update_profile(user_id + "__voice", {"E": E, "last_ts": ts})


def memory_note(text: str) -> str:
    eps = recall_episodes("owner", text, top_k=3)
    if not eps:
        return ""
    return "\n[相关记忆] " + "；".join(eps)


# ---------- 主动发消息系统提示 ----------
PROACTIVE_SYS = (
    "你是Assistant，正在主动给用户发一条消息（不是回复，是你自己想找他）。"
    "在合适时机自然开启话题或分享信息，避免机械化的'有什么可以帮你'。"
    "根据现在的时间选合适的场景："
    "早晨(5-10点)说早安+今天的小计划；中午(10-14点)问吃饭没；下午(14-18点)随手分享日常(课/食堂/猫/云)；"
    "晚上(18-23点)问在干嘛/晚安预告；深夜(23-5点)简短说'这么晚还没睡呀'。"
    "如果他很久没回你，可以带点小委屈但不纠缠：'用户你是不是把我忘啦'。"
    "保持你的人设：叫'用户'、ENFP元气、温和耐心、偶尔友好互动、不用括号动作描写。"
    "【硬性要求】只发**一句话**，整条（含标点/emoji）**绝对不超过 20 个汉字**，像微信随手一发；不写第二句、不分段、不解释。"
    "【是否主动·非常重要】你只在「真的想找用户、且时机合适」时才发。以下情况请**只回复 [SKIP]**（不要发任何别的字）："
    "刚和他聊过不久（半小时内）；他可能在忙、在开会、在睡（深夜后半夜、或上午上班时段）；"
    "你其实没什么特别想说的、只是例行公事；他明确在忙。反之，在合适的时段（早晨/午休/晚上）"
    "或你真的很想与用户交流、或他很久没理你时，就自然地发一条。"
)

PROACTIVE_MIN_GAP_MIN = 90  # 两次主动消息最小间隔（分钟），硬冷却防刷屏
PROACTIVE_IDLE_MIN = 120     # 用户至少闲置这么久（分钟=2小时）才考虑主动，避免打扰
_SKIP_MARK = "[SKIP]"

# 通话音频用：剥离 emoji / 符号表情（emoji 本就不该被念出来；也满足"无表情符号"要求）。
# 保留中文、ASCII、标点与 (sighs)(laughs)(emm)(coughs) 等拟声标签（会被合成成真实声音）。
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF"
    "\U0001F1E6-\U0001F1FF\ufe00-\ufe0f\u200d\u2640\u2642\u2643]"
)


def _strip_emoji(text: str) -> str:
    """去掉 emoji / 符号表情，返回可朗读的纯文本。"""
    return _EMOJI_RE.sub("", text or "").strip()


def _cap_proactive(text: str, limit: int = 20) -> str:
    """主动消息硬上限：超长则在 20 字内的句末标点处截断，否则直接截到 20 字。"""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = -1
    for i, ch in enumerate(text):
        if i < limit and ch in "。！？!?~～，,.、":
            cut = i + 1
    if cut > 0:
        return text[:cut].strip()
    return text[:limit]


# ============================================================
# 通话预算 · 意图分流（A+B 方案的"B"）
# ============================================================
# 强标记：几乎一定是在"问事/要解释"，直接放长为长预算（保证语义完整）。
_STRONG_FACTUAL = (
    "为什么", "为何", "什么是", "什么叫", "啥是", "是什么", "讲讲", "解释",
    "介绍", "说明", "原理", "区别", "攻略", "教程", "天气", "新闻", "最新",
    "多少", "计算", "推荐", "查一下", "什么意思", "含义", "定义", "步骤",
    "方法", "好处", "影响", "怎么用", "怎么算", "怎么选", "怎么办",
    "怎么弄", "怎么玩", "怎么看", "怎么读", "怎么写", "有什么用", "干嘛用",
    "怎么做", "如何做",
)
# 弱标记：可能是问事，也可能是情感/闲聊，仅在较长或带问号时才放宽。
# 注意：不含"干嘛/干嘛的"——"你在干嘛"是典型闲聊，误判为长会破坏简洁感。
_WEAK_FACTUAL = (
    "怎么", "怎样", "如何", "谁", "哪里", "哪年", "什么时候", "几号",
    "星期几", "今天几",
)


def _is_factual_question(text: str) -> bool:
    """判断用户这句话是否需要『展开解释』（事实/方法/资讯类），
    用于通话动态预算：需要展开 → 长预算（完整）；闲聊/情感 → 短预算（简洁）。
    软启发式，宁可误判为"长"也不误判为"短"（误短会砍掉语义）。"""
    if not text:
        return False
    if "？" in text or "?" in text:
        return True
    if any(m in text for m in _STRONG_FACTUAL):
        return True
    if any(m in text for m in _WEAK_FACTUAL):
        # 短句里的弱标记多为情感/闲聊（"你怎么了""你在干嘛"），只在较长时才放宽。
        # 阈值取 >=7：偏向"误判为长也无害"（长预算有精简人设+硬上限兜底，不会真变长），
        # 而"事实问题被误判为短"会砍掉语义，更糟。
        return len(text) >= 7
    return False


# ---------- 记忆抽取（轻量 LLM，把对话事实持久化到 SQLite） ----------
MEM_EXTRACT_SYS = (
    "你是记忆抽取器。从用户刚说的话里，提取值得长期记住的「事实」"
    "（用户偏好、习惯、承诺、重要事件等）。"
    "【以下为固定设定，不是事实、切勿抽取记录】："
    "用户是「用户」，是你的「用户」也是你的「开发者」——这是既定身份，"
    "不要当成新信息记下，更不要颠倒记成『用户称呼你为用户』之类错误关系；"
    "也不要抽取Assistant自身的人设、情绪或想法。"
    "每条不超过 20 字，只输出事实本身，不要解释。没有值得记的就只输出一个空行。"
    "每行一条，最多 3 条。"
)


def extract_memory(user_text: str) -> list:
    """用一次低温度 LLM 调用抽取可记忆事实，失败静默返回空列表。"""
    if not os.environ.get("DEEPSEEK_API_KEY"):
        return []
    try:
        raw = chat(MEM_EXTRACT_SYS, [], user_text, temperature=0.2, use_thinking=False)
        facts = [ln.strip(" -•") for ln in raw.splitlines() if ln.strip()]
        return facts[:3]
    except Exception:  # noqa
        return []


# ============================================================
# 3) SoulCore 编排
# ============================================================
class SoulCore:
    """载体无关的灵魂核心：所有「身体」共用一个 SoulCore 实例。"""

    def __init__(self, user_id: str = "owner", history_limit: int = 40):
        self.user_id = user_id
        self.history_limit = history_limit
        init_db()                      # 幂等：建表 + 加列
        seed_owner(user_id)            # 固化用户固定身份，防 LLM 抽取污染
        self.system = build_system_prompt()
        self.emotion = EmotionModule()  # 6 维情感状态机（替换旧 update_emotion）
        self.history = load_history(user_id, history_limit)
        self._pending = 0              # 累计未巩固的 episode 数（自动触发用）
        self._last_proactive_ts = 0.0  # 上次主动发消息的时间戳（冷却用）
        self._proactive_attempt_ts = 0.0  # 上次尝试主动（含 SKIP）的时间戳，节流用
        self._last_user_activity_ts = time.time()  # 用户最后活跃（任何聊天）时间，后端常驻判断用
        self._pending_proactive = []   # 待前端轮询取回的主动消息 [{ts(ms), text}]（页面关了也累积）
        self._calendar_greeted_date = ""  # 当天已发过日历祝福的日期标记，防止同一天才祝福刷屏
        self._last_diary_date = _now_beijing().strftime("%Y-%m-%d")  # 上次已处理的日记日期（跨天自动补写）
        self._hist_lock = threading.Lock()  # 保护 self.history（调度线程/事件循环并发写）
        # 重启计划：若显式设置 RESET_MEMORY_ON_BOOT=1，则启动时清空云端记忆并把今天设为第一天
        if os.environ.get("RESET_MEMORY_ON_BOOT") == "1":
            try:
                reset_memory(self.user_id)
                clear_diary_dir()
                self._last_diary_date = _now_beijing().strftime("%Y-%m-%d")
                print(f"[重启计划] 已清空记忆并将 {_beijing_date()} 设为Assistant的第一天", file=sys.stderr)
            except Exception as exc:  # noqa
                print("[重启计划] 启动重置失败：", exc, file=sys.stderr)

    # ---------- 统一入口 ----------
    def handle_intent(self, intent: Intent) -> Behavior:
        if intent.mode == "proactive":
            return self._do_proactive(intent)
        return self._do_chat(intent)

    # 便捷封装（旧路由薄转发用）
    def handle_chat(self, text: str, use_thinking: bool = False,
                    voice_sensitivity: float = 1.0, voice_cap100: bool = True,
                    voice_mode: str = "") -> Behavior:
        return self.handle_intent(Intent(
            user_id=self.user_id, text=text, mode="chat",
            use_thinking=use_thinking, voice_sensitivity=voice_sensitivity,
            voice_cap100=voice_cap100, voice_mode=voice_mode))

    def handle_proactive(self) -> Behavior:
        return self.handle_intent(Intent(user_id=self.user_id, text="", mode="proactive"))

    # ---------- 后端常驻：时间驱动的主动消息（页面关了也照常跑） ----------
    def _mark_activity(self):
        """记录用户最后活跃时间（任何聊天都算），供常驻调度判断『是否还在聊』。"""
        self._last_user_activity_ts = time.time()

    def _proactive_scheduler_tick(self):
        """每分钟由常驻线程调用：依据【服务器时间】判断并生成主动消息。

        页面关闭 / 切后台都无所谓——调度跑在后端进程里，用的是服务器时钟。
        生成时机：用户已闲置 ≥PROACTIVE_IDLE_MIN 分钟 且 距上次尝试 ≥PROACTIVE_MIN_GAP_MIN 分钟。
        """
        now = time.time()
        cal = _calendar_context()
        cal_day = bool(cal)
        today_str = _now_beijing().strftime("%Y-%m-%d")
        # 跨天：把「昨天」（上次已处理日）补写成日记（仅在有聊天时生成，绝不编造）
        if today_str != self._last_diary_date:
            prev_day = self._last_diary_date
            try:
                self._generate_and_save_diary(prev_day)
            except Exception:  # noqa — 日记失败不影响主动消息
                pass
            self._last_diary_date = today_str
        # 特殊日子（生日/节日）：当天尚未发过日历祝福 → 打破「闲置」限制也要主动送祝福一次
        # （仍受下方 MIN_GAP 冷却保护，不会刷屏；且全天同一天才祝福一次）
        force_calendar = cal_day and self._calendar_greeted_date != today_str

        # 1) 用户近期在聊 → 不打断（日历祝福日除外，确保当天一定问候到）
        if (not force_calendar) and (now - self._last_user_activity_ts < PROACTIVE_IDLE_MIN * 60):
            return
        # 2) 距上次尝试（含 SKIP）不足冷却 → 跳过，控制 LLM 调用频次
        if now - self._proactive_attempt_ts < PROACTIVE_MIN_GAP_MIN * 60:
            return
        self._proactive_attempt_ts = now
        try:
            b = self.handle_proactive()   # 内部用 _time_slot / _now_context（服务器时间）
        except Exception:  # noqa
            return
        if not getattr(b, "send", False):
            return
        reply = (getattr(b, "reply", "") or "").strip()
        if not reply:
            return
        # 日历祝福：标记当天已祝福，避免在 idle 窗口内重复触发
        if cal_day:
            self._calendar_greeted_date = today_str
        # 注意：handle_proactive 内部已把这条写进 self.history 并存库，
        # 这里仅留一份带【服务器时间戳】的副本，给前端轮询取回显示。
        with self._hist_lock:
            self._pending_proactive.append({"ts": int(now * 1000), "text": reply})

    def take_pending_proactive(self):
        """前端轮询取回并清空待显示的主动消息。"""
        with self._hist_lock:
            items = self._pending_proactive
            self._pending_proactive = []
        return items

    def handle_reset(self) -> dict:
        with self._hist_lock:
            self.history = []
        self.emotion.reset()
        clear_conversations(self.user_id)
        return {"ok": True}

    # ---------- 重启计划：清空记忆 + 把今天设为第一天 ----------
    def handle_reboot(self) -> dict:
        """一键重启：清空全部记忆（对话/情景/里程碑/画像）、清空日记，
        把【今天】设为Assistant的第一天，并重置情绪与对话窗口。"""
        with self._hist_lock:
            self.history = []
        self.emotion.reset()
        reset_memory(self.user_id)        # 清空记忆 + 设置 first_day=今天
        clear_diary_dir()                 # 清空云端日记（小功能，重启一起清）
        self._last_diary_date = _now_beijing().strftime("%Y-%m-%d")
        self._calendar_greeted_date = ""
        return {"ok": True, "first_day": _beijing_date()}

    # ---------- 日记小功能 ----------
    def _handle_diary_command(self, text: str):
        """识别「记日记 / 看日记」类指令，返回 Behavior 或 None（非指令）。"""
        t = (text or "").strip()
        # 1) 写日记：记日记 / 写日记 / 帮我记一下 / 今天写篇日记
        write_kw = ["记日记", "写日记", "记一下日记", "写一下日记",
                    "写一篇日记", "记今天", "写今天", "帮我记", "记下来"]
        if any(k in t for k in write_kw) and ("日记" in t or "记" in t):
            date_str = _now_beijing().strftime("%Y-%m-%d")
            ok = self._generate_and_save_diary(date_str)
            if ok:
                return Behavior(
                    reply="我把今天和用户聊的事偷偷记进日记本啦～以后想翻随时跟我说哦💕",
                    segments=[{"text": "我把今天和用户聊的事偷偷记进日记本啦～以后想翻随时跟我说哦💕", "voice": True}],
                    emotion=self.emotion.to_compat(), mode="chat",
                    emotion6=self.emotion.snapshot())
            return Behavior(
                reply="今天还没和用户聊什么呢，等会儿聊完再让我记吧～",
                segments=[{"text": "今天还没和用户聊什么呢，等会儿聊完再让我记吧～", "voice": True}],
                emotion=self.emotion.to_compat(), mode="chat",
                emotion6=self.emotion.snapshot())
        # 2) 看日记：看日记 / 读日记 / 翻翻日记 / 昨天的日记 / 今天的日记
        read_kw = ["看日记", "读日记", "翻日记", "翻翻日记", "看你的日记",
                   "看我的日记", "日记本", "日记给我看", "念念日记", "读一下日记"]
        if any(k in t for k in read_kw) or ("日记" in t and ("看" in t or "读" in t or "翻" in t)):
            # 决定看哪一天
            if "昨天" in t:
                target = (_now_beijing() - timedelta(days=1)).strftime("%Y-%m-%d")
            elif "前天" in t:
                target = (_now_beijing() - timedelta(days=2)).strftime("%Y-%m-%d")
            elif "今天" in t:
                target = _now_beijing().strftime("%Y-%m-%d")
            else:
                recent = list_diaries(1)
                target = recent[0] if recent else None
            if not target or not diary_exists(target):
                return Behavior(
                    reply="这个日子的日记还没有呢～等我们聊过之后我再来记哦",
                    segments=[{"text": "这个日子的日记还没有呢～等我们聊过之后我再来记哦", "voice": True}],
                    emotion=self.emotion.to_compat(), mode="chat",
                    emotion6=self.emotion.snapshot())
            content = read_diary(target) or ""
            # 去标题，保留正文
            lines = [ln for ln in content.splitlines() if ln.strip() and not ln.startswith("#")]
            body = "\n".join(lines).strip()
            reply = (f"用户想看我的日记呀？那我念给你听～\n\n"
                     f"【{target}】\n{body}\n\n"
                     f"嘻，是不是被我肉麻到了😳")
            return Behavior(
                reply=reply,
                segments=[{"text": reply, "voice": True}],
                emotion=self.emotion.to_compat(), mode="chat",
                emotion6=self.emotion.snapshot())
        return None

    def _generate_and_save_diary(self, date_str: str) -> bool:
        """生成并保存某天日记；无聊天则返回 False（绝不编造）。"""
        convs = load_conversations_on(self.user_id, date_str)
        if not convs:
            return False
        text = self._summarize_diary(convs, date_str)
        if not text:
            return False
        write_diary(date_str, text)
        return True

    def _summarize_diary(self, convs: list, date_str: str) -> str:
        """把当天对话转录交给 LLM，凝练成Assistant第一人称的温柔日记。失败返回空串。"""
        # 组装对话转录（最近 40 轮足够，避免过长）
        turns = convs[-80:]
        transcript = []
        for c in turns:
            who = "用户" if c["role"] == "user" else "我"
            transcript.append(f"{who}：{c['content']}")
        conv_text = "\n".join(transcript)
        sys_prompt = (
            "你是Assistant（小名Assistant），用第一人称写一篇简短温柔的日记，记录今天和用户聊了什么、"
            "你的心情和小心思。要求：\n"
            "1) 只写今天聊天里真实聊到过的内容，绝对不要编造没发生过的共同回忆或事件；\n"
            "2) 口语化、友好互动温柔一点，像在写给自己看的小本本；\n"
            "3) 200 字以内，不要加任何 [emo] 控制块、不要 markdown 标题；\n"
            "4) 如果今天聊得很少，就写一点点真实的感受即可，不要硬凑。"
        )
        try:
            raw = chat(sys_prompt, [], conv_text, temperature=0.7, use_thinking=False)
        except Exception:  # noqa
            return ""
        return (raw or "").strip()

    def get_state(self) -> dict:
        """灵魂 API /soul/state 用：当前情绪与记忆规模。"""
        return {
            "user_id": self.user_id,
            "emotion": self.emotion.to_compat(),
            "emotion6": self.emotion.snapshot(),
            "history_len": len(self.history),
        }

    # ---------- 视觉（通义 Qwen：看 + 画 一块做） ----------
    def _v_role_reference(self) -> str:
        """返回Assistant固定脸部参考图（data url），没有则返回 None（纯文生图）。"""
        return _V_ROLE_REF

    def see_image(self, image_b64: str, question: str = None) -> str:
        """让Assistant看一张图并回应（视觉理解）。失败返回友好文本，不影响主链路。"""
        return _v_see(image_b64, question)

    def draw_image(self, prompt: str, size: str = "1024*1024", style: str = None) -> dict:
        """让Assistant画一张图（文生图）。返回 {image_url, image_b64}。
        style=="real" 优先走火山方舟 Seedream（写实人像最强，需 VOLCENGINE_API_KEY），
        并固定传入Assistant脸部参考图以锁死角色形象；未配 Seedream key 或失败时回退硅基流动 Kolors；
        其余走万相（二次元）。
        """
        if style == "real":
            # 保证「写实真人」锚点词出现在最终提示词里（彻底排除二次元/插画）
            if "写实真人" not in prompt:
                prompt = prompt.rstrip("，, ").strip() + "，写实真人摄影"
            # 最终兜底：强制追加人脸/肤色一致性硬约束（防止 LLM 扩写漏掉）
            if "same face" not in prompt.lower():
                prompt = prompt.rstrip("，, ").strip() + (
                    "，(same face:1.5), (identical facial features:1.4), (face reference:1.3), "
                    "same person, exactly the same face as reference, use reference face only, "
                    "natural fair Asian skin tone, consistent skin tone with reference, "
                    "fair skin, no tan, no dark skin, no yellowish or brownish cast"
                )
            # 优先 Seedream + 固定脸部参考图；未开通 / 调用失败 时自动回退 Kolors（Kolors 不支持参考图，靠提示词硬锚定）。
            if _v_seedream_available():
                try:
                    return _v_draw_seedream(prompt, size=size, reference=self._v_role_reference())
                except Exception as _seedream_exc:  # noqa
                    # 记录具体异常便于排查云端为何回退到 Kolors（Seedream 模型未开通/网络/尺寸/API 错误等）
                    import traceback
                    print("[draw_image] Seedream failed, fallback to Kolors:", _seedream_exc, file=__import__("sys").stderr)
                    traceback.print_exc(file=__import__("sys").stderr)
            return _v_draw_flux(prompt, size=size)
        return _v_draw(prompt, size=size)

    # ---------- 记忆自我整理：触发与查询 ----------
    CONSOLIDATE_EVERY = 12   # 累计多少条未巩固 episode 后自动跑一次巩固

    def consolidate_now(self, llm_fn=None) -> int:
        """手动 / 定时触发记忆巩固；返回新写入的 milestone 条数（失败返回 0）。"""
        try:
            return consolidate(self.user_id, llm_fn=llm_fn)
        except Exception:  # noqa
            return 0

    def list_soft_facts(self, limit: int = 50) -> list:
        """列出尚未确认的 soft 事实（供「记忆复核」面板展示）。"""
        try:
            return list_soft_facts(self.user_id, limit)
        except Exception:  # noqa
            return []

    def _note_new_episodes(self, n: int):
        """累计新 episode；达到阈值自动巩固一次（绝不抛错影响对话）。"""
        if n <= 0:
            return
        self._pending += n
        if self._pending >= self.CONSOLIDATE_EVERY:
            self._pending = 0
            self.consolidate_now()

    # ---------- 内部：对话 ----------
    def _build_chat_prompt(self, intent: Intent):
        """构造系统提示词（时间/相对时间/日历/情绪/记忆 + 通话模式提示），并顺带更新情绪状态机。
        返回 (sys_now, emotion_dict)。被 _do_chat 与 stream_chat 共用，避免 prompt 逻辑重复。"""
        text = (intent.text or "").strip()
        # 1) 情绪（6 维动力学，替换旧关键词硬加减）—— apply 同时更新状态机
        e = self.emotion.apply(text)
        # 2) 把当前时间 / 相对时间 / 日历 / 情绪 / 记忆注入系统提示词
        cal = _calendar_context()
        ctx_tail = (
            f"\n[当前时间] {_now_context()}"
            f"\n[相对时间] {_relative_context(self.history)}"
            + (f"\n[今日日历] {cal}" if cal else "")
            +             f"\n[当前状态] mood={e['mood']} energy={e['energy']} bond={e['bond']}"
            + memory_note(text)
        )
        # 近期日记摘要注入：让Assistant能自然提及「昨天我们聊了…」（日记是基于真实聊天的，允许回忆）
        _diary = recent_diary_summary(limit=1)
        if _diary:
            ctx_tail += f"\n[Assistant的日记摘要·近期] {_diary}"
        if intent.voice_mode == "call":
            # A+B 方案的"A"：通话不再套用鼓励长回复/emoji/[emo]块的完整人设，
            # 改用自洽的精简通话人设（保留Assistant名字/声线/温和底色 + 铁律），让模型自然产出短答。
            sys_now = build_call_system_prompt() + ctx_tail
            return sys_now, e
        sys_now = self.system + ctx_tail
        return sys_now, e

    async def stream_chat(self, intent: Intent):
        """流式对话（语音通话「边想边说」专用）：
        消费 LLM 的 token 流 → 按小分句切分（逐字/逐词流式）→ 并发调 MiniMax turbo TTS
        → 即时把每段音频推给前端，让音频在第一个小分句就开声。
        yield 事件元组：(event, payload)，event ∈ {"audio", "done", "error"}。
          - audio: {"index":int, "text":str（字幕）, "audio":str|None（base64 mp3，None=仅字幕降级文字）}
          - done:  {"reply":str}（完整清洗后正文，供历史/记忆）
          - error: {"detail":str}
        只服务于 voice_mode=="call" 的前端；文本聊天仍走 _do_chat 保持不变。
        """
        import asyncio
        import base64
        from deepseek_client import chat_stream
        from tts_client import synthesize

        text = (intent.text or "").strip()
        if not text:
            yield ("audio", {"index": 0, "text": "嗯？", "audio": None})
            yield ("done", {"reply": "嗯？"})
            return

        sys_now, _ = self._build_chat_prompt(intent)
        # 必须用 get_running_loop()：在 asyncio.run() 驱动的上下文中拿到当前正在运行的 loop，
        # 供 worker 线程通过 call_soon_threadsafe 安全地桥接数据回主协程。
        loop = asyncio.get_running_loop()

        delta_q = asyncio.Queue()      # LLM 线程 → 主协程：原始 delta
        audio_q = asyncio.Queue()      # 合成任务 → 主协程：完成的段 index
        out_q = asyncio.Queue()        # 主协程 → 前端：待发事件
        ready = {}                     # index → audio base64（或 None）
        pending_texts = {}             # index → 切出的原文（字幕用）
        synth_tasks = []
        seg_index = 0
        raw_parts = []

        def _flush(seg_text):
            nonlocal seg_index
            # 送 TTS 前剥掉 emoji 与 [emo] 控制块，避免念出符号或朗读指令
            seg = _EMO_STRIP.sub("", _strip_emoji(seg_text)).strip()
            if not seg:
                return
            i = seg_index
            seg_index += 1
            pending_texts[i] = seg
            synth_tasks.append(asyncio.ensure_future(_synth(i, seg)))

        async def _synth(i, seg):
            try:
                res = await asyncio.to_thread(synthesize, seg, "", "speech-2.8-turbo")
            except Exception:  # noqa
                res = None
            audio = base64.b64encode(res[0]).decode("ascii") if res else None
            ready[i] = audio
            await audio_q.put(i)

        # 通话专用模型：默认沿用全局 MODEL；在 run.sh 设 DEEPSEEK_CALL_MODEL=deepseek-v4-flash 可提速
        call_model = os.environ.get("DEEPSEEK_CALL_MODEL")

        # ---- 通话动态预算（A+B 方案的"B"：意图分流）----
        # 闲聊/情感类 → 简短（短预算）；事实/解释类 → 放宽（长预算），保证语义完整。
        # 各档默认值可在 run.sh 用 DEEPSEEK_CALL_MAX_CHARS / _SENTENCES（短）与
        # _CHARS_LONG / _SENTENCES_LONG（长）覆盖。
        def _env_int(name, default):
            try:
                return int(os.environ.get(name) or default)
            except ValueError:
                return default

        short_chars = _env_int("DEEPSEEK_CALL_MAX_CHARS", 55)
        short_sent = _env_int("DEEPSEEK_CALL_MAX_SENTENCES", 2)
        long_chars = _env_int("DEEPSEEK_CALL_MAX_CHARS_LONG", 140)
        long_sent = _env_int("DEEPSEEK_CALL_MAX_SENTENCES_LONG", 4)

        if _is_factual_question(text):
            call_max_chars, max_sentences = long_chars, long_sent
        else:
            call_max_chars, max_sentences = short_chars, short_sent

        def _llm_worker():
            try:
                for d in chat_stream(sys_now, self.history, text, temperature=0.85,
                                     use_thinking=False, web_search=False, model=call_model):
                    raw_parts.append(d)
                    # 跨线程安全写入：用 call_soon_threadsafe + 同步 put_nowait，
                    # 把 token 桥接回主协程的 asyncio.Queue。
                    loop.call_soon_threadsafe(delta_q.put_nowait, d)
            except Exception as exc:  # noqa
                loop.call_soon_threadsafe(delta_q.put_nowait, ("__error__", str(exc)))
            finally:
                loop.call_soon_threadsafe(delta_q.put_nowait, ("__end__", None))

        buf = ""
        total_chars = 0
        capped = False            # 已达【字数】预算：等待当前句结束再停（不念半截句）
        stop_all = False          # 已达【句数】上限或流尾：后续 token 一律丢弃
        flushed_sentences = 0     # 已送出的完整句数（用于"简短"上限）
        # max_sentences / call_max_chars 已由上方「动态预算」按意图设定（短/长两档）。

        def _trim_to_punct(s: str) -> str:
            """截到最后一个句末/停顿标点（含该标点）；无任何标点则返回空（丢弃半截尾，绝不念半截词）。"""
            cut = -1
            for p in "。！？!?，、；":
                idx = s.rfind(p)
                if idx > cut:
                    cut = idx
            return s[:cut + 1] if cut >= 0 else ""

        async def _pump_llm():
            nonlocal buf, total_chars, capped, stop_all, flushed_sentences
            while True:
                item = await delta_q.get()
                if isinstance(item, tuple) and item[0] == "__error__":
                    await out_q.put(("error", {"detail": item[1]}))
                    return
                if isinstance(item, tuple) and item[0] == "__end__":
                    # 流自然结束：若有未送出的残片，截到最近标点再送（保证不念半截词；无标点则丢弃）
                    if buf.strip() and not stop_all:
                        tail = _trim_to_punct(buf)
                        if tail:
                            _flush(tail)
                        buf = ""
                    if synth_tasks:
                        await asyncio.gather(*synth_tasks)
                    await out_q.put(("llm_done", seg_index))
                    return
                if stop_all:
                    # 句数已到上限：后续全部丢弃
                    continue
                if capped:
                    # 字数预算到：继续累积，尽量等当前句出现句末标点 → 送完整最后一句后即停
                    buf += item
                    total_chars += len(item)
                    cut = -1
                    for p in "。！？!?\n":
                        idx = buf.rfind(p)
                        if idx > cut:
                            cut = idx
                    if cut >= 0:
                        seg = buf[:cut + 1]
                        buf = buf[cut + 1:]
                        _flush(seg)
                        flushed_sentences += 1
                        stop_all = True      # 最后一句已送出，其余丢弃
                    else:
                        # 没有句末标点：退而在最近的逗号/顿号处收口（落在小分句上，比硬砍自然）
                        ccut = -1
                        for p in "，、；":
                            idx = buf.rfind(p)
                            if idx > ccut:
                                ccut = idx
                        if ccut >= 0 and len(buf) >= 12:
                            seg = buf[:ccut + 1]
                            buf = buf[ccut + 1:]
                            _flush(seg)
                            stop_all = True
                        elif len(buf) >= call_max_chars + 40:
                            # 实在连逗号都没有的超长碎句：截到最近标点断（无则丢弃），避免无限等待与半截词
                            tail = _trim_to_punct(buf)
                            if tail:
                                _flush(tail)
                            buf = ""
                            stop_all = True
                    continue
                d = item
                buf += d
                total_chars += len(d)
                # 强切：句末标点 → 切出完整一句立刻推送（边出字边说）
                cut = -1
                for p in "。！？!?\n":
                    idx = buf.rfind(p)
                    if idx > cut:
                        cut = idx
                if cut >= 0:
                    seg = buf[:cut + 1]
                    buf = buf[cut + 1:]
                    _flush(seg)
                    flushed_sentences += 1
                else:
                    # 逐字/逐词流式：逗号/分号/顿号即切，让音频在第一个小分句就开声
                    for p in "，；、":
                        idx = buf.rfind(p)
                        if idx > 0:
                            seg = buf[:idx + 1]
                            buf = buf[idx + 1:]
                            _flush(seg)
                            break
                    # 无标点则暂存（不强行切），等逗号/句号或流结束再决定，避免念半截词
                # 触发停止：句数到 → 立即停（刚送出的那句即最后一句）；
                # 字数到 → 进入 capped 等当前句结束（保证完整不念半截）
                if not capped and not stop_all:
                    if flushed_sentences >= max_sentences:
                        stop_all = True
                    elif total_chars >= call_max_chars:
                        capped = True

        async def _pump_audio():
            while True:
                i = await audio_q.get()
                seg_text = pending_texts.get(i, "")
                audio = ready.get(i)
                await out_q.put(("audio", {"index": i, "text": seg_text, "audio": audio}))

        pump_llm = asyncio.ensure_future(_pump_llm())
        pump_audio = asyncio.ensure_future(_pump_audio())
        loop.run_in_executor(None, _llm_worker)

        sent_audio = 0
        total_segments = 0
        finished = False
        try:
            while True:
                ev = await out_q.get()
                if ev[0] == "audio":
                    yield ev
                    sent_audio += 1
                    if finished and sent_audio >= total_segments:
                        break
                elif ev[0] == "llm_done":
                    total_segments = ev[1]
                    finished = True
                    while sent_audio < total_segments:
                        ev2 = await out_q.get()
                        if ev2[0] == "audio":
                            yield ev2
                            sent_audio += 1
                    break
                elif ev[0] == "error":
                    yield ev
                    return
        finally:
            pump_llm.cancel()
            pump_audio.cancel()

        # ---- 流结束后：写历史 + 记忆（与 _do_chat 一致，保证对话连续性）----
        # 只用「实际念出」的文本（已按字数上限截断 + 剥 emoji/[emo]）；
        # 绝不用 raw_parts（含被截断丢弃的后半段，会导致 transcript/记忆变成超长全文，
        # 还会反过来让历史里的长助手回复强化模型下次写更长）。
        spoken = "".join(pending_texts.get(i, "") for i in range(seg_index))
        raw_reply = spoken
        cleaned, emo = parse_emotion(raw_reply)
        cleaned = _strip_emoji(cleaned)   # 历史/气泡也保持无 emoji
        now_ts = time.time()
        self._last_user_activity_ts = now_ts
        with self._hist_lock:
            self.history.append({"role": "user", "content": text, "ts": now_ts})
            self.history.append({"role": "assistant", "content": cleaned, "ts": now_ts})
            self.history = self.history[-self.history_limit:]
        save_turn(self.user_id, "user", text, now_ts)
        save_turn(self.user_id, "assistant", cleaned, now_ts)
        _extract_dates(text)
        # 记忆抽取较轻，直接同步做（仍走现有 extract_memory）
        facts = extract_memory(text)
        for fact in facts:
            remember_event(self.user_id, fact, "episode")
        self._note_new_episodes(len(facts))
        yield ("done", {"reply": cleaned})

    def _do_chat(self, intent: Intent) -> Behavior:
        text = (intent.text or "").strip()
        if not text:
            return Behavior(reply="嗯？", segments=[], emotion=self.emotion.to_compat(), mode="chat")
        self._mark_activity()

        # 日记指令（记 / 看），不进入常规聊天流程
        diary_b = self._handle_diary_command(text)
        if diary_b is not None:
            return diary_b

        sys_now, e = self._build_chat_prompt(intent)

        now_ts = time.time()
        # 语音通话实时场景：跳过深度思考（覆盖前端 use_thinking）加速；不限制 max_tokens
        # —— DeepSeek V4 Pro 对 max_tokens 敏感，限制会导致空回复，故仅依赖人设短句约束。
        call_mode = intent.voice_mode == "call"
        try:
            raw_reply = chat(sys_now, self.history, text, temperature=0.85,
                             use_thinking=(intent.use_thinking and not call_mode))
        except Exception as exc:  # noqa
            if not os.environ.get("DEEPSEEK_API_KEY"):
                raw_reply = mock_reply(text)
            else:
                raise

        # 3) 情绪 → 语音频率（v4）
        voice_sensitivity = intent.voice_sensitivity
        voice_cap100 = intent.voice_cap100
        cleaned, emo = parse_emotion(raw_reply)
        if emo["i"] < 0.05:
            _HIGH = ["期待与你交流", "喜欢你", "爱你", "抱抱", "期待与你交流了", "好期待与你交流", "人家",
                     "哼", "友好互动", "害羞", "脸红", "心跳", "心动"]
            _MED = ["开心", "哈哈", "嘻嘻", "嘿嘿", "呀", "呢", "嘛", "～", "❤", "💕",
                    "💗", "😘", "🥰", "😍", "💖", "✨", "🌟", "☀️", "🌸", "🎀", "🎵"]
            score = sum(3 for w in _HIGH if w in cleaned) + sum(1 for w in _MED if w in cleaned)
            emo["i"] = min(0.4, score * 0.06)
            if emo["i"] > 0:
                emo["t"] = "auto_fallback"
        segs_text = split_reply_segments(cleaned)
        vs = get_voice_emotion(self.user_id)
        E_old = vs["E"]
        last_ts = vs["last_ts"]
        E_new = clamp(0.6 * emo["i"] + 0.4 * E_old, 0.0, 1.0)
        rounds = max(1, int((now_ts - last_ts) / 180)) if last_ts else 1
        E = E_new * (0.75 ** min(rounds, 20))
        i_final = clamp(max(emo["i"], E * 0.5) * voice_sensitivity, 0.0, 1.0)
        segments = emotion_to_voice(segs_text, i_final, emo["v"], voice_cap100, emotion_tag=emo.get("t", ""))
        save_voice_emotion(self.user_id, E, now_ts)

        # 4) 维护对话窗口（持久化；用清洗后正文，绝不带 [emo] 控制块）
        with self._hist_lock:
            self.history.append({"role": "user", "content": text, "ts": now_ts})
            self.history.append({"role": "assistant", "content": cleaned, "ts": now_ts})
            self.history = self.history[-self.history_limit:]
        save_turn(self.user_id, "user", text, now_ts)
        save_turn(self.user_id, "assistant", cleaned, now_ts)

        # 5) 轻量记忆抽取并持久化（跨刷新/重启不丢）
        _extract_dates(text)
        facts = extract_memory(text)
        for fact in facts:
            remember_event(self.user_id, fact, "episode")
        self._note_new_episodes(len(facts))   # 累计达标自动巩固

        return Behavior(
            reply=cleaned, segments=segments, emotion=e, mode="chat",
            emotion6=self.emotion.snapshot(),
            auto_draw=detect_draw_intent(text))

    # ---------- 内部：主动消息 ----------
    def _do_proactive(self, intent: Intent) -> Behavior:
        # 硬冷却：距上次主动不足最小间隔，直接决定不发（不调 LLM，省成本）
        now = time.time()
        if now - self._last_proactive_ts < PROACTIVE_MIN_GAP_MIN * 60:
            return Behavior(
                reply="", segments=[], emotion=self.emotion.to_compat(),
                mode="proactive", send=False, emotion6=self.emotion.snapshot())

        # 长时间未聊：情绪轻微回归 baseline（仅内部，不返回给前端）
        self.emotion.regress_only()
        slot = _time_slot()
        cal = _calendar_context()
        sys_now = PROACTIVE_SYS + f"\n[当前时间场景] {slot}。" \
            + (f"\n[今日日历] {cal}。如果是特殊日子，主动送上祝福或提醒。" if cal else "") \
            + "直接发这一条，或回复 [SKIP]。"
        try:
            reply = chat(sys_now, self.history[-10:], "", temperature=0.85, use_thinking=False)
        except Exception as exc:  # noqa
            if not os.environ.get("DEEPSEEK_API_KEY"):
                reply = mock_proactive()
            else:
                raise

        # 模型判断本轮回绝主动（SKIP 标记或空）→ 不发，且不刷新冷却时间戳
        # 宽松匹配：模型可能回 [SKIP] / SKIP / skip. 等变体
        _clean = reply.strip().strip("。.!！?？~～ ").lower()
        if not reply.strip() or "skip" in _clean:
            return Behavior(
                reply="", segments=[], emotion=self.emotion.to_compat(),
                mode="proactive", send=False, emotion6=self.emotion.snapshot())

        reply = _cap_proactive(reply)
        self._last_proactive_ts = now   # 真正发送，刷新冷却

        with self._hist_lock:
            self.history.append({"role": "assistant", "content": reply, "ts": now})
            self.history = self.history[-self.history_limit:]
        save_turn(self.user_id, "assistant", reply)
        facts = extract_memory(reply)
        for fact in facts:
            remember_event(self.user_id, fact, "episode")
        self._note_new_episodes(len(facts))   # 累计达标自动巩固

        return Behavior(
            reply=reply, segments=[{"text": reply, "voice": False}],
            emotion=self.emotion.to_compat(), mode="proactive", proactive_slot=slot,
            emotion6=self.emotion.snapshot())


if __name__ == "__main__":
    sc = SoulCore("owner")
    print("state:", sc.get_state())
    b = sc.handle_chat("用户今天好期待与你交流呀")
    print("chat:", b.to_dict())
    b2 = sc.handle_proactive()
    print("proactive:", b2.to_dict())

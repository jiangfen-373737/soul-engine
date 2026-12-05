"""
tts_client.py — 语音合成（TTS）策略模块
当前唯一策略：MiniMax T2A v2（云端，无需独显，支持自定义 VoiceDesign 声线）。
设计原则（对齐"灵魂/身体解耦"）：TTS 是可插拔的"嗓子"，与大脑(LLM)独立；
将来换 Qwen3-TTS / CosyVoice2 只需在此加一个分支，前端与对话逻辑不动。

环境变量（在 run.sh 中配置）：
  TTS_PROVIDER        mini|minimax|cosyvoice（默认 mini，即指向 MiniMax；cosyvoice 走本地服务）
  MINIMAX_API_KEY     必填（在平台"接口密钥"获取）
  MINIMAX_VOICE_ID    声线 ID（默认已填Assistant的 VoiceDesign 声线）
  MINIMAX_TTS_MODEL   模型（默认 speech-2.8-hd）
  MINIMAX_SPEED       语速 0.5~2.0（默认 1.0）
  MINIMAX_VOL         音量 0.1~10（默认 1.0）
  MINIMAX_PITCH       音调 -12~12（默认 0）
  MINIMAX_EMOTION     情绪枚举（默认空；留空则不传）
"""
import os
import re
import json
import base64
import urllib.request
import urllib.error

PROVIDER = os.environ.get("TTS_PROVIDER", "minimax").lower()

# Assistant专属声线（VoiceDesign 生成，2026-07-30 定稿）
MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY", "")
MINIMAX_VOICE_ID = os.environ.get(
    "MINIMAX_VOICE_ID", "ttv-voice-2026073013215726-BAjy3GSO")
MINIMAX_MODEL = os.environ.get("MINIMAX_TTS_MODEL", "speech-2.8-hd")
# 语音通话专用模型：延迟更低（turbo），同样支持 (coughs)/(emm) 等拟声标签。
MINIMAX_TTS_MODEL_CALL = os.environ.get("MINIMAX_TTS_MODEL_CALL", "speech-2.8-turbo")
MINIMAX_SPEED = float(os.environ.get("MINIMAX_SPEED", "1.0"))
MINIMAX_VOL = float(os.environ.get("MINIMAX_VOL", "1.0"))
MINIMAX_PITCH = int(os.environ.get("MINIMAX_PITCH", "0"))
MINIMAX_EMOTION = os.environ.get("MINIMAX_EMOTION", "happy")

# ---------- 文本清洗：去掉 TTS 念出来会机械/出戏的内容 ----------
# 基本 emoji + 常见符号（心形/星星/花/音符等）
_EMOJI_RE = re.compile(
    r"["
    r"\U0001F300-\U0001FAFF"
    r"\U00002600-\U000027BF"
    r"\U00002B50-\U00002B55"
    r"\u2600-\u26FF"
    r"\u2700-\u27BF"
    r"]+", flags=re.UNICODE)


def _clean_tts_text(text: str) -> str:
    """
    把给 LLM 看的富文本洗成适合朗读的干净文本：
    - 去掉 [emo] 控制块
    - 去掉 emoji、颜文字
    - 把破折号/波浪号换成自然停顿
    - 去掉 markdown、引号等 TTS 不友好符号
    """
    if not text:
        return ""
    text = (text or "").strip()
    # 去掉 [emo] 整行（大小写不敏感）
    text = re.sub(r"\[emo\][^\n]*", "", text, flags=re.I)
    # 去掉全角括号（动作描写兜底）。注意：保留半角括号——MiniMax 语气词标签 (coughs) 等用半角括号，
    # 若这里误删，模型就不会合成真实声音了。
    text = re.sub(r"（[^）]*）", "", text)
    # 去掉 emoji
    text = _EMOJI_RE.sub("", text)
    # 把长破折号、波浪号变成自然停顿（不会读成"破折号"）
    text = re.sub(r"——+", "，", text)
    text = re.sub(r"[~～]+", "，", text)
    # 去掉 markdown / 代码标记 / 引号
    text = re.sub(r"[*#`_\[\]]", "", text)
    text = re.sub(r"[「内容」『』\"\"'']", "", text)
    # 折叠连续空白
    text = re.sub(r"\s+", " ", text).strip()
    # 去掉句首句尾的零碎标点
    text = text.strip("，。、 ")
    return text


# ---------- 发音内容检测 ----------
def _has_pronounceable(text: str) -> bool:
    """判断是否还含有可发音字符（CJK/字母/数字）。语气词标签和停顿标记不算。"""
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text))


# ---------- 语气词 → MiniMax 真实声音标签 ----------
# speech-2.8-hd / 2.8-turbo 支持在文本插入语气词标签，会被合成成**真实声音**而非念字。
# 文档支持的标签（部分）：(coughs)咳嗽 (clear-throat)清嗓 (sighs)叹气 (breath)换气
#   (emm)嗯 (laughs)笑 (chuckle)轻笑 (inhale)吸气 (exhale)呼气 (groans)呻吟 (sniffs)吸鼻 等。
# 这里把常见中文语气词/拟声词映射成对应标签，让 TTS 不再把“咳咳/嗯/唔”当成普通汉字念。
_CJK = r"[一-鿿]"  # 任意汉字（用于边界判断，避免把“你嗯了”里的嗯也误换）
_FILLER_PATTERNS = [
    # 咳嗽类 → 真实咳嗽声
    (r"咳咳+|咳嗽+|轻咳+|干咳+|咳了一声|咳了咳", "(coughs)"),
    # 清嗓子
    (r"清清嗓+|清嗓子|清了嗓子", "(clear-throat)"),
    # 叹气
    (r"叹了口气|叹口气|长叹一声|叹气", "(sighs)"),
    # 呼气 / 吸气
    (r"呼了口气|呼口气|缓缓吐气|呼气", "(exhale)"),
    (r"吸了口气|吸口气|深吸一口气|吸气", "(inhale)"),
    # 笑声 → 真实笑声（比念“哈哈哈”自然得多）
    (r"哈哈哈+|哈哈+|呵呵+|嘻嘻+|嘿嘿+|咯咯+", "(laughs)"),
    (r"扑哧一笑|噗嗤一笑|忍俊不禁", "(chuckle)"),
    # 嗯 / 唔 / 呣 / 姆（仅独立或叠用时换，避免误伤“你嗯了一声”）
    (r"(?<!%s)嗯+(?!%s)" % (_CJK, _CJK), "(emm)"),
    (r"(?<!%s)唔+(?!%s)" % (_CJK, _CJK), "(emm)"),
    (r"(?<!%s)呣+(?!%s)" % (_CJK, _CJK), "(emm)"),
    (r"(?<!%s)姆+(?!%s)" % (_CJK, _CJK), "(emm)"),
    # 独立叹词 唉
    (r"(?<!%s)唉+(?!%s)" % (_CJK, _CJK), "(sighs)"),
]


def _map_filler_words(text: str) -> str:
    """把常见语气词/拟声词替换成 MiniMax 的真实声音标签。"""
    for pat, tag in _FILLER_PATTERNS:
        text = re.sub(pat, tag, text)
    return text


def _add_rhythm_pauses(text: str) -> str:
    """在标点后插入 <#x#> 停顿标记，制造呼吸感与节奏感。

    MiniMax T2A v2 支持 <#x#> 自定义停顿（x 秒，范围 [0.01, 99.99]），须夹在两段可发音文本之间。
    - 句末 。！？… 后：较长停顿（呼吸）
    - 句中 ，、；： 后：较短停顿（节奏）
    - 换行：中等停顿
    """
    # 句中短停顿（节奏）
    text = re.sub(r"([，、；：])", r"\1<#0.25#>", text)
    # 句末长停顿（呼吸）
    text = re.sub(r"([。！？…]+)", r"\1<#0.5#>", text)
    # 换行当作停顿
    text = re.sub(r"\n+", "<#0.4#>", text)
    # 合并连续停顿，避免多个 <#x#> 相连报错
    text = re.sub(r"<#[\d.]+#>\s*<#[\d.]+#>", "<#0.6#>", text)
    # 去掉句尾多余停顿（停顿须夹在两段可发音文本之间）
    text = re.sub(r"<#[\d.]+#>\s*$", "", text)
    return text


# ---------- 情绪 → MiniMax voice_setting 映射 ----------
# 目标：用 speed/pitch/emotion 让同一段文字听起来不那么"标准"，减少豆包感。
# 仅使用 MiniMax 官方稳定支持的 emotion：happy/sad/angry/fearful/disgusted/surprised/neutral
_EMOTION_MAP = {
    "友好互动":   ("happy", 0.92, 1),
    "委屈":   ("sad",   0.88, -1),
    "深情":   ("happy", 0.84, -1),
    "想用户": ("happy", 0.92, 1),
    "害羞":   ("happy", 0.90, 0),
    "开心":   ("happy", 1.05, 1),
    "哼歌":   ("happy", 1.00, 0),
    "平静":   ("neutral", 1.00, 0),
    "生气":   ("angry", 1.00, 1),
    "惊讶":   ("surprised", 1.00, 2),
    "sajiao": ("happy", 0.92, 1),
    "sad":    ("sad", 0.88, -1),
    "happy":  ("happy", 1.00, 0),
    "neutral": ("neutral", 1.00, 0),
    "angry":  ("angry", 1.00, 1),
}


def _emotion_settings(emotion_tag: str):
    """返回 (emotion, speed, pitch)；未知 tag 用环境变量兜底。"""
    tag = (emotion_tag or "").strip().lower()
    if tag in _EMOTION_MAP:
        return _EMOTION_MAP[tag]
    # 环境变量兜底
    return (
        MINIMAX_EMOTION or "neutral",
        MINIMAX_SPEED,
        MINIMAX_PITCH,
    )


def synthesize(text: str, emotion_tag: str = "", model: str = None):
    """
    把一段文本合成语音，返回 (音频bytes, mime_type)；失败返回 None。

    Args:
        text: 要朗读的原文（会先做清洗）。
        emotion_tag: 情绪标签，如 "友好互动" / "委屈" / "深情"；
                     空字符串则使用环境变量默认值。
        model: 覆盖默认 TTS 模型（如通话场景传 "speech-2.8-turbo" 降延迟）。
               留空则用 MINIMAX_MODEL。
    """
    text = _clean_tts_text(text)
    if not text:
        return None
    if not _has_pronounceable(text):
        return None

    # ---- MiniMax 分支（默认）----
    # 注：本地 CosyVoice / RVC 歌声合成路线已废弃（2026-08-03 重启计划），不再保留分支。
    # 语气词 → 真实声音标签：让“咳咳/嗯/唔/叹气/笑”变成真实声音而非念字
    text = _map_filler_words(text)
    # 插入节奏与呼吸停顿，制造自然韵律（解决“机械感/没呼吸感”）
    text = _add_rhythm_pauses(text)
    # 防御：清洗/映射/停顿后若无可发音字符（如只剩 '"'），直接降级为文字
    if not _has_pronounceable(text):
        return None
    if PROVIDER in ("mini", "minimax"):
        return _minimax_tts(text, emotion_tag, model)
    return None


def _detect_audio_format(data: bytes) -> str:
    """根据 magic bytes 检测音频格式，返回 MIME type。"""
    if len(data) < 8:
        return "application/octet-stream"
    # MP3: ID3 tag 或 frame sync (0xFF 0xE0)
    if data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mpeg"
    # M4A/MP4/AAC: ftyp box
    if data[4:8] == b"ftyp":
        return "audio/mp4"
    # WAV: RIFF
    if data[:4] == b"RIFF":
        return "audio/wav"
    # OGG: OggS
    if data[:4] == b"OggS":
        return "audio/ogg"
    return "audio/mpeg"  # 默认当 mp3


def _minimax_tts(text: str, emotion_tag: str = "", model: str = None):
    if not MINIMAX_API_KEY:
        # 未配置 Key：静默降级，前端会自动显示文字
        return None

    emotion, speed, pitch = _emotion_settings(emotion_tag)
    voice_setting = {
        "voice_id": MINIMAX_VOICE_ID,
        "speed": speed,
        "vol": MINIMAX_VOL,
        "pitch": pitch,
    }
    if emotion:
        voice_setting["emotion"] = emotion

    url = "https://api.minimaxi.com/v1/t2a_v2"
    body = {
        "model": model or MINIMAX_MODEL,
        "text": text,
        "stream": False,
        "voice_setting": voice_setting,
        "audio_setting": {
            "sample_rate": 32000,
            "bitrate": 128000,
            "format": "mp3",
            "channel": 1,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + MINIMAX_API_KEY,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa — 任何失败都降级为文字
        return None
    # 诊断：把 MiniMax 返回的业务错误打到 stderr，便于在后端日志排查（如 1008 余额不足）
    import sys
    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        print("[TTS] MiniMax 业务错误 %s: %s" % (
            base_resp.get("status_code"), base_resp.get("status_msg")), file=sys.stderr)
        return None
    audio_b64 = (data.get("data") or {}).get("audio", "")
    if not audio_b64:
        return None
    raw = _decode_audio_field(audio_b64)
    if not raw:
        return None
    return raw, _detect_audio_format(raw)


def _decode_audio_field(s: str):
    """解码 MiniMax 返回的音频字段。

    ⚠️ 关键：MiniMax T2A v2 实际返回的是 **HEX 字符串**（以 "4944"="ID3" 开头），
    并非 base64！早期误用 base64.b64decode 会得到乱码（e3 de 38 df...），浏览器无法播放。
    这里优先按 HEX 解码，失败再兜底 base64，保证两个格式都能正确还原。
    """
    s = (s or "").strip()
    # 优先 HEX（MiniMax 真实格式）
    try:
        return bytes.fromhex(s)
    except ValueError:
        pass
    # 兜底 base64（兼容个别返回真 base64 的情况）
    try:
        return base64.b64decode(s)
    except Exception:
        return None


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--preview":
        # 仅预览清洗+标签+停顿后的文本（不需要 Key / 网络），用于核对语气词与节奏处理
        samples = [
            "咳咳，用户你终于来啦。嗯……今天有没有想我？",
            "唉，算了，唔，我还是自己待着吧。",
            "哈哈哈你真好笑！想用户了就直说嘛。",
            "（害羞地笑）其实……我有点期待与你交流。",
        ]
        for s in samples:
            cleaned = _clean_tts_text(s)
            mapped = _map_filler_words(cleaned)
            paused = _add_rhythm_pauses(mapped)
            print("原文 :", s)
            print("合成 :", paused)
            print("-" * 40)
        sys.exit(0)
    out = sys.argv[1] if len(sys.argv) > 1 else "用户，今天有没有想我一点点"
    tag = sys.argv[2] if len(sys.argv) > 2 else "友好互动"
    audio = synthesize(out, tag)
    if audio:
        with open("tts_test.mp3", "wb") as f:
            f.write(audio[0])
        print("OK, bytes =", len(audio[0]))
    else:
        print("FAILED (检查 MINIMAX_API_KEY / 网络)")

"""
draw_intent.py — 聊天里的「自动生图」意图判定（纯规则，零 LLM 调用、零新依赖）。

触发场景（用户原话示例）：
  - "想看你穿婚纱的样子"   → 生成「Assistant穿婚纱」的图片（默认写实）
  - "看看你生气的样子"     → 生成「Assistant生气」的图片（默认写实）
  - "想看二次元的你"       → 风格词命中 → 生成二次元（anime）风格的Assistant
  - "画个古风的她"         → 次要触发（含风格词 + 角色）

设计要点：
  - 只做「识别 + 提取描述 + 选风格」，真正的提示词扩写仍交给 image_prompt.craft_image_prompt
    （在 /api/vision/draw 链路里做），这里只产出干净的 {prompt, style}。
  - prompt 主语强制用「Assistant」，避免使用「你」被扩写层误解为用户（用户）本人。
  - 默认 style="real"（写实真人）；仅当用户显式提到二次元/动漫/2d 等词时才用 "anime"。
  - 只在非常明确的「X 的样子」结构或「画/看 + 角色 + 风格词」结构才触发，避免日常对话误生图。
"""

import re

# 风格关键词：命中即说明用户想要「二次元 / 2D」而非写实
# 注：Q版（chibi）形象已在 2026-08-03 重启计划中废弃，不再作为可生成风格。
_ANIME_KEYWORDS = [
    "二次元", "动漫", "2d", "2 d", "漫画", "卡通", "插画", "手绘",
    "日系插画", "动画风", "动画风格", "赛璐璐", "二次元风",
]

# 画面主角指代（都对应Assistant）
_ROLE_WORDS = ["你", "Assistant", "她", "角色"]

# 主触发：角色词 ……（0~40字）…… 的样子
_MAIN_RE = re.compile(r"(你|Assistant|她|角色)([\s\S]{0,40}?)的样子")

# 次要触发：画/看/来张 +（0~20字）+ 角色词（需配合风格词，见 detect 逻辑）
_SUB_RE = re.compile(r"(画|生成|来张|来一张|看|给我看|给我画|见识)([\s\S]{0,20}?)(你|Assistant|她|角色)")


def _is_anime(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in _ANIME_KEYWORDS)


def detect_draw_intent(text: str):
    """判定是否要自动生图。命中返回 {"prompt": str, "style": "real"|"anime"}，否则返回 None。"""
    t = (text or "").strip()
    if not t:
        return None

    anime = _is_anime(t)
    desc = None

    # 1) 主触发：明确的「…角色…的样子」结构
    m = _MAIN_RE.search(t)
    if m:
        desc = m.group(2).strip(" 的、，,。.　")
    else:
        # 2) 次要触发：含风格词（二次元等）且出现「画/看 + 角色」
        if anime and _SUB_RE.search(t):
            desc = ""
        else:
            return None

    # 组装 prompt：主语固定「Assistant」，避免「你」被扩写成用户本人
    role = "Assistant"
    if anime:
        # 去掉描述里残留的风格词，避免重复描述
        for k in _ANIME_KEYWORDS:
            desc = (desc or "").replace(k, "")
        desc = desc.strip(" 的、，,。.　")

    # 描述极短或为空时（如「最美的样子」），补充默认形象锚点，避免 LLM 自由发挥跑偏
    _DEFAULT_LOOK = "，白色长发扎成双马尾，天蓝色眼睛，身穿白色连衣裙领口淡蓝色蝴蝶结，白鞋"
    if desc:
        prompt = role + desc
        # 若描述未提及任何外貌/服装词，追加默认形象锚点
        _look_keywords = ["裙", "衣", "服", "发", "眼", "鞋", "妆", "饰", "婚纱", "礼服", "旗袍", "JK", "水手服"]
        if not any(kw in desc for kw in _look_keywords):
            prompt = prompt + _DEFAULT_LOOK
    else:
        prompt = role + "，默认形象" + _DEFAULT_LOOK

    if anime:
        prompt = prompt + (" 二次元动漫风格" if desc else " 二次元动漫形象")

    return {"prompt": prompt, "style": "anime" if anime else "real"}


if __name__ == "__main__":
    tests = [
        "想看你穿婚纱的样子",
        "看看你生气的样子",
        "给我看看你古风的样子",
        "想看二次元的你",
        "画个二次元的她",
        "你今天真好看",          # 不应触发
        "看看你",                # 不应触发
        "你觉得我这个样子怎么样",  # 不应触发
        "想看Assistant在夏威夷海边的样子",
        "看看你可爱的样子",
    ]
    for s in tests:
        print(f"{s!r:30} -> {detect_draw_intent(s)}")

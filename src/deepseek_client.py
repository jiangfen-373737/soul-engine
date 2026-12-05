"""
deepseek_client.py — DeepSeek V4 调用封装（OpenAI 兼容）
文档: https://api-docs.deepseek.com/
模型: deepseek-v4-pro (默认·强推理) | deepseek-v4-flash (快·省)
注意: 旧模型 deepseek-chat / deepseek-reasoner 已于 2026-07-24 停用。
"""
import os
import re
import json
import html
import urllib.request
import urllib.parse
from openai import OpenAI

BASE_URL = "https://api.deepseek.com"
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

# 联网搜索总开关（默认开；设为 0 / false 可关闭，避免依赖外网）
WEB_SEARCH_ENABLED = os.environ.get("JOOXI_WEB_SEARCH", "1").lower() not in ("0", "false", "no")

# 惰性初始化：缺 API Key 时也能导入模块（对话走开发兜底回复）
_client = None

# 括号动作/神态描写（中英文括号）清洗：远程文字聊天里不存在肢体动作
_PAREN_RE = re.compile(r"（[^）]*）|\([^)]*\)")

# 联网搜索工具定义（标准 function 类型，DeepSeek 官方 chat 接口支持）
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "当用户的问题需要实时信息、最新新闻、当前事实、具体数据、"
            "或你知识截止之后/不确定的内容时使用。输入搜索关键词，"
            "返回若干条相关网页标题与摘要。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "用于搜索的关键词或问题"}
            },
            "required": ["query"],
        },
    },
}


def _bing_search(query: str, n: int = 5) -> str:
    """用 Bing 网页搜索取前 n 条结果摘要（无需额外密钥）。"""
    q = urllib.parse.quote(query)
    url = "https://www.bing.com/search?q=" + q + "&setlang=zh-CN&cc=CN"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
            ),
            "Accept-Language": "zh-CN,zh;q=0.9",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read().decode("utf-8", "ignore")
    except Exception as exc:  # noqa
        return f"（搜索失败：{exc}）"

    def strip(s: str) -> str:
        s = re.sub(r"<[^>]+>", "", s)
        return html.unescape(s).strip()

    blocks = re.findall(r'<li class="b_algo".*?</li>', raw, re.S)
    results = []
    for b in blocks[: n * 2]:
        if len(results) >= n:
            break
        t = re.search(r"<h2>(?:<a[^>]*>)?(.*?)(?:</a>)?</h2>", b, re.S)
        s = re.search(r"<p[^>]*>(.*?)</p>", b, re.S)
        title = strip(t.group(1)) if t else ""
        snip = strip(s.group(1)) if s else ""
        if title:
            results.append(f"- {title}：{snip}")
    if not results:
        # 兜底：抓取通用摘要段落
        for p in re.findall(r'<p class="[^"]*b_lineclamp[^"]*">(.*?)</p>', raw, re.S)[:n]:
            txt = strip(p)
            if txt:
                results.append(f"- {txt}")
    if not results:
        return "（未找到相关结果）"
    return "联网搜索结果：\n" + "\n".join(results[:n])


def clean_reply(text: str) -> str:
    """清洗模型输出：删除括号里的动作/神态描写，折叠多余空白。
    用于后端模式，保证对话历史与记忆库都不含舞台提示。"""
    if not text:
        return text
    text = _PAREN_RE.sub("", text)            # 删 (动作)(神态)
    text = re.sub(r"[ \t]{2,}", " ", text)    # 折叠连续空格
    text = re.sub(r"\n{3,}", "\n\n", text)    # 折叠过多空行
    return text.strip()


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=API_KEY or "sk-nokey", base_url=BASE_URL)
    return _client


def chat(
    system_prompt: str,
    history: list,          # [{"role":"user"/"assistant","content":""}]
    user_msg: str,
    temperature: float = 0.9,
    use_thinking: bool = False,   # 思考模式（后端默认开启，由 do_chat 传入）
    reasoning_effort: str = "high",
    web_search: bool = True,      # 联网搜索：模型仅在判断需要时才触发
    max_tokens: int = None,       # 限制输出长度（通话场景用较短值加速）
    model: str = None,            # 模型覆盖：None→全局 MODEL；通话可单独传更快模型
) -> str:
    messages = [{"role": "system", "content": system_prompt}]
    messages += history
    messages.append({"role": "user", "content": user_msg})

    client = _get_client()
    kwargs = dict(
        model=model or MODEL,
        messages=messages,
        temperature=temperature,
        stream=False,
    )
    if max_tokens and max_tokens > 0:
        kwargs["max_tokens"] = max_tokens
    # 联网搜索：用标准 function 工具，模型自动决定是否检索（普通闲聊不触发）
    if web_search and WEB_SEARCH_ENABLED:
        kwargs["tools"] = [SEARCH_TOOL]
        kwargs["tool_choice"] = "auto"
    # V4 思考模式（可选，复杂场景开）
    if use_thinking:
        kwargs["reasoning_effort"] = reasoning_effort
        kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

    resp = client.chat.completions.create(**kwargs)
    msg = resp.choices[0].message

    # 若模型决定联网搜索：执行搜索 -> 注入上下文 -> 再生成最终回答
    if web_search and WEB_SEARCH_ENABLED and getattr(msg, "tool_calls", None):
        for tc in msg.tool_calls:
            if getattr(tc.function, "name", "") == "web_search":
                try:
                    q = json.loads(tc.function.arguments or "{}").get("query", "")
                    ctx = _bing_search(q)
                except Exception:  # noqa
                    ctx = "（搜索解析失败）"
                messages.append({"role": "assistant", "content": None, "tool_calls": [tc]})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": ctx or "（未找到相关结果）"})
        # 二次调用给最终答案（不再带工具，避免循环；按用户设置决定是否思考）
        kwargs2 = dict(model=model or MODEL, messages=messages, temperature=temperature, stream=False)
        if max_tokens and max_tokens > 0:
            kwargs2["max_tokens"] = max_tokens
        if use_thinking:
            kwargs2["reasoning_effort"] = reasoning_effort
            kwargs2["extra_body"] = {"thinking": {"type": "enabled"}}
        resp = client.chat.completions.create(**kwargs2)
        msg = resp.choices[0].message

    content = msg.content
    if not content and getattr(msg, "tool_calls", None):
        content = "（联网查询暂时没拿到结果，用户你换个说法再问一遍好不好～）"
    return clean_reply(content or "")


def chat_stream(
    system_prompt: str,
    history: list,
    user_msg: str,
    temperature: float = 0.85,
    use_thinking: bool = False,
    web_search: bool = False,   # 流式模式默认关搜索：避免 tool_calls 二次调用把流式搞复杂
    model: str = None,          # 模型覆盖：None→全局 MODEL；通话可单独传更快模型
    max_tokens: int = None,     # 输出硬上限（通话场景用较小值强制短回复）
) -> "Iterator[str]":
    """流式版本（同步生成器）：逐增量 yield 模型输出 content。

    专为语音通话「边想边说」场景设计：
    - 关闭思考（use_thinking 默认 False，通话已强制）：降低首 token 延迟。
    - 关闭联网搜索：流式下 tool_calls 需要二次调用，会让音频切分时机失控，通话闲聊也基本不触发搜索。
    - 返回的只是裸 content 增量，清洗/切句/情绪由编排层（soul_core.stream_chat）负责。
    """
    messages = [{"role": "system", "content": system_prompt}]
    messages += history
    messages.append({"role": "user", "content": user_msg})

    client = _get_client()
    kwargs = dict(
        model=model or MODEL,
        messages=messages,
        temperature=temperature,
        stream=True,
    )
    if max_tokens and max_tokens > 0:
        kwargs["max_tokens"] = max_tokens
    if use_thinking:
        kwargs["reasoning_effort"] = "high"
        kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

    stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)
        if content:
            yield content


if __name__ == "__main__":
    from persona import build_system_prompt
    print(chat(build_system_prompt(), [], "在吗？", use_thinking=False))

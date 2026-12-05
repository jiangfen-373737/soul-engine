"""
app.py — 私有陪伴 Web App 后端（FastAPI）· 薄转发层
真实的「灵魂编排」已迁入 soul_core.SoulCore（载体无关）。

本文件现在只负责：
  - HTTP 路由（把请求归一成 Intent 送进 SoulCore）
  - API 令牌保护（防陌生人滥用 / 污染记忆）
  - 静态资源 / PWA 托管
  - /api/tts 直接转发语音合成（TTS 是「嗓子」，与大脑解耦）

运行：
  cd src && PYTHONPATH="<pkgs>;." python -m uvicorn app:app --host 127.0.0.1 --port 8765

接口：
  GET  /                -> 聊天页面
  POST /api/chat        -> {"message","use_thinking","voice_sensitivity","voice_cap100"}
  POST /api/tts         -> {"text"} -> 音频流
  POST /api/proactive   -> Assistant主动发一条
  POST /api/reset       -> 清空本轮对话
  GET  /soul/state      -> 灵魂当前状态（情绪6维 + 记忆规模）· 验证解耦用
  GET  /static/*        -> 前端静态资源 / PWA
"""
import os
import asyncio
import json
import base64
import time
import threading
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Request, HTTPException, Depends, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from tts_client import synthesize
from soul_core import SoulCore, Intent
from vision_service import available as vision_available
from image_prompt import craft_image_prompt, infer_image_size
from stt_service import transcribe as stt_transcribe, available as stt_available
from diary import read_diary, list_diaries, diary_exists

# ---------- 初始化 ----------
ROOT = Path(__file__).resolve().parent.parent      # 项目根
STATIC = ROOT / "static"
USER_ID = "owner"                                  # 单人：固定用户

# SoulCore 在实例化时完成 init_db / seed_owner / load_history / 构建系统提示
soul = SoulCore(USER_ID)

# 后端常驻调度：每分钟判断一次，按【服务器时间】主动生成消息（页面关了也照常跑）。
# 前端只负责轮询取回显示，时间感知完全由后端时钟驱动。
def _proactive_scheduler_loop():
    while True:
        try:
            soul._proactive_scheduler_tick()
        except Exception:  # noqa
            pass
        time.sleep(60)

threading.Thread(target=_proactive_scheduler_loop, daemon=True, name="proactive-sched").start()

app = FastAPI(title="拟人化角色对话引擎")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


# ---------- API 令牌保护（防止陌生人滥用 / 污染记忆） ----------
API_TOKEN = os.environ.get("API_TOKEN", "")


def _is_same_origin(req: Request) -> bool:
    host = req.headers.get("host", "")
    origin = req.headers.get("origin") or req.headers.get("referer") or ""
    if not host or not origin:
        return False
    return urlparse(origin).netloc == host


def require_token(request: Request):
    if not API_TOKEN:
        return
    if _is_same_origin(request):
        return
    token = request.query_params.get("token") or request.headers.get("X-API-Token")
    if token != API_TOKEN:
        raise HTTPException(status_code=403, detail="缺少或错误的 API 令牌")


def _ws_token_ok(token: str) -> bool:
    """WebSocket 握手时的令牌校验（与 HTTP 同源免令牌规则一致）。"""
    if not API_TOKEN:
        return True
    return token == API_TOKEN


# ---------- 路由 ----------
@app.get("/")
def index():
    return FileResponse(str(STATIC / "index.html"))


@app.get("/api/info", dependencies=[Depends(require_token)])
def info():
    """返回后端实际使用的模型与思考能力，便于前端设置页确认。"""
    return JSONResponse({
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro"),
        "thinking_supported": True,
        "vision_available": vision_available(),
        "stt_available": stt_available(),
    })


@app.post("/api/chat", dependencies=[Depends(require_token)])
async def do_chat(request: Request):
    data = await request.json()
    text = (data.get("message") or "").strip()
    use_thinking = bool(data.get("use_thinking", False))
    voice_mode = (data.get("voice_mode") or "").strip()
    if not text:
        return JSONResponse({"reply": "嗯？"})
    try:
        b = soul.handle_chat(
            text,
            use_thinking=use_thinking,
            voice_sensitivity=float(data.get("voice_sensitivity", 1.0)),
            voice_cap100=bool(data.get("voice_cap100", True)),
            voice_mode=voice_mode,
        )
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse(b.to_dict())


# ============================================================
# 语音通话「边想边说」流式端点（SSE）
# 仅 voice_mode=="call" 的前端使用：LLM 一边生成 token，后端一边按句切分、
# 一边调 MiniMax turbo 合成、一边把每段音频（base64 mp3）推给前端即时播放。
# 文本聊天仍走上面的 /api/chat（整段返回），互不影响。
# ============================================================
_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",   # 防止 nginx/网关缓冲，保证逐段即时下发
}


def _sse(event: str, payload: dict) -> str:
    """把事件包成 SSE 文本块（event: / data:）。"""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/chat_stream", dependencies=[Depends(require_token)])
async def do_chat_stream(request: Request):
    data = await request.json()
    text = (data.get("message") or "").strip()
    use_thinking = bool(data.get("use_thinking", False))
    voice_mode = (data.get("voice_mode") or "").strip()

    if not text:
        async def _empty():
            yield _sse("audio", {"index": 0, "text": "嗯？", "audio": None})
            yield _sse("done", {"reply": "嗯？"})
        return StreamingResponse(_empty(), media_type="text/event-stream", headers=_SSE_HEADERS)

    intent = Intent(
        user_id=USER_ID,
        text=text,
        mode="chat",
        use_thinking=use_thinking,
        voice_sensitivity=float(data.get("voice_sensitivity", 1.0)),
        voice_cap100=bool(data.get("voice_cap100", True)),
        voice_mode=voice_mode,
    )

    async def _gen():
        async for event, payload in soul.stream_chat(intent):
            yield _sse(event, payload)

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@app.post("/api/tts", dependencies=[Depends(require_token)])
async def do_tts(request: Request):
    """把一段文本合成语音，返回音频流。前端语音条点播时调用。"""
    data = await request.json()
    text = (data.get("text") or "").strip()
    emotion_tag = (data.get("emotion") or "").strip()
    model = (data.get("model") or "").strip()   # 通话场景传 speech-2.8-turbo 降延迟
    if not text:
        return JSONResponse({"error": "empty"}, status_code=400)
    try:
        result = await asyncio.to_thread(synthesize, text, emotion_tag, model or None)
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    if not result:
        # 清洗后没有可发音内容（如只剩标点/引号/停顿标签），降级为文字，不返回 500/502
        return JSONResponse({"error": "empty_or_unpronounceable"}, status_code=400)
    audio_bytes, mime_type = result
    return Response(content=audio_bytes, media_type=mime_type)


@app.post("/api/proactive", dependencies=[Depends(require_token)])
def do_proactive():
    """Assistant主动发一条消息（不依赖用户输入），由时间场景驱动。"""
    try:
        b = soul.handle_proactive()
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse(b.to_dict())


@app.get("/api/proactive/pending", dependencies=[Depends(require_token)])
def proactive_pending():
    """前端轮询：取回后端在正确服务器时间生成的主动消息（页面关闭期间也会累积）。

    返回 {"messages": [{"ts": <毫秒时间戳>, "text": "..."}, ...]}，取回即清空。
    """
    return JSONResponse({"messages": soul.take_pending_proactive()})


@app.post("/api/reset", dependencies=[Depends(require_token)])
def reset():
    soul.handle_reset()
    return JSONResponse({"ok": True})


@app.post("/api/reboot", dependencies=[Depends(require_token)])
def reboot():
    """重启计划：清空全部记忆 + 日记，把今天设为Assistant的第一天。"""
    try:
        res = soul.handle_reboot()
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse(res)


# ============================================================
# 日记小功能（云端 Markdown，独立于 memory.db 记忆文件）
# ============================================================
@app.post("/api/diary/write", dependencies=[Depends(require_token)])
async def diary_write(request: Request):
    """立即生成并保存当天（或指定 date）日记。返回 {ok, date}。"""
    date_str = None
    try:
        data = await request.json()
        date_str = (data or {}).get("date")
    except Exception:  # noqa
        pass
    if not date_str:
        from datetime import datetime, timezone, timedelta
        date_str = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    try:
        ok = soul._generate_and_save_diary(date_str)
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse({"ok": ok, "date": date_str})


@app.get("/api/diary/read", dependencies=[Depends(require_token)])
def diary_read(date: str = ""):
    """读取某天日记；不传 date 取最近一篇。返回 {date, text} 或 {date:null}。"""
    if not date:
        recent = list_diaries(1)
        date = recent[0] if recent else None
    if not date or not diary_exists(date):
        return JSONResponse({"date": date, "text": None})
    return JSONResponse({"date": date, "text": read_diary(date)})


@app.get("/api/diary/list", dependencies=[Depends(require_token)])
def diary_list():
    """列出已有日记日期（倒序）。返回 {dates:[...]}。"""
    return JSONResponse({"dates": list_diaries(30)})


@app.get("/soul/state", dependencies=[Depends(require_token)])
def soul_state():
    """灵魂当前状态：情绪（兼容三元 + 完整6维）+ 记忆规模。验证「解耦」用。"""
    return JSONResponse(soul.get_state())


@app.post("/soul/memory/consolidate", dependencies=[Depends(require_token)])
def memory_consolidate():
    """手动触发记忆巩固（自动触发也会调同一函数）；返回新写入的 milestone 条数。"""
    try:
        added = soul.consolidate_now()
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse({"ok": True, "added": added})


@app.get("/soul/memory/soft", dependencies=[Depends(require_token)])
def memory_soft():
    """列出尚未确认的 soft 事实（记忆复核面板用）。"""
    try:
        facts = soul.list_soft_facts()
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse({"facts": facts})


# ============================================================
# 语音识别（ASR）：让Assistant「听到」用户说的话
# 前端录音（建议转 WAV）→ 上传 → DashScope paraformer 异步转写 → 返回文字
# ============================================================
@app.post("/api/asr", dependencies=[Depends(require_token)])
async def do_asr(request: Request):
    """语音识别：前端把录音转成 base64（data url 或纯 base64 + fmt）上传，返回识别文字。

    用 JSON base64 而非 multipart，避免额外依赖 python-multipart（与视觉接口风格一致）。
    """
    try:
        data = await request.json()
    except Exception:  # noqa
        return JSONResponse({"error": "bad json"}, status_code=400)
    audio = data.get("audio") or ""
    fmt = (data.get("fmt") or "wav").lower()
    if audio.startswith("data:"):
        _, _, b64 = audio.partition(",")
    else:
        b64 = audio
    try:
        raw = base64.b64decode(b64)
    except Exception:  # noqa
        return JSONResponse({"error": "bad_audio"}, status_code=400)
    if not raw:
        return JSONResponse({"error": "empty"}, status_code=400)
    ctype = "audio/wav" if fmt == "wav" else ("audio/webm" if fmt == "webm" else "audio/ogg")
    fname = "voice." + fmt
    try:
        text = stt_transcribe(raw, fname, ctype, timeout=60)
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    if not text:
        return JSONResponse({"error": "empty_result"}, status_code=422)
    return JSONResponse({"text": text})


# ============================================================
# 通义 Qwen 视觉：看 + 画 一块做（统一 DASHSCOPE_API_KEY）
# ============================================================
@app.post("/api/vision/see", dependencies=[Depends(require_token)])
async def vision_see(request: Request):
    """视觉理解：前端把图片（base64 / data url）发来，Assistant看后文字回应。"""
    try:
        data = await request.json()
    except Exception:  # noqa
        return JSONResponse({"error": "bad json"}, status_code=400)
    image = data.get("image") or ""
    question = data.get("question")
    try:
        answer = soul.see_image(image, question)
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse({"answer": answer})


@app.post("/api/vision/draw", dependencies=[Depends(require_token)])
async def vision_draw(request: Request):
    """文生图：前端给提示词，Assistant画一张图（url + base64 二选一）。"""
    try:
        data = await request.json()
    except Exception:  # noqa
        return JSONResponse({"error": "bad json"}, status_code=400)
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse({"error": "empty prompt"}, status_code=400)
    style = (data.get("style") or "anime").strip()
    try:
        # 先把口语扩写成专业生图提示词（异常自动降级为原话）
        detailed = await asyncio.to_thread(craft_image_prompt, prompt, style)
        # 写实风格根据描述自动选择 9:16（默认）或 16:9（场景）；前端也可显式传 size 覆盖
        size = data.get("size") or infer_image_size(detailed or prompt, style)
        res = soul.draw_image(detailed, size, style)
    except Exception as exc:  # noqa
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse({
        "image_url": res.get("image_url"),
        "image_b64": res.get("image_b64"),
        "prompt": detailed,
    })


# ============================================================
# WebSocket：实时意图 / 行为流（灵魂 API 的核心载体无关通道）
# 任何「身体」（网页 / 手机 / 机器人）都通过它和灵魂实时双向通信：
#   客户端发 Intent JSON → 服务端逐条下发 Behavior 事件流（start / segment / emotion / done）
# 这是「换身体不换魂」的真正证明，实时通话、机器人身体都建立在此之上。
# ============================================================
@app.websocket("/soul/stream")
async def soul_stream(ws: WebSocket):
    await ws.accept()
    token = ws.query_params.get("token")
    if not _ws_token_ok(token):
        await ws.send_json({"type": "error", "detail": "缺少或错误的 API 令牌"})
        await ws.close(code=1008)
        return
    try:
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except Exception:  # noqa
                await ws.send_json({"type": "error", "detail": "JSON 解析失败"})
                continue

            intent = Intent(
                user_id=USER_ID,
                text=(data.get("text") or "").strip(),
                mode=data.get("mode", "chat"),
                use_thinking=bool(data.get("use_thinking", False)),
                voice_sensitivity=float(data.get("voice_sensitivity", 1.0)),
                voice_cap100=bool(data.get("voice_cap100", True)),
                voice_mode=data.get("voice_mode", ""),
            )
            await ws.send_json({"type": "start", "mode": intent.mode})
            try:
                b = await asyncio.to_thread(soul.handle_intent, intent)
            except Exception as exc:  # noqa
                await ws.send_json({"type": "error", "detail": str(exc)})
                continue

            # 逐气泡流式下发（真实 LLM token 流式化是下一步升级，协议已预留）
            for i, seg in enumerate(b.segments):
                await ws.send_json({
                    "type": "segment",
                    "index": i,
                    "text": seg.get("text", ""),
                    "voice": bool(seg.get("voice", False)),
                })
            await ws.send_json({
                "type": "emotion",
                "emotion": b.emotion,
                "emotion6": b.emotion6,
            })
            await ws.send_json({
                "type": "done",
                "reply": b.reply,
                "mode": b.mode,
                "slot": b.proactive_slot,
            })
    except WebSocketDisconnect:
        pass


# ---------- 根路径静态兜底 ----------
@app.get("/{path:path}")
async def serve_root_assets(path: str):
    if path.startswith("api/") or path == "api":
        raise HTTPException(status_code=404)
    if path.startswith("soul/"):
        raise HTTPException(status_code=404)
    candidate = STATIC / path
    if candidate.is_file():
        return FileResponse(str(candidate))
    return FileResponse(str(STATIC / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

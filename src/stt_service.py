"""
stt_service.py — 通义听悟 / paraformer 录音文件转写（ASR）
让Assistant「听到」用户说的话：前端录音 → 后端上传 DashScope → 异步转写 → 返回文字。

设计约束（对齐 vision_service.py 风格）：
  - 仅标准库 urllib + 原生 multipart/form-data，零新增依赖
  - 缺 DASHSCOPE_API_KEY 时 transcribe 抛 SttUnavailable，绝不拖垮聊天主链路

配置（环境变量）：
  DASHSCOPE_API_KEY    必填（与视觉 / 生图共用）
  DASHSCOPE_ASR_MODEL  转写模型，默认 paraformer-v1（便宜 · 中文稳）
"""
import os
import time
import json
import uuid
import urllib.request
import urllib.error

API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
ASR_MODEL = os.environ.get("DASHSCOPE_ASR_MODEL", "paraformer-v1")
FILES_URL = "https://dashscope.aliyuncs.com/api/v1/files"
TRANSCRIBE_URL = "https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription"
TASK_URL = "https://dashscope.aliyuncs.com/api/v1/tasks/"


class SttUnavailable(Exception):
    """语音识别这种「锦上添花」操作失败时抛出，由上层降级处理。"""
    pass


def available() -> bool:
    return bool(API_KEY)


def _auth_headers(extra=None):
    h = {"Authorization": "Bearer " + (API_KEY or "nokey")}
    if extra:
        h.update(extra)
    return h


def _post_json(url, payload, headers, timeout=60):
    data = json.dumps(payload).encode("utf-8")
    h = {"Content-Type": "application/json"}
    h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def _get_json(url, headers=None, timeout=30):
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def _http_get(url, timeout=30):
    """下载公开链接（如转录结果 JSON），不带鉴权头。"""
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _guess_ext(content_type: str) -> str:
    ct = (content_type or "").lower()
    if "webm" in ct:
        return ".webm"
    if "ogg" in ct or "opus" in ct:
        return ".ogg"
    if "mp3" in ct or "mpeg" in ct:
        return ".mp3"
    if "wav" in ct:
        return ".wav"
    if "m4a" in ct or "mp4" in ct:
        return ".m4a"
    if "flac" in ct:
        return ".flac"
    return ".bin"


def _upload_file(data: bytes, filename: str, content_type: str) -> str:
    """手写 multipart/form-data 上传到 DashScope files，返回其 OSS 临时可访问 url。

    注意：DashScope 录音文件转写只接受「公网音频 URL」，不支持直接传字节。
    这里把音频先上传到 DashScope 自己的文件存储（返回带 STS 令牌的临时 OSS 链接），
    再把这个链接交给转写服务 —— 语音只短暂存在于 DashScope 侧，自己服务器无需暴露。
    """
    boundary = "----sttb" + uuid.uuid4().hex
    body = bytearray()
    body += ("--" + boundary + "\r\n").encode("utf-8")
    body += ('Content-Disposition: form-data; name="file"; filename="%s"\r\n'
             % filename).encode("utf-8")
    body += ("Content-Type: %s\r\n\r\n" % content_type).encode("utf-8")
    body += data
    body += b"\r\n"
    body += ("--" + boundary + "--\r\n").encode("utf-8")
    req = urllib.request.Request(
        FILES_URL, data=bytes(body),
        headers=_auth_headers({
            "Content-Type": "multipart/form-data; boundary=" + boundary,
        }),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode("utf-8", "ignore"))
    up = (d.get("data") or {}).get("uploaded_files") or []
    if not up:
        raise SttUnavailable("文件上传失败：" + json.dumps(d, ensure_ascii=False)[:200])
    file_id = up[0].get("file_id")
    if not file_id:
        raise SttUnavailable("文件上传未返回 file_id：" + json.dumps(d, ensure_ascii=False)[:200])
    # 取回 OSS 临时链接（带 STS 令牌，DashScope 转写服务可访问）
    try:
        gd = _get_json(FILES_URL + "/" + file_id, _auth_headers(), timeout=20)
    except Exception as e:  # noqa
        raise SttUnavailable("获取文件链接失败：" + str(e))
    url = (gd.get("data") or {}).get("url")
    if not url:
        raise SttUnavailable("获取文件链接失败：" + json.dumps(gd, ensure_ascii=False)[:200])
    return url


def transcribe(audio: bytes, filename: str = "voice.webm",
               content_type: str = "audio/webm", timeout: int = 60) -> str:
    """
    把一段录音转成文字。
    返回：成功 -> 识别文字（已 strip）；失败 -> 抛 SttUnavailable。
    """
    if not API_KEY:
        raise SttUnavailable("未配置 DASHSCOPE_API_KEY，语音识别不可用")
    if not audio:
        raise SttUnavailable("空音频")

    file_url = _upload_file(audio, filename, content_type)

    payload = {
        "model": ASR_MODEL,
        "input": {"file_urls": [file_url]},
        "parameters": {"channel_id": [0], "language_hints": ["zh", "en"]},
    }
    try:
        d = _post_json(TRANSCRIBE_URL, payload,
                       _auth_headers({"X-DashScope-Async": "enable"}), timeout=30)
    except urllib.error.HTTPError as e:
        raise SttUnavailable("转写请求失败：" + str(e))
    except Exception as e:  # noqa
        raise SttUnavailable("转写请求异常：" + str(e))

    task_id = (d.get("output") or {}).get("task_id")
    if not task_id:
        raise SttUnavailable("转写任务创建失败：" + json.dumps(d, ensure_ascii=False)[:200])

    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        time.sleep(2)
        try:
            td = _get_json(TASK_URL + task_id, _auth_headers(), timeout=20)
        except Exception as e:  # noqa
            last_err = str(e)
            continue
        status = (td.get("output") or {}).get("task_status")
        if status == "SUCCEEDED":
            results = (td.get("output") or {}).get("results") or []
            if not results:
                raise SttUnavailable("转写成功但无结果返回")
            turl = results[0].get("transcription_url")
            if turl:
                try:
                    raw = _http_get(turl, timeout=20)
                    rj = json.loads(raw.decode("utf-8", "ignore"))
                except Exception:  # noqa
                    raise SttUnavailable("转录结果下载失败")
                transcripts = rj.get("transcripts") or []
                if transcripts:
                    return (transcripts[0].get("text") or "").strip()
                return (results[0].get("transcription") or results[0].get("text") or "").strip()
            return (results[0].get("transcription") or results[0].get("text") or "").strip()
        if status == "FAILED":
            raise SttUnavailable("转写失败：" + json.dumps(td.get("output"), ensure_ascii=False)[:200])
        last_err = "任务状态：" + str(status)

    raise SttUnavailable("转写超时（%ss），%s" % (timeout, last_err))


if __name__ == "__main__":
    print("available:", available())

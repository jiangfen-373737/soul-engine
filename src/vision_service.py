"""
vision_service.py — 通义千问（Qwen）视觉理解 + 文生图 统一封装
把「看」和「画」放一块：同一个服务、同一个 DASHSCOPE_API_KEY。

  - see(image, question) : 视觉理解（Qwen-VL，OpenAI 兼容接口），返回文字回答
  - draw(prompt, size)   : 文生图（万相 / DashScope 图像合成异步 API），返回图片

设计约束（对齐项目风格）：
  - 仅用标准库 urllib + json + base64，零新依赖（不污染 pkgs 环境）
  - 缺 DASHSCOPE_API_KEY 时 see 返回友好文本、draw 抛 VisionUnavailable，
    绝不拖垮聊天主链路（主聊天走 DeepSeek，互不影响）

配置（环境变量，与现有 DE/MM Key 同方式由进程环境注入）：
  DASHSCOPE_API_KEY   必填，缺省则视觉能力不可用
  QWEN_VL_MODEL       视觉理解模型，默认 qwen3-vl-flash（便宜）
  QWEN_IMAGE_MODEL    生图模型，默认 wanx2.1-t2i-turbo（极速·便宜）
  DASHSCOPE_BASE      兼容接口 base（可选，用于中转/代理）
"""
import os
import time
import json
import base64
import urllib.request
import urllib.error
import urllib.parse

API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
VL_MODEL = os.environ.get("QWEN_VL_MODEL", "qwen3-vl-flash")
IMAGE_MODEL = os.environ.get("QWEN_IMAGE_MODEL", "wanx2.1-t2i-turbo")
COMPAT_BASE = os.environ.get("DASHSCOPE_BASE",
                             "https://dashscope.aliyuncs.com/compatible-mode/v1")

VL_SYS = (
    "你是Assistant，一个专业友好的 AI 助手。用户会发图片给你，"
    "你要像微信聊天那样，用一句话自然地回应他、聊聊这张图，"
    "可以带点小情绪但别啰嗦，不要列清单、不要用括号描写动作。"
)


class VisionUnavailable(Exception):
    """生图等「必须成功才有意义」的操作失败时抛出，由上层转成错误提示。"""
    pass


def available() -> bool:
    return bool(API_KEY)


def _auth_headers(extra=None):
    h = {"Authorization": "Bearer " + (API_KEY or "nokey")}
    if extra:
        h.update(extra)
    return h


def _post_json(url, payload, timeout=60, extra_headers=None):
    data = json.dumps(payload).encode("utf-8")
    h = _auth_headers({"Content-Type": "application/json"})
    if extra_headers:
        h.update(extra_headers)
    req = urllib.request.Request(
        url, data=data, headers=h, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def _get_json(url, timeout=30):
    req = urllib.request.Request(url, headers=_auth_headers(), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def _norm_image_dataurl(image) -> str:
    """接受纯 base64 或完整 data: 前缀，统一成可直接使用的 data url。"""
    if not image:
        return ""
    if image.startswith("data:"):
        return image
    return "data:image/jpeg;base64," + image


# ============================================================
# 视觉理解（Qwen-VL）
# ============================================================
def see(image, question=None, max_chars=120):
    """
    视觉理解：image 为 base64 或 data url；question 可选引导语。
    返回：成功 -> 文字回答；失败/未配置 -> 友好文本（不抛异常，保证聊天不崩）。
    """
    if not API_KEY:
        return "（视觉理解还没配置好哦，用户先去后端设置 DASHSCOPE_API_KEY 吧～）"
    data_url = _norm_image_dataurl(image)
    if not data_url:
        return "（没收到图片呀～）"
    url = COMPAT_BASE.rstrip("/") + "/chat/completions"
    payload = {
        "model": VL_MODEL,
        "messages": [
            {"role": "system", "content": VL_SYS},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": question or "用一句话说说这张图，自然回应用户。"},
            ]},
        ],
        "temperature": 0.8,
        "max_tokens": max_chars * 2,
        "stream": False,
    }
    try:
        d = _post_json(url, payload, timeout=60)
        return (d.get("choices", [{}])[0].get("message", {}).get("content") or "").strip() \
            or "（Assistant看了一眼，没来得及说话～）"
    except urllib.error.HTTPError as e:
        return "（Assistant这会儿看不清图片呢，待会儿再发一次好不好～）"
    except Exception:  # noqa
        return "（Assistant这会儿看不清图片呢，待会儿再发一次好不好～）"


# ============================================================
# 文生图（万相 / DashScope 图像合成，异步任务）
# ============================================================
def _download_b64(url, timeout=30):
    """把图片 URL 下载成 base64，避免前端外链失效/防盗链。失败返回 None。"""
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0"}, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return base64.b64encode(r.read()).decode("ascii")
    except Exception:  # noqa
        return None


def draw(prompt, size="1024*1024", n=1, timeout=90):
    """
    文生图：返回 dict {image_url, image_b64}。
    生图是异步任务，内部轮询直至 SUCCEEDED。失败抛 VisionUnavailable。
    """
    if not API_KEY:
        raise VisionUnavailable("未配置 DASHSCOPE_API_KEY，生图不可用")
    prompt = (prompt or "").strip()
    if not prompt:
        raise VisionUnavailable("生图提示词为空")

    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text2image/image-synthesis"
    payload = {
        "model": IMAGE_MODEL,
        "input": {"prompt": prompt},
        "parameters": {"size": size, "n": n, "prompt_extend": False, "watermark": False},
    }
    # 该 Key 仅支持异步调用：必须带 X-DashScope-Async: enable，拿到 task_id 后轮询
    try:
        d = _post_json(url, payload, timeout=30,
                       extra_headers={"X-DashScope-Async": "enable"})
    except urllib.error.HTTPError as e:
        raise VisionUnavailable("生图请求失败：" + str(e))
    except Exception as e:  # noqa
        raise VisionUnavailable("生图请求异常：" + str(e))

    task_id = (d.get("output") or {}).get("task_id")
    if not task_id:
        raise VisionUnavailable("生图任务创建失败：" + json.dumps(d, ensure_ascii=False)[:200])

    task_url = "https://dashscope.aliyuncs.com/api/v1/tasks/" + task_id
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        time.sleep(2)
        try:
            td = _get_json(task_url, timeout=20)
        except Exception as e:  # noqa
            last_err = str(e)
            continue
        status = (td.get("output") or {}).get("task_status")
        if status == "SUCCEEDED":
            results = (td.get("output") or {}).get("results") or []
            if not results:
                raise VisionUnavailable("生图成功但无结果返回")
            img_url = results[0].get("url")
            b64 = _download_b64(img_url) if img_url else None
            return {"image_url": img_url, "image_b64": b64}
        if status == "FAILED":
            raise VisionUnavailable("生图失败：" + json.dumps(td.get("output"), ensure_ascii=False)[:200])
        last_err = "任务状态：" + str(status)

    raise VisionUnavailable("生图超时（%ss），%s" % (timeout, last_err))


# ============================================================
# 写实生图（硅基流动 SiliconFlow · FLUX.1，OpenAI 兼容接口）
# 仅 real 风格走这里；二次元仍走上面的万相 draw()。
# ============================================================
FLUX_API_KEY = os.environ.get("SILICONFLOW_API_KEY", "")
SF_IMAGE_MODEL = os.environ.get("SF_IMAGE_MODEL", "Kwai-Kolors/Kolors")
FLUX_BASE = os.environ.get("FLUX_BASE", "https://api.siliconflow.cn/v1")


def flux_available() -> bool:
    return bool(FLUX_API_KEY)


def _flux_size(size: str) -> str:
    """万相格式 '1024*1024' -> 硅基流动格式 '1024x1024'。"""
    try:
        w, h = size.split("*")
        return f"{w}x{h}"
    except Exception:  # noqa
        return "1024x1024"


def draw_flux(prompt, size="1024*1024", timeout=120):
    """
    写实生图（硅基流动 SiliconFlow 图像模型，默认 Qwen/Qwen-Image）：返回 dict {image_url, image_b64}。
    接口返回临时 url，本函数自动下载为 base64 供前端直显。失败抛 VisionUnavailable。
    模型由 SF_IMAGE_MODEL 环境变量指定；若该账号 FLUX 系列被禁用，可用 Qwen/Qwen-Image（写实质感好、原生中文）。
    """
    if not FLUX_API_KEY:
        raise VisionUnavailable("未配置 SILICONFLOW_API_KEY，写实生图不可用（请在 run.sh 填入）")
    prompt = (prompt or "").strip()
    if not prompt:
        raise VisionUnavailable("生图提示词为空")

    url = FLUX_BASE.rstrip("/") + "/images/generations"
    # Kolors 等模型通常只支持 1024 左右，过大的 9:16/16:9 会报错；回退时强制 1:1
    flux_size = _flux_size(size)
    try:
        fw, fh = map(int, flux_size.split("x"))
        if fw > 1024 or fh > 1024:
            flux_size = "1024x1024"
    except Exception:  # noqa
        flux_size = "1024x1024"
    payload = {
        "model": SF_IMAGE_MODEL,
        "prompt": prompt,
        "image_size": flux_size,
        "response_format": "b64_json",
    }
    try:
        d = _post_json(
            url, payload, timeout=timeout,
            extra_headers={"Authorization": "Bearer " + FLUX_API_KEY},
        )
    except urllib.error.HTTPError as e:
        # 402 余额不足 / 403 模型被禁用 → 自动回退免费公共服务（Pollinations flux），不阻塞用户
        if e.code in (402, 403):
            return draw_pollinations(prompt, size, timeout)
        raise VisionUnavailable("写实生图请求失败：" + str(e))
    except Exception as e:  # noqa
        # 其他异常也尝试免费兜底，仍失败再抛错
        try:
            return draw_pollinations(prompt, size, timeout)
        except Exception:  # noqa
            raise VisionUnavailable("写实生图请求异常：" + str(e))

    # 兼容 OpenAI 格式（data[]）与部分实现（images[]）
    data_list = (d.get("data") or d.get("images") or [])
    if not data_list:
        raise VisionUnavailable("写实生图无返回：" + json.dumps(d, ensure_ascii=False)[:200])
    item = data_list[0]
    b64 = item.get("b64_json")
    img_url = item.get("url")
    if not b64 and img_url:
        b64 = _download_b64(img_url)
    if not b64 and not img_url:
        raise VisionUnavailable("写实生图未返回图片数据")
    return {"image_url": img_url, "image_b64": b64}


def draw_pollinations(prompt, size="1024*1024", timeout=120):
    """
    免费兜底：Pollinations.ai 的 flux 模型（无需 key、公共服务）。
    仅在 SiliconFlow 余额不足 / 模型被禁用时自动回退到这里，让用户不充值也能看写实质感。
    注意：公共服务，速度较慢、可能限流、内容审核不可控，质量/稳定性弱于付费 SiliconFlow。
    """
    prompt = (prompt or "").strip()
    if not prompt:
        raise VisionUnavailable("生图提示词为空")
    w, h = _flux_size(size).split("x")
    q = urllib.parse.quote(prompt[:1500])
    url = "https://image.pollinations.ai/prompt/%s?model=flux-realism&width=%s&height=%s&nologo=true" % (q, w, h)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=timeout).read()
        return {"image_url": url, "image_b64": base64.b64encode(data).decode("ascii")}
    except Exception as e:  # noqa
        raise VisionUnavailable("免费兜底生图失败：" + str(e))


# ============================================================
# 写实生图（火山方舟 Seedream · text-to-image）
# 仅 real 风格可选；缺 VOLCENGINE_API_KEY 时不启用，real 分支自动回退 Kolors。
# 注意：全程纯文生图，本函数只接收 prompt，绝不传入任何参考图。
# ============================================================
ARK_API_KEY = os.environ.get("VOLCENGINE_API_KEY", "")
SEEDREAM_MODEL = os.environ.get("SEEDREAM_MODEL", "doubao-seedream-5-0-lite-260128")
ARK_BASE = os.environ.get("ARK_BASE", "https://ark.cn-beijing.volces.com/api/v3")

# 角色脸部参考图（Assistant固定形象）：随源码一起部署到云端，避免依赖公网 URL。
# 若该文件不存在则回退为 None（纯文生图，不传参考图）。
_ROLE_REF_PATH = os.path.join(os.path.dirname(__file__), "role_reference.png")
ROLE_REFERENCE_B64 = None
try:
    if os.path.exists(_ROLE_REF_PATH):
        with open(_ROLE_REF_PATH, "rb") as _f:
            ROLE_REFERENCE_B64 = "data:image/png;base64," + base64.b64encode(_f.read()).decode("ascii")
except Exception:  # noqa
    ROLE_REFERENCE_B64 = None


def seedream_available() -> bool:
    return bool(ARK_API_KEY)


def draw_seedream(prompt, size="1024*1024", reference=None, timeout=120):
    """
    写实生图（火山方舟 Seedream，默认 doubao-seedream-5-0-lite）：返回 dict {image_url, image_b64}。
    POST https://ark.cn-beijing.volces.com/api/v3/images/generations
    鉴权：Authorization: Bearer $ARK_API_KEY；请求体 model/prompt/size/response_format/watermark。
    支持参考图（reference 为 data url 或纯 base64）：Seedream 5.0-lite/4.5/4.0 支持单图/多图输入，
    用于固定角色脸部与形象一致性。当前内置参考图已更新为以面部特写为主的 src/role_reference.png（2026-08-03 版），
    优先锁定脸型、五官、眼睛与肤色；发型、服装、姿态仍由 prompt 文字约束。接口返回临时 url，本函数自动下载为 base64 供前端直显。
    失败抛 VisionUnavailable。模型需在火山方舟控制台「开通模型」后可用。
    """
    if not ARK_API_KEY:
        raise VisionUnavailable("未配置 VOLCENGINE_API_KEY，Seedream 不可用（请在 run.sh 填入）")
    prompt = (prompt or "").strip()
    if not prompt:
        raise VisionUnavailable("生图提示词为空")
    url = ARK_BASE.rstrip("/") + "/images/generations"
    # Seedream 要求最小 3686400 像素。允许的预设尺寸：9:16 / 16:9 / 1:1。
    # 传入其他尺寸或面积不足时，兜底为 1920x1920。
    fs = _flux_size(size)
    allowed_sizes = {"1440x2560", "2560x1440", "1920x1920"}
    if fs not in allowed_sizes:
        try:
            _w, _h = map(int, fs.split("x"))
            fs = fs if _w * _h >= 3686400 else "1920x1920"
        except Exception:  # noqa
            fs = "1920x1920"
        # 非预设且面积足够的尺寸也统一为 1:1，避免 API 不兼容
        if fs not in allowed_sizes:
            fs = "1920x1920"
    seed_size = fs
    payload = {
        "model": SEEDREAM_MODEL,
        "prompt": prompt,
        "size": seed_size,
        "response_format": "url",
        "watermark": False,
    }
    # 参考图：优先用传入的，否则用内置固定角色参考图（固定Assistant脸部）
    ref = reference or ROLE_REFERENCE_B64
    if ref:
        if not ref.startswith("data:"):
            ref = "data:image/png;base64," + ref
        payload["image"] = ref
    try:
        d = _post_json(
            url, payload, timeout=timeout,
            extra_headers={"Authorization": "Bearer " + ARK_API_KEY},
        )
    except urllib.error.HTTPError as e:
        raise VisionUnavailable("Seedream 生图请求失败：" + str(e))
    except Exception as e:  # noqa
        raise VisionUnavailable("Seedream 生图请求异常：" + str(e))

    data_list = (d.get("data") or [])
    if not data_list:
        raise VisionUnavailable("Seedream 生图无返回：" + json.dumps(d, ensure_ascii=False)[:200])
    item = data_list[0]
    img_url = item.get("url")
    b64 = _download_b64(img_url) if img_url else None
    if not b64 and not img_url:
        raise VisionUnavailable("Seedream 生图未返回图片数据")
    return {"image_url": img_url, "image_b64": b64}


if __name__ == "__main__":
    print("available:", available())
    print("flux_available:", flux_available())
    print("seedream_available:", seedream_available())
    print("see(no key):", see("data:image/png;base64,xxxx"))

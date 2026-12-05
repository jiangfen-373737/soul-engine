"""
image_prompt.py — 生图提示词推断层
把用户简短口语 → 专业生图 prompt（含主体 / 场景 / 构图 / 光线 / 风格 / 细节 + Negative）。
用 DeepSeek 完成「理解 → 扩写」，再交给万相生图。

设计约束（对齐项目风格）：
  - 直接拿 raw content，不经过 deepseek_client 的 clean_reply，
    以免把权重括号 (masterpiece:1.2) 之类的语法清掉。
  - 仅用标准库 + openai（环境已有），零新依赖。
  - 缺 DEEPSEEK_API_KEY 或任何异常时，降级返回原话，保证生图链路不崩。
"""
import os
from openai import OpenAI

DEEPSEEK_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
IMAGE_PROMPT_MODEL = os.environ.get("IMAGE_PROMPT_MODEL", "deepseek-v4-flash")

PREFIX = (
    "你是顶尖的 AI 绘画提示词工程师，擅长把用户简短的口语描述，扩写成专业、画面感强、"
    "能被文生图模型（如万相 / Stable Diffusion）准确理解的绘画提示词。"
)

# 角色定义（风格无关，外貌对齐 v11 Q版定稿，但正常人物比例）
_ROLE_BLOCK = (
    "\n【角色定义】\n"
    "- 若用户提到「Assistant」「她」「角色」等，将其理解为画面主角：一位【纯白色】长发、扎成两个清晰的高双马尾、薄而直的空气刘海、"
    "【明亮天蓝色】瞳孔、眼神灵动可爱的少女；身高约 160cm 的娇小少女体型，身材匀称、比例接近人体黄金比例（约七头身，腰线在身高中位偏下，腿修长自然）；"
    "身穿领口带淡蓝色蝴蝶结的白色小连衣裙，脚穿白鞋，身上无任何饰品；按构图需要可全身或半身，但面部与发型特征必须稳定一致。\n"
    "- 若用户提到「用户」「我」「男主」等，描述为：一位清秀的青年男性。\n"
    "- 若两者都提到，按用户表述安排同框；都没提则只画场景 / 物体，不出现人物。\n"
)

# 通用扩写 / 输出要求（风格无关）
_COMMON_BLOCK = (
    "\n【扩写要求】\n"
    "把描述扩展为包含以下要素的中文提示词：主体外观与姿态、场景环境、构图视角、光线氛围、色调、材质质感、细节点缀。要具体、有画面感，避免抽象。\n"
    "\n【输出格式】\n"
    "从第一行起写「正向提示词」（中文为主，可夹杂英文风格关键词，用逗号分隔）。\n"
    "最后单独一行以「Negative:」开头，写出负面提示词（低质量、变形、多余肢体、模糊、水印、文字乱码等，逗号分隔）。\n"
    "\n【重要】\n"
    "- 只输出提示词本身，不要任何解释、不要引号包裹、不要 Markdown。\n"
    "- 不要编造具体的时间、地点、事件细节（这是想象画面，不是回忆）。"
)

# 风格段落（二选一）
STYLE_ANIME = (
    "\n【风格】默认「二次元动漫插画」风格（masterpiece, anime illustration, 细腻, 高饱和度, 柔和光影, 日系动画质感）。"
)
STYLE_REAL = (
    "\n【风格】本次强制使用「写实真人 / 真实摄影照片」风格（realistic human photo）。\n"
    "硬性要求：最终输出的正向提示词【必须】包含「写实真人」这个中文关键词（放在靠前位置），"
    "这是用来彻底排除二次元/插画的锚点词。要求如下：\n"
    "1. 正向提示词开头必须包含强写实摄影关键词：写实真人摄影，photorealistic, RAW photo, DSLR photography, "
    "85mm portrait lens, f/1.8, realistic skin texture with natural pores, subtle natural makeup, "
    "natural hair strands, soft film grain, cinematic lighting, natural soft shadows, soft bokeh, "
    "ultra detailed, 8k uhd。\n"
    "2. 若用户提到「Assistant」「她」「角色」等画面主角，必须把她真人化为「人类年轻女性 / young human woman」，"
    "并【严格固定】以下外貌特征（这是角色一致性核心，任何情况下都不得偏离）：\n"
    "  - 发色：纯白色长发（pure white hair，雪白 not 银灰 / 米白 / 灰白），绝对禁止染发、挑染、渐变；\n"
    "  - 发型：扎成两个清晰可见的【高双马尾】（twin high ponytails / two side ponytails，分别位于头部左右两侧），"
    "马尾根部用细小透明橡皮筋固定且尽量隐藏，白色长发从马尾自然垂落；绝对禁止披发、散发、单马尾、麻花辫；\n"
    "  - 刘海：薄而直的【空气刘海】（airy bangs / thin straight bangs）；\n"
    "  - 眼睛：明亮【天蓝色】瞳孔（sky blue eyes / light blue iris），必须在正向提示词显著位置用英文强调："
    "`(sky blue eyes:1.3), (light blue iris:1.2)`，确保眼睛明显呈天蓝色，不能是棕色、黑色、灰色或深色眼睛；\n"
    "  - 体型：【身高约 160cm 的娇小少女】，身材匀称、比例接近人体黄金比例（约七头身，腰线在身高中位偏下，腿修长自然），"
    "禁止成年壮硕 / 高大 / 儿童 Q 版比例；\n"
    "  - 服装：身穿白色连衣裙（white dress），领口系着淡蓝色蝴蝶结（light blue bow tie at collar），"
    "该蝴蝶结只在领口位置，绝对不在头发、手腕或腰间；脚穿白色休闲鞋 / 白色乐福鞋（white shoes）；\n"
    "  - 饰品：身上【无任何饰品】——无耳环、无项链、无 choker、无手链、无发饰 / 发夹 / 发圈蝴蝶结"
    "（no jewelry, no accessories, no necklace, no choker, no earrings, no hair accessories, no hair bows in hair, no hair clips）。\n"
    "  - 脸型与五官（最强约束）：【人物脸部必须 100% 复刻参考图】，已提供一张角色脸部参考图并会随请求一并传入模型；"
    "该参考图是角色形象的绝对权威，任何情况下都必须优先服从参考图，而不是服从文字描述中的发型/服装变化。"
    "请在正向提示词最显著位置强调：`(same face:1.6), (identical facial features:1.5), (face reference:1.4), same person, "
    "exactly the same face as reference, use reference face only, replicate reference face accurately`。\n"
    "    必须保持：脸型轮廓、五官分布与比例、眼睛形状与眼距、眉形、鼻梁高度与宽度、嘴唇厚度与唇形、"
    "耳朵位置与形状、下巴线条、颧骨与脸颊轮廓、肤色与肤质，全部与参考图完全一致；"
    "仅允许根据场景改变表情（微笑/闭眼/侧脸等）、姿态、光线与服装细节，"
    "绝对不允许换脸、换肤色、变人种、变成另一个人的脸、改变眼型或唇形。\n"
    "  - 肤色（强约束）：必须与参考图完全一致——`(fair skin:1.2), natural fair skin tone, consistent skin tone with reference, "
    "soft warm porcelain skin, no tan, no dark skin, no yellowish or brownish cast`，严禁偏黄、偏棕、偏黑或 unnatural pale。\n"
    "  - 禁止西方金发碧眼长相、禁止萌系 / 萝莉 / Q 版 / 日系二次元化、禁止校服 / JK 制服 / 水手服 / 学院风（"
    "除非用户明确要求，否则一律白色连衣裙 + 淡蓝蝴蝶结，不穿任何制服）。\n"
    "3. 若用户提到「用户」「我」「男主」等，描述为人类青年男性（young human man）。\n"
    "4. 正向提示词里绝对不要出现 anime, manga, cartoon, illustration, 2D, drawing, sketch, "
    "cel shading, outline, big anime eyes, stylized, Q版, 二次元, 描边, 手绘, 漫画, 动画, 3D render, "
    "CG, digital art, game character, doll, plastic skin, smooth skin, pale unnatural skin, western features, "
    "blonde hair, green eyes, sailor uniform, school uniform, JK, Japanese schoolgirl 等任何非真实摄影或制服类词汇。\n"
    "5. Negative 行必须重点排除：anime, manga, cartoon, illustration, 2D, drawing, sketch, "
    "cel shading, outline, big eyes, stylized, Q版, 二头身, 二次元, 描边, 手绘, 漫画, 动画, "
    "3D render, CG, game character, doll, plastic skin, smooth skin, unrealistic, pale skin, "
    "western features, blonde hair, (jewelry:1.4), (earrings:1.4), (necklace:1.4), (choker:1.4), "
    "hair accessories, hair bows in hair, hair clips, hair pins, hair ornaments, "
    "sailor uniform, school uniform, JK, Japanese schoolgirl, "
    "single ponytail, hair down, loose hair, brown eyes, black eyes, dark eyes, extra limbs, "
    "(different face:1.4), (changed face:1.4), (wrong face:1.4), (different person:1.4), "
    "tan skin, dark skin, yellowish skin, brownish skin, mismatched skin tone, "
    "blurry, low quality, watermark, text, logo。"
)


def build_craft_sys(style):
    style_block = STYLE_REAL if style == "real" else STYLE_ANIME
    return PREFIX + _ROLE_BLOCK + _COMMON_BLOCK + style_block


_client = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=DEEPSEEK_KEY or "nokey", base_url="https://api.deepseek.com")
    return _client


def craft_image_prompt(user_text: str, style=None) -> str:
    """把用户一句口语扩写成生图 prompt；失败 / 空则返回原话（降级）。

    style: "anime"（默认，二次元动漫）或 "real"（写实摄影真人）。
    """
    user_text = (user_text or "").strip()
    if not user_text:
        return ""
    if not DEEPSEEK_KEY:
        return user_text
    try:
        resp = _get_client().chat.completions.create(
            model=IMAGE_PROMPT_MODEL,
            messages=[
                {"role": "system", "content": build_craft_sys(style)},
                {"role": "user", "content": user_text},
            ],
            temperature=0.95,
            stream=False,
        )
        out = (resp.choices[0].message.content or "").strip()
        if out:
            return out
    except Exception:  # noqa
        pass
    return user_text


# 场景关键词：命中则写实图用 16:9，否则默认 9:16
_SCENE_RATIO_KEYWORDS = [
    "风景", "景色", "风光", "全景", "场景", "背景", "海边", "海滩", "海", "湖", "江", "河",
    "夕阳", "日落", "日出", "黄昏", "夜空", "星空", "天空", "城市", "街道", "公园", "森林",
    "山川", "山", "草原", "沙漠", "雪地", "房间", "室内", "室外", "wide shot", "landscape",
    "scenery", "panorama", "city", "street", "beach", "sunset", "sunrise", "ocean", "mountain",
    "lake", "room", "indoor", "outdoor",
]

# 人物/特写关键词：即使命中场景词，若同时命中这些则以人物为主（仍 9:16）
_PORTRAIT_OVERRIDE = ["自拍", "头像", "大头照", "证件照", "portrait", "selfie", "close-up", "close up"]


def infer_image_size(user_text: str, style=None) -> str:
    """根据用户描述推断生图尺寸。

    - anime 风格保持 1024*1024。
    - real 风格：默认 9:16（1440*2560）；若描述明显是场景/风景/环境则 16:9（2560*1440）。
    """
    if style != "real":
        return "1024*1024"
    text = (user_text or "").lower()
    has_scene = any(kw.lower() in text for kw in _SCENE_RATIO_KEYWORDS)
    has_portrait = any(kw.lower() in text for kw in _PORTRAIT_OVERRIDE)
    if has_scene and not has_portrait:
        return "2560*1440"
    return "1440*2560"


if __name__ == "__main__":
    print(craft_image_prompt("Assistant牵着我的手看夕阳"))
    print("----REAL----")
    print(craft_image_prompt("Assistant牵着我的手看夕阳", style="real"))

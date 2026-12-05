# Soul Engine · 拟人化角色对话引擎

> 一套可私有化部署、多端可用、具备长期人格一致性的 AI 对话系统。
> 本项目为脱敏后的架构展示版本，原项目为个人用途，人设与私人数据已移除。

## 这个项目解决什么

多数 AI 对话产品有三个通病：聊几句就失忆、人设前后矛盾、只会打字。本项目针对这三点做系统化解决：

| 痛点 | 常规做法 | 本项目 |
|---|---|---|
| 没有长期记忆 | 靠上下文窗口，一关就忘 | SQLite 持久化 + 4 层分级记忆 + 定期巩固，跨会话记住用户 |
| 人格不一致 | 一段固定 system prompt | 人格内核独立成模块，配合情感状态与记忆动态注入 |
| 交互单薄 | 纯文本 | 文字 + 语音合成 + 语音识别 + 实时通话 + AI 生图 + 视觉理解 |
| 会编造回忆 | 无约束，模型自由发挥 | 记忆分 hard / soft / rejected 三态，自动推断的事实禁止当成确凿回忆 |

## 核心架构

```
┌─────────────── 身体客户端（可替换）───────────────┐
│   Web PWA   │   Android App   │   预留硬件端      │
└───────────────┬───────────────────────────────────┘
                │ 提交 Intent / 拉取 Behavior
┌───────────────▼───────────────────────────────────┐
│              Soul Core · 与载体无关的内核           │
│  感知 → 情感状态机 → 记忆检索 → LLM → 多模态表达     │
└───────────────┬───────────────────────────────────┘
                │
        FastAPI + SQLite + 云部署 + Token 鉴权
```

**核心设计：Intent / Behavior 标准协议**。输入统一为 Intent，输出为 Behavior 流（一条输入可产出文字 + 语音 + 图）。灵魂内核与终端解耦——换端不换内核，同一套系统换人设、换界面即可复用。

## 技术亮点

### 1. 标准协议（Intent / Behavior）
```json
// 输入
{
  "intent_id": "uuid",
  "modality": "text | voice | image | proactive",
  "source": "web | app | robot",
  "payload": { "text": "..." },
  "context": { "time_of_day": "晚上" }
}

// 输出：一次输入可产出多条行为
{
  "behaviors": [
    { "modality": "text",  "payload": {...}, "emotion": {...} },
    { "modality": "voice", "payload": {...} },
    { "modality": "image", "payload": {...} }
  ],
  "soul_state": { "emotion": {...} }
}
```

### 2. 六维情感状态机
不是关键词加减分，而是可解释的情绪动力学：
- 6 个连续维度（愉悦 / 激动 / 亲密 / 安全 / 娇傲 / 想念）
- 基态（人格决定）+ 当前态（事件冲击）
- 时间衰减方程：`current = baseline + (current - baseline) * decay^(Δt/τ)`
- 情绪驱动语气、主动行为与语音情绪标签

### 3. 四层记忆 + 巩固流水线
- L0 工作记忆（会话窗口）→ L1 情景记忆 → L2 语义记忆（用户画像）→ L3 关系记忆（里程碑）
- 巩固流水线：采集 → 聚类 → 提取稳定事实 → 冲突检测 → 升级 / 归档（低频执行，不阻塞对话）
- 防编造三态：`hard`（确认事实）/ `soft`（推断，禁止当真）/ `rejected`（否定，永不复活）

### 4. 多模态与降级
- LLM：DeepSeek V4（OpenAI 兼容接口）
- TTS：MiniMax T2A v2，可插拔"嗓子"，未配置则静默降级为纯文字
- 生图：Seedream / 通义万相 / Kolors 多模型可插拔，支持参考图固定角色形象
- ASR + WebSocket 实时半双工语音通话 + SSE 流式输出

## 技术栈

Python 3.12 · FastAPI · Uvicorn · WebSocket · SSE · SQLite · DeepSeek V4 · MiniMax TTS · PWA · Capacitor · 1Panel · systemd

## 快速开始

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY="your-key"
cp config.example.yaml config.yaml
bash run.sh.example
```

访问 `http://localhost:8000`。客户端需带 `?token=` 或 `X-API-Token` 头（鉴权逻辑见源码）。

## 说明

- 本仓库为**脱敏展示版本**：已移除真实 API 密钥、服务器地址、访问令牌、个人身份与私人关系设定
- 完整设计文档（架构协议草案 / 情感状态机设计 / 记忆巩固设计）见 `docs/`
- 这是一个个人项目，用于展示架构设计与工程落地能力，非生产级服务

## 已知局限（诚实说明）

- 记忆检索为关键词 + Jaccard，非向量检索；工业级方案应换 BM25 + 向量混合
- 未建立量化评测体系（如 LoCoMo / LongMemEval）
- 单用户设计，未做多租户隔离
- 无自动化测试

> 这些是个人项目的合理取舍，不是认知盲区——改进方向已在 `docs/` 中记录。

## License

MIT

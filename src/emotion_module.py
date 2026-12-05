"""
emotion_module.py — 情感状态机（6 维动力学模型）
替换原 app.py 中基于关键词硬加减的 update_emotion()。

设计要点（对齐 docs/情感状态机与记忆自我整理设计.md）：
- 6 个维度：valence(愉悦度) / arousal(唤醒度) / closeness(亲密度) /
  secure(安全感) / playful(俏皮度) / longing(思念度)
- 每个维度有 baseline（人设稳态）与 current（实时值，0~1）。
- 事件冲击：读用户消息，按情感词典把事件映射成各维 delta。
- 衰减/回归：每轮对话后 current 向 baseline 指数回归（regress）。
- 冲突解决：少量简单规则（如 valence 偏负时抑制 playful）。
- 对外兼容：apply(text) 返回 {mood, energy, bond}(0~100)，
  对应前端既有字段，前端零改动；snapshot() 返回完整 6 维（供灵魂 API / 调试）。

⚠️ 诚实边界：这是"可信的情绪模型"，不是"真有感情"——
  它让Assistant的情绪像人一样随时间、互动真实演化，而非打标签。
"""
from typing import Dict, List


class EmotionModule:
    DIMENSIONS = ["valence", "arousal", "closeness", "secure", "playful", "longing"]

    # 人设稳态（baseline）：元气、亲和、安全感中等偏高、俏皮、略思念。
    # 派生初值：mood=valence*100≈68, energy=arousal*100≈72, bond=closeness*100≈55，
    # 与原 INITIAL_EMOTION={mood:68,energy:72,bond:55} 对齐，旧会话视觉无跳变。
    BASELINE = {
        "valence": 0.68,
        "arousal": 0.72,
        "closeness": 0.55,
        "secure": 0.62,
        "playful": 0.65,
        "longing": 0.45,
    }

    # 情感词典：关键词 -> 各维冲击 delta（范围约 [-0.4, 0.4]）。
    # 比原 POS/NEG 三标量更细：区分"亲密/思念/安全/俏皮"等不同情绪面。
    _LEXICON = {
        # —— 正向亲密 ——
        "期待与你交流": {"valence": 0.18, "closeness": 0.12, "longing": 0.15, "playful": 0.05},
        "喜欢你": {"valence": 0.20, "closeness": 0.15, "longing": 0.12},
        "爱你": {"valence": 0.25, "closeness": 0.20, "longing": 0.15},
        "爱": {"valence": 0.18, "closeness": 0.12, "longing": 0.10},
        "抱抱": {"valence": 0.18, "closeness": 0.15, "arousal": 0.10, "playful": 0.08},
        "辛苦": {"valence": 0.10, "secure": 0.10, "closeness": 0.06},
        "乖": {"valence": 0.12, "secure": 0.10, "playful": 0.06},
        "可爱": {"valence": 0.12, "secure": 0.08, "playful": 0.08},
        "好看": {"valence": 0.10, "secure": 0.06},
        "陪你": {"valence": 0.10, "closeness": 0.10, "longing": -0.05},
        "夸": {"valence": 0.12, "secure": 0.12},
        "疼你": {"valence": 0.15, "closeness": 0.12, "secure": 0.08},
        # —— 负向 / 压力 ——
        "烦": {"valence": -0.20, "arousal": 0.10, "playful": -0.10, "secure": -0.05},
        "滚": {"valence": -0.30, "closeness": -0.15, "secure": -0.10},
        "别烦": {"valence": -0.25, "arousal": -0.10, "secure": -0.08},
        "忙": {"valence": -0.08, "arousal": 0.12, "longing": 0.06},
        "累": {"valence": -0.12, "arousal": -0.15, "secure": -0.06},
        "敷衍": {"valence": -0.18, "closeness": -0.08, "secure": -0.10},
        "骗": {"valence": -0.30, "closeness": -0.18, "secure": -0.20},
        "讨厌": {"valence": -0.20, "closeness": -0.10},
        "凶": {"valence": -0.18, "secure": -0.12},
        "冷漠": {"valence": -0.15, "closeness": -0.10, "secure": -0.08},
    }

    def __init__(self, baseline: Dict[str, float] = None):
        self.baseline = dict(self.BASELINE)
        if baseline:
            self.baseline.update({k: v for k, v in baseline.items() if k in self.DIMENSIONS})
        self.current = dict(self.baseline)

    # ---------- 事件冲击 ----------
    def _apply_lexicon(self, text: str):
        for word, deltas in self._LEXICON.items():
            if word in text:
                for dim, dv in deltas.items():
                    self.current[dim] = self._clamp01(self.current[dim] + dv)

    # ---------- 冲突解决（少量规则） ----------
    def _resolve_conflicts(self):
        # 心情偏负时，俏皮与思念都不稳：压低 playful
        if self.current["valence"] < 0.45:
            self.current["playful"] = self._clamp01(self.current["playful"] - 0.05)
        # 安全感低时，亲密表达也会收紧
        if self.current["secure"] < 0.40:
            self.current["closeness"] = self._clamp01(self.current["closeness"] - 0.03)

    # ---------- 衰减 / 回归 ----------
    def _regress(self, rate: float):
        for dim in self.DIMENSIONS:
            self.current[dim] += (self.baseline[dim] - self.current[dim]) * rate
        self.current = {k: self._clamp01(v) for k, v in self.current.items()}

    # ---------- 对外接口 ----------
    def apply(self, text: str) -> Dict[str, float]:
        """处理一轮用户输入：冲击 -> 冲突解决 -> 回归。返回兼容 {mood,energy,bond}。"""
        self._apply_lexicon(text or "")
        self._resolve_conflicts()
        self._regress(0.12)  # 单轮回归率：让情绪回到稳态一部分，避免一直停在极端
        return self.to_compat()

    def regress_only(self) -> Dict[str, float]:
        """无新输入时（如主动发消息、长时间未聊）也向 baseline 轻微回归。"""
        self._regress(0.08)
        return self.to_compat()

    @staticmethod
    def _clamp01(x):
        return max(0.0, min(1.0, x))

    def to_compat(self) -> Dict[str, float]:
        """6 维 -> 前端兼容的 {mood, energy, bond}(0~100)。"""
        mood = int(round(self.current["valence"] * 100))
        # energy 保留下限 10（原逻辑 min(10,...)），避免"精力归零"显得死板
        energy = int(round(max(0.10, self.current["arousal"]) * 100))
        bond = int(round(self.current["closeness"] * 100))
        return {"mood": mood, "energy": energy, "bond": bond}

    def snapshot(self) -> Dict[str, float]:
        """完整 6 维快照（供灵魂 API / 调试）。"""
        return {k: round(v, 3) for k, v in self.current.items()}

    def reset(self):
        self.current = dict(self.baseline)


if __name__ == "__main__":
    em = EmotionModule()
    print("初始(兼容):", em.to_compat(), "6维:", em.snapshot())
    print("收到'期待与你交流':", em.apply("用户今天好期待与你交流"))
    print("收到'滚':", em.apply("你烦不烦，滚"))
    print("回归后:", em.regress_only())

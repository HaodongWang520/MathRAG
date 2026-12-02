"""会话级用户画像（不登录、不持久化）。

画像只活在当前进程的内存里：
- 来源 1：首次使用时用户自报的 5 题问卷（``SURVEY_QUESTIONS``）；
- 来源 2：本轮查询自带的 tags（MSE 的 ``queries_*.parquet`` 里有 ``tags`` 列）；
- 来源 3：追问行为（同一会话内 tags 复现、指代词、极短问题）。

约束：
- 不做任何落盘（没有 save/load，进程结束即消失）；
- 只注入 user message，150–250 token，由 ``render_profile`` 按预算裁剪；
- 字段缺失就不写，不用默认值硬填，避免“假个性化”；
- 画像只影响解释深度、例子与术语密度，不改变事实边界与引用规则（写进画像段头）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

# --------------------------------------------------------------------------
# 1. 五题问卷（首次会话自报）
# --------------------------------------------------------------------------

SURVEY_QUESTIONS: list[str] = [
    "Q1 学习阶段：high_school / undergrad_low / undergrad_high / master / self",
    "Q2 主要目标：exam（考试）/ homework（作业）/ research（科研）/ interest（兴趣）",
    "Q3 已学课程：逗号分隔，如“微积分,线性代数”",
    "Q4 解释深度：L1（直觉）/ L2（推导）/ L3（严格）",
    "Q5 知识状态：已掌握=…;薄弱=…（分号分隔，可留空）",
]

_STAGE = {
    "high_school": "高中",
    "undergrad_low": "本科低年级",
    "undergrad_high": "本科高年级",
    "master": "研究生",
    "self": "自学",
}

_GOAL = {
    "exam": "期末考试",
    "homework": "作业与习题",
    "research": "科研/论文",
    "interest": "兴趣拓展",
}

_LEVEL = {
    "L1": "L1 直觉（多用类比与具体数字例子，少符号）",
    "L2": "L2 推导（定义→推导→例题，步骤完整、不跳步）",
    "L3": "L3 严格（形式化陈述、检查条件、必要时给反例与边界）",
}

_LEVEL_ALIAS = {"直觉": "L1", "推导": "L2", "严格": "L3", "l1": "L1", "l2": "L2", "l3": "L3"}

_PRONOUN = re.compile(r"它|这个|那个|上面|上述|该|此|其|这道|这题|这种|同样|继续")
_TAG_SPLIT = re.compile(r"[,，、;；]+")

# 画像段预算：估计 token 数（中文按 0.75 token/字、英文按 1.3 token/词，偏保守）
MAX_TOKENS_DEFAULT = 230
MIN_TOKENS_TARGET = 150


@dataclass
class SessionProfile:
    """一次会话内的临时画像；刻意不提供任何 save/load。"""

    session_id: str
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    turns: int = 0
    stage: str | None = None
    goal: str | None = None
    courses: list[str] = field(default_factory=list)
    level: str | None = None
    language: str | None = None
    styles: list[str] = field(default_factory=list)
    mastered: list[str] = field(default_factory=list)
    weak: list[str] = field(default_factory=list)
    recent_tags: list[str] = field(default_factory=list)
    tag_counts: dict[str, int] = field(default_factory=dict)
    followups: int = 0
    focus_tag: str | None = None
    last_tags: list[str] = field(default_factory=list)
    last_qid: str | None = None
    explicit: set[str] = field(default_factory=set)
    error_patterns: dict[str, int] = field(default_factory=dict)

    def has_content(self) -> bool:
        return bool(
            self.stage or self.goal or self.courses or self.level
            or self.mastered or self.weak or self.recent_tags or self.error_patterns
            or self.turns > 1
        )

    def snapshot(self) -> dict[str, Any]:
        """给评测/日志用的只读快照（不含原始对话）。"""
        return {
            "session_id": self.session_id,
            "turns": self.turns,
            "stage": self.stage,
            "goal": self.goal,
            "courses": list(self.courses),
            "level": self.level,
            "language": self.language,
            "styles": list(self.styles),
            "mastered": list(self.mastered),
            "weak": list(self.weak),
            "recent_tags": list(self.recent_tags),
            "followups": self.followups,
            "focus_tag": self.focus_tag,
        }

    def to_teaching_dict(self) -> dict[str, Any]:
        """只导出教学画像字段（不含任何原始对话/问题文本）。"""
        return {
            "stage": self.stage,
            "goal": self.goal,
            "courses": list(self.courses),
            "level": self.level,
            "language": self.language,
            "styles": list(self.styles),
            "mastered": list(self.mastered),
            "weak": list(self.weak),
            "recent_tags": list(self.recent_tags),
            "tag_counts": dict(self.tag_counts),
            "followups": self.followups,
            "focus_tag": self.focus_tag,
            "error_patterns": dict(self.error_patterns),
            "explicit": sorted(self.explicit),
        }

    @classmethod
    def from_teaching_dict(cls, session_id: str, data: dict[str, Any]) -> "SessionProfile":
        p = cls(session_id=session_id)
        for key in ("stage", "goal", "courses", "level", "language", "styles",
                    "mastered", "weak", "recent_tags", "tag_counts", "followups",
                    "focus_tag", "error_patterns"):
            value = data.get(key)
            if value not in (None, [], {}):
                setattr(p, key, value)
        p.explicit = set(data.get("explicit") or [])
        return p

    def note_error(self, pattern: str, inc: int = 1) -> None:
        """显式记录错误模式（来自用户自报/前端标签，不从问题文本瞎猜）。"""
        key = str(pattern).strip()
        if key:
            self.error_patterns[key] = self.error_patterns.get(key, 0) + int(inc)


def _split_list(text: str | Iterable[str] | None) -> list[str]:
    if not text:
        return []
    if isinstance(text, str):
        items = _TAG_SPLIT.split(text)
    else:
        items = [str(x) for x in text]
    out: list[str] = []
    for x in items:
        x = str(x).strip()
        if x and x not in out:
            out.append(x)
    return out


def _parse_knowledge(text: str | None) -> tuple[list[str], list[str]]:
    """解析 '已掌握=求导,矩阵;薄弱=分部积分'（也接受冒号、中文冒号）。"""
    mastered: list[str] = []
    weak: list[str] = []
    if not text:
        return mastered, weak
    for seg in re.split(r"[;；]+", str(text)):
        seg = seg.strip()
        if not seg:
            continue
        m = re.match(r"(已掌握|掌握|薄弱点|薄弱)\s*[=:：]\s*(.*)", seg)
        if not m:
            continue
        key, val = m.group(1), m.group(2)
        items = _split_list(val)
        if key in ("已掌握", "掌握"):
            mastered.extend(items)
        else:
            weak.extend(items)
    return mastered[:8], weak[:8]


def parse_survey(
    stage: str | None = None,
    goal: str | None = None,
    courses: str | Iterable[str] | None = None,
    level: str | None = None,
    knowledge: str | None = None,
    language: str | None = None,
    styles: str | Iterable[str] | None = None,
) -> dict[str, Any]:
    """把五个问卷答案规整成 dict；未回答的字段保持 None/空，不做默认填充。"""
    level_code = None
    if level:
        level_code = _LEVEL_ALIAS.get(str(level).strip().lower(), str(level).strip().upper())
        if level_code not in _LEVEL:
            level_code = None
    mastered, weak = _parse_knowledge(knowledge)
    return {
        "stage": _STAGE.get(str(stage).strip().lower(), stage) if stage else None,
        "goal": _GOAL.get(str(goal).strip().lower(), goal) if goal else None,
        "courses": _split_list(courses),
        "level": level_code,
        "language": (language or "").strip() or None,
        "styles": _split_list(styles),
        "mastered": mastered,
        "weak": weak,
    }


def create_profile(session_id: str, survey: dict[str, Any] | None = None) -> SessionProfile:
    """新建会话画像；survey 只在首轮传入，后续轮次不要重复覆盖。"""
    p = SessionProfile(session_id=session_id)
    if survey:
        for key in ("stage", "goal", "courses", "level", "language", "styles", "mastered", "weak"):
            value = survey.get(key)
            if value:
                setattr(p, key, value)
                p.explicit.add(key)
    return p


def observe(profile: SessionProfile, row: dict[str, Any]) -> None:
    """吸收本轮查询：tags + 追问行为。只更新行为层，不推断“已掌握/薄弱”（防误判固化）。"""
    profile.turns += 1
    qid = str(row.get("qid", "") or "")
    question = str(row.get("text") or row.get("question") or "")
    raw_tags = row.get("tags")
    if raw_tags is None or isinstance(raw_tags, float):  # pandas 缺失值为 NaN
        raw_tags = []
    elif isinstance(raw_tags, str):
        raw_tags = _TAG_SPLIT.split(raw_tags)
    tags = [str(t).strip().lower() for t in raw_tags if str(t).strip()]
    tags = [t for t in dict.fromkeys(tags)]

    if tags:
        for t in tags:
            profile.tag_counts[t] = profile.tag_counts.get(t, 0) + 1
        # 新 tags 放前面，保留最近 5 个
        merged = tags + [t for t in profile.recent_tags if t not in tags]
        profile.recent_tags = merged[:5]

    is_followup = False
    if profile.turns > 1:
        if tags and profile.last_tags and (set(tags) & set(profile.last_tags)):
            is_followup = True
        elif len(question) <= 30 and _PRONOUN.search(question):
            is_followup = True
    if is_followup:
        profile.followups += 1

    # 焦点概念：出现次数最多的 tag（至少 2 次才写成“连续追问”）
    repeated = [t for t, c in profile.tag_counts.items() if c >= 2]
    if repeated:
        profile.focus_tag = max(repeated, key=lambda t: (profile.tag_counts[t], -profile.recent_tags.index(t) if t in profile.recent_tags else -99))

    profile.last_tags = tags
    profile.last_qid = qid or profile.last_qid

def estimate_tokens(text: str) -> int:
    """保守 token 估算（按中文 1 token/字计上限）：中文 1.0/字、英文 1.3/词、数字 0.6/个、符号 0.5/个。"""
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = re.findall(r"[A-Za-z]+", text)
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    consumed = cjk + sum(len(w) for w in words) + sum(len(n) for n in numbers)
    other = max(0, len(text) - consumed - text.count(" ") - text.count("\n"))
    return int(round(cjk * 1.0 + len(words) * 1.3 + len(numbers) * 0.6 + other * 0.5 + 4))


def render_profile(profile: SessionProfile | None, max_tokens: int = MAX_TOKENS_DEFAULT) -> str:
    """渲染画像段：按优先级拼行，超过预算就丢掉低优先级行；控制 150–250 token。"""
    if profile is None or not profile.has_content():
        return ""

    header = (
        "【学生画像】（会话内临时信息，可能不完整；仅用于调整解释深度与例子，"
        "不改变事实边界与引用要求）"
    )
    lines: list[str] = []

    # 1) 阶段 / 目标
    bits = []
    if profile.stage:
        bits.append(f"阶段：{profile.stage}")
    if profile.goal:
        bits.append(f"目标：{profile.goal}")
    if bits:
        lines.append("；".join(bits))

    # 2) 深度与偏好（个性化真正起作用的地方）
    pref = []
    if profile.language:
        pref.append(f"语言 {profile.language}")
    if profile.level:
        pref.append(_LEVEL.get(profile.level, profile.level))
    if profile.styles:
        pref.append("、".join(profile.styles[:3]))
    if pref:
        lines.append("偏好：" + "；".join(pref))

    # 3) 已掌握
    if profile.mastered:
        lines.append("已掌握：" + "、".join(profile.mastered[:4]))

    # 4) 薄弱
    if profile.weak:
        lines.append("薄弱点：" + "、".join(profile.weak[:4]))

    # 5) 已学课程
    if profile.courses:
        lines.append("已学课程：" + "、".join(profile.courses[:4]))

    # 5b) 讲解约定（由画像推出的教学策略，不改变事实边界）
    if profile.level or profile.weak or profile.styles:
        lines.append("讲解约定：先结论后步骤；薄弱点先补一句前置；例子优先于术语；长度随题型自适应。")

    # 6) 近期关注（来自本轮/近期 tags）
    if profile.recent_tags:
        lines.append("近期关注：" + "、".join(profile.recent_tags[:4]))

    # 6b) 错误模式
    if profile.error_patterns:
        top = sorted(profile.error_patterns.items(), key=lambda kv: -kv[1])[:3]
        lines.append("错误模式：" + "、".join(f"{k}×{v}" for k, v in top))

    # 7) 会话/追问行为
    if profile.turns > 1:
        text = f"会话：第 {profile.turns} 轮"
        if profile.followups:
            text += f"，连续追问 {profile.followups} 次"
        if profile.focus_tag:
            text += f"（{profile.focus_tag}）"
        lines.append(text + "，可能仍有未理解处")

    body_lines = [header] + lines
    # 预算裁剪：从最后一行开始丢，至少保留 header + 前两行（阶段/偏好）
    while body_lines and estimate_tokens("\n".join(body_lines)) > max_tokens:
        if len(body_lines) <= 3:
            break
        body_lines.pop()
    block = "\n".join(body_lines)
    # 极长单行兜底
    if estimate_tokens(block) > max_tokens:
        while estimate_tokens(block) > max_tokens and len(block) > 40:
            block = block[:-1]
        block = block.rstrip() + "…"
    return block

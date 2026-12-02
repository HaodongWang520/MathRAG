"""步骤 46：三档应答协议 + 会话级画像的自检（不调用大模型、不需要索引）。

覆盖：
1. 系统提示词必须包含三档协议与“禁止因资料不完整而整段拒答”；
2. 画像段只在 user message 里出现、位于【资料】之前，长度落在 150–250 token；
3. L1/L2/L3 三个画像渲染出的深度描述不同，且不越预算；
4. 无问卷、无 tags 时不注入（不做假个性化）；
5. 同一 session 复用画像、不同 session 隔离；问卷只在首轮生效；
6. 追问行为（tags 复现 + 指代词）能被计数。

    python scripts/46_profile_prompt_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.profile import (  # noqa: E402
    MAX_TOKENS_DEFAULT,
    SURVEY_QUESTIONS,
    create_profile,
    estimate_tokens,
    observe,
    parse_survey,
    render_profile,
)
from mathrag.prompts import SYSTEM_PROMPT, build_user_prompt  # noqa: E402
from mathrag.rag import get_session, reset_sessions  # noqa: E402

DOC = "[1] Integration by parts\nLet u and v be differentiable; then ∫u dv = uv − ∫v du."
QUESTION = "怎么用分部积分算 ∫x e^x dx？"


def _full_survey(level: str) -> dict:
    return parse_survey(
        stage="undergrad_low",
        goal="exam",
        courses="微积分,线性代数",
        level=level,
        knowledge="已掌握=求导法则,矩阵乘法;薄弱=分部积分",
        language="中文",
        styles="例子优先,分步推导",
    )


def main() -> None:
    ok = True

    # 1) 系统提示词协议
    must = [
        "可完整回答", "可部分回答", "不可回答",
        "禁止因资料不完整而整段拒答", "资料未覆盖",
        "你自己的话", "文献综述", "打个比方",
    ]
    missing = [m for m in must if m not in SYSTEM_PROMPT]
    print(f"[1] 三档协议关键字：{'OK' if not missing else 'MISSING ' + str(missing)}")
    ok &= not missing
    assert "2026" not in SYSTEM_PROMPT and "session" not in SYSTEM_PROMPT.lower(), "system 必须静态"

    # 2) 三档画像 + token 预算
    blocks = {}
    for level in ("L1", "L2", "L3"):
        p = create_profile(f"s-{level}", _full_survey(level))
        observe(p, {"qid": "q1", "text": "什么是分部积分？", "tags": ["calculus", "integration"]})
        observe(p, {"qid": "q2", "text": "那它的公式呢？", "tags": ["calculus", "integration"]})
        block = render_profile(p, MAX_TOKENS_DEFAULT)
        tokens = estimate_tokens(block)
        blocks[level] = block
        in_range = 150 <= tokens <= 250
        print(f"[2] {level}: tokens={tokens} 预算内={in_range}")
        if not in_range:
            print(block)
        ok &= in_range
        ok &= ("直觉" in block) if level == "L1" else True
        ok &= ("推导" in block) if level == "L2" else True
        ok &= ("严格" in block) if level == "L3" else True

    assert blocks["L1"] != blocks["L2"] != blocks["L3"], "三个画像必须渲染出不同深度"
    print("\n--- L2 画像渲染示例 ---\n" + blocks["L2"] + "\n---\n")

    # 3) 画像只在 user message，且顺序正确
    user = build_user_prompt(QUESTION, context=DOC, profile_block=blocks["L2"])
    order = [user.find("【学生画像】"), user.find("【资料】"), user.find("【问题】")]
    ordered = all(x >= 0 for x in order) and order == sorted(order)
    only_user = "【学生画像】" not in SYSTEM_PROMPT
    print(f"[3] 画像在 user message 且位于资料前：{ordered}；system 无画像：{only_user}")
    ok &= ordered and only_user

    # 4) 无问卷无 tags 不注入
    empty = render_profile(create_profile("s-empty"), MAX_TOKENS_DEFAULT)
    print(f"[4] 空画像注入长度：{len(empty)}（应为 0）")
    ok &= empty == ""

    # 5) session 复用/隔离，问卷只首轮生效
    reset_sessions()
    p1 = get_session("u1", _full_survey("L2"))
    p1_id = id(p1)
    p2 = get_session("u1", _full_survey("L3"))  # 同 session 再传问卷：应被忽略
    same = id(p2) == p1_id and p2.level == "L2"
    p3 = get_session("u2", _full_survey("L1"))
    isolated = p3.level == "L1" and p3.session_id == "u2"
    print(f"[5] 同会话复用且问卷不覆盖：{same}；会话隔离：{isolated}")
    ok &= same and isolated

    # 6) 追问行为
    p = create_profile("u3", _full_survey("L2"))
    observe(p, {"qid": "a", "text": "什么是分部积分？", "tags": ["integration"]})
    observe(p, {"qid": "b", "text": "这个怎么用？", "tags": ["integration"]})
    observe(p, {"qid": "c", "text": "再举一个例子", "tags": ["integration"]})
    follow_ok = p.turns == 3 and p.followups >= 2 and p.focus_tag in {"calculus", "integration"}
    print(f"[6] 追问计数：turns={p.turns}, followups={p.followups}, focus={p.focus_tag} -> {follow_ok}")
    ok &= follow_ok

    print("\n问卷（5 题）：")
    for q in SURVEY_QUESTIONS:
        print("  " + q)

    print("\n自检结果：" + ("PASS" if ok else "FAIL"))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

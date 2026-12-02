"""步骤 8：用检索结果做 RAG。先用 --dry-run 检查 prompt，再配 key 跑真实生成。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.profile import SURVEY_QUESTIONS, parse_survey  # noqa: E402
from mathrag.rag import run  # noqa: E402
from mathrag.utils import get_logger, set_seed  # noqa: E402

log = get_logger("08_rag")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--dataset", choices=["mse", "proofwiki"], default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=None, help="跑多少条查询")
    parser.add_argument("--run", default="hybrid_all", help="用哪组检索配置")
    parser.add_argument("--dry-run", action="store_true", help="只拼 prompt，不调用模型")
    # 会话级画像（不登录、不持久化）：同一 --session 的多条查询共享一份内存画像
    parser.add_argument("--session", default=None, help="会话 id；传了才启用会话级画像")
    # 用户级双画像（持久化）：兴趣画像（时序质心）+ 教学画像；需先跑 scripts/48_build_profiles.py
    parser.add_argument("--user-id", default=None, help="用户 id；启用双画像并记录交互事件（优先于 --session）")
    parser.add_argument("--no-log-events", action="store_true", help="只读画像、不写 ask 事件（评测用）")
    parser.add_argument("--stage", default=None, help="问卷Q1：high_school/undergrad_low/undergrad_high/master/self")
    parser.add_argument("--goal", default=None, help="问卷Q2：exam/homework/research/interest")
    parser.add_argument("--courses", default=None, help="问卷Q3：已学课程，逗号分隔")
    parser.add_argument("--level", default=None, choices=["L1", "L2", "L3"], help="问卷Q4：解释深度")
    parser.add_argument("--knowledge", default=None, help="问卷Q5：已掌握=…;薄弱=…")
    parser.add_argument("--language", default=None, help="偏好语言（可空）")
    parser.add_argument("--styles", default=None, help="风格偏好，逗号分隔，如“例子优先,分步”")
    parser.add_argument("--no-profile", action="store_true", help="关闭画像注入（对照组）")
    parser.add_argument("--no-rerank", action="store_true", help="跳过 GBDT 重排，直接用加权融合检索")
    parser.add_argument("--print-survey", action="store_true", help="打印 5 题问卷后退出")
    args = parser.parse_args()

    if args.print_survey:
        for q in SURVEY_QUESTIONS:
            print(q)
        return

    cfg = Config.load(args.config, ROOT)
    if args.dataset:
        cfg.set("dataset.name", args.dataset)
    set_seed(int(cfg.get("seed", 42)))

    survey = None
    if any([args.stage, args.goal, args.courses, args.level, args.knowledge,
            args.language, args.styles]):
        survey = parse_survey(
            stage=args.stage, goal=args.goal, courses=args.courses, level=args.level,
            knowledge=args.knowledge, language=args.language, styles=args.styles,
        )
        if not args.session:
            args.session = "cli-demo"
            log.info("已自报问卷但未指定 --session，自动使用 session=cli-demo")

    if survey and args.user_id:
        log.info("已传 --user-id，双画像优先；问卷字段本轮不注入（教学画像以数据库快照为准）")

    run(
        cfg, split=args.split, n=args.n, dry_run=args.dry_run, run_name=args.run,
        session_id=args.session, survey=survey, profile_enabled=not args.no_profile,
        user_id=args.user_id, log_events=not args.no_log_events,
        use_rerank=not args.no_rerank,
    )


if __name__ == "__main__":
    main()

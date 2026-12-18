"""Command line: python -m fraudlens <command>.

  all                      generate -> check -> train/benchmark -> agent eval (rule backend)
  generate [--accounts N]  build the synthetic SQLite database
  check                    run data-quality checks and build the clean table + features
  benchmark                train detectors on a time split, write reports/benchmark.md
  explain SESSION_ID       investigate one alert (--backend auto|rule|claude)
  alerts [--n 10]          list top-scored sessions from the test period to try `explain` on
  eval-agent               evaluate the analyst (--backend rule|claude|auto, --n 60)
  feedback SESSION_ID --label fraud|legit [--comment ...]
  feedback-report
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import DB_PATH, MODEL_PATH


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fraudlens", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--accounts", type=int, default=3000); g.add_argument("--seed", type=int, default=7)
    sub.add_parser("check")
    sub.add_parser("benchmark")
    e = sub.add_parser("explain"); e.add_argument("session_id"); e.add_argument("--backend", default="auto", choices=["auto", "rule", "claude"])
    e.add_argument("--json", action="store_true")
    al = sub.add_parser("alerts"); al.add_argument("--n", type=int, default=10)
    ev = sub.add_parser("eval-agent"); ev.add_argument("--backend", default="rule", choices=["auto", "rule", "claude"]); ev.add_argument("--n", type=int, default=60)
    fb = sub.add_parser("feedback"); fb.add_argument("session_id"); fb.add_argument("--label", required=True, choices=["fraud", "legit"]); fb.add_argument("--comment", default="")
    sub.add_parser("feedback-report")
    a = sub.add_parser("all"); a.add_argument("--accounts", type=int, default=3000)
    args = p.parse_args(argv)

    from .db import connect

    if args.cmd in ("generate", "all"):
        from .generate_data import generate, write_sqlite

        tables = generate(n_accounts=args.accounts, seed=getattr(args, "seed", 7))
        write_sqlite(tables, DB_PATH)
        s = tables["sessions_raw"]
        print(f"Generated {len(s):,} raw sessions, fraud rate {s.is_fraud.mean():.2%} -> {DB_PATH}")

    if args.cmd in ("check", "all"):
        from . import features, quality

        con = connect()
        print(quality.format_results(quality.run_checks(con)))
        quality.build_clean_table(con)
        df = features.build_features(con)
        print(f"Clean table + {len(df):,} feature rows built.")

    if args.cmd in ("benchmark", "all"):
        from .benchmark import run_benchmark

        s = run_benchmark(connect())
        for r in s["results"]:
            print(f"{r['model']:7} precision {r['precision']:.3f} recall {r['recall']:.3f} F1 {r['f1']:.3f} PR-AUC {r['pr_auc']:.3f}")
        print("Report: reports/benchmark.md")

    if args.cmd in ("explain", "alerts", "eval-agent", "all"):
        from .models import load

        dets = load(MODEL_PATH)

    if args.cmd == "alerts":
        from .agent.eval_agent import build_alert_set

        al = build_alert_set(connect(), dets, n=args.n * 2).sort_values("score", ascending=False).head(args.n)
        print(al[["session_id", "score"]].to_string(index=False))

    if args.cmd == "explain":
        from .agent.runner import format_result, investigate

        r = investigate(connect(read_only=True), dets, args.session_id, backend=args.backend)
        print(json.dumps(r, indent=2, default=str) if args.json else format_result(r))

    if args.cmd in ("eval-agent", "all"):
        from .agent.eval_agent import evaluate

        backend = getattr(args, "backend", "rule")
        s = evaluate(connect(), connect(read_only=True), dets, backend=backend, n=getattr(args, "n", 60))
        print(json.dumps(s, indent=2))
        print(f"Report: reports/agent_eval_{backend}.md")

    if args.cmd == "feedback":
        from .feedback import record

        print(record(connect(), args.session_id, args.label, args.comment))

    if args.cmd == "feedback-report":
        from .feedback import report

        print(report(connect()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

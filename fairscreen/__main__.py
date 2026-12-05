"""CLI.
  python -m fairscreen screen data/jd.md data/resumes   # rank, flag, draft outreach
  python -m fairscreen eval                             # run evals + ship gate
Add --mode claude to use the real model (needs ANTHROPIC_API_KEY)."""
import argparse
import json
from pathlib import Path

from .evals import run_evals
from .pipeline import run


def main() -> None:
    p = argparse.ArgumentParser(prog="fairscreen")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen"); s.add_argument("jd"); s.add_argument("resumes")
    e = sub.add_parser("eval"); e.add_argument("--data", default="data")
    sub.add_parser("models", help="list the Groq models your key can use")
    for x in (s, e):  # noqa
        x.add_argument("--mode", choices=["mock", "claude"]); x.add_argument("--out", default="reports")
    a = p.parse_args()

    if a.cmd == "models":
        from .llm import GroqClient
        print("\n".join(GroqClient.list_models()))
        return

    if a.cmd == "screen":
        r = run(Path(a.jd), Path(a.resumes), Path(a.out), a.mode)
        print(f"Rubric for {r['rubric']['role']}:")
        for c in r["rubric"]["criteria"]:
            print(f"  {c['weight']:.2f}  {'MUST ' if c['must_have'] else '     '}{c['name']}")
        print("\nRanking:")
        for s_ in r["ranking"]:
            print(f"  {s_['weighted_score']:>4}  {s_['decision']:<8} {s_['candidate_id']:<22} {'; '.join(s_['flags'])}")
        print(f"\n{len(r['outbox'])} outreach drafts waiting for approval in {a.out}/screening.json")
    else:
        r = run_evals(Path(a.data), Path(a.out), a.mode)
        print((Path(a.out) / "evals.md").read_text())


if __name__ == "__main__":
    main()

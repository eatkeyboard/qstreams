"""Separate local plan, explicit cloud phases, and second-process CPU review."""
from pathlib import Path
import argparse
import json


def main():
    p = argparse.ArgumentParser(description="SD1 signed native FFN writes")
    p.add_argument("action", choices=("plan", "execute", "_worker", "review-qualification", "review-results"))
    p.add_argument("--artifacts", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan", type=Path)
    p.add_argument("--authorization", type=Path)
    p.add_argument("--binding", type=Path)
    p.add_argument("--phase", choices=("qualify", "measure"))
    p.add_argument("--review", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--index", type=int)
    p.add_argument("--owner", type=int)
    a = p.parse_args()
    if a.action == "plan":
        if a.artifacts is None: p.error("--artifacts required")
        from .plan import generate
        plan = generate(a.artifacts, a.output)
        print(json.dumps({"models": plan["model_count"], "conditions": plan["condition_count"],
                          "quote": plan["quote"], "GPU_executed": False}, ensure_ascii=True))
    elif a.action in ("execute", "_worker"):
        if any(v is None for v in (a.plan, a.authorization, a.binding, a.phase)):
            p.error("explicit --plan/--authorization/--binding/--phase required")
        from .execution import execute, worker
        if a.action == "execute":
            execute(a.plan, a.authorization, a.binding, a.phase, a.output, a.review)
        else:
            if a.index is None or a.owner is None: p.error("worker identity required")
            worker(a.plan, a.authorization, a.binding, a.phase, a.output, a.index, a.owner)
    else:
        if a.plan is None or a.input is None: p.error("--plan/--input required")
        from .review import review_qualification, review_results
        function = review_qualification if a.action == "review-qualification" else review_results
        result = function(a.plan, a.input, a.output)
        print(json.dumps({"status": result["status"], "checks": result["checks"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()

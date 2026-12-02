"""Command line interface:  python -m oracle_auth {list,run} ..."""
import argparse

from .runner import load_stages, run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m oracle_auth", description="ORACLE RF-fingerprint authentication pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list the stages in run order")
    r = sub.add_parser("run", help="run the stages in order")
    r.add_argument("--until", help="stop after this stage (e.g. Z2)")
    r.add_argument("--skip", default="", help="comma-separated stages to leave out (later stages may then fail)")
    r.add_argument("--with", dest="extra", default="", help="also run these optional stages (e.g. export)")
    r.add_argument("--only", default="", help="run only these stages (comma-separated), after the setup stages and what they require")
    r.add_argument("--keep-going", action="store_true", help="continue after a failed stage")
    a = p.parse_args(argv)
    if a.cmd == "list":
        for i, s in enumerate(load_stages(), 1):
            flag = "" if s.enabled else "  (optional: --with " + s.id + ")"
            print(f"{i:03d}  {s.id:<10} {s.title[:95]}{flag}")
        return 0
    split = lambda x: [v.strip() for v in x.split(",") if v.strip()]
    return run(until=a.until, skip=split(a.skip), only_disabled=split(a.extra), only=split(a.only), keep_going=a.keep_going)

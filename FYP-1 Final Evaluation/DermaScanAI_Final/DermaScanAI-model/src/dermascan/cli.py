"""Command-line interface.

    dermascan                      open the desktop app
    dermascan screen PHOTO [...]   screen one photo, print the result
    dermascan selftest OUT.json    screen a bundled SCC sample through every
                                   stage and write the outcome (used by the
                                   release pipeline to smoke-test the .exe)
    dermascan web [--host H]       web interface on http://127.0.0.1:8000

Examples
    dermascan screen lesion.jpg --age 72 --region Face --yes grew bleed --no itch
    dermascan screen lesion.jpg --json
"""

from __future__ import annotations

import argparse
import json
import sys

from dermascan import __version__


def _form_from_args(args) -> dict:
    from dermascan import metadata as md
    form = md.empty_form()
    form["age"] = args.age
    if args.region:
        form["region"] = args.region.title()
    for key in args.yes or []:
        form["symptoms"][key] = md.YES
    for key in args.no or []:
        form["symptoms"][key] = md.NO
    return form


def cmd_screen(args) -> int:
    from dermascan import enhance, metadata
    from dermascan.service import PhotoRejected, ScreeningService

    try:
        photo = enhance.load_image(args.photo)
        form = _form_from_args(args)
        problems = metadata.validate(form)
        if problems:
            print("Invalid details: " + "; ".join(problems), file=sys.stderr)
            return 2
        service = ScreeningService.load()
        result = service.screen(photo, form, explain=False, save=not args.no_save,
                                source=f"cli: {args.photo}")
    except PhotoRejected as exc:
        print(str(exc), file=sys.stderr)
        for c in exc.quality.checks:
            if c.advice:
                print(f"  - {c.advice}", file=sys.stderr)
        return 3
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(dict(result.record, report_id=result.report_id), indent=1))
        return 0
    d = result.decision
    print(f"{d.level.upper()}: {d.headline}")
    print(d.advice)
    for reason in d.reasons:
        print(f"  - {reason}")
    print("Class probabilities:")
    for code, p in sorted(result.probabilities.items(), key=lambda kv: -kv[1]):
        print(f"  {code}  {p:6.1%}")
    if result.report_id:
        print(f"Saved as {result.report_id}  ({result.seconds:.2f}s)")
    return 0


def cmd_selftest(args) -> int:
    """Screen a bundled SCC sample end to end; exit 0 only if every stage worked."""
    import time

    from dermascan import enhance, metadata, paths
    from dermascan.service import ScreeningService

    out = {"version": __version__, "ok": False}
    try:
        index = json.loads((paths.samples_dir() / "samples_index.json").read_text("utf-8"))
        sample = next(r for r in index if r.get("label") == "SCC")
        t = time.perf_counter()
        service = ScreeningService.load()
        out["load_seconds"] = round(time.perf_counter() - t, 2)
        photo = enhance.load_image(paths.samples_dir() / sample["file"])
        result = service.screen(photo, metadata.from_sample(sample), source="selftest",
                                dataset_label="SCC")
        out.update(ok=True, sample=sample["file"], level=result.decision.level,
                   scc_probability=round(result.decision.scc, 4),
                   heatmap_shape=list(result.heatmap.shape) if result.heatmap is not None
                   else None, report_id=result.report_id,
                   screen_seconds=round(result.seconds, 2))
    except Exception as exc:                                  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


def cmd_web(args) -> int:
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError:
        print('The web interface needs FastAPI: pip install -e ".[web]"', file=sys.stderr)
        return 1
    from dermascan.web import serve
    return serve(args.host, args.port)


def main(argv=None) -> int:
    from dermascan import metadata as md
    ap = argparse.ArgumentParser(prog="dermascan", description=__doc__.split("\n")[0])
    ap.add_argument("--version", action="version", version=f"DermaScanAI {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    sc = sub.add_parser("screen", help="screen one photo")
    sc.add_argument("photo")
    sc.add_argument("--age", type=int)
    sc.add_argument("--region", choices=[r.lower() for r in md.REGIONS] + md.REGIONS,
                    metavar="REGION", help="body region, e.g. Face, Forearm")
    keys = [k for k, _ in md.SYMPTOMS]
    sc.add_argument("--yes", nargs="*", choices=keys, metavar="SYMPTOM",
                    help=f"symptoms answered yes: {', '.join(keys)}")
    sc.add_argument("--no", nargs="*", choices=keys, metavar="SYMPTOM")
    sc.add_argument("--json", action="store_true", help="print the full report as JSON")
    sc.add_argument("--no-save", action="store_true", help="do not add to report history")
    sc.set_defaults(func=cmd_screen)

    st = sub.add_parser("selftest", help="end-to-end check of an installed build")
    st.add_argument("out")
    st.set_defaults(func=cmd_selftest)

    wb = sub.add_parser("web", help="start the web interface")
    wb.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = this computer only (default); 0.0.0.0 = your network too")
    wb.add_argument("--port", type=int, default=8000)
    wb.set_defaults(func=cmd_web)

    sub.add_parser("gui", help="open the desktop app (the default)")

    args = ap.parse_args(argv)
    if getattr(args, "func", None):
        return args.func(args)
    from dermascan.app.gui import main as gui_main
    gui_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())

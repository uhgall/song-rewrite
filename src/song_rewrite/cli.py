from __future__ import annotations

import argparse
import json
import sys

from .paths import load_dotenv
from . import pipeline


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Song rewrite pipeline CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-songs")
    p_create = sub.add_parser("create-session")
    p_create.add_argument("--label")

    p_load = sub.add_parser("load-score")
    p_load.add_argument("session_id")
    p_load.add_argument("--song-id", default="amazing_grace")
    p_load.add_argument("--bpm", type=float)

    p_id = sub.add_parser("extract-template")
    p_id.add_argument("session_id")

    p_brief = sub.add_parser("set-brief")
    p_brief.add_argument("session_id")
    p_brief.add_argument("--topic", required=True)
    p_brief.add_argument("--tone")

    p_set = sub.add_parser("set-lyrics")
    p_set.add_argument("session_id")
    p_set.add_argument("lines", nargs="+")

    args = parser.parse_args(argv)
    if args.cmd == "list-songs":
        result = pipeline.tool_list_songs()
    elif args.cmd == "create-session":
        result = pipeline.tool_create_session(args.label)
    elif args.cmd == "load-score":
        result = pipeline.tool_load_score(args.session_id, song_id=args.song_id, bpm=args.bpm)
    elif args.cmd == "extract-template":
        result = pipeline.tool_extract_template(args.session_id)
    elif args.cmd == "set-brief":
        result = pipeline.tool_set_brief(args.session_id, topic=args.topic, tone=args.tone)
    elif args.cmd == "set-lyrics":
        result = pipeline.tool_set_lyrics(args.session_id, args.lines)
    else:
        parser.error("unknown command")
        return 2
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

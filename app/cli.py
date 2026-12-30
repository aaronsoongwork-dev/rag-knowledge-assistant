"""Command line: python -m app.cli {status,ingest,search,ask,chat,reindex}"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from app.config import load_settings
from app.ingestion import SUPPORTED_EXTENSIONS
from app.models import RAGError
from app.pipeline import KnowledgeAssistant
from app.retrieval import MODES


def _print_answer(result: dict) -> None:
    answer = result["answer"]
    if result["standalone_query"] != result["question"]:
        print(f"(searched for: {result['standalone_query']})\n")
    print(answer["text"])
    if answer.get("notice"):
        print(f"\nNote: {answer['notice']}")
    if answer["sources"]:
        print("\nSources:")
        for s in answer["sources"]:
            print(f"  [{s['number']}] {s['filename']} ({s['location']})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="Enterprise Knowledge Assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show configuration and index size")
    p_ingest = sub.add_parser("ingest", help="index files or folders")
    p_ingest.add_argument("paths", nargs="+", type=Path)
    p_search = sub.add_parser("search", help="retrieval only (no LLM)")
    p_search.add_argument("query")
    p_search.add_argument("--mode", choices=MODES, default="hybrid")
    p_search.add_argument("--no-rerank", action="store_true")
    p_search.add_argument("-k", "--top-k", type=int, default=None)
    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    sub.add_parser("chat", help="interactive conversation with follow-ups")
    sub.add_parser("reindex", help="re-embed all chunks with the configured embedder")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")  # never crash on characters the console can't show

    assistant = KnowledgeAssistant(load_settings())
    try:
        if args.command == "status":
            for key, value in assistant.status().items():
                print(f"{key:15} {value}")
        elif args.command == "ingest":
            files: list[Path] = []
            for path in args.paths:
                if path.is_dir():
                    files.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS))
                elif path.is_file():
                    files.append(path)
                else:
                    print(f"skip: {path} does not exist", file=sys.stderr)
            for f in files:
                try:
                    r = assistant.ingest(f.name, f.read_bytes())
                    print(f"{'already indexed' if r.duplicate else 'indexed':16} {f.name} ({r.document.num_chunks} chunks)")
                except RAGError as exc:
                    print(f"{'failed':16} {f.name}: {exc}", file=sys.stderr)
        elif args.command == "search":
            result = assistant.search(args.query, mode=args.mode, rerank=not args.no_rerank, top_k=args.top_k)
            for rc in result.chunks:
                c = rc.chunk
                print(f"#{rc.rank}  {c.filename} ({c.location})  bm25={rc.bm25_rank} vector={rc.vector_rank} "
                      f"rrf={rc.rrf_score:.4f}" + (f" rerank={rc.rerank_score:.3f}" if rc.rerank_score is not None else ""))
                print(textwrap.indent(textwrap.shorten(c.text, 300), "    "))
        elif args.command == "ask":
            _print_answer(assistant.ask(args.question))
        elif args.command == "chat":
            session = assistant.conversations.new_session_id()
            print("Ask questions about your documents. Empty line or Ctrl+C to quit; '/reset' starts over.\n")
            while True:
                try:
                    question = input("you> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not question:
                    break
                if question == "/reset":
                    assistant.reset_conversation(session)
                    print("(conversation reset)\n")
                    continue
                try:
                    _print_answer(assistant.ask(question, session))
                except RAGError as exc:
                    print(f"error: {exc}")
                print()
        elif args.command == "reindex":
            print(assistant.reindex())
    except RAGError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        assistant.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

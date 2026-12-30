"""Compare retrievers on the labelled question set.

    python eval/run_eval.py                  # BM25 vs vector vs hybrid (vs hybrid+rerank if Cohere is set)
    python eval/run_eval.py -k 3 --verbose   # list the questions each retriever missed
    python eval/run_eval.py --with-answers   # also ask Claude each question and check its citations (costs API calls)

The sample documents are indexed into a temporary local store, so your real index (and your
Pinecone index) is never touched. The embedding model and reranker come from your .env settings.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_settings  # noqa: E402
from app.evaluation import evaluate, load_dataset, table  # noqa: E402
from app.ingestion import SUPPORTED_EXTENSIONS  # noqa: E402
from app.pipeline import KnowledgeAssistant  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", type=Path, default=ROOT / "sample_docs")
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "dataset.json")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--with-answers", action="store_true", help="also evaluate Claude's cited answers")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # never crash on characters the console can't show

    items = load_dataset(args.dataset)
    with tempfile.TemporaryDirectory() as tmp:
        settings = load_settings().with_overrides(data_dir=Path(tmp), vector_store="local")
        assistant = KnowledgeAssistant(settings)
        try:
            files = sorted(p for p in args.docs.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
            for f in files:
                assistant.ingest(f.name, f.read_bytes())
            status = assistant.status()
            print(f"Indexed {status['documents']} documents / {status['chunks']} chunks")
            print(f"Embeddings: {status['embedder']} | reranker: {status['reranker'] or 'none'} | {len(items)} questions\n")

            def retriever(mode: str, rerank: bool):
                return lambda q: [rc.chunk for rc in assistant.search(q, mode=mode, rerank=rerank, top_k=args.k).chunks]

            configs = [("BM25", "bm25", False), ("Vector", "vector", False), ("Hybrid (RRF)", "hybrid", False)]
            if assistant.reranker is not None:
                configs.append(("Hybrid (RRF) + rerank", "hybrid", True))
            reports = [evaluate(name, items, retriever(mode, rerank), args.k) for name, mode, rerank in configs]
            print(table(reports))
            if args.verbose:
                for r in reports:
                    if r.misses:
                        print(f"\n{r.name} missed:")
                        for q in r.misses:
                            print(f"  - {q}")

            if args.with_answers:
                print("\nAnswer evaluation (Claude):")
                cited_ok = 0
                for item in items:
                    result = assistant.ask(item.question)  # new session per question
                    files_cited = {s["filename"] for s in result["answer"]["sources"]}
                    ok = item.filename in files_cited
                    cited_ok += ok
                    print(f"  {'OK  ' if ok else 'MISS'} {item.question}  -> cites {sorted(files_cited) or 'nothing'}")
                print(f"\nCitation accuracy (answer cites the expected document): {cited_ok / len(items):.1%}")
        finally:
            assistant.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

import argparse
import json
import pathlib
import sys
from embedding_client import EmbeddingClient
from graph_db import connect
from llm_client import LLMClient
from retrievers import answer, retrieve
from vector_store import VectorStore

_HERE = pathlib.Path(__file__).resolve().parent
RETRIEVERS = ["vector", "name", "hybrid", "cypher"]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", type=pathlib.Path, default=_HERE / "test_set.json")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--only", default=",".join(RETRIEVERS))
    parser.add_argument("--collection", default="movies_collection")
    args = parser.parse_args()

    test_set = json.loads(args.test.read_text(encoding="utf-8"))["questions"]
    chosen = [r for r in args.only.split(",") if r in RETRIEVERS]
    out_dir = _HERE / "results"
    out_dir.mkdir(exist_ok=True)
    saved = out_dir / "answers.json"
    rows = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else []
    done = {(r["run"], r["id"], r["retriever"]) for r in rows}

    emb = EmbeddingClient()
    driver, llm = connect(), LLMClient()
    store = VectorStore(embedder=emb, name=args.collection)
    for run_no in range(1, args.runs + 1):
        for q in test_set:
            for name in chosen:
                if (run_no, q["id"], name) in done:
                    continue
                got = retrieve(driver, emb, llm, store, q["question"], name)
                text = answer(llm, q["question"], got["sources"])
                if got.get("problem"):
                    text = f"(query refused or failed: {got['problem']})"
                rows.append({"run": run_no, "id": q["id"], "retriever": name, "answer": text,
                             "query": got.get("query"), "sources": got["sources"]})
                saved.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
                print(f"run {run_no} {q['id']:4} {name:7} {' '.join(text.split())[:140]}")
    driver.close()

    lines = [f"# Answers on `{args.test.name}`\n",
             "Verdicts: correct, partly, wrong, silent (no answer although one exists).\n"]
    for q in test_set:
        lines += [f"\n## {q['id']}. {q['question']}\n", f"**Expected:** {q['expected']}\n",
                  "| Run | Retriever | Answer | Verdict |", "|---|---|---|---|"]
        for r in sorted((r for r in rows if r["id"] == q["id"]),
                        key=lambda r: (r["retriever"], r["run"])):
            lines.append(f"| {r['run']} | {r['retriever']} | "
                         f"{' '.join(r['answer'].split()).replace('|', '/')} | |")
    (out_dir / "answers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwritten: {out_dir / 'answers.md'}")


if __name__ == "__main__":
    main()
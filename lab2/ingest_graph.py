"""Lab 2 — Ingest extracted data into the knowledge graph."""
import argparse
import sys
import time
import extraction
from graph_db import breakdown, connect, counts, run
from enrichment import load_saved
from kg_loader import copy_vectors, load_all, read_chunks, read_movies, resolve_results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", default="corpus/movies_base.csv")
    parser.add_argument("--reset", action="store_true", help="Empty the database first")
    parser.add_argument("--extract", action="store_true", help="Re-run extraction first")
    parser.add_argument("--provider", choices=["gemini", "openrouter"],
                        default="openrouter")
    parser.add_argument("--no-vectors", action="store_true")
    args = parser.parse_args()
    started = time.time()

    chunks = read_chunks(args.csv)
    print(f"1. chunks:     {len(chunks)} from {len({c['movie_id'] for c in chunks})} movies")

    path = extraction.CORPUS_RESULTS
    if args.extract:
        from llm_client import LLMClient
        if path.exists():
            path.unlink()
        llm = LLMClient(provider=args.provider)
        results = extraction.extract(llm, chunks)
        extraction.save_results(results, chunks, path, complete=True, provider=llm.provider,
                                model=llm.model, per_call=5)
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python extraction.py --all` first.")
    results = extraction.load_results(path, chunks)
    if not results.get("complete"):
        raise SystemExit(f"{path.name} is incomplete: run `python extraction.py --all` to finish it.")
    print(f"3. extraction: {len(results['mentions'])} mentions, "
          f"{len(results['relations'])} relationships, read from {path.name}")

    driver = connect()
    if args.reset:
        run(driver, "MATCH (n) DETACH DELETE n")
        print("   database emptied (constraints and indexes kept)")

    before = counts(driver)
    resolved = resolve_results(results)
    themes, franchises = load_saved(read_movies(args.csv))
    for label, got, cmd in (("themes", themes, "--themes"), ("franchises", franchises, "--franchises")):
        if got is None:
            print(f"   (no complete saved {label}: run `python enrichment.py {cmd}`; loading without them)")
    enriched = load_all(driver, chunks, resolved, themes=themes, franchises=franchises)
    print(f"5. enrichment: {enriched['about']} ABOUT, {enriched['part_of']} PART_OF relationships")
    print(f"4. load:      {len(resolved['entities'])} entities, {len(resolved['mentions'])} mentions, "
          f"{len(resolved['relations'])} relationships; {len(resolved['merged'])} entities had "
          f"several spellings, {len(resolved['type_conflicts'])} names came under two types, "
          f"{len(resolved['dropped_relations'])} relationships dropped")

    if not args.no_vectors:
        n = copy_vectors(driver, chunks)
        print(f"2. vectors:    {n} of {len(chunks)} chunks, copied from Chroma")

    after = counts(driver)
    if before == after and before["nodes"]:
        print("   unchanged -- the load is idempotent")
    detail = breakdown(driver)
    print("\n   nodes by label:        " + ", ".join(f"{k} {v}" for k, v in detail["labels"].items()))
    print("   relationships by type: " + ", ".join(f"{k} {v}" for k, v in detail["relationships"].items()))
    print(f"   {time.time() - started:.1f}s")
    driver.close()


if __name__ == "__main__":
    main()
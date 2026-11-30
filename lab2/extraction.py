"""Lab 2 — extract a knowledge graph from chunks of movie plots, with a schema.

    python extraction.py --sample                  # 10 chunks: check the schema and prompt first
    python extraction.py --all                     # the whole corpus
    python extraction.py --all --per-call 5        # fewer chunks per call: finds more, costs more calls

The schema is the design: `type` fields are Literal types built from kg_model.py, so the
model cannot return a type the design does not contain. Every mention and relationship
carries the id of the chunk it came from, which is what lets an answer cite its source.

Progress is saved after every call to extractions/<name>.json; if a call fails
(free models are rate limited and withdrawn without notice), run the same command again
and it continues from the first chunk not yet extracted. Every results file records the
provider and model that produced it.
"""

import datetime
import hashlib
import json
import pathlib
import sys
import time
from typing import Literal, Optional

from pydantic import BaseModel

from kg_model import ENTITY_TYPES, EXTRACTED_TYPES

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "extractions"

INSTRUCTION = """You extract a knowledge graph from chunks of movie plot summaries.

Each chunk is introduced by its id in square brackets.

Return, as mentions, each with the id of the chunk it comes from:
- every Character that a chunk names (a person, creature or toy that acts in the plot);
  use the name the plot uses, not a description such as "the villain";
- every Organization that a chunk names: a team, army, family, company, species, school.

Return also every relationship that a chunk states, with the id of that chunk:
- ENEMY_OF, from a Character to a Character who opposes them;
- ALLY_OF, from a Character to a Character who is on their side;
- MEMBER_OF, from a Character to an Organization they belong to.

Rules:
- Use only the declared types.
- Extract a relationship only if the chunk states it. Do not add relationships that are
  merely plausible, and never use knowledge about the movie that the chunk does not contain.
- Give every name in its canonical form: a short noun phrase, the full name when the chunk
  gives it. Do not return the movie title as an entity.
- A chunk that names nothing of these kinds yields nothing."""

EntityType = Literal[tuple(ENTITY_TYPES)]
RelationType = Literal[tuple(EXTRACTED_TYPES)]


class Mention(BaseModel):
    name: str
    type: EntityType
    chunk_id: str


class Relation(BaseModel):
    source: str
    type: RelationType
    target: str
    chunk_id: str


class Extraction(BaseModel):
    mentions: list[Mention]
    relations: list[Relation]


def instruction() -> str:
    return INSTRUCTION


def _prompt(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)


def _chunk_id(returned: str) -> str:
    """The id without the brackets the prompt puts around it (models sometimes copy them)."""
    return returned.strip().strip("[]").strip()


def _chat_with_retry(llm, prompt, **kw):
    import requests

    for attempt in range(1, 6):
        try:
            result = llm.chat(prompt, **kw)
            if kw.get("schema") is not None and result.parsed is None:
                raise ValueError("порожня відповідь моделі")
            return result
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else 0
            if code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
            wait = min(10 * attempt, 60)
            print(f"  [HTTP {code}; waiting {wait}s, attempt {attempt}/5]")
            time.sleep(wait)
        except (ValueError, KeyError) as exc:   
            if attempt == 3:
                raise
            print(f"  [unparseable reply ({type(exc).__name__}); retrying]")


def extract(llm, chunks: list[dict], *, per_call: int = 5, thinking: Optional[str] = None,
            verbose: bool = True, resume: Optional[dict] = None, on_call=None) -> dict:
    """Extract mentions and relationships from chunks, several chunks per call.

    Returns {"mentions", "relations", "calls", "done", "dropped_unknown_chunk"}.
    A chunk id the model invents (one not in the call) is dropped and counted.
    """
    out = resume or {"mentions": [], "relations": [], "calls": [], "done": [],
                     "dropped_unknown_chunk": 0}
    done = set(out["done"])
    todo = [c for c in chunks if c["id"] not in done]
    for start in range(0, len(todo), per_call):
        batch = todo[start:start + per_call]
        t0 = time.time()
        result = _chat_with_retry(llm, _prompt(batch), system=INSTRUCTION,
                                  schema=Extraction, thinking=thinking)
        ids = {c["id"] for c in batch}
        parsed = result.parsed
        for m in parsed.mentions:
            chunk = _chunk_id(m.chunk_id)
            if chunk in ids:
                out["mentions"].append({"name": m.name, "type": m.type, "chunk": chunk})
            else:
                out["dropped_unknown_chunk"] += 1
        for r in parsed.relations:
            chunk = _chunk_id(r.chunk_id)
            if chunk in ids:
                out["relations"].append({"source": r.source, "type": r.type,
                                         "target": r.target, "chunk": chunk})
            else:
                out["dropped_unknown_chunk"] += 1
        out["calls"].append({"chunks": len(batch), "seconds": round(time.time() - t0, 1),
                             "prompt": result.usage.prompt_tokens,
                             "thinking": result.usage.thinking_tokens,
                             "answer": result.usage.answer_tokens})
        out["done"].extend(c["id"] for c in batch)
        if on_call:
            on_call(out)
        if verbose:
            c = out["calls"][-1]
            print(f"  call {len(out['calls'])}: {c['chunks']} chunks, {c['seconds']}s, "
                  f"{len(out['mentions'])} mentions, {len(out['relations'])} relations so far")
    return out


def fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c["id"].encode("utf-8") + b"\0" + c["text"].encode("utf-8") + b"\0")
    return h.hexdigest()[:16]


def save_results(results: dict, chunks: list[dict], path: pathlib.Path, **settings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"created": datetime.date.today().isoformat(), "chunks": len(chunks),
              "corpus_fingerprint": fingerprint(chunks), **settings, **results}
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")


def load_results(path: pathlib.Path, chunks: Optional[list[dict]] = None) -> dict:
    record = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if chunks is not None and record["corpus_fingerprint"] != fingerprint(chunks):
        raise ValueError(f"{pathlib.Path(path).name} was extracted from different chunks than the "
                         "corpus now produces. Re-extract, or restore the CSV and chunk settings.")
    return record


CORPUS_RESULTS = RESULTS / "movies.json"

if __name__ == "__main__":
    import argparse

    from kg_loader import read_chunks
    from llm_client import LLMClient

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample", action="store_true", help="The first ten chunks")
    group.add_argument("--all", action="store_true", help="The whole corpus")
    parser.add_argument("--csv", default="corpus/movies_base.csv")
    parser.add_argument("--per-call", type=int, default=5)
    parser.add_argument("--provider", choices=["gemini", "openrouter"],
                        default="openrouter")
    args = parser.parse_args()

    chunks = read_chunks(args.csv)
    if args.sample:
        chunks = chunks[:10]
    out = RESULTS / "sample.json" if args.sample else CORPUS_RESULTS
    print(f"{len(chunks)} chunks -> {out}")

    llm = LLMClient(provider=args.provider)
    settings = dict(provider=llm.provider, model=llm.model, per_call=args.per_call)

    resume = None
    if out.exists():
        earlier = load_results(out, chunks)
        if earlier.get("complete"):
            raise SystemExit(f"{out.name} is already complete. Delete it to extract again.")
        resume = {k: earlier[k] for k in ("mentions", "relations", "calls", "done",
                                          "dropped_unknown_chunk")}
        print(f"resuming: {len(resume['done'])} of {len(chunks)} chunks already done")

    def progress(partial):
        save_results(partial, chunks, out, complete=False, **settings)

    started = time.time()
    try:
        results = extract(llm, chunks, per_call=args.per_call, resume=resume, on_call=progress)
    except Exception as exc:
        raise SystemExit(f"stopped: {exc}\nProgress is saved in {out}. Run the same command again.")
    save_results(results, chunks, out, complete=True, **settings)
    print(f"{len(results['calls'])} calls, {time.time() - started:.0f}s: "
          f"{len(results['mentions'])} mentions, {len(results['relations'])} relations")
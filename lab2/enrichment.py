"""Lab 2 — enrich the graph with themes and franchises."""
import datetime
import hashlib
import json
import pathlib
import sys
import time
from typing import Literal, Optional

from pydantic import BaseModel

from extraction import _chat_with_retry
from kg_model import THEMES

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "extractions"
THEMES_PATH = RESULTS / "themes.json"
FRANCHISES_PATH = RESULTS / "franchises.json"

ThemeName = Literal[tuple(THEMES)]

THEME_INSTRUCTION = f"""You tag movies with themes, from their plot summaries.

Each movie is introduced by its id in square brackets, followed by its plot summary.

For every movie return its id and up to three themes, chosen ONLY from this list:
{", ".join(THEMES)}.

Rules:
- Judge from the summary alone. Add a theme only if the summary clearly points to it;
  do not use what you know about the movie from elsewhere.
- A movie whose summary points to no theme gets an empty list. Fewer is better than a guess.
- Return every movie of the input, each exactly once, with its id copied exactly."""

FRANCHISE_INSTRUCTION = """You are given a list of movie titles.

Group the titles that belong to the same franchise, series or shared universe, judging by
the titles alone: numbered or named sequels, a shared name ("Harry Potter and ..."), an
obvious sub-series.

Rules:
- Return only groups of at least two titles from the list.
- Use every title exactly as given, and put each title in at most one group.
- Name a franchise by its common short name, for example "Harry Potter".
- Do not group titles merely because they share a genre, a studio or an actor."""


class MovieThemes(BaseModel):
    movie_id: str
    themes: list[ThemeName]


class ThemeTags(BaseModel):
    movies: list[MovieThemes]


class FranchiseGroup(BaseModel):
    franchise: str
    titles: list[str]


class Franchises(BaseModel):
    groups: list[FranchiseGroup]


def _fingerprint(parts: list[str]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8") + b"\0")
    return h.hexdigest()[:16]


def themes_fingerprint(movies: list[dict]) -> str:
    return _fingerprint([f"{m['id']}\x1f{m['text']}" for m in movies])


def franchises_fingerprint(movies: list[dict]) -> str:
    return _fingerprint([f"{m['id']}\x1f{m['title']}" for m in movies])


def _save(path: pathlib.Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"created": datetime.date.today().isoformat(), **record}
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")


def tag_themes(llm, movies: list[dict], *, per_call: int = 10, resume: Optional[dict] = None,
               on_call=None, verbose: bool = True) -> dict:
    """Themes for every movie. movies: [{"id", "title", "text"}] (id is an int or a string).

    Returns {"themes": {movie_id: [theme, ...]}, "done": [...], "calls": [...], "missing": n}.
    A theme outside the list, or an id the model invents, is dropped; a movie the model
    leaves out gets no themes and is counted under "missing".
    """
    out = resume or {"themes": {}, "done": [], "calls": [], "missing": 0}
    done = set(out["done"])
    todo = [m for m in movies if str(m["id"]) not in done]
    for start in range(0, len(todo), per_call):
        batch = todo[start:start + per_call]
        prompt = "\n\n".join(f"[{m['id']}]\n{m['text']}" for m in batch)
        t0 = time.time()
        result = _chat_with_retry(llm, prompt, system=THEME_INSTRUCTION, schema=ThemeTags)
        ids = {str(m["id"]) for m in batch}
        got = {}
        for item in result.parsed.movies:
            movie_id = item.movie_id.strip().strip("[]").strip()
            if movie_id in ids:
                got[movie_id] = list(dict.fromkeys(item.themes))[:3]
        for movie_id in ids:
            if movie_id not in got:
                out["missing"] += 1
            out["themes"][movie_id] = got.get(movie_id, [])
        out["done"].extend(sorted(ids))
        out["calls"].append({"movies": len(batch), "seconds": round(time.time() - t0, 1),
                             "prompt": result.usage.prompt_tokens,
                             "answer": result.usage.answer_tokens})
        if on_call:
            on_call(out)
        if verbose:
            tagged = sum(1 for v in out["themes"].values() if v)
            print(f"  themes call {len(out['calls'])}: {len(batch)} movies, "
                  f"{tagged}/{len(out['done'])} tagged so far")
    return out


def find_franchises(llm, titles: list[str], *, verbose: bool = True) -> dict:
    """{franchise name: [titles]} for groups of two or more titles from the list."""
    result = _chat_with_retry(llm, "\n".join(titles), system=FRANCHISE_INSTRUCTION,
                              schema=Franchises)
    known, used, groups = set(titles), set(), {}
    for g in result.parsed.groups:
        members = [t for t in dict.fromkeys(g.titles) if t in known and t not in used]
        name = " ".join(g.franchise.split())
        if name and len(members) >= 2:
            groups.setdefault(name, []).extend(members)
            used.update(members)
    if verbose:
        print(f"  franchises: {len(groups)} groups covering {len(used)} of {len(titles)} titles")
    return groups


def load_saved(movies: list[dict]) -> tuple[Optional[dict], Optional[dict]]:
    """(themes, franchises) from the saved files: themes as {movie_id: [themes]},
    franchises as {name: [movie ids]}. Either is None if its file is missing, incomplete,
    or was made from other movies than the ones given."""
    themes = franchises = None
    if THEMES_PATH.exists():
        rec = json.loads(THEMES_PATH.read_text(encoding="utf-8"))
        if rec.get("complete") and rec.get("fingerprint") == themes_fingerprint(movies):
            themes = rec["themes"]
    if FRANCHISES_PATH.exists():
        rec = json.loads(FRANCHISES_PATH.read_text(encoding="utf-8"))
        if rec.get("complete") and rec.get("fingerprint") == franchises_fingerprint(movies):
            by_title = {}
            for m in movies:
                by_title.setdefault(m["title"], []).append(m["id"])
            franchises = {name: [i for t in titles for i in by_title.get(t, [])]
                          for name, titles in rec["groups"].items()}
    return themes, franchises


if __name__ == "__main__":
    import argparse

    from kg_loader import read_movies
    from llm_client import LLMClient

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--themes", action="store_true")
    parser.add_argument("--franchises", action="store_true")
    parser.add_argument("--csv", default="corpus/movies_base.csv")
    parser.add_argument("--per-call", type=int, default=10)
    parser.add_argument("--provider", choices=["gemini", "openrouter"], default="openrouter")
    args = parser.parse_args()
    if not (args.themes or args.franchises):
        raise SystemExit("choose --themes and/or --franchises")

    movies = read_movies(args.csv)
    llm = LLMClient(provider=args.provider)
    settings = dict(provider=llm.provider, model=llm.model)
    print(f"{len(movies)} movies, model {llm.model}")

    if args.themes:
        fp = themes_fingerprint(movies)
        resume, finished = None, False
        if THEMES_PATH.exists():
            earlier = json.loads(THEMES_PATH.read_text(encoding="utf-8"))
            if earlier.get("fingerprint") != fp:
                raise SystemExit("themes.json was made from other movies: delete it to start again")
            finished = bool(earlier.get("complete"))
            if not finished:
                resume = {k: earlier[k] for k in ("themes", "done", "calls", "missing")}
                print(f"resuming themes: {len(resume['done'])} of {len(movies)} done")
        if finished:
            print("themes.json is already complete; delete it to tag again")
        else:
            try:
                res = tag_themes(llm, movies, per_call=args.per_call, resume=resume,
                                 on_call=lambda r: _save(THEMES_PATH, {
                                     "fingerprint": fp, "complete": False, **settings, **r}))
            except Exception as exc:
                raise SystemExit(f"stopped: {exc}\nProgress is saved. Run the same command again.")
            _save(THEMES_PATH, {"fingerprint": fp, "complete": True, **settings, **res})
            print(f"themes saved: {THEMES_PATH} ({res['missing']} movies missing from replies)")

    if args.franchises:
        if FRANCHISES_PATH.exists():
            print("franchises.json exists; delete it to ask again")
        else:
            groups = find_franchises(llm, [m["title"] for m in movies])
            _save(FRANCHISES_PATH, {"fingerprint": franchises_fingerprint(movies),
                                    "complete": True, **settings, "groups": groups})
            print(f"franchises saved: {FRANCHISES_PATH}")
            for name, titles in groups.items():
                print(f"  {name}: {', '.join(titles)}")
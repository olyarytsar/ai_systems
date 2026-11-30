"""Lab 3 - agent over the movie graph (Lab 1 Chroma + Lab 2 Neo4j).

Who does what
    the MODEL decides   which tool to call, with which arguments, and when to stop;
                        it may PROPOSE a fact about the user (tool `remember`)
    the CODE fixes      the instruction, the limits on calls, the read-only Cypher,
                        recall of memory (nearest facts go into the system prompt),
                        and writing to the memory store
    the USER decides    whether a proposed fact is stored (confirm), and may delete it (forget)
"""

import os
import time
from datetime import date
from typing import Callable, Literal, Optional

from langchain.agents import create_agent
from langchain.agents.middleware import (ModelCallLimitMiddleware, SummarizationMiddleware,
                                         ToolCallLimitMiddleware, ToolErrorMiddleware,
                                         dynamic_prompt)
from langchain.tools import tool
from langchain_core.messages.utils import count_tokens_approximately

from agent_kit import COUNTER, answer, openrouter_model, show
from graph_db import run_read
from llm_client import LLMClient
from memory import MemoryStore
from retrievers import by_name, hybrid

DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"

INSTRUCTION = """You are an assistant for a database of 150 movies (Disney, Pixar, Marvel, \
Harry Potter, Spider-Man and others). Answer only from tool results and from what you know \
about the user. Never use your own knowledge about movies. Answer in the language of the question.

Choose the tool by the kind of question:
- list_movies: counts, lists, the highest/lowest rating, the newest/oldest movie, the movies of \
a franchise, a genre or a character.
- character_facts: relations of a named character or organization (enemies, allies, groups).
- search_movies: what happens in a movie, plots, themes, anything else about the content.
Search at most twice for one question. If the tools do not contain the answer, reply exactly: \
not stated.

Cite every claim: [chunk id] for chunk ids such as [12#0] from search_movies and character_facts, \
[movie id] for movies from list_movies. Two sentences maximum, unless a list is asked for.

Memory: when the user tells you something about themselves that will matter in a later \
conversation (favourite genres or franchises, movies already watched, how they want answers), call \
remember once for each such fact, written as one short sentence about the user. Never store the \
question itself, facts about movies, or private data (name, address, contacts). A remembered fact \
is only a proposal: the user confirms it, so never say that it is saved: say that you suggest remembering it. If a new fact contradicts a fact listed under WHAT YOU \
KNOW ABOUT THE USER, pass that fact's id as `replaces`. Use the known facts when they help \
(for example for recommendations): recommend only movies that a tool returned, and skip movies the user has already watched."""

LIMITS = {"search_movies": 2, "character_facts": 2, "list_movies": 3, "remember": 3}

_COLUMN = {"rating": "m.rating", "date": "m.release_date", "title": "m.title"}
_FILTERS = """
MATCH (m:Movie)
WHERE ($franchise IS NULL OR EXISTS {
        MATCH (m)-[:PART_OF]->(f:Franchise) WHERE toLower(f.name) CONTAINS toLower($franchise) })
  AND ($genre IS NULL OR EXISTS {
        MATCH (m)-[:HAS_GENRE]->(g:Genre) WHERE toLower(g.name) = toLower($genre) })
  AND ($character IS NULL OR EXISTS {
        MATCH (c:Character)-[:APPEARS_IN]->(m) WHERE toLower(c.name) CONTAINS toLower($character) })
  AND ($title IS NULL OR toLower(m.title) CONTAINS toLower($title))
RETURN m.id AS id, m.title AS title, m.release_date AS date, m.rating AS rating
"""
SHOWN = 15

class UserMemory:
    """Facts about the user. The model proposes, the user confirms, the code writes."""

    def __init__(self, name: str = "movie_agent_memory", *, reset: bool = False):
        self.store = MemoryStore(name=name, reset=reset)
        self.pending: list[dict] = []         
        self._cache: dict = {}

    def recall(self, question: str, k: int = 3) -> list[tuple[str, str]]:
        """The k stored facts nearest in meaning to the question, as (id, fact)."""
        if question not in self._cache:
            n = min(k, self.store.count())
            hits = self.store.search(question, n_results=n) if n else []
            self._cache[question] = [(h["id"], h["chunk"]) for h in hits]
        return self._cache[question]

    def all(self) -> list[dict]:
        return self.store.all()

    def propose(self, fact: str, replaces: str = "") -> str:
        old = {f["id"]: f["fact"] for f in self.store.all()}
        replaces = replaces.strip() if replaces.strip() in old else ""
        self.pending.append({"fact": fact.strip(), "replaces": replaces, "old": old.get(replaces, "")})
        return "Proposed. The fact is stored only after the user confirms it."

    def confirm(self, yes: Optional[bool] = None) -> list[str]:
        """Ask the user about each proposal. `yes=True/False` answers for all of them
        without asking (for a scripted demo). Returns the ids of the stored facts."""
        stored = []
        for p in self.pending:
            note = f"  (replaces: {p['old']})" if p["replaces"] else ""
            print(f"memory proposal: {p['fact']}{note}")
            ok = yes if yes is not None else input("  save it? [y/n] ").strip().lower().startswith("y")
            if not ok:
                print("  not saved")
                continue
            when = str(date.today())
            if p["replaces"]:
                self.store.replace(p["replaces"], p["fact"], source="user confirmed", when=when)
                stored.append(p["replaces"])
            else:
                stored += self.store.add([p["fact"]], source="user confirmed", when=when)
            print("  saved")
        self.pending.clear()
        self._cache.clear()
        return stored

    def forget(self, fact_id: str) -> None:
        self.store.delete(fact_id)
        self._cache.clear()

    def print_all(self) -> None:
        for f in self.store.all():
            print(f"{f['id']}  {f['when']}  {f['fact']}")


def make_tools(driver, emb, memory: Optional[UserMemory] = None) -> dict:
    """The tools, by name. Every one of them only reads, except `remember`, which only proposes."""

    @tool
    def search_movies(query: str) -> str:
        """Search the movie summaries for passages (with chunk ids) and graph facts about
        what they mention. Use it for plots, events and themes of movies."""
        return "\n".join(hybrid(driver, emb, query)) or "Nothing found."

    @tool
    def character_facts(name: str) -> str:
        """Graph facts (enemies, allies, membership of a group, movies) about a character or
        organization, given its exact English name such as 'Harry Potter' or 'Tony Stark'.
        Returns nothing if the graph has no such name."""
        facts = by_name(driver, name)
        return "\n".join(facts) if facts else (
            f"No facts: the graph has no character or organization named {name!r}.")

    @tool
    def list_movies(franchise: Optional[str] = None, genre: Optional[str] = None,
                    character: Optional[str] = None, title_contains: Optional[str] = None,
                    sort_by: Literal["rating", "date", "title"] = "rating",
                    descending: bool = True) -> str:
        """Exact list of movies from the database with release date and rating, with the
        total count. Filters (all optional, combined with AND): franchise name such as
        'Harry Potter'; genre such as 'Animation'; a character who appears in the movie; a
        part of the title. Use it for counts, the highest or lowest rating, the newest or
        oldest movie (sort_by='date'), and lists. The first row is the best by sort_by."""
        order = f"ORDER BY ({_COLUMN[sort_by]} IS NULL), {_COLUMN[sort_by]} {'DESC' if descending else 'ASC'}"
        rows = run_read(driver, _FILTERS + order, franchise=franchise, genre=genre,
                        character=character, title=title_contains)
        if not rows:
            return "No movies match. Try fewer filters or title_contains."
        lines = [f"[movie {r['id']}] {r['title']} | released {r['date']} | rating {r['rating']}"
                 for r in rows[:SHOWN]]
        return (f"{len(rows)} movies match, sorted by {sort_by} "
                f"{'descending' if descending else 'ascending'} "
                f"(showing {len(lines)}):\n" + "\n".join(lines))

    tools = {t.name: t for t in (search_movies, character_facts, list_movies)}

    if memory is not None:
        @tool
        def remember(fact: str, replaces: str = "") -> str:
            """Propose to remember one lasting fact about the user, written as one short
            sentence about the user. The user must confirm it before it is stored. If it
            replaces an older fact listed under WHAT YOU KNOW ABOUT THE USER, put that
            fact's id in `replaces`."""
            return memory.propose(fact, replaces)

        tools["remember"] = remember
    return tools


def system_prompt(question: str, instruction: str = INSTRUCTION, *,
                  memory: Optional[UserMemory] = None,
                  retrieve: Optional[Callable[[str], list[str]]] = None) -> str:
    """What the code puts in the system prompt for one question: the instruction, then
    the facts about the user nearest to the question, then (retrieval="fixed" only) sources."""
    parts = [instruction]
    if memory is not None:
        facts = memory.recall(question)
        parts.append("WHAT YOU KNOW ABOUT THE USER (id, fact)\n"
                     + ("\n".join(f"- [{i}] {f}" for i, f in facts) or "(nothing stored)"))
    if retrieve is not None:
        sources = retrieve(question)
        parts.append("SOURCES\n" + ("\n".join(f"[{i}] {s}" for i, s in enumerate(sources, 1))
                                    or "(none found)"))
    return "\n\n".join(parts)


def context(instruction: str, *, memory=None, retrieve=None):
    """Middleware: builds the system prompt before every model call, for the latest question."""

    @dynamic_prompt
    def assemble(request) -> str:
        question = next((m.text for m in reversed(request.messages) if m.type == "human"), "")
        return system_prompt(question, instruction, memory=memory, retrieve=retrieve)

    return assemble


def show_context(question: str, *, memory=None, retrieve=None, width: int = 160) -> None:
    """Print the system prompt for this question. No model call."""
    for line in system_prompt(question, memory=memory, retrieve=retrieve).splitlines():
        print(line if len(line) <= width else f"{line[:width]} ... ({len(line):,} characters)")


def as_result(error, request):
    """For ToolErrorMiddleware: the error goes back to the model as the tool's result."""
    return f"Error: {type(error).__name__}: {error}"


def chat_model(provider: str = "openrouter", model: Optional[str] = None):
    """One LangChain interface, two providers.
    "openrouter": the free models (50 requests a day for all of them together).
    "gemini":     Google's Gemini API with your GEMINI_API_KEY (the free tier allows about
                  20 requests a day per model). Needs: pip install langchain-google-genai"""
    if provider == "openrouter":
        return openrouter_model(model or DEFAULT_MODEL)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model or LLMClient(provider="gemini").model,
                                      api_key=os.environ["GEMINI_API_KEY"],
                                      timeout=120, max_retries=6, callbacks=[COUNTER])
    raise ValueError(f"unknown provider {provider!r}: use 'openrouter' or 'gemini'")


def build_agent(driver, emb, memory: Optional[UserMemory] = None, *, provider: str = "openrouter",
                model: Optional[str] = None, retrieval: Literal["tool", "fixed"] = "tool", summarise_after: Optional[int] = None,
                max_model_calls: int = 6, instruction: str = INSTRUCTION):
    """provider:         "openrouter" or "gemini"; model: a model name, or None for the default.
    retrieval="tool":  the model decides whether to search (search_movies is a tool).
    retrieval="fixed": the code searches before every answer; sources go in the system prompt.
    summarise_after:   once the history has this many messages, older ones become a summary.
    max_model_calls:   the run is stopped after this many model calls."""
    llm = chat_model(provider, model)
    tools = make_tools(driver, emb, memory)
    retrieve = None
    if retrieval == "fixed":
        del tools["search_movies"]
        retrieve = lambda q: hybrid(driver, emb, q)          

    middleware = [context(instruction, memory=memory, retrieve=retrieve)]
    if summarise_after:
        middleware.append(SummarizationMiddleware(llm, trigger=("messages", summarise_after),
                                                  keep=("messages", 2)))
    middleware.append(ToolErrorMiddleware(on_error=as_result))
    middleware += [ToolCallLimitMiddleware(tool_name=name, run_limit=n)
                   for name, n in LIMITS.items() if name in tools]
    middleware.append(ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end"))
    return create_agent(llm, tools=list(tools.values()), middleware=middleware)


def ask(agent, question: str, history: Optional[list] = None, *, memory: Optional[UserMemory] = None,
        confirm: Optional[bool] = None, quiet: bool = False) -> list:
    """One turn. Prints the steps (tool, arguments, result), the answer, the model calls and
    the length of the history. If the model proposed facts about the user, asks the user
    to confirm them (confirm=True/False answers for all without asking)."""
    sent = list(history or []) + [{"role": "user", "content": question}]
    before, started = COUNTER.calls, time.perf_counter()
    messages = agent.invoke({"messages": sent})["messages"]
    seconds = time.perf_counter() - started
    if not quiet:
        start = max(i for i, m in enumerate(messages) if m.type == "human" and m.text == question)
        earlier = {m["content"] if isinstance(m, dict) else m.text for m in sent}
        for m in messages[:start]:               # a summary made in this turn
            if m.text not in earlier and m.additional_kwargs.get("lc_source") == "summarization":
                print(f"summary   {' '.join(m.text.split())[:600]}")
        *steps, last = messages[start:]
        show(steps)
        answer(last)
        calls = COUNTER.calls - before
        print(f"{calls} model call{'' if calls == 1 else 's'} in this turn ({seconds:.0f} s), "
              f"{COUNTER.calls} since the kernel started")
        print(f"history: {len(messages)} messages, about {count_tokens_approximately(messages):,} tokens")
    if memory is not None and memory.pending:
        memory.confirm(confirm)
    return messages


def talk(agent, memory: Optional[UserMemory] = None) -> None:
    """A conversation in the notebook: type a question, empty line to stop."""
    history = None
    while (q := input("question> ").strip()):
        history = ask(agent, q, history, memory=memory)
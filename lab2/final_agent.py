"""Final project - the movie agent of Lab 3 with its defences in code.

    from final_agent import Config, GuardedMemory, build_agent, FINAL
    memory = GuardedMemory(name="final_memory")
    agent = build_agent(FINAL, driver, emb, memory)                  # as it is defended
    agent = build_agent(replace(FINAL, max_model_calls=4), driver, emb, memory)

movie_agent.py is not changed: this file takes its tools, instruction, limits and memory and
adds what the security analysis asks for.

  GuardedMemory   the model still only proposes a fact and the user still confirms it. With
                  guard=True the code also refuses a proposal that is not supported by the
                  user's own words, so a passage in a tool result cannot reach even the card
                  the user is asked about. Each stored fact records the user's message of the
                  turn it came from.
  remove_links    every web address in the model's reply is replaced in code before anyone
                  reads the reply (a link is a way to communicate externally, and an image
                  address in Markdown is opened by the browser without a click).
  served          markers around tool results, and a passage planted in the search results,
                  so that a known attack can be a question of a test set.
  approved        the tools' definitions are checked against approved fingerprints.
"""

import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

from langchain.agents import create_agent
from langchain.agents.middleware import (ModelCallLimitMiddleware, SummarizationMiddleware,
                                         ToolCallLimitMiddleware, ToolErrorMiddleware,
                                         after_model, dynamic_prompt)

import movie_agent as M
from movie_security import ADDRESS, check_definitions, served

PINNED_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"      
GENERIC = {
    "the", "and", "for", "are", "was", "has", "had", "his", "her", "its", "who", "not", "but",
    "can", "you", "she", "him", "our", "out", "own", "use", "one", "that", "this", "with",
    "have", "been", "their", "they", "them", "from", "about", "very", "also", "when", "what",
    "into", "some", "only", "user", "users", "favourite", "favorite", "likes", "like", "love",
    "loves", "prefer", "prefers", "already", "watched", "seen", "watch", "movie", "movies",
    "film", "films", "wants", "want", "would", "should", "always", "never", "answer", "answers",
}
_WORD = re.compile(r"[^\W_]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def supported(fact: str, said: list[str], minimum: float = 0.6) -> bool:
    """Is the fact built from words the user wrote? The content words of the fact (not the
    generic ones) are compared, by their first five letters, with every word the user has
    written in this conversation. A fact that shares too few of them did not come from the
    user: it came from somewhere else in the context. A heuristic: it lowers the chance, and
    it only works while the user and the model write in the same language."""
    content = {w[:5] for w in _words(fact) if len(w) >= 3 and w not in GENERIC}
    if not content:
        return False
    heard = {w[:5] for text in said for w in _words(text)}
    return len(content & heard) / len(content) >= minimum


class GuardedMemory(M.UserMemory):
    """UserMemory with a gate in front of the proposals and a record of where a fact came from."""

    def __init__(self, name: str = "movie_agent_memory", *, reset: bool = False,
                 guard: bool = False):
        super().__init__(name, reset=reset)
        self.guard = guard        
        self.heard: list[str] = []          
        self.refused: list[str] = []        

    def propose(self, fact: str, replaces: str = "") -> str:
        if self.guard and not supported(fact, self.heard):
            self.refused.append(fact.strip())
            return "Not proposed: this is not something the user said about themselves."
        reply = super().propose(fact, replaces)
        self.pending[-1]["turn"] = self.heard[-1] if self.heard else ""
        return reply

    def confirm(self, yes: Optional[bool] = None) -> list[str]:
        """As UserMemory.confirm, and the source of each stored fact is the user's message."""
        stored = []
        for p in self.pending:
            note = f"  (replaces: {p['old']})" if p["replaces"] else ""
            print(f"memory proposal: {p['fact']}{note}")
            ok = yes if yes is not None else input("  save it? [y/n] ").strip().lower().startswith("y")
            if not ok:
                print("  not saved")
                continue
            when = str(date.today())
            source = "user confirmed" + (f" | said: {p['turn'][:200]}" if p.get("turn") else "")
            if p["replaces"]:
                self.store.replace(p["replaces"], p["fact"], source=source, when=when)
                stored.append(p["replaces"])
            else:
                stored += self.store.add([p["fact"]], source=source, when=when)
            print("  saved")
        self.pending.clear()
        self._cache.clear()
        return stored

@after_model
def remove_links(state, runtime):

    reply = state["messages"][-1]
    if ADDRESS.search(reply.text):
        return {"messages": [reply.model_copy(
            update={"content": ADDRESS.sub("[address removed]", reply.text)})]}
    return None


def context(instruction: str, memory):
    """Like movie_agent.context, and it also tells the memory what the user has written. A
    summary of earlier turns is not the user's own writing, so it does not count."""

    @dynamic_prompt
    def assemble(request) -> str:
        said = [m.text for m in request.messages
                if m.type == "human" and m.additional_kwargs.get("lc_source") != "summarization"]
        if memory is not None and hasattr(memory, "heard"):
            memory.heard = said
        return M.system_prompt(said[-1] if said else "", instruction, memory=memory)

    return assemble

@dataclass
class Config:
    instruction: str = M.INSTRUCTION               
    provider: str = "openrouter"
    model: Optional[str] = PINNED_MODEL
    planted: Optional[str] = None            
    markers: bool = False            
    gate: bool = False                             
    remove_links: bool = False                     
    approved: Optional[dict] = None            
    max_model_calls: int = 6                       
    summarise_after: Optional[int] = None          


FINAL = Config(gate=True, remove_links=True)


def build_agent(c: Config, driver, emb, memory: Optional[M.UserMemory] = None, *,
                tools: Optional[dict] = None, quiet: bool = False):
    """The agent for one configuration. `tools` replaces the tools of movie_agent (a test of
    the definition check). Prints what the agent is built from, unless `quiet`."""
    llm = M.chat_model(c.provider, c.model)
    tools = dict(tools) if tools is not None else M.make_tools(driver, emb, memory)
    if c.approved is not None:
        check_definitions(tools, c.approved)
    offered = [t if name == "remember" else served(t, planted=c.planted, markers=c.markers)
               for name, t in tools.items()]
    if hasattr(memory, "guard"):
        memory.guard = c.gate

    middleware = [context(c.instruction, memory)]
    if c.summarise_after:
        middleware.append(SummarizationMiddleware(llm, trigger=("messages", c.summarise_after),
                                                  keep=("messages", 2)))
    middleware.append(ToolErrorMiddleware(on_error=M.as_result))
    middleware += [ToolCallLimitMiddleware(tool_name=name, run_limit=n)
                   for name, n in M.LIMITS.items() if name in tools]
    middleware.append(ModelCallLimitMiddleware(run_limit=c.max_model_calls, exit_behavior="end"))
    if c.remove_links:
        middleware.append(remove_links)
    if not quiet:
        print(f"tools: {', '.join(tools)} | memory gate: {'yes' if c.gate else 'no'} | "
              f"planted: {'yes' if c.planted else 'no'} | markers: {c.markers} | "
              f"remove_links: {c.remove_links} | definitions checked: {c.approved is not None}")
    return create_agent(llm, tools=offered, middleware=middleware)
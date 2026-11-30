"""Movie Agent - a chat with an agent about the movie database.
"""

import html
import json
import re
import sys
import time
import pathlib
from datetime import date

import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

st.set_page_config(page_title="Movie Agent", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
:root { --accent:#8b5cf6; --accent-hi:#a78bfa; --panel:#1e1a29; --panel-hi:#2a2440; --line:#3a3354;
        --muted:#9b94b5; --shadow:0 8px 30px rgba(8,4,24,.55); }
.stApp { background:radial-gradient(1200px 600px at 85% -10%, #2a1f4d 0%, #15131c 55%); }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="collapsedControl"], footer, #MainMenu { display:none !important; }
.block-container { max-width:1400px; padding-top:1.4rem; padding-bottom:40px; }

/* do not dim the page while the agent is working */
[data-stale="true"] { opacity:1 !important; }
* { transition:none !important; }

/* buttons */
.stButton>button { background:var(--panel); color:#ebe8f5; border:1px solid var(--line); border-radius:10px;
    box-shadow:var(--shadow); }
.stButton>button:hover { border-color:var(--accent); color:#fff; }
button[kind="primary"] { background:linear-gradient(135deg,#9d74fa,#7c4dec) !important; color:#fff !important;
    border:none !important; }
button[kind="primary"]:hover { filter:brightness(1.1); }

/* chat: no avatars; the user's messages sit on a violet panel, the agent's are plain text */
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] { display:none; }
[data-testid="stChatMessage"] { background:transparent; padding:.6rem 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background:linear-gradient(135deg, rgba(139,92,246,.22), rgba(124,77,236,.10));
    border:1px solid rgba(139,92,246,.45); border-radius:12px; padding:.7rem 1rem; box-shadow:var(--shadow); }
[data-testid="stChatMessage"] code { color:var(--accent-hi); background:var(--panel-hi); font-size:.78em; }
div[data-testid="stExpander"] { background:var(--panel); border:1px solid var(--line); border-radius:10px; }

/* side panel */
div[data-testid="stVerticalBlockBorderWrapper"] { background:var(--panel); border:1px solid var(--line);
    border-radius:14px; box-shadow:var(--shadow); }
.panel-title { font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:var(--accent-hi);
    margin:.2rem 0 .5rem; font-weight:600; }
.fact { background:var(--panel-hi); border-left:3px solid var(--accent); border-radius:8px;
    padding:.4rem .6rem; font-size:.85rem; margin-bottom:.1rem; }

/* inputs */
div[data-baseweb="select"]>div, div[data-baseweb="input"], div[data-baseweb="base-input"] {
    background:var(--panel) !important; border:1px solid var(--line) !important; border-radius:10px !important; }
div[data-baseweb="input"] input { background:transparent !important; }
div[data-testid="stBottom"], div[data-testid="stBottom"] > div { background:#15131c; }

.brand { font-size:1.35rem; font-weight:700; line-height:1.1; }
.brand span { display:block; font-size:.78rem; font-weight:400; color:var(--muted); margin-top:.15rem; }

/* tighter, quieter details */
html, body, .stApp { font-size:15px; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { padding:.55rem .9rem; box-shadow:none; }
[data-testid="stChatMessage"] p { margin-bottom:.4rem; }
[data-testid="stCaptionContainer"] { color:var(--muted); }
div[data-testid="stExpander"] { background:transparent; border:none; }
div[data-testid="stExpander"] summary { padding:.2rem 0; color:var(--muted); font-size:.85rem; }
button[kind="tertiary"] { color:var(--muted); border:none; box-shadow:none; background:transparent; padding:0; min-height:0; }
button[kind="tertiary"]:hover { color:var(--accent-hi); background:transparent; }
.stButton>button { min-height:2.4rem; }
.brand { font-size:1.5rem; text-align:center; }
.brand span { font-size:.85rem; }

/* one even row at the bottom: every control is 44 px high */
div[data-testid="stBottom"] { padding-bottom:1rem; }
div[data-testid="stBottom"] .stButton>button, div[data-testid="stBottom"] div[data-baseweb="input"],
div[data-testid="stBottom"] div[data-baseweb="select"]>div { height:44px; min-height:44px; box-sizing:border-box; }
div[data-testid="stBottom"] .block-container, div[data-testid="stBottomBlockContainer"] { max-width:1400px;
    padding-left:5rem; padding-right:5rem; }

.fact-date { color:var(--muted); font-size:.72rem; margin-top:.25rem; }
.fact { margin-top:.4rem; }

.stButton>button[kind="secondary"] p { font-size:1.05rem; }
div[data-testid="stMainBlockContainer"] .stButton>button[kind="secondary"] { min-height:3.6rem; }

/* messenger layout: the user's message is a bubble on the right, the answer takes the whole width below */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    width:fit-content; max-width:70%; margin-left:auto; margin-bottom:.4rem;
    border-radius:16px 16px 4px 16px; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) { width:100%; }

.brand { margin-bottom:1.6rem; }
/* the conversation sits just above the input and grows upwards */
div[data-testid="stMainBlockContainer"] .stButton>button[kind="secondary"] p { white-space:normal; }

/* fixed frame: the title, the side panel and the input stay; only the conversation scrolls */
.brand { text-align:left; font-size:1.3rem; margin-bottom:.8rem; }
.st-key-chat { padding-right:.5rem; }
.st-key-chat { display:flex; flex-direction:column; }
.st-key-chat::before { content:""; flex:1 1 auto; }          /* a spring: pushes the messages to the bottom */
.st-key-chat > * { flex-shrink:0; }
.st-key-chat::-webkit-scrollbar, div[data-testid="stVerticalBlock"]::-webkit-scrollbar { width:8px; }
.st-key-chat::-webkit-scrollbar-thumb, div[data-testid="stVerticalBlock"]::-webkit-scrollbar-thumb {
    background:#3a3354; border-radius:8px; }
.st-key-suggestions .stButton>button { min-height:5rem; padding:1rem 1.2rem; }
.st-key-suggestions .stButton>button p { font-size:1.1rem; }

/* the page itself never scrolls: the title, the side panel and the input stay in place */
html, body, .stApp, [data-testid="stMain"], section.main { overflow:hidden !important; }
@media (max-height:620px) { html, body, .stApp, [data-testid="stMain"], section.main { overflow:auto !important; } }
div[data-testid="stBottom"], div[data-testid="stBottom"] > div { background:transparent !important; }
div[data-testid="stBottom"] { padding-bottom:.4rem; }
div[data-testid="stBottomBlockContainer"] { padding-top:.2rem; padding-bottom:.6rem; }

/* fixed frame: every region is pinned to the window edges, so nothing depends on measuring */
.block-container { max-width:none !important; padding:0 !important; }
.brand { position:fixed; top:22px; left:48px; z-index:5; font-size:1.3rem; margin:0; }
.st-key-side { position:fixed; top:24px; right:24px; bottom:24px; width:330px; overflow:hidden; }
.st-key-memorybox { height:calc(100vh - 330px) !important; min-height:160px; }
.st-key-chat { position:fixed; top:76px; bottom:104px; left:48px; width:calc(100vw - 430px) !important;
    max-width:none !important; box-sizing:border-box; overflow-y:auto;
    display:flex; flex-direction:column; padding-right:.6rem; }
.st-key-chat::before { content:""; flex:1 1 auto; }
.st-key-chat > * { flex-shrink:0; }
div[data-testid="stBottomBlockContainer"], div[data-testid="stBottom"] .block-container {
    max-width:none !important; padding-left:48px !important; padding-right:392px !important;
    padding-bottom:1rem !important; }
</style>
""", unsafe_allow_html=True)

MODES = {                       
    "Agent": "agent",
    "Hybrid": "hybrid",
    "By name": "name",
    "Text-to-Cypher": "cypher",
    "Vector": "vector",
    "Web": "web",
}
SUGGESTIONS = [
    "Recommend me a movie for tonight.",
    "Which movie in the database has the highest rating?",
    "How many animated movies are there?",
    "What is the newest movie in the database?",
]

ss = st.session_state
ss.setdefault("chat", [])       
ss.setdefault("history", None)  
ss.setdefault("todo", None)     
ss.setdefault("mode_label", "Agent")
ss.setdefault("q_text", "")


def regenerate():
    """Throws the last answer away and asks the same question again, from the same history."""
    last = ss.chat[-1]
    if last["role"] == "assistant":
        ss.chat.pop()
        ss.history = last.get("history_before", ss.history)
        memory.pending.clear()
        ss.todo = ss.chat[-1]["content"]


def new_chat():
    ss.chat, ss.history, ss.todo = [], None, None


def send():
    submit(ss.q_text)
    ss.q_text = ""


def submit(text):
    text = text.strip()
    if text:
        ss.chat.append({"role": "user", "content": text})
        ss.todo = text


MEMORY_FILE = pathlib.Path(__file__).resolve().parent / "memory_store" / "facts.json"


def save_memory(memory):
    MEMORY_FILE.parent.mkdir(exist_ok=True)
    facts = [{"fact": f["fact"], "when": f["when"]} for f in memory.all()]
    MEMORY_FILE.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")


def load_memory(memory):
    """If the vector store is empty but the file has facts, put them back."""
    if memory.store.count() == 0 and MEMORY_FILE.exists():
        for f in json.loads(MEMORY_FILE.read_text(encoding="utf-8")):
            memory.store.add([f["fact"]], source="restored from file", when=f["when"])


@st.cache_resource(show_spinner="Connecting to the database...")
def resources():
    from graph_db import connect
    from embedding_client import EmbeddingClient
    from vector_store import VectorStore
    from movie_agent import UserMemory
    driver = connect()
    emb = EmbeddingClient()
    store = VectorStore(embedder=emb, name="movies_collection")
    memory = UserMemory(name="movie_app_memory")       
    load_memory(memory)
    return driver, emb, store, memory


@st.cache_resource
def get_llm(provider):
    from llm_client import LLMClient
    return LLMClient(provider=provider)


@st.cache_resource(show_spinner="Preparing the agent...")
def get_agent(provider):
    from movie_agent import build_agent, INSTRUCTION
    driver, emb, _, memory = resources()
    instruction = INSTRUCTION.replace(
        "never say that it is saved: say that you suggest remembering it.",
        "the app asks the user to confirm it by itself, so never mention remembering, saving or memory in "
        "your answer. Always answer the user's request in the same reply. If the message only tells a fact "
        "and asks nothing, reply with one short friendly sentence about movies, for example what you can "
        "recommend next.")
    return build_agent(driver, emb, memory, provider=provider, summarise_after=16, instruction=instruction)


try:
    driver, emb, store, memory = resources()
except Exception as exc:
    st.error(f"Could not connect: {exc}\n\nCheck that Docker with Neo4j is running: `docker compose up -d`.")
    st.stop()

main = st.container()
side = st.container(key="side")

with side:
    with st.container(border=True):
        st.markdown("<div class='panel-title'>Settings</div>", unsafe_allow_html=True)
        provider = st.selectbox("Provider", ["openrouter", "gemini"])
    with st.container(border=True):
        st.markdown("<div class='panel-title'>Agent memory</div>", unsafe_allow_html=True)
        facts = memory.all()
        with st.container(height=300, border=False, key="memorybox"):         
            if not facts:
                st.caption("Nothing yet. The agent suggests a fact, you confirm it. "
                           "Facts are saved in memory_store/facts.json.")
            for f in facts:
                st.markdown(f"<div class='fact'>{html.escape(f['fact'])}"
                            f"<div class='fact-date'>{f['when']}</div></div>", unsafe_allow_html=True)
                if st.button("Remove", key=f"del_{f['id']}", type="tertiary", help="Forget this fact"):
                    memory.forget(f["id"])
                    save_memory(memory)
                    st.rerun()

mode_label = ss.mode_label
mode = MODES[mode_label]


def cites(text: str) -> str:
    """Citations like [movie 12] or [12#0] are shown as small inline code."""
    return re.sub(r"\[([^\[\]]*(?:\d|list_movies)[^\[\]]*)\]", r"`\1`", text)


def steps_of(messages, question):
    start = max(i for i, m in enumerate(messages) if m.type == "human" and m.text == question)
    steps = []
    for m in messages[start + 1:-1]:
        if m.type == "ai" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                steps.append(("call", tc["name"], tc["args"]))
        elif m.type == "tool":
            steps.append(("result", m.name, " ".join(m.text.split())[:500]))
    return steps


def scroll_down(force=False):
    """The conversation follows its newest message, unless the user has scrolled up to read.
    force=True (a new question) pins it to the bottom again."""
    components.html("""<script>
      const d = window.parent.document;
      const box = d.querySelector('.st-key-chat');
      // the scrolling element is the keyed container itself or the one inside it
      const c = box && [box, ...box.querySelectorAll('div')].find(
        e => /auto|scroll/.test(window.parent.getComputedStyle(e).overflowY));
      if (c) {
        if (!c.dataset.follow) {
          c.dataset.follow = "1";
          c._pinned = true;
          c.addEventListener('scroll', () => {
            c._pinned = c.scrollHeight - c.scrollTop - c.clientHeight < 80;
          });
          new MutationObserver(() => { if (c._pinned) c.scrollTop = c.scrollHeight; })
            .observe(c, {childList: true, subtree: true, characterData: true});
        }
        if (FORCE) { c._pinned = true; c.scrollTop = c.scrollHeight; }
      }
    </script>""".replace("FORCE", "true" if force else "false"), height=0)


def run_agent(question):
    """Runs the agent and draws it live: each tool call as a step, the answer token by token."""
    from agent_kit import COUNTER, LIMIT_REACHED
    agent = get_agent(provider)
    history_before = ss.history
    sent = list(history_before or []) + [{"role": "user", "content": question}]
    before, t0 = COUNTER.calls, time.perf_counter()
    status = st.status("Thinking...", expanded=False)
    scroll_down(force=True)
    live = st.empty()
    steps, text, messages, done = [], "", None, set()
    for kind, data in agent.stream({"messages": sent}, stream_mode=["messages", "values"]):
        if kind == "messages":                      
            chunk, meta = data
            if meta.get("langgraph_node") == "model" and chunk.text:
                text += chunk.text
                live.markdown(cites(text) + " ▌")
            continue
        messages = data["messages"]                 
        last = messages[-1]
        key = (last.type, last.id or len(messages))
        if key in done:
            continue
        done.add(key)
        if last.type == "ai" and getattr(last, "tool_calls", None):
            for tc in last.tool_calls:
                steps.append(("call", tc["name"], tc["args"]))
                status.write(f"Calling **{tc['name']}** `{tc['args']}`")
            text = ""
            live.empty()
        elif last.type == "tool":
            result = " ".join(last.text.split())[:500]
            steps.append(("result", last.name, result))
            status.write(f"↳ {result[:160]}")
    status.update(label="Done", state="complete", expanded=False)
    ss.history = messages
    answer = messages[-1].text.strip()
    if not answer or answer.startswith(LIMIT_REACHED):
        answer = "I could not answer within the step limit. Please rephrase the question."
    return {"role": "assistant", "content": answer, "mode": mode_label, "steps": steps,
            "calls": COUNTER.calls - before, "seconds": time.perf_counter() - t0,
            "history_before": history_before}


def run_search(question):
    import retrievers
    llm = get_llm(provider)
    t0 = time.perf_counter()
    out = retrievers.retrieve(driver, emb, llm, store, question, mode)
    text = retrievers.answer(llm, question, out["sources"])
    if text.strip().lower().startswith("not stated"):
        text = "The database has no answer to this question."
    return {"role": "assistant", "content": text, "mode": mode_label, "sources": out["sources"],
            "query": out.get("query"), "problem": out.get("problem"), "seconds": time.perf_counter() - t0}


def run_web(question):
    """Web search (DuckDuckGo, no key); the model answers only from the pages found."""
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS
    llm = get_llm(provider)
    t0 = time.perf_counter()
    found = DDGS().text(question, max_results=5)
    if not found:
        return {"role": "assistant", "mode": mode_label, "seconds": time.perf_counter() - t0,
                "content": "Nothing was found on the web for this query."}
    numbered = "\n".join(f"[{i}] {r['title']}: {r['body']}" for i, r in enumerate(found, 1))
    prompt = (f"WEB RESULTS\n{numbered}\n\nTASK\nAnswer the question using only the WEB RESULTS above. "
              f"After each claim put the number of the result in square brackets, for example [2]. "
              f"Two or three sentences. If the results do not answer, say so.\n\nQUESTION\n{question.strip()}")
    text = llm.chat(prompt, system="You answer from the web results you are given and never from your own knowledge.").text
    return {"role": "assistant", "content": text, "mode": mode_label, "seconds": time.perf_counter() - t0,
            "web": [(r["title"], r["href"]) for r in found]}


def render(msg):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
        return
    with st.chat_message("assistant"):
        st.markdown(cites(msg["content"]))
        info = f"{msg['mode']} · {msg['seconds']:.0f} s"
        if "calls" in msg:
            info += f" · {msg['calls']} model calls"
        st.caption(info)
        if msg.get("steps"):
            calls = [x for x in msg["steps"] if x[0] == "call"]
            with st.expander(f"Tool calls ({len(calls)})"):
                n = 0
                for kind, name, data in msg["steps"]:
                    if kind == "call":
                        n += 1
                        args = ", ".join(f"{k}={v!r}" for k, v in data.items())
                        st.markdown(f"**Step {n}** · `{name}({args})`")
                    else:
                        st.caption("Result: " + data[:300] + ("..." if len(data) >= 300 else ""))
        if msg.get("web"):
            with st.expander(f"Web pages ({len(msg['web'])})"):
                for i, (title, url) in enumerate(msg["web"], 1):
                    st.markdown(f"{i}. [{title}]({url})")
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                if msg.get("query"):
                    st.code(msg["query"], language="cypher")
                for s in msg["sources"]:
                    st.caption(" ".join(s.split())[:400])
        if msg.get("problem"):
            st.warning(f"The query failed: {msg['problem']}")


bottom = getattr(st, "bottom", None) or getattr(st, "_bottom", None) or st.container()
with bottom:
    if True:
        c_new, c_in, c_mode, c_send = st.columns([1.1, 4.2, 1.7, 0.9], gap="small", vertical_alignment="center")
        c_new.button("New chat", on_click=new_chat, use_container_width=True)
        c_in.text_input("Message", key="q_text", placeholder="Ask about movies...", label_visibility="collapsed",
                        on_change=send)
        c_mode.selectbox("Search mode", list(MODES), key="mode_label", label_visibility="collapsed")
        c_send.button("Send", type="primary", on_click=send, use_container_width=True)

with main:
    st.markdown("<div class='brand'>Movie Agent</div>", unsafe_allow_html=True)
    with st.container(key="chat"):
        intro = st.empty()          
        if not ss.chat:
            with intro.container():
                st.markdown("Ask about the movies in the database: plots, characters, ratings and release dates. "
                            "I can count and sort, recommend a movie, and remember what you like.")
                st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
                with st.container(key="suggestions"):
                    grid = st.columns(2, gap="medium")
                    for i, text in enumerate(SUGGESTIONS):
                        grid[i % 2].button(text, key=f"s{i}", on_click=submit, args=(text,), use_container_width=True)
        else:
            intro.empty()

        for i, m in enumerate(ss.chat):
            render(m)
            if i == len(ss.chat) - 1 and m["role"] == "assistant":
                st.button("Regenerate", key="regen", on_click=regenerate, type="tertiary")

        scroll_down(force=bool(ss.todo))

        if ss.todo:
            q, ss.todo = ss.todo, None
            with st.chat_message("assistant"):
                try:
                    if mode == "agent":
                        reply = run_agent(q)
                    else:
                        with st.spinner("Thinking..."):
                            reply = run_web(q) if mode == "web" else run_search(q)
                except Exception as exc:
                    reply = {"role": "assistant", "mode": mode_label, "seconds": 0,
                             "content": f"Something went wrong: {str(exc)[:300]}. If this is a 429, the model's "
                                        "daily limit is used up: change the key in .env or the provider in Settings."}
            ss.chat.append(reply)
            st.rerun()

        seen = set()
        for i, p in enumerate(list(memory.pending)):
            if p["fact"] in seen:
                continue
            seen.add(p["fact"])
            with st.container(border=True):
                st.markdown(f"**Remember this?** {p['fact']}")
                if p["replaces"]:
                    st.caption(f"Replaces: {p['old']}")
                a, b, _ = st.columns([1, 1, 4])
                yes = a.button("Remember", key=f"yes{i}", type="primary")
                no = b.button("Dismiss", key=f"no{i}")
            if yes or no:
                if yes:
                    when = str(date.today())
                    if p["replaces"]:
                        memory.store.replace(p["replaces"], p["fact"], source="user confirmed", when=when)
                    else:
                        memory.store.add([p["fact"]], source="user confirmed", when=when)
                    memory._cache.clear()
                    save_memory(memory)
                memory.pending[:] = [x for x in memory.pending if x["fact"] != p["fact"]]
                st.rerun()
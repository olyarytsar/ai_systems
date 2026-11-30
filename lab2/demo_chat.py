import sys
from graph_db import connect
from embedding_client import EmbeddingClient
from agent_kit import show
from movie_agent import UserMemory, build_agent, ask, show_context

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROVIDER = "openrouter"     
MODEL = None                 

driver = connect()
emb = EmbeddingClient()
memory = UserMemory(name="pair_demo_memory", reset=True)
agent = build_agent(driver, emb, memory, provider=PROVIDER, model=MODEL)

history = None
last_q = "What do I like?"
while (q := input("question> ").strip()):
    if q == "/history":
        show(history or [])
    elif q == "/memory":
        memory.print_all()
    elif q == "/ctx":
        show_context(last_q, memory=memory)
    elif q.startswith("/forget"):
        memory.forget(q.split()[-1])
        memory.print_all()
    elif q == "/new":
        history = None
        print("Нова розмова: історія очищена, факти в пам'яті лишились.")
    else:
        last_q = q
        history = ask(agent, q, history, memory=memory)
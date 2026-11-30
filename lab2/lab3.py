from graph_db import connect
from embedding_client import EmbeddingClient
from movie_agent import *

driver = connect()
emb = EmbeddingClient()
memory = UserMemory(reset=True)
agent = build_agent(driver, emb, memory)

# 1. Розмова: користувач розповідає про себе. Модель пропонує факти, ти відповідаєш y/n
h = ask(agent, "Some background: my favourite genre is Animation, and I have already watched Big Hero 6.", memory=memory)
print("\nSTORED:")
memory.print_all()

# 2. Нова розмова без history: агент знає про користувача лише з пам'яті
print()
h = ask(agent, "Recommend me a movie for tonight.", memory=memory)
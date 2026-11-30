"""
    vector(store, question)              Lab 1: nearest chunks from Chroma (the baseline)
    by_name(driver, question)            graph facts about entities the question names exactly
    hybrid(driver, emb, question)        nearest chunks, then graph facts about what they mention
    text_to_cypher(driver, llm, question)  an LLM writes a Cypher query; it runs read-only
    answer(llm, question, sources)       generation grounded in the sources, with citations

"""

import json
import re

from graph_db import run_read
from kg_model import EXTRACTED_TYPES

SYSTEM = (
    "You answer questions using only the sources you are given. If the sources do not "
    "answer the question, reply exactly: not stated. Never fill a gap from your own "
    "knowledge."
)
FORMAT = (
    "Two sentences maximum. After each claim put the id of the chunk that supports it in "
    "square brackets, for example [12#0]. Chunk ids appear in the sources as `CHUNK <id>` "
    "or in `chunks: [...]`."
)

_REL_TYPES = list(EXTRACTED_TYPES)


def chat(llm, prompt: str, **kw):
    return llm.chat(prompt, **kw)


def answer(llm, question: str, sources: list[str]) -> str:
    if not sources:
        return "not stated"
    numbered = "\n".join(f"[{i}] {s.strip()}" for i, s in enumerate(sources, 1))
    prompt = (f"SOURCES\n{numbered}\n\nTASK\nAnswer the question using only the SOURCES above.\n\n"
              f"FORMAT\n{FORMAT}\n\nQUESTION\n{question.strip()}")
    return chat(llm, prompt, system=SYSTEM).text


def _chunk_sources(driver, ids: list[str], limit: int = 6) -> list[str]:
    if not ids:
        return []
    rows = run_read(driver, """
        MATCH (m:Movie)-[:HAS_CHUNK]->(c:Chunk) WHERE c.id IN $ids
        RETURN c.id AS id, c.text AS text, m.title AS title""", ids=list(ids)[:limit])
    return [f"CHUNK {r['id']} ({r['title']}): {r['text']}" for r in rows]


def _facts(driver, names: list[str], limit: int = 25) -> tuple[list[str], list[str]]:
    facts, chunk_ids = [], []
    rows = run_read(driver, """
        MATCH (e:Entity)-[r]-(o:Entity) WHERE e.name IN $names AND type(r) IN $types
        RETURN DISTINCT startNode(r).name AS a, type(r) AS t, endNode(r).name AS b,
               r.chunks AS chunks LIMIT $limit""", names=names, types=_REL_TYPES, limit=limit)
    for r in rows:
        facts.append(f"FACT ({r['a']})-[:{r['t']}]->({r['b']}) chunks: {r['chunks']}")
        chunk_ids += r["chunks"]
    rows = run_read(driver, """
        MATCH (e:Character)-[:APPEARS_IN]->(m:Movie) WHERE e.name IN $names
        RETURN e.name AS name, collect(DISTINCT m.title) AS movies""", names=names)
    for r in rows:
        facts.append(f"FACT ({r['name']})-[:APPEARS_IN]->(movies: {', '.join(r['movies'])})")

    rows = run_read(driver, """
        MATCH (m:Movie)-[r:ABOUT|PART_OF]->(e:Entity) WHERE e.name IN $names
        RETURN e.name AS name, type(r) AS t, collect(DISTINCT m.title)[..15] AS movies,
               collect(DISTINCT r.chunks)[..3] AS chunks""", names=names)
    for r in rows:
        facts.append(f"FACT (movies: {', '.join(r['movies'])})-[:{r['t']}]->({r['name']})")
        for chunk_list in r["chunks"]:
            chunk_ids += chunk_list or []
    return facts, list(dict.fromkeys(chunk_ids))


def _named_entities(driver, text: str) -> list[str]:
    low = text.lower()
    names = [r["name"] for r in run_read(driver, "MATCH (e:Entity) RETURN e.name AS name")]
    return [n for n in names if re.search(r"(?<!\w)" + re.escape(n.lower()) + r"(?!\w)", low)]


_CHUNK_IDS: dict = {}


def _chunk_id(source, index) -> str:
    """Chroma ids are '0', '1', ...; the graph's chunk ids are '<movie_id>#<j>'. Map one to the other,
    so that Lab 1's answers cite the same ids as the graph's."""
    if not _CHUNK_IDS:
        from kg_loader import read_chunks
        _CHUNK_IDS.update({(c["source"], c["index"]): c["id"] for c in read_chunks()})
    return _CHUNK_IDS.get((source, index), f"{source}#{index}")


def vector(store, question: str, k: int = 3) -> list[str]:
    """Lab 1's retriever: the nearest chunks from the Chroma store, cited by graph chunk id."""
    out = []
    for r in store.search(question, n_results=k):
        m = r["metadata"]
        out.append(f"CHUNK {_chunk_id(m.get('source'), m.get('chunk_index'))} "
                   f"({m.get('source', '?')}): {r['chunk']}")
    return out


def by_name(driver, question: str) -> list[str]:
    names = _named_entities(driver, question)
    if not names:
        return []
    facts, ids = _facts(driver, names)
    return facts + _chunk_sources(driver, ids)


def _vector_neo4j(driver, emb, question: str, k: int) -> list[dict]:
    q = emb.embed(question, task_type="RETRIEVAL_QUERY")
    return run_read(driver, """
        CALL db.index.vector.queryNodes('chunk_embeddings', $k, $vec) YIELD node, score
        MATCH (m:Movie)-[:HAS_CHUNK]->(node)
        RETURN node.id AS id, node.text AS text, m.title AS title, score
        ORDER BY score DESC""", k=k, vec=q)


def hybrid(driver, emb, question: str, k: int = 3) -> list[str]:
    rows = _vector_neo4j(driver, emb, question, k)
    sources = [f"CHUNK {r['id']} ({r['title']}): {r['text']}" for r in rows]
    mentioned = run_read(driver, """
        MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE c.id IN $ids
        RETURN DISTINCT e.name AS name""", ids=[r["id"] for r in rows])
    facts, ids = _facts(driver, [m["name"] for m in mentioned])
    have = {r["id"] for r in rows}
    return sources + facts + _chunk_sources(driver, [i for i in ids if i not in have], limit=4)


SCHEMA = """Neo4j graph schema (read-only).
Nodes: (:Movie {id, title, release_date, rating}), (:Genre {name}), (:Chunk {id, text, source}),
       (:Character {name}), (:Organization {name}), (:Theme {name}), (:Franchise {name})
       [Character, Organization, Theme and Franchise also carry :Entity]
Relationships:
  (:Movie)-[:HAS_GENRE]->(:Genre)
  (:Movie)-[:HAS_CHUNK]->(:Chunk)
  (:Movie)-[:ABOUT]->(:Theme)
  (:Movie)-[:PART_OF]->(:Franchise)
  (:Chunk)-[:MENTIONS]->(:Character|:Organization)
  (:Character)-[:APPEARS_IN]->(:Movie)
  (:Character)-[:ENEMY_OF]->(:Character)
  (:Character)-[:ALLY_OF]->(:Character)
  (:Character)-[:MEMBER_OF]->(:Organization)
Extracted relationships (ENEMY_OF, ALLY_OF, MEMBER_OF, ABOUT) have a list property `chunks`
with the ids of the chunks that state them.
Genre names are capitalised English words such as 'Action' or 'Animation'.
Theme names are lower case: friendship, family, love, revenge, survival, war, justice,
self-discovery, sacrifice, journey, power and corruption, fear.
Movie.release_date is a string 'YYYY-MM-DD'; Movie.rating is a number from 0 to 10."""

CYPHER_SYSTEM = (
    SCHEMA + "\n\nWrite ONE read-only Cypher query that answers the user's question. Rules:\n"
    "- Use only the labels, relationship types and properties listed above.\n"
    "- Match names case-insensitively with toLower(x.name) CONTAINS toLower('...').\n"
    "- When you return an extracted relationship, also return r.chunks AS chunks.\n"
    "- Never write CREATE, MERGE, SET, DELETE, REMOVE, DROP or CALL. Add LIMIT 25.\n"
    "- Reply with the query only, no explanation and no code fences.\n"
    "- After WITH/RETURN with an aggregation (count, collect) or DISTINCT you can only use the "
    "variables and aliases that were returned; ORDER BY an alias, not an earlier variable.\n"
    "- Name a relationship inside the brackets, like (a)-[r:ENEMY_OF]->(b), and read r.chunks from it. "
    "Never write MATCH r = (...): that makes r a path.\n"
    "Example: MATCH (a:Character)-[r:ENEMY_OF]->(b:Character) "
    "WHERE toLower(a.name) CONTAINS toLower('harry potter') "
    "RETURN b.name AS enemy, r.chunks AS chunks LIMIT 25\n"
)


def text_to_cypher(driver, llm, question: str) -> tuple[list[str], str, str | None]:
    """Returns (sources, query, problem). `problem` is set when the query was refused or failed."""
    query = chat(llm, question, system=CYPHER_SYSTEM).text
    query = re.sub(r"^```(?:cypher)?|```$", "", query.strip(), flags=re.MULTILINE).strip().rstrip(";")
    try:
        rows = run_read(driver, query)
    except Exception as exc:
        return [], query, f"{type(exc).__name__}: {str(exc)[:200]}"
    sources, ids = [f"QUERY RESULT {json.dumps(r, ensure_ascii=False, default=str)}" for r in rows[:25]], []
    for r in rows:
        for v in r.values():
            if isinstance(v, list) and v and all(isinstance(x, str) and "#" in x for x in v):
                ids += v
    return sources + _chunk_sources(driver, list(dict.fromkeys(ids)), limit=4), query, None


def retrieve(driver, emb, llm, store, question: str, retriever: str) -> dict:
    """Run one named retriever. Returns {"sources", and for cypher "query", "problem"}."""
    if retriever == "vector":
        return {"sources": vector(store, question)}
    if retriever == "name":
        return {"sources": by_name(driver, question)}
    if retriever == "hybrid":
        return {"sources": hybrid(driver, emb, question)}
    if retriever == "cypher":
        sources, query, problem = text_to_cypher(driver, llm, question)
        return {"sources": sources, "query": query, "problem": problem}
    raise ValueError(f"unknown retriever {retriever!r}")
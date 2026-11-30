import pathlib
import re
from collections import Counter
import pandas as pd
from chunking import chunk_text
from graph_db import run, run_script
from kg_model import DECLARED_TYPES, ENTITY_TYPES, EXTRACTED_TYPES, TYPES, key

HERE = pathlib.Path(__file__).resolve().parent
CONSTRAINTS = HERE / "constraints.cypher"
CHUNK_SIZE, OVERLAP = 40, 10
VECTOR_INDEX = "chunk_embeddings"


def clean_text(text) -> str:
    return " ".join(text.split()) if isinstance(text, str) else ""


def read_chunks(csv_path: str = "corpus/movies_base.csv") -> list[dict]:
    df = pd.read_csv(csv_path)
    chunks = []
    for _, row in df.iterrows():
        synopsis = clean_text(row.get("text_content", ""))
        if not synopsis:
            continue
            
        movie_id = int(row["movie_id"])
        title = str(row.get("title", "Unknown"))
        genres = str(row.get("genres", ""))
        release_date = str(row.get("release_date", ""))
        rating = float(row.get("rating", 0.0))

        meta_prefix = f"Movie: {title} ({release_date}), Genres: {genres}, Rating: {rating}. Synopsis: "

        for j, piece in enumerate(chunk_text(synopsis, chunk_size=CHUNK_SIZE, overlap=OVERLAP)):
            enriched_piece = meta_prefix + piece
            chunks.append({
                "id": f"{movie_id}#{j}", 
                "text": enriched_piece, 
                "index": j,
                "source": title, 
                "movie_id": movie_id,
                "genres": genres,
                "release_date": release_date,
                "rating": rating,
            })
    return chunks


def read_movies(csv_path: str = "corpus/movies_base.csv") -> list[dict]:
    df = pd.read_csv(csv_path)
    movies = []
    for _, row in df.iterrows():
        text = clean_text(row.get("text_content", ""))
        if text:
            movies.append({"id": int(row["movie_id"]), "title": str(row.get("title", "Unknown")),
                           "text": text})
    return movies


def check_type(rel_type: str) -> str:
    if rel_type not in DECLARED_TYPES:
        raise ValueError(f"undeclared relationship type {rel_type!r}; "
                         f"the model declares {sorted(DECLARED_TYPES)}")
    return rel_type


def load_constraints(driver) -> int:
    return run_script(driver, CONSTRAINTS)


def _genres(raw: str) -> list[str]:
    return sorted({g.strip() for g in re.split(r"[,|/;]", raw) if g.strip() and g.strip() != "nan"})


def load_text_layer(driver, chunks: list[dict]) -> dict:
    movies = {}
    for c in chunks:
        movies.setdefault(c["movie_id"], c)
    rows = [{"id": mid, "title": c["source"], "release_date": c["release_date"],
             "rating": c["rating"], "genres": _genres(c["genres"])} for mid, c in movies.items()]
    run(driver, """
        UNWIND $rows AS row
        MERGE (m:Movie {id: row.id})
        SET m.title = row.title, m.release_date = row.release_date, m.rating = row.rating
        WITH m, row
        UNWIND row.genres AS g
        MERGE (genre:Genre {name: g})
        MERGE (m)-[:HAS_GENRE]->(genre)""", rows=rows)
    run(driver, """
        UNWIND $rows AS row
        MERGE (c:Chunk {id: row.id})
        SET c.text = row.text, c.source = row.source, c.chunk_index = row.chunk_index
        WITH c, row
        MATCH (m:Movie {id: row.movie_id})
        MERGE (m)-[:HAS_CHUNK]->(c)""",
        rows=[{"id": c["id"], "text": c["text"], "source": c["source"],
               "chunk_index": c["index"], "movie_id": c["movie_id"]} for c in chunks])
    run(driver, """
        UNWIND $pairs AS p
        MATCH (a:Chunk {id: p.a}), (b:Chunk {id: p.b})
        MERGE (a)-[:NEXT]->(b)""",
        pairs=[{"a": a["id"], "b": b["id"]} for a, b in zip(chunks, chunks[1:])
               if a["movie_id"] == b["movie_id"]])
    return {"movies": len(movies), "chunks": len(chunks)}


def resolve_results(results: dict) -> dict:

    forms = {}

    def entity(label, name):
        k = key(name)
        return (TYPES.get(k, label), k) if k else None

    def note(e, name):
        forms.setdefault(e, Counter())[" ".join(name.split())] += 1

    mentions, relations, dropped = set(), set(), []
    for m in results["mentions"]:
        if m["type"] not in ENTITY_TYPES:
            raise ValueError(f"undeclared entity type {m['type']!r}")
        e = entity(m["type"], m["name"])
        if e:
            note(e, m["name"])
            mentions.add((m["chunk"], e))
    for r in results["relations"]:
        frm, to = EXTRACTED_TYPES[check_type(r["type"])]
        a, b = entity(frm, r["source"]), entity(to, r["target"])
        if not (a and b) or a == b:
            continue
        if (a[0], b[0]) != (frm, to):
            dropped.append(r)
            continue
        note(a, r["source"])
        note(b, r["target"])
        relations.add((r["type"], a, b, r["chunk"]))

    name = {e: max(sorted(c), key=c.get) for e, c in forms.items()}
    labels_of_key = {}
    for label, k in forms:
        labels_of_key.setdefault(k, []).append(label)
    return {
        "entities": sorted((label, name[(label, k)]) for label, k in forms),
        "mentions": sorted((c, e[0], name[e]) for c, e in mentions),
        "relations": sorted((t, name[a], name[b], c) for t, a, b, c in relations),
        "merged": {name[e]: sorted(c) for e, c in sorted(forms.items()) if len(c) > 1},
        "type_conflicts": {name[(labels[0], k)]: sorted(labels)
                           for k, labels in sorted(labels_of_key.items()) if len(labels) > 1},
        "dropped_relations": dropped,
    }


def load_extraction(driver, resolved: dict) -> None:

    for label in ENTITY_TYPES:
        run(driver, f"UNWIND $names AS name MERGE (e:{label} {{name: name}}) SET e:Entity",
            names=[n for lab, n in resolved["entities"] if lab == label])
    for rel_type, (frm, to) in EXTRACTED_TYPES.items():
        rows = [{"a": a, "b": b, "chunk": c}
                for t, a, b, c in resolved["relations"] if t == rel_type]
        run(driver, f"""
            UNWIND $rows AS row
            MATCH (a:{frm} {{name: row.a}}), (b:{to} {{name: row.b}})
            MERGE (a)-[r:{check_type(rel_type)}]->(b)
            SET r.chunks = CASE
                WHEN r.chunks IS NULL THEN [row.chunk]
                WHEN row.chunk IN r.chunks THEN r.chunks
                ELSE r.chunks + row.chunk END""", rows=rows)
    for label in ENTITY_TYPES:
        run(driver, f"""
            UNWIND $rows AS row
            MATCH (c:Chunk {{id: row.chunk}}), (e:{label} {{name: row.name}})
            MERGE (c)-[:{check_type('MENTIONS')}]->(e)""",
            rows=[{"chunk": c, "name": n} for c, lab, n in resolved["mentions"] if lab == label])
    run(driver, f"""
        MATCH (m:Movie)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(ch:Character)
        MERGE (ch)-[:{check_type('APPEARS_IN')}]->(m)""")


def load_enrichment(driver, chunks: list[dict], themes: dict | None, franchises: dict | None) -> dict:

    from kg_model import THEMES

    n_about = n_part = 0
    if themes is not None:
        run(driver, "UNWIND $names AS n MERGE (t:Theme {name: n}) SET t:Entity", names=THEMES)
        by_movie = {}
        for c in chunks:
            by_movie.setdefault(str(c["movie_id"]), []).append(c["id"])
        rows = [{"movie": int(mid), "theme": t, "chunks": by_movie.get(str(mid), [])}
                for mid, ts in themes.items() for t in ts if t in THEMES]
        run(driver, f"""
            UNWIND $rows AS row
            MATCH (m:Movie {{id: row.movie}}), (t:Theme {{name: row.theme}})
            MERGE (m)-[r:{check_type('ABOUT')}]->(t)
            SET r.chunks = row.chunks""", rows=rows)
        n_about = len(rows)
    if franchises is not None:
        names = list(franchises)
        run(driver, "UNWIND $names AS n MERGE (f:Franchise {name: n}) SET f:Entity", names=names)
        rows = [{"movie": int(i), "franchise": name} for name, ids in franchises.items() for i in ids]
        run(driver, f"""
            UNWIND $rows AS row
            MATCH (m:Movie {{id: row.movie}}), (f:Franchise {{name: row.franchise}})
            MERGE (m)-[:{check_type('PART_OF')}]->(f)""", rows=rows)
        n_part = len(rows)
    return {"about": n_about, "part_of": n_part}


def load_all(driver, chunks: list[dict], resolved: dict, themes=None, franchises=None) -> dict:
    load_constraints(driver)
    load_text_layer(driver, chunks)
    load_extraction(driver, resolved)
    return load_enrichment(driver, chunks, themes, franchises)


def ensure_vector_index(driver, dimensions: int) -> None:
    run(driver, f"""
        CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS
        FOR (c:Chunk) ON (c.embedding)
        OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dimensions)},
                                 `vector.similarity_function`: 'cosine'}}}}""")


def copy_vectors(driver, chunks: list[dict], collection: str = "movies_collection") -> int:

    from vector_store import VectorStore

    store = VectorStore(name=collection)
    if store.count() == 0:
        print(f"  Chroma collection {collection!r} is empty; run `python ingest.py --reset` first")
        return 0
    ours = {(c["source"], c["index"]): c for c in chunks}
    rows, dim = [], 0
    for row in store.export():
        k = (row["metadata"].get("source"), row["metadata"].get("chunk_index"))
        chunk = ours.get(k)
        if chunk and chunk["text"] == row["chunk"]:
            rows.append({"id": chunk["id"], "vector": row["embedding"]})
            dim = len(row["embedding"])
    if rows:
        ensure_vector_index(driver, dim)
        for i in range(0, len(rows), 100):
            run(driver, """
                UNWIND $rows AS row
                MATCH (c:Chunk {id: row.id})
                CALL db.create.setNodeVectorProperty(c, 'embedding', row.vector)""",
                rows=rows[i:i + 100])
    return len(rows)
import pathlib
from typing import Optional

import chromadb

from lab2.results.embedding_client import EmbeddingClient


class VectorStore:
    def __init__(
        self,
        embedder: Optional[EmbeddingClient] = None,
        name: str = "chunks",
        *,
        path: Optional[str] = None,
        reset: bool = False,
    ):
        self.embedder = embedder or EmbeddingClient()
        if path is None:
            path = str(pathlib.Path(__file__).resolve().parent / "chroma")
        self.path = path
        self._client = chromadb.PersistentClient(path=path)
        if reset:
            try:
                self._client.delete_collection(name)
            except Exception:
                pass 
        self._collection = self._client.get_or_create_collection(
            name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    def peek(self, n: int = 5) -> list[dict]:

        got = self._collection.get(limit=n, include=["documents", "metadatas"])
        metas = got.get("metadatas") or [None] * len(got["documents"])
        return [
            {"id": i, "chunk": d, "metadata": m or {}}
            for i, d, m in zip(got["ids"], got["documents"], metas)
        ]

    def export(self, limit: Optional[int] = None, offset: Optional[int] = None) -> list[dict]:

        got = self._collection.get(
            limit=limit, offset=offset, include=["documents", "metadatas", "embeddings"]
        )
        metas = got.get("metadatas") or [None] * len(got["ids"])
        return [
            {"id": i, "chunk": d, "metadata": m or {}, "embedding": [float(x) for x in e]}
            for i, d, m, e in zip(got["ids"], got["documents"], metas, got["embeddings"])
        ]

    def collections(self) -> list[str]:

        return [c.name for c in self._client.list_collections()]

    def add(self, chunks: list[str], metadatas: Optional[list[dict]] = None) -> None:

        if metadatas is not None and len(metadatas) != len(chunks):
            raise ValueError(f"{len(chunks)} chunks but {len(metadatas)} metadatas")
        vectors = self.embedder.embed_batch(chunks, task_type="RETRIEVAL_DOCUMENT")
        start = self._collection.count()
        ids = [str(start + i) for i in range(len(chunks))]
        self._collection.add(ids=ids, embeddings=vectors, documents=chunks, metadatas=metadatas)

    def search(self, query: str, *, n_results: int = 5) -> list[dict]:

        query_vector = self.embedder.embed(query, task_type="RETRIEVAL_QUERY")
        return self.search_by_vector(query_vector, n_results=n_results)

    def search_by_vector(self, query_vector: list[float], *, n_results: int = 5) -> list[dict]:

        result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["documents", "distances", "metadatas"],
        )
        metas = result.get("metadatas") or [[None] * len(result["documents"][0])]
        return [
            {"chunk": doc, "distance": dist, "metadata": meta or {}, "id": i}
            for doc, dist, meta, i in zip(
                result["documents"][0], result["distances"][0], metas[0], result["ids"][0]
            )
        ]


if __name__ == "__main__":
    store = VectorStore(name="smoke_test", reset=True)
    store.add(
        [
            "The model can only work with what is in its context.",
            "Everything in the context window is paid for on every call.",
            "A recipe for making bread starts with mixing flour and water.",
        ],
        metadatas=[
            {"source": "context.md", "chunk_index": 0},
            {"source": "context.md", "chunk_index": 1},
            {"source": "cookbook.md", "chunk_index": 0},
        ],
    )
    for row in store.search("what does the model see?", n_results=3):
        m = row["metadata"]
        cite = f"{m.get('source', '?')}#{m.get('chunk_index', '?')}"
        print(f"  distance={row['distance']:.4f}  [{cite}]  {row['chunk']}")

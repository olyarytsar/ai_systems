import argparse
import sys
import time
import pandas as pd

from chunking import chunk_text
from vector_store import VectorStore

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.split())


def main() -> None:
  
    parser = argparse.ArgumentParser(description="Імпорт бази фільмів у векторне сховище")
    parser.add_argument("--csv", type=str, default="corpus/movies_base.csv", help="A CSV file containing the corpus")
    parser.add_argument("--chunk-size", type=int, default=30, help="Words per chunk")
    parser.add_argument("--overlap", type=int, default=10, help="Words repeated between chunks")
    parser.add_argument("--name", default="movies_collection", help="Chroma collection name")
    parser.add_argument("--reset", action="store_true", help="Clear the collection first")
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.csv)
    except FileNotFoundError:
        raise SystemExit(f"CSV file not found: {args.csv}")

    chunks: list[str] = []
    metadatas: list[dict] = []
    step = args.chunk_size - args.overlap
    
    for index, row in df.iterrows():
        synopsis = clean_text(row.get('text_content', ''))
        if not synopsis:
            continue

        title = str(row.get('title', 'Unknown'))
        genres = str(row.get('genres', ''))
        release_date = str(row.get('release_date', ''))
        rating = float(row.get('rating', 0.0))

      
        pieces = chunk_text(synopsis, chunk_size=args.chunk_size, overlap=args.overlap)
        
       
        meta_prefix = f"Movie: {title} ({release_date}), Genres: {genres}, Rating: {rating}. Synopsis: "

        for j, piece in enumerate(pieces):
     
            enriched_piece = meta_prefix + piece
            chunks.append(enriched_piece)
         
            metadatas.append({
                "source": title, 
                "genres": genres,
                "release_date": release_date,
                "rating": rating,
                "chunk_index": j,
                "n_chunks": len(pieces),
                "start_word": j * step,
            })
            
        print(f"  {title[:38]:<40} {len(synopsis.split()):>6} words -> {len(pieces):>4} chunks")
            

    if not chunks:
        raise SystemExit("Corpus produced no chunks -- is it empty?")

    store = VectorStore(name=args.name, reset=args.reset)
    already = store.count()
    if already and not args.reset:
        print(f"\nCollection {args.name!r} already holds {already} chunks.")
        print("Pass --reset to rebuild it, or --name to ingest alongside it.")
        return

    minutes = len(chunks) / 90
    print(f"\n{len(df)} documents -> {len(chunks)} chunks")
    print(f"Embedding at ~90 texts/minute: expect roughly {minutes:.0f} minute(s).")
    print("Leave this running.\n")

    started = time.time()
    store.add(chunks, metadatas=metadatas)
    elapsed = time.time() - started

    print(f"\nDone. {store.count()} chunks indexed in {elapsed / 60:.1f} minutes.")
    print(f"Stored in {store.path} -- open it from a notebook with VectorStore(name={args.name!r}).")


if __name__ == "__main__":
    main()
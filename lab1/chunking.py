def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.split())

def chunk_text(text: str, chunk_size: int = 30, overlap: int = 10) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size})")

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    step = chunk_size - overlap
    
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
        start += step
        
    return chunks
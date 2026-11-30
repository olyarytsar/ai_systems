import re

ENTITY_TYPES = {"Character": "name", "Organization": "name"}

EXTRACTED_TYPES = {
    "ENEMY_OF": ("Character", "Character"),
    "ALLY_OF": ("Character", "Character"),
    "MEMBER_OF": ("Character", "Organization"),
}

STRUCTURAL_TYPES = {
    "HAS_CHUNK": ("Movie", "Chunk"),
    "NEXT": ("Chunk", "Chunk"),
    "HAS_GENRE": ("Movie", "Genre"),
    "MENTIONS": ("Chunk", "Character or Organization"),
    "APPEARS_IN": ("Character", "Movie"),
    "ABOUT": ("Movie", "Theme"),
    "PART_OF": ("Movie", "Franchise"),
    "WATCHED": ("User", "Movie"),
}

DECLARED_TYPES = {**EXTRACTED_TYPES, **STRUCTURAL_TYPES}
THEMES = [
    "friendship", "family", "love", "revenge", "survival", "war", "justice",
    "self-discovery", "sacrifice", "journey", "power and corruption", "fear",
]

ALIASES = {
    "stark": "tony stark",
    "the government": "government",
    "harry": "harry potter",
}

TYPES = {
    "dora milaje": "Organization",
    "the basterds": "Organization",
    "the capitol": "Organization",
    "the hunters": "Organization",
    "the rebellion": "Organization",
    "third reich": "Organization",
}


def key(name: str) -> str:
    """The form two names must share to be the same entity: lower case, one kind of dash,
    single spaces, no punctuation at the ends, then the alias table."""
    k = re.sub(r"[‐-―]", "-", name.lower())
    k = " ".join(k.split()).strip(" .,;:!?\"'()[]")
    return ALIASES.get(k, k)
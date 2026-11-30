import os
import pathlib
import re

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

_WRITE = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|LOAD\s+CSV|CALL\s+apoc|CALL\s+dbms|CALL\s+db\.create)\b",
    re.IGNORECASE,
)


def connect():
    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password123")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    return driver


def run(driver, query: str, **params) -> list[dict]:
    records, _, _ = driver.execute_query(query, parameters_=params)
    return [r.data() for r in records]


def is_read_only(query: str) -> bool:
    return not _WRITE.search(query)

def run_read(driver, query: str, **params) -> list[dict]:
    if not is_read_only(query):
        raise PermissionError("query contains a write or administrative clause")
    with driver.session(default_access_mode="READ") as session:
        return [r.data() for r in session.run(query, **params)]


def run_script(driver, path: pathlib.Path) -> int:
    text = pathlib.Path(path).read_text(encoding="utf-8")
    text = re.sub(r"//[^\n]*", "", text)
    statements = [s.strip() for s in text.split(";") if s.strip()]
    for s in statements:
        run(driver, s)
    return len(statements)


def counts(driver) -> dict:
    n = run(driver, "MATCH (n) RETURN count(n) AS n")[0]["n"]
    r = run(driver, "MATCH ()-[r]->() RETURN count(r) AS n")[0]["n"]
    return {"nodes": n, "relationships": r}


def breakdown(driver) -> dict:
    labels = run(driver, "MATCH (n) UNWIND labels(n) AS l RETURN l, count(*) AS n ORDER BY n DESC")
    rels = run(driver, "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS n ORDER BY n DESC")
    return {"labels": {x["l"]: x["n"] for x in labels},
            "relationships": {x["t"]: x["n"] for x in rels}}
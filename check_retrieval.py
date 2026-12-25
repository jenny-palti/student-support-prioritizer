import json
import os
from pathlib import Path

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import main

REPO = Path(__file__).parent


def load_api_key():
    key = os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    env_path = REPO / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("GOOGLE_API_KEY"):
                _, _, value = line.partition("=")
                return value.strip().strip('"').strip("'")
    raise SystemExit("GOOGLE_API_KEY not found in the environment or in .env")


def pick_model():
    for name in ("models/gemini-embedding-001", "models/embedding-001"):
        try:
            GoogleGenerativeAIEmbeddings(model=name).embed_query("test")
            print(f"Using embedding model: {name}")
            return name
        except Exception as error:
            print(f"  {name} unavailable ({type(error).__name__})")
    raise SystemExit("No embedding model worked.")


def normalise(vectors):
    array = np.array(vectors)
    return array / np.linalg.norm(array, axis=1, keepdims=True)


os.environ["GOOGLE_API_KEY"] = load_api_key()

entries = json.loads((REPO / "data" / "guidance.json").read_text())
passages = [entry["text"] for entry in entries]
print(f"Loaded {len(entries)} passages.")

model_name = pick_model()

doc_vectors = normalise(
    GoogleGenerativeAIEmbeddings(
        model=model_name, task_type="retrieval_document"
    ).embed_documents(passages)
)

steps_by_level = {}
unique_steps = []
for level in range(1, 7):
    raw = main.protocol_steps(level)
    steps = [step for step in raw if isinstance(step, str)]
    if len(steps) != len(raw):
        print(f"  warning: level {level} returned {len(raw) - len(steps)} non-string steps")
    steps_by_level[level] = steps
    for step in steps:
        if step not in unique_steps:
            unique_steps.append(step)

print(f"Found {len(unique_steps)} unique protocol steps across six levels.")

query_vectors = normalise(
    GoogleGenerativeAIEmbeddings(
        model=model_name, task_type="retrieval_query"
    ).embed_documents(unique_steps)
)
vector_for = dict(zip(unique_steps, query_vectors))

for level in range(1, 7):
    print(f"\n{'=' * 70}\nLEVEL {level}\n{'=' * 70}")
    for step in steps_by_level[level]:
        scores = doc_vectors @ vector_for[step]
        ranked = np.argsort(scores)[::-1][:3]
        print(f"\n  STEP: {step}")
        for rank, index in enumerate(ranked, start=1):
            print(f"    {rank}. {scores[index]:.3f}  [{entries[index]['source']}]")
            print(f"       topic: {entries[index]['topic']}")

print(f"\n{'=' * 70}\nALL TOP-1 SCORES, SORTED LOW TO HIGH\n{'=' * 70}")
for step in sorted(unique_steps, key=lambda s: (doc_vectors @ vector_for[s]).max()):
    best = (doc_vectors @ vector_for[step]).max()
    print(f"  {best:.3f}  {step[:60]}")
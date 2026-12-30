import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
INDEX_DIR = RESULTS_DIR / "index"
QUESTIONS_FILE = DATA_DIR / "questions.json"

CHUNK_WORDS = 200
OVERLAP_WORDS = 40
DECAY_WEIGHTS = (1.0, 0.5, 0.25, 0.125)
PROMOTE_TOP_N = 15
PROMOTE_MIN_CHILDREN = 2
PROMOTE_MIN_FRACTION = 0.5
PROMOTE_OTHER_WEIGHT = 0.025
HIT_K = 5
MRR_K = 10
MODEL_NAME = "intfloat/multilingual-e5-small"


def words(text):
    return text.split()


def windows(tokens, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    if size <= overlap:
        raise ValueError("overlap must be < size")
    if not tokens:
        return []
    step = size - overlap
    out = []
    i = 0
    n = len(tokens)
    while i < n:
        w = tokens[i:i + size]
        out.append(w)
        if i + size >= n:
            break
        i += step
    return out


def sections_by_id(sections):
    return {s["id"]: s for s in sections}


def load_tree(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_questions(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rank_sections(scores, sections_by_id_map, top_k=10):
    items = sorted(scores.items(),
                   key=lambda kv: (-kv[1], sections_by_id_map[kv[0]]["order"]))
    return [sid for sid, _ in items[:top_k]]


def load_model(model_name=MODEL_NAME, device=None):
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(model_name, device=device), device


def encode(model, texts, show_progress_bar=False):
    return model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
    )

"""Finds the passages closest to each question."""
import numpy as np


def find_passages(questions, passages, settings):
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer(settings.embedder, device="cpu")
    library = embedder.encode(passages, normalize_embeddings=True, batch_size=64)
    queries = embedder.encode(questions, normalize_embeddings=True, batch_size=64)
    top = np.argsort(-(queries @ library.T), axis=1)[:, :settings.passages_per_question]
    return [[passages[i] for i in row] for row in top]

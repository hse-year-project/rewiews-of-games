import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import TOPIC_NOISE, TOPIC_SHORT, TOPICS_DIR
from src.db import read, write
from src.text.embeddings import Embeddings

REFERENCE = "reference_vectors.npy"  # cached sample vectors


def reassign_noise(topics, vectors, centroids, threshold) -> np.ndarray:
    """Noise reviews -> the topic with the most similar center, if similar enough."""
    topics = np.array(topics)
    noise = topics == TOPIC_NOISE
    if noise.any():
        sims = vectors[noise] @ centroids.T
        topics[noise] = np.where(sims.max(axis=1) >= threshold, sims.argmax(axis=1), TOPIC_NOISE)
    return topics


class TopicAssigner:
    """kNN vote over the topic sample, then noise to the nearest center."""

    def __init__(self, vectors, clusters, centroids, neighbors, threshold, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.reference = torch.from_numpy(np.array(vectors)).to(self.device, dtype)
        self.clusters = torch.from_numpy(np.array(clusters)).to(self.device)
        self.centroids, self.neighbors, self.threshold = centroids, neighbors, threshold

    @classmethod
    def load(cls, model: str, topics_dir: Path = TOPICS_DIR, device=None):
        """Load the fitted topics; caches the sample vectors."""
        params = json.loads((topics_dir / "params.json").read_text())
        sample = pd.read_parquet(
            topics_dir / "sample.parquet", columns=["recommendation_id", "cluster"]
        )
        cached = topics_dir / REFERENCE
        if cached.exists():
            vectors = np.load(cached)
        else:
            vectors = Embeddings(model).matrix(sample["recommendation_id"]).astype(np.float16)
            save_reference(vectors, topics_dir)
        if len(vectors) != len(sample):
            raise ValueError(f"{cached} does not match the sample: delete it to rebuild")
        centroids = np.load(topics_dir / "centroids.npy")
        return cls(
            vectors,
            sample["cluster"].to_numpy(),
            centroids,
            params["NEIGHBORS"],
            params["OUTLIER_THRESHOLD"],
            device,
        )

    def topics(self, vectors, batch=4096) -> np.ndarray:
        """Topic id per row of `vectors` (float32, normalized)."""
        out = [np.empty(0, dtype=np.int64)]
        for b in range(0, len(vectors), batch):
            query = torch.from_numpy(vectors[b : b + batch]).to(self.device, self.reference.dtype)
            neighbors = (query @ self.reference.T).topk(self.neighbors, dim=1).indices
            out.append(torch.mode(self.clusters[neighbors], dim=1).values.cpu().numpy())
        return reassign_noise(np.concatenate(out), vectors, self.centroids, self.threshold)


def save_reference(vectors: np.ndarray, topics_dir: Path = TOPICS_DIR):
    np.save(topics_dir / REFERENCE, vectors.astype(np.float16))


def assign_new(model: str, assigner: TopicAssigner) -> pd.DataFrame:
    """Assign topics to kept reviews without one; unembedded ones wait."""
    todo = read.reviews_without_topic()
    short = todo["is_short"].fillna(False).astype(bool)
    parts = [todo.loc[short, ["recommendation_id"]].assign(topic_id=TOPIC_SHORT)]
    for ids, vectors in Embeddings(model).vectors(todo.loc[~short, "recommendation_id"]):
        parts.append(pd.DataFrame({"recommendation_id": ids, "topic_id": assigner.topics(vectors)}))
    assigned = pd.concat(parts, ignore_index=True).astype({"topic_id": "int64"})
    if not assigned.empty:
        write.add_review_topics(assigned)
    waiting = len(todo) - len(assigned)
    print(
        f"topics: {len(assigned):,} reviews assigned"
        + (f", {waiting:,} wait for their embedding" if waiting else "")
    )
    return assigned.merge(todo[["recommendation_id", "appid"]], on="recommendation_id")

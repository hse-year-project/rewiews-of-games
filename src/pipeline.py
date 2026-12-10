import logging
import threading
from datetime import datetime

import pandas as pd

from src.clean.run import clean_reviews
from src.collect.run import collect, parse
from src.config import TOPICS_DIR
from src.features.daily import update_text_features
from src.text.assign import TopicAssigner, assign_new
from src.text.embeddings import embed_new, load_encoder

log = logging.getLogger(__name__)


def run(
    jobs: pd.DataFrame,
    model="BAAI/bge-m3",
    every_minutes=10,
    embed=True,
    topics=True,
    text_features=True,
) -> pd.DataFrame:
    """Collect `jobs` (from collect.run.plan) and meanwhile parse, clean, embed and assign topics
    to what has arrived; update the daily text features once at the end.

    Collection mostly waits on Steam's request limit, so it runs in a background thread while
    this thread processes the new data every `every_minutes`, and once more when it is done.
    Topics are assigned only when they have been fitted (notebooks/topics/01_fit_assign).
    Interrupting stops both. Returns collect()'s result per job.
    """
    stop = threading.Event()
    outcome = {}

    def collect_all():
        try:
            outcome["result"] = collect(jobs, stop)
        except Exception as e:  # re-raised below, after processing what was collected
            outcome["error"] = e

    collector = threading.Thread(target=collect_all, name="collect", daemon=True)
    collector.start()
    encoder = load_encoder(model) if embed else None
    assigner = None
    if topics and (TOPICS_DIR / "params.json").exists():
        assigner = TopicAssigner.load(model)
    elif topics:
        log.warning("no fitted topics in %s: new reviews get no topic", TOPICS_DIR)
    try:
        while True:
            collector.join(timeout=every_minutes * 60)
            finished = not collector.is_alive()
            process(model, encoder, assigner, final=finished, text_features=text_features)
            if finished:
                break
    except KeyboardInterrupt:
        stop.set()
        collector.join()
        raise
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def process(model: str, encoder=None, assigner=None, final=False, text_features=True):
    """One pass over what is new: parse raw pages, clean reviews, embed kept reviews, assign
    topics. On the final pass also the cleaning report over all reviews and the text features
    (recounted only for game-days with new or changed reviews)."""
    print(f"--- {datetime.now():%H:%M:%S} processing new data")
    parse()
    clean_reviews(report=final)
    if encoder is not None:
        embed_new(model, encoder)
    if assigner is not None:
        assign_new(model, assigner)
    if final and text_features:
        print(f"text features: {update_text_features():,} game-days counted")

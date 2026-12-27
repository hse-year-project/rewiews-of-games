from datetime import date, datetime
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from src.models.registry import list_versions, read_meta
from src.service.db.models import ModelVersion
from src.service.services.errors import NotFound
from src.service.services.model import Forecaster, Loader


def sync_versions(session: Session, model_dir: Path) -> None:
    """Register the version folders not yet in the table."""
    known = set(session.scalars(select(ModelVersion.version)))
    for path in list_versions(model_dir):
        meta = read_meta(path)
        if meta["version"] in known:
            continue
        session.add(
            ModelVersion(
                version=meta["version"],
                kind=meta["kind"],
                data_until=date.fromisoformat(meta["data_until"]),
                trained_at=datetime.fromisoformat(meta["trained_at"]),
                games=meta["games"],
                series=meta["series"],
                params=meta["params"],
                metrics=meta["metrics"],
                path=str(path),
            )
        )
    session.commit()


def list_models(session: Session) -> list[ModelVersion]:
    """Newest first."""
    order = (ModelVersion.trained_at.desc(), ModelVersion.version.desc())
    return list(session.scalars(select(ModelVersion).order_by(*order)))


def get_model(session: Session, version: str) -> ModelVersion:
    model = session.get(ModelVersion, version)
    if model is None:
        raise NotFound(f"model version {version} not found", "model_not_found")
    return model


def activate(session: Session, version: str, loader: Loader) -> tuple[ModelVersion, Forecaster]:
    """Load a version and mark it as the served one."""
    model = get_model(session, version)
    forecaster = loader(Path(model.path))
    session.execute(update(ModelVersion).values(is_active=ModelVersion.version == version))
    session.commit()
    session.refresh(model)
    return model, forecaster


def load_active(session: Session, version: str | None, loader: Loader) -> Forecaster | None:
    """At startup: the active version, else the configured one, else the newest."""
    models = list_models(session)
    active = next((m.version for m in models if m.is_active), None)
    chosen = active or version or (models[0].version if models else None)
    return activate(session, chosen, loader)[1] if chosen else None

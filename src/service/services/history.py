from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from src.service.db.models import Prediction, PredictionItem, User
from src.service.services.errors import NotFound


def page(
    session: Session, user: User, limit: int, offset: int, appid: int | None
) -> tuple[int, list[Prediction]]:
    """The user's predictions: filtered, then newest first by id, then one page."""
    query = select(Prediction).where(Prediction.user_id == user.id)
    if appid is not None:
        query = query.where(Prediction.appid == appid)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(query.order_by(Prediction.id.desc()).limit(limit).offset(offset))
    return total, list(rows)


def get(session: Session, user: User, prediction_id: int) -> Prediction:
    prediction = session.get(Prediction, prediction_id)
    if prediction is None or prediction.user_id != user.id:
        raise NotFound(f"prediction {prediction_id} not found", "prediction_not_found")
    return prediction


def remove(session: Session, user: User) -> int:
    """Delete all the user's predictions; returns how many."""
    chosen = list(session.scalars(select(Prediction.id).where(Prediction.user_id == user.id)))
    session.execute(delete(PredictionItem).where(PredictionItem.prediction_id.in_(chosen)))
    session.execute(delete(Prediction).where(Prediction.id.in_(chosen)))
    session.commit()
    return len(chosen)

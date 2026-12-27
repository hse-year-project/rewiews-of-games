from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from src.service.db.models import Prediction, PredictionItem, Role, User
from src.service.services.errors import NotFound


def page(
    session: Session, user: User, limit: int, offset: int, appid: int | None
) -> tuple[int, list[Prediction]]:
    """The user's predictions (an admin's: everyone's): filtered, newest first by id, one page."""
    query = select(Prediction)
    if user.role != Role.admin:
        query = query.where(Prediction.user_id == user.id)
    if appid is not None:
        query = query.where(Prediction.appid == appid)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(query.order_by(Prediction.id.desc()).limit(limit).offset(offset))
    return total, list(rows)


def get(session: Session, user: User, prediction_id: int) -> Prediction:
    prediction = session.get(Prediction, prediction_id)
    if prediction is None or (user.role != Role.admin and prediction.user_id != user.id):
        raise NotFound(f"prediction {prediction_id} not found", "prediction_not_found")
    return prediction


def remove(session: Session) -> int:
    """Delete all predictions; returns how many."""
    deleted = session.scalar(select(func.count()).select_from(Prediction)) or 0
    session.execute(delete(PredictionItem))
    session.execute(delete(Prediction))
    session.commit()
    return deleted

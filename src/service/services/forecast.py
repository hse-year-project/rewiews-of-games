import pandas as pd
from sqlalchemy.orm import Session

from src.config import game_names
from src.service.db.models import Prediction, PredictionItem, User
from src.service.schemas.forecast import ForwardIn, GameOut
from src.service.services.errors import NotFound
from src.service.services.model import Forecaster


def forward(session: Session, model: Forecaster, request: ForwardIn, user: User) -> Prediction:
    """Forecast a game's next week and save it to the user's history."""
    if request.appid not in model.appids:
        raise NotFound(f"no forecast for game {request.appid}", "game_not_found")
    if request.types is not None:
        unknown = sorted(set(request.types) - model.types)
        if unknown:
            raise NotFound(f"unknown review types: {', '.join(unknown)}", "type_not_found")

    frame = model.forecast(request.appid, request.types)
    prediction = Prediction(
        user_id=user.id,
        model_version=model.meta["version"],
        appid=request.appid,
        forecast_week=pd.Timestamp(frame["week"].iloc[0]).date(),
        items=[
            PredictionItem(type=row.type, share=float(row.share), last_share=float(row.last_share))
            for row in frame.itertuples()
        ],
    )
    session.add(prediction)
    session.commit()
    return prediction


def games(model: Forecaster) -> list[GameOut]:
    names = game_names()
    out = []
    for appid in sorted(model.appids):
        frame = model.forecast(appid)
        week = pd.Timestamp(frame["week"].iloc[0]).date()
        out.append(
            GameOut(appid=appid, name=names.get(appid), forecast_week=week, types=len(frame))
        )
    return out

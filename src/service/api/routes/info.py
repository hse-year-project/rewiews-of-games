from fastapi import APIRouter, Request, Response, status
from sqlalchemy import text

from src.service.api.deps import SessionDep
from src.service.schemas.info import HealthOut, InfoOut, ModelInfo

router = APIRouter(tags=["service"])

DESCRIPTION = (
    "Forecasts what Steam players will write about a game next week: for each of 45 review "
    "types (topics found with BERTopic in ~25M reviews of 61 games, e.g. 'Cheaters, bots and "
    "bans'), the share of the game's reviews of that type in the coming week."
)


@router.get("/info", response_model=InfoOut, summary="What the service does and its model")
def info(request: Request) -> InfoOut:
    loaded = request.app.state.model
    model = ModelInfo.model_validate(loaded.meta) if loaded else None
    return InfoOut(
        name="Steam review topics forecast",
        description=DESCRIPTION,
        target=(
            "share of each review type among the game's reviews with a type, one week ahead "
            "(week = Monday to Sunday, UTC)"
        ),
        metric=(
            "weighted RMSE in share units and R² against the naive forecast (last week's share), "
            "weight = min(reviews with a type that week, 500); rolling-origin backtest"
        ),
        research=[
            "notebooks/eda/: the data, time series and events",
            "notebooks/topics/: the BERTopic review types",
            "notebooks/models/: metrics, baselines, LightGBM and MLP (RESULTS.md)",
        ],
        model=model,
    )


@router.get(
    "/health",
    response_model=HealthOut,
    summary="Readiness: the database answers and a model is loaded",
    responses={503: {"model": HealthOut, "description": "Not ready"}},
)
def health(request: Request, session: SessionDep, response: Response) -> HealthOut:
    try:
        session.execute(text("SELECT 1"))
        database = True
    except Exception:
        database = False
    model = request.app.state.model
    ok = database and model is not None
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    version = model.meta["version"] if model else None
    return HealthOut(status="ok" if ok else "unavailable", database=database, model=version)

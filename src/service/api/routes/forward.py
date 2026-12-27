from fastapi import APIRouter

from src.service.api.deps import CurrentUser, ModelDep, SessionDep
from src.service.schemas.common import errors
from src.service.schemas.forecast import ForwardIn, GameOut, PredictionOut
from src.service.services import forecast

router = APIRouter(tags=["forecast"])


@router.post(
    "/forward",
    response_model=PredictionOut,
    summary="Forecast a game's review types for next week",
    description=(
        "Runs the model on the game's latest complete week and returns, for each review type, "
        "the forecast share, last week's share and the change. Saved to your history."
    ),
    responses=errors(401, 404, 503),
)
def forward(
    body: ForwardIn, session: SessionDep, model: ModelDep, user: CurrentUser
) -> PredictionOut:
    return PredictionOut.model_validate(forecast.forward(session, model, body, user))


@router.get(
    "/games",
    response_model=list[GameOut],
    summary="Games the model can forecast",
    responses=errors(503),
)
def games(model: ModelDep) -> list[GameOut]:
    return forecast.games(model)

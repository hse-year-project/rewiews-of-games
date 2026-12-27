from typing import Annotated

from fastapi import APIRouter, Query

from src.service.api.deps import AdminUser, CurrentUser, SessionDep
from src.service.schemas.common import errors
from src.service.schemas.forecast import DeletedOut, HistoryPage, PredictionOut
from src.service.services import history

router = APIRouter(prefix="/history", tags=["history"])


@router.get(
    "",
    response_model=HistoryPage,
    summary="Your predictions (an admin's: everyone's)",
    responses=errors(401),
)
def history_page(
    session: SessionDep,
    user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    appid: Annotated[int | None, Query(gt=0, description="only this game")] = None,
) -> HistoryPage:
    total, rows = history.page(session, user, limit, offset, appid)
    items = [PredictionOut.model_validate(p) for p in rows]
    return HistoryPage(total=total, limit=limit, offset=offset, items=items)


@router.get(
    "/{prediction_id}",
    response_model=PredictionOut,
    summary="One of your predictions",
    responses=errors(401, 404),
)
def history_item(prediction_id: int, session: SessionDep, user: CurrentUser) -> PredictionOut:
    return PredictionOut.model_validate(history.get(session, user, prediction_id))


@router.delete(
    "",
    response_model=DeletedOut,
    summary="Delete all predictions (admin)",
    responses=errors(401, 403),
)
def delete_history(session: SessionDep, admin: AdminUser) -> DeletedOut:
    return DeletedOut(deleted=history.remove(session))

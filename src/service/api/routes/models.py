from fastapi import APIRouter, Request

from src.service.api.deps import AdminUser, SessionDep
from src.service.schemas.common import errors
from src.service.schemas.models import ModelVersionOut
from src.service.services import model_registry

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelVersionOut], summary="Model versions, newest first")
def list_models(session: SessionDep) -> list[ModelVersionOut]:
    return [ModelVersionOut.model_validate(m) for m in model_registry.list_models(session)]


@router.get(
    "/{version}", response_model=ModelVersionOut, summary="One model version", responses=errors(404)
)
def get_model(version: str, session: SessionDep) -> ModelVersionOut:
    return ModelVersionOut.model_validate(model_registry.get_model(session, version))


@router.post(
    "/{version}/activate",
    response_model=ModelVersionOut,
    summary="Serve this version in /forward (admin)",
    responses=errors(401, 403, 404),
)
def activate(
    version: str, request: Request, session: SessionDep, admin: AdminUser
) -> ModelVersionOut:
    model, forecaster = model_registry.activate(session, version, request.app.state.loader)
    request.app.state.model = forecaster
    return ModelVersionOut.model_validate(model)

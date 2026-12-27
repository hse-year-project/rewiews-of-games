from pydantic import ConfigDict

from src.service.schemas.info import ModelInfo


class ModelVersionOut(ModelInfo):
    is_active: bool

    model_config = ConfigDict(from_attributes=True)

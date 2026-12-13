"""Contratos de entrada y salida de la API."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, StrictInt


class EntradaPrediccion(BaseModel):
    """Claves del pipeline presentes en el JSON, incluso si valen null."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {"date_block_num": 34, "shop_id": 25, "item_id": 2252}
            ]
        },
    )

    date_block_num: StrictInt | None
    shop_id: StrictInt | None
    item_id: StrictInt | None


class ResultadoPrediccion(BaseModel):
    """Resultado individual con identificador y hora de la solicitud."""

    uuid: UUID
    item_cnt_month: float
    timestamp: str


class ResultadoLote(BaseModel):
    """Resultado o error de una posición del lote."""

    uuid: UUID
    item_cnt_month: float | None
    timestamp: str
    error: str | None


class Estado(BaseModel):
    """Estado de disponibilidad del pipeline."""

    status: str
    model_loaded: bool

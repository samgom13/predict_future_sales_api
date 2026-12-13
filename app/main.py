"""Inicio, registro y rutas HTTP para el pronóstico de ventas."""

import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, SkipValidation, ValidationError
from starlette.responses import Response
from threadpoolctl import threadpool_limits

from app.esquemas import (
    EntradaPrediccion,
    Estado,
    ResultadoLote,
    ResultadoPrediccion,
)
from app.prediccion import ServicioPrediccion, registro

RAIZ = Path(__file__).resolve().parents[1]
HORA = ZoneInfo("America/Guatemala")
SALIDA_INVALIDA = "El modelo generó una predicción inválida."
TIPO_LOTE = Annotated[
    list[SkipValidation[EntradaPrediccion]],
    Field(min_length=1, max_length=1000),
]


@asynccontextmanager
async def cargar_modelo(api: FastAPI) -> AsyncIterator[None]:
    """Mantiene una sola instancia del pipeline por proceso."""
    ruta = Path(
        os.environ.get(
            "PFS_MODEL_PATH",
            RAIZ / "models" / "pipeline_completo.pkl",
        )
    )
    carpeta = RAIZ / "logs"
    carpeta.mkdir(exist_ok=True)
    archivo = RotatingFileHandler(
        carpeta / "api.log",
        maxBytes=5_000_000,
        backupCount=2,
        encoding="utf-8",
    )
    archivo.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
    )
    registro.setLevel(logging.INFO)
    registro.addHandler(archivo)
    registro.propagate = False
    try:
        if not ruta.is_file():
            raise FileNotFoundError(
                f"Modelo ausente en {ruta}. Consulta el README."
            )
        with threadpool_limits(limits=2):
            api.state.modelo = ServicioPrediccion(ruta)
            registro.info("Pipeline listo: %s", ruta.name)
            yield
    finally:
        registro.removeHandler(archivo)
        archivo.close()


app = FastAPI(
    title="API de pronóstico de ventas",
    description="Predicción mensual por tienda y producto.",
    version="1.0.0",
    lifespan=cargar_modelo,
)


@app.middleware("http")
async def registrar_solicitud(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Registra un identificador para cada solicitud y su estado HTTP."""
    request.state.uuid = uuid4()
    request.state.timestamp = datetime.now(HORA).strftime("%Y-%m-%d %H:%M:%S")
    try:
        respuesta = await call_next(request)
    except Exception:
        registro.exception("solicitud=%s error interno", request.state.uuid)
        raise
    registro.info(
        "solicitud=%s %s %s estado=%s",
        request.state.uuid,
        request.method,
        request.url.path,
        respuesta.status_code,
    )
    respuesta.headers["X-Request-ID"] = str(request.state.uuid)
    return respuesta


def detalle_validacion(errores: list[dict]) -> str:
    """Describe campos inválidos en español sin reproducir la entrada."""
    mensajes = []
    for error in errores:
        ubicacion = [str(parte) for parte in error["loc"] if parte != "body"]
        campo = ".".join(ubicacion) or "cuerpo"
        motivo = {
            "missing": "campo obligatorio ausente",
            "int_type": "se esperaba un entero o null",
            "model_type": "se esperaba un objeto JSON",
            "dict_type": "se esperaba un objeto JSON",
            "list_type": "se esperaba un arreglo JSON",
            "too_short": "el arreglo debe tener al menos una fila",
            "too_long": "el arreglo admite hasta 1.000 filas",
            "json_invalid": "JSON inválido",
        }.get(error["type"], "valor inválido")
        mensajes.append(f"{campo}: {motivo}")
    return "; ".join(mensajes)


@app.exception_handler(RequestValidationError)
async def solicitud_invalida(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    """Devuelve un motivo legible para solicitudes con estado 422."""
    detalle = detalle_validacion(error.errors())
    registro.warning(
        "solicitud=%s validación: %s",
        request.state.uuid,
        detalle,
    )
    return JSONResponse(status_code=422, content={"detail": detalle})


@app.get("/health")
def salud() -> Estado:
    """Confirma que la API inició y cargó el archivo del modelo."""
    return Estado(status="ok", model_loaded=True)


@app.post("/predict_one_row")
def predecir_una(
    entrada: EntradaPrediccion,
    request: Request,
) -> ResultadoPrediccion:
    """Predice las ventas de una combinación tienda-producto."""
    uuid = request.state.uuid
    modelo: ServicioPrediccion = request.app.state.modelo
    (valor,) = modelo.predecir([(uuid, entrada)], uuid)
    if valor is None:
        raise HTTPException(500, detail=SALIDA_INVALIDA)
    return ResultadoPrediccion(
        uuid=uuid,
        item_cnt_month=valor,
        timestamp=request.state.timestamp,
    )


@app.post("/predict_multiple_rows")
def predecir_varias(
    filas: TIPO_LOTE,
    request: Request,
) -> list[ResultadoLote]:
    """Predice las filas válidas y conserva el orden y los errores."""
    solicitud = request.state.uuid
    respuesta = []
    validas: list[tuple[UUID, EntradaPrediccion]] = []
    posiciones = []
    for indice, fila in enumerate(filas):
        uuid = uuid4()
        error_fila = None
        try:
            entrada = EntradaPrediccion.model_validate(fila)
        except ValidationError as error:
            error_fila = detalle_validacion(error.errors())
            registro.warning(
                "solicitud=%s uuid=%s validación fila=%s: %s",
                solicitud,
                uuid,
                indice + 1,
                error_fila,
            )
        else:
            validas.append((uuid, entrada))
            posiciones.append(indice)
        respuesta.append(
            ResultadoLote(
                uuid=uuid,
                item_cnt_month=None,
                timestamp=request.state.timestamp,
                error=error_fila,
            )
        )

    if validas:
        modelo: ServicioPrediccion = request.app.state.modelo
        valores = modelo.predecir(validas, solicitud)
        for indice, valor in zip(posiciones, valores):
            if valor is None:
                respuesta[indice].error = SALIDA_INVALIDA
            else:
                respuesta[indice].item_cnt_month = valor
            registro.info(
                "solicitud=%s uuid=%s procesada",
                solicitud,
                respuesta[indice].uuid,
            )
    return respuesta

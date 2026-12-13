"""Comprueba los contratos HTTP y la inferencia con el modelo real."""

from collections.abc import Iterator
from datetime import datetime
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

PAR = {"date_block_num": 34, "shop_id": 25, "item_id": 2252}


@pytest.fixture(scope="module")
def cliente() -> Iterator[TestClient]:
    """Inicia una sola vez la API para toda la batería."""
    with TestClient(app) as prueba:
        yield prueba


def test_salud_y_prediccion(cliente: TestClient) -> None:
    """Comprueba carga del pipeline y el formato de la predicción simple."""
    assert cliente.get("/health").json() == {
        "status": "ok",
        "model_loaded": True,
    }
    respuesta = cliente.post("/predict_one_row", json={**PAR, "extra": True})
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert UUID(datos["uuid"]) == UUID(respuesta.headers["X-Request-ID"])
    datetime.strptime(datos["timestamp"], "%Y-%m-%d %H:%M:%S")
    assert 0 <= datos["item_cnt_month"] <= 20


@pytest.mark.parametrize(
    "entrada",
    [
        {"item_id": 2252, "date_block_num": 34},
        {**PAR, "shop_id": "25"},
        {**PAR, "item_id": False},
        ["mes", "tienda", "producto"],
    ],
)
def test_entrada_invalida(cliente: TestClient, entrada: object) -> None:
    """Rechaza claves ausentes, tipos incorrectos y cuerpos no válidos."""
    respuesta = cliente.post("/predict_one_row", json=entrada)
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"]


def test_nulos_y_valores_raros(cliente: TestClient) -> None:
    """Sigue infiriendo con nulos y valores fuera del dominio."""
    nulos = dict.fromkeys(PAR)
    raros = {"date_block_num": 95, "shop_id": -3, "item_id": 2**35}
    respuesta = cliente.post("/predict_multiple_rows", json=[nulos, raros])
    assert respuesta.status_code == 200
    assert all(fila["error"] is None for fila in respuesta.json())


def test_lote_preserva_orden(cliente: TestClient) -> None:
    """Una fila inválida no altera las predicciones ni su posición."""
    otro = {**PAR, "item_id": 5037}
    casos = [PAR, 7, otro, {**otro, "item_id": "texto"}, PAR]
    respuesta = cliente.post("/predict_multiple_rows", json=casos)
    assert respuesta.status_code == 200
    filas = respuesta.json()
    assert len({fila["uuid"] for fila in filas}) == len(casos)
    assert len({fila["timestamp"] for fila in filas}) == 1
    for indice in (1, 3):
        assert filas[indice]["item_cnt_month"] is None
        assert filas[indice]["error"]
    for indice in (0, 2, 4):
        esperado = cliente.post("/predict_one_row", json=casos[indice])
        assert filas[indice]["error"] is None
        assert (
            filas[indice]["item_cnt_month"]
            == (esperado.json()["item_cnt_month"])
        )


@pytest.mark.parametrize("entrada", [{}, [], [PAR] * 1001])
def test_lote_invalido(cliente: TestClient, entrada: object) -> None:
    """Valida forma y tamaño del cuerpo completo."""
    respuesta = cliente.post("/predict_multiple_rows", json=entrada)
    assert respuesta.status_code == 422


def test_lote_maximo(cliente: TestClient) -> None:
    """Acepta el máximo documentado de mil pares."""
    respuesta = cliente.post("/predict_multiple_rows", json=[PAR] * 1000)
    assert respuesta.status_code == 200
    assert len(respuesta.json()) == 1000


@pytest.mark.parametrize("salida", [np.array([np.inf]), np.array(["texto"])])
def test_salida_invalida(
    cliente: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    salida: np.ndarray,
) -> None:
    """Una predicción inválida devuelve 500 o un error de la fila."""
    modelo = app.state.modelo.estimador
    monkeypatch.setattr(modelo, "predict", lambda claves: salida)
    assert cliente.post("/predict_one_row", json=PAR).status_code == 500
    resultado = cliente.post("/predict_multiple_rows", json=[PAR]).json()[0]
    assert resultado["item_cnt_month"] is None
    assert resultado["error"]

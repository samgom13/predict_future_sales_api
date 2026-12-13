"""Preparación e inferencia con el pipeline publicado en el Proyecto 2."""

import logging
from numbers import Real
from pathlib import Path
from threading import Lock
from uuid import UUID

import joblib
import numpy as np
import pandas as pd
from predict_future_sales.features import (
    CATEGORICAL_COLUMNS,
    KEY_COLUMNS,
    MONTH,
    TEST_MONTH,
    make_panel,
)

from app.esquemas import EntradaPrediccion

registro = logging.getLogger("ventas.api")
ID_DESCONOCIDO = 2**31 - 1


class ServicioPrediccion:
    """Carga el modelo y utiliza sus transformaciones ajustadas."""

    def __init__(self, ruta: Path) -> None:
        self.pipeline = joblib.load(ruta)
        self.caracteristicas = self.pipeline.named_steps["caracteristicas"]
        self.estimador = self.pipeline[1:]
        self.bloqueo = Lock()

        historia = self.caracteristicas.history
        panel = make_panel(historia, range(TEST_MONTH))
        self.tipicos = {
            MONTH: int(panel[MONTH].median()),
            "shop_id": int(panel["shop_id"].mode().iat[0]),
            "item_id": int(panel["item_id"].mode().iat[0]),
        }

        preprocesador = self.pipeline.named_steps["transformaciones"]
        categorias = preprocesador.named_transformers_["categorias"]
        codificador = categorias.named_steps["codificar"]
        self.vistos = {
            columna: set(codigos)
            for columna, codigos in zip(
                CATEGORICAL_COLUMNS,
                codificador.categories_,
                strict=True,
            )
        }

    def predecir(
        self,
        filas: list[tuple[UUID, EntradaPrediccion]],
        solicitud: UUID,
    ) -> list[float | None]:
        """Transforma y predice un conjunto de filas.

        Args:
            filas: Identificador y claves validadas de cada fila.
            solicitud: Identificador de la solicitud HTTP.

        Returns:
            Predicciones válidas; None marca una salida inválida del modelo.
        """
        entradas = [
            self._preparar(entrada, uuid, solicitud) for uuid, entrada in filas
        ]
        tabla = pd.DataFrame(entradas, columns=KEY_COLUMNS)
        with self.bloqueo:
            variables = self.caracteristicas.transform(tabla)
            valores = self.estimador.predict(variables)

        for indice, faltantes in enumerate(variables.isna().to_numpy()):
            uuid = filas[indice][0]
            imputadas = variables.columns[faltantes].tolist()
            if imputadas:
                registro.warning(
                    "solicitud=%s uuid=%s imputadas=%s",
                    solicitud,
                    uuid,
                    ",".join(imputadas),
                )
            for columna in ("item_category_id", "city_id"):
                valor = variables[columna].iat[indice]
                if pd.notna(valor) and valor not in self.vistos[columna]:
                    registro.warning(
                        "solicitud=%s uuid=%s %s=%s no visto",
                        solicitud,
                        uuid,
                        columna,
                        valor,
                    )

        if np.shape(valores) != (len(filas),):
            registro.error(
                "solicitud=%s forma de salida inválida",
                solicitud,
            )
            return [None] * len(filas)

        resultados = []
        for (uuid, _), valor in zip(filas, valores):
            if not isinstance(valor, Real) or not np.isfinite(valor):
                registro.error(
                    "solicitud=%s uuid=%s predicción inválida",
                    solicitud,
                    uuid,
                )
                resultados.append(None)
                continue

            prediccion = float(valor)
            if not 0 <= prediccion <= 20:
                registro.warning(
                    "solicitud=%s uuid=%s predicción fuera de [0,20]: %s",
                    solicitud,
                    uuid,
                    prediccion,
                )
            resultados.append(prediccion)
        return resultados

    def _preparar(
        self,
        entrada: EntradaPrediccion,
        uuid: UUID,
        solicitud: UUID,
    ) -> dict[str, int]:
        """Imputa claves nulas y adapta valores al dominio del pipeline."""
        claves = {}
        for nombre, valor in entrada.model_dump().items():
            if valor is None:
                valor = self.tipicos[nombre]
                registro.warning(
                    "solicitud=%s uuid=%s %s imputado=%s",
                    solicitud,
                    uuid,
                    nombre,
                    valor,
                )
            if nombre == MONTH:
                limite = min(max(valor, 0), TEST_MONTH)
                if limite != valor:
                    registro.warning(
                        "solicitud=%s uuid=%s %s=%s ajustado a %s",
                        solicitud,
                        uuid,
                        nombre,
                        valor,
                        limite,
                    )
                claves[nombre] = limite
                continue
            if valor not in self.vistos[nombre]:
                registro.warning(
                    "solicitud=%s uuid=%s %s=%s no visto",
                    solicitud,
                    uuid,
                    nombre,
                    valor,
                )
            claves[nombre] = (
                valor if 0 <= valor <= ID_DESCONOCIDO else ID_DESCONOCIDO
            )
        return claves

# API de pronóstico de ventas

Proyecto 3 de Product Development, Universidad Galileo. Samuel Gómez y
Luis Zarate. La API reutiliza el pipeline entrenado del
[Proyecto 2](https://github.com/samgom13/PRODUCT-DEVELOPMENT/tree/7aa27614e8f3a9285d94c605f6a5852c8eaed89a)
y sirve predicciones mensuales por tienda y producto a la
[web app](https://github.com/samgom13/predict_future_sales_webapp).

## Instalación

Usa Python 3.13.9 y Git para instalar la dependencia del Proyecto 2, fijada
al commit con el que se generó el pipeline. En PowerShell:

```powershell
git clone https://github.com/samgom13/predict_future_sales_api.git
cd predict_future_sales_api
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copia el archivo `pipeline_completo.pkl` del Proyecto 2 en
`models/pipeline_completo.pkl`, o define `PFS_MODEL_PATH` con su ruta.
Para regenerarlo, sigue las instrucciones del repositorio de investigación
y ejecuta sus notebooks 02, 03 y 04 con los CSV de Kaggle. El archivo
serializado del **Proyecto 2** incluye el histórico agregado que usa la
ingeniería de características. El servicio carga un archivo del equipo
generado o recibido desde ese proyecto.

```powershell
uvicorn app.main:app --reload
```

La API escucha en http://127.0.0.1:8000, con Swagger en
http://127.0.0.1:8000/docs. `GET /health` confirma que el modelo está
disponible. Se carga una vez por proceso al iniciar.

## Entradas

Las tres claves deben estar presentes en cada objeto. Los campos
adicionales se ignoran. La identificación de categorías y los rezagos se
calculan dentro del pipeline según el histórico anterior al mes objetivo.

| Campo | Descripción | Tipo | Valores válidos |
| --- | --- | --- | --- |
| `date_block_num` | Mes a predecir, desde enero de 2013 | Entero o null | 0 a 34 |
| `shop_id` | ID de la tienda en el catálogo | Entero o null | IDs de `shops.csv` |
| `item_id` | ID del producto en el catálogo | Entero o null | IDs de `items.csv` |

Un `null` se imputa antes del pipeline con la mediana entera del mes o la
moda del ID calculada en el panel del ajuste final. La API registra la
imputación, los IDs y categorías no vistos y las predicciones fuera de
0–20. El pipeline admite IDs desconocidos dentro de su rango. Si un ID
cae fuera del rango técnico, se transforma en un código desconocido. Los
meses fuera del horizonte usan el extremo más cercano y quedan en el log,
pues el histórico proporciona rezagos hasta el bloque 34. La web app
limita los formularios al horizonte cubierto y usa catálogos coherentes.

## Ejemplos y respuestas

Predicción individual en PowerShell:

```powershell
$entrada = @{date_block_num=34; shop_id=25; item_id=2252} |
    ConvertTo-Json -Compress
$url = "http://127.0.0.1:8000/predict_one_row"
$entrada | curl.exe -sS -H "Content-Type: application/json" --data-binary "@-" $url
```

También puedes usar el cliente HTTP de PowerShell:

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/predict_one_row" -Method Post `
    -ContentType "application/json" -Body $entrada
```

La salida trae `uuid`, `item_cnt_month` y `timestamp`
(`YYYY-MM-DD HH:MM:SS`, hora de Guatemala). Las respuestas HTTP incluyen
`X-Request-ID` para buscar la solicitud en `logs/api.log`.

`POST /predict_multiple_rows` recibe un arreglo sin clave contenedora,
de 1 a 1.000 filas. Devuelve un resultado por fila, en el mismo orden y
con una marca de tiempo común. Si falla una fila, su predicción es
`null` y se informa el motivo en `error`. En las filas válidas,
`error` es `null`.

Un cuerpo inválido, un campo obligatorio ausente o una clave no entera
dan 422 en la predicción individual. Un resultado inválido del modelo
da 500 en predicción individual y un error de fila en predicción por
lotes. El registro se escribe en `logs/api.log`.

## Pruebas

Con el modelo disponible, ejecuta:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

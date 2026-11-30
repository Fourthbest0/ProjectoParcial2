# Proyecto Parcial 2: Extracción de conocimiento en bases de datos

Código del Proyecto Parcial 2 (UTEQ, grupo IDGS17).
Alumno: Pablo Emanuel Granados Aldana · Docente: M.C.C. Emmanuel Martínez Hernández

Se trabaja con tres bases SQLite: fraude en transacciones con tarjeta, abandono de clientes de una tienda en línea
y estabilidad de una red eléctrica. En cada una se hace el ETL, se revisan las variables y se entrenan tres modelos
(regresión logística, XGBoost y una red neuronal) para contestar las preguntas del proyecto. Las respuestas y las
gráficas explicadas están en el reporte en PDF; aquí está todo el código y los resultados que salen de correrlo.

## Qué hay en la carpeta

```
bases/        aquí van los .db (no se suben a GitHub porque pesan mucho)
data/         lo que deja el ETL: el parquet limpio (no se sube) y un JSON con lo que se limpió
resultados/   por cada base: JSON con los resultados, CSV con las tablas y las gráficas en figuras/
etl_*.py      limpieza y preparación de cada base
run_*.py      gráficas, entrenamiento de los modelos y resultados de cada base
```

Hay un `etl_` y un `run_` por base: `fintech`, `ecommerce` y `smartgrid`.

## Cómo correrlo

Necesita Python 3.10 y unos 16 GB de RAM si se corre con las bases completas. No ocupa GPU.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Después se copian los tres `.db` a la carpeta `bases/` y se corre cada base en dos pasos, siempre desde la raíz del proyecto:

```
python etl_fintech.py
python run_fintech.py

python etl_ecommerce.py
python run_ecommerce.py

python etl_smartgrid.py
python run_smartgrid.py
```

Para probar que todo jala sin esperar, `run_*.py` acepta `--rapido` (tarda un par de minutos) y los `etl_*.py`
aceptan `--bucket 8` para usar solo 1/8 de las filas. Por defecto usan la base completa.

## Qué hace cada script

**etl_\*.py** limpia la base: pasa a NULL los marcadores `-999` y `999999.9` y los valores imposibles, unifica las
categorías que venían escritas de varias formas (por ejemplo `MXN` y `mxn`), quita duplicados, une las tablas, crea
variables nuevas y rellena los nulos con la mediana del entrenamiento. Guarda `data/<base>_clean.parquet` y un
reporte `data/<base>_etl_reporte.json` con todos los conteos.

**run_\*.py** hace las gráficas de cada variable, entrena los tres modelos y guarda todo en `resultados/<base>/`:
las figuras numeradas, un `<base>_resultados.json` con las métricas y las respuestas a las preguntas, y algunos CSV.
Los modelos se entrenan así:

- Regresión logística: máximo 300 iteraciones.
- XGBoost: hasta 1,000 árboles con `learning_rate` de 0.05, y se detiene solo si la validación ya no mejora.
- Red neuronal: 60 épocas, y se queda con los pesos de la época que tuvo la menor pérdida en validación.

El entrenamiento tarda entre 10 y 25 minutos por base (el ETL aparte), casi todo en XGBoost y la red neuronal.

## Cosas a tener en cuenta

- La base de la red eléctrica no trae la clase (Nominal, Elevada, Crítica), así que la saqué del consumo con los
  percentiles 70 y 95 del entrenamiento. El consumo no se usa como variable de entrada para que el modelo no vea la respuesta.
- En fintech el monto mezcla MXN, USD y EUR porque la base no trae tipo de cambio.
- La red neuronal entrena con una muestra de hasta un millón de filas para que no tarde horas.
- Los `.db`, los `.parquet` y los modelos entrenados no están en el repo; se vuelven a generar con los scripts.
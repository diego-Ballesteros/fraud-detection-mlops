# ADR 0014 — La arquitectura de serving

- **Estado:** aceptado
- **Fecha:** 2026-12-08
- **Origen:** decisión del Arquitecto aprobada por el humano; el Ejecutor la transcribe. Son las
  decisiones D4, D7 y D8 de la sección 5.1 de `docs/ROADMAP.md`, aprobadas el 2026-12-08.

---

## Contexto

El Curso IV despliega el modelo del Curso III sin reentrenarlo: el artefacto del ADR 0010, byte
a byte. El enunciado exige el `.pkl` del mejor modelo dentro de la carpeta `/app`
(`docs/ENUNCIADO_CURSO_IV.md`, entregable E5 y punto d.2), y en el Curso III `app/` estaba
reservada para una app que no se construyó (ambigüedad C del enunciado).

Lo que el Arquitecto midió fuera del repositorio al cargar el artefacto (`docs/ROADMAP.md`,
sección 3), y que condiciona las tres decisiones:

- `models/registry.py` importa mlflow, así que la API no puede cargar el modelo a través de él.
- El pickle referencia `DerivedFeatures` y `log1p_non_negative` por nombre: el contenedor
  necesita el paquete instalado, no solo el `.pkl`.
- Con el artefacto tal cual, una columna faltante termina en `KeyError` y un `type` desconocido
  en `ValueError`: los dos serían un error 500 en una API que no valide antes.

## Decisión

### D4 · El artefacto se mueve a `app/model/`

El `.pkl` se **mueve** a `app/model/fraud_detection_pipeline.pkl`. Su ruta se define una sola
vez, en `config.py` (`settings.ARTIFACT_PATH`), y `models/registry.py` la reexporta como
`ARTIFACT_PATH`, para que los scripts, los tests y los notebooks que la importan desde ahí no
cambien.

**Alternativa descartada:** copiarlo. Quedarían dos artefactos que pueden divergir.

### D7 · La lógica de la API vive en el paquete

La lógica de la API vive en `src/fraud_detection/serving/`; `app/main.py` solo la monta.

**Alternativa descartada:** el código en `app/`, fuera de mypy y con menos tests.

### D8 · El contrato de entrada es estricto

La petición a `/predict` tiene exactamente **5 campos**: `step`, `type`, `amount`,
`oldbalanceOrg` y `oldbalanceDest`. Un campo extra, un campo faltante o un `type` desconocido
devuelven **422**. Las features derivadas (`amount_equals_origin_balance`, `hour_sin`,
`hour_cos`) se calculan dentro del `Pipeline`, nunca las envía el cliente; y `nameOrig`,
`nameDest`, `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud` e `isFraud` se rechazan con
422, porque no existen cuando se decide o no son mediciones. El detalle de cada campo está en
`docs/ROADMAP.md`, sección 5.2, y su única fuente de verdad será el esquema Pydantic de
`serving/contract.py`.

**Alternativa descartada:** ignorar los campos extra. Un cliente que envía `newbalanceOrig`
creería que el modelo lo usa.

## Consecuencias

- `serving/` carga el `.pkl` sin importar mlflow y verifica su sha256 contra el del ADR 0010.
  `CLAUDE.md` lo escribe como regla dura: el código de `serving/` no importa mlflow, shap,
  optuna ni evidently, porque la imagen no los tiene (ADR 0015). El turno 6B agrega un test que
  falla si la app los importa.
- D7 y D8 se implementan en el turno 6B; en este turno solo se movió el artefacto.

## D4, medido al aplicarlo (turno 6A, 2026-12-08)

| Medición | Resultado |
|---|---|
| sha256 antes, en `artifacts/fraud_detection_pipeline.pkl` | `41869ee0e5239ca66e0024a10bff4b727cf7ba0a6b6a8087a45da010de5d4ebd`, 512.224 bytes |
| sha256 después, en `app/model/fraud_detection_pipeline.pkl` | Idéntico. Git registra el cambio como un renombre (`R`), no como un archivo nuevo |
| `registry.ARTIFACT_PATH` | Es el mismo objeto que `settings.ARTIFACT_PATH` |
| Tests que cargan el artefacto (`test_drift.py` y `test_registry.py`, con `skipif` si falta el archivo) | Corren y pasan; ninguno se salta |
| Carga con `pickle` en un entorno con solo la base y el grupo `api` | Carga, y predice 1,000000 para la TRANSFER que vacía la cuenta y 0,000055 para el PAYMENT ordinario de `docs/ROADMAP.md`, sección 3 |

`app/.gitkeep` se eliminó: `app/` ya no está vacía, y `tests/test_project_rules.py`, que exige
que `app/` exista, la encuentra en un clon limpio por el `.pkl`.

**Nota de estado (2026-12-08, turno 6B):** D7 y D8 están implementados. La lógica de la API vive en
`src/fraud_detection/serving/` (`contract`, `artifact`, `baseline`, `metrics`, `app`) y
`app/main.py` solo hace `app = create_app()`. El contrato estricto es `serving/contract.py`, con
`extra="forbid"` y la lista de `type` tomada de `data/schema.py`. El test anunciado en
"Consecuencias" es `test_the_app_imports_and_loads_without_the_ml_group`
(`tests/test_serving_artifact.py`): un intérprete nuevo importa la app, la construye y carga el
artefacto y el baseline, y falla si quedan en `sys.modules` mlflow, shap, optuna, evidently o
matplotlib. Su control (`test_the_import_guard_can_fail`) encuentra mlflow al importar
`models.registry`. La identidad del artefacto (nombre y versión del registro, columnas de entrada
y sha256) se define una sola vez, en `config.py`, como `ARTIFACT_PATH`, y `registry` la reexporta.
`serving/artifact.py` verifica el sha256 sobre los bytes **antes** de deserializarlos. Un 422 con
un número no finito terminaba en 500, y se corrigió en el mismo turno (ERR-028). La decisión no
cambia.

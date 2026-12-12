# Fraud Detection MLOps — el detector de fraude, en producción

API REST que sirve el detector de fraude del Curso III (PaySim, un LightGBM dentro de un único
`Pipeline`, **el mismo artefacto byte a byte, sin reentrenar**), empaquetada en una imagen Docker
publicada en Docker Hub, desplegada en Render por un CD de GitHub Actions y monitoreada con
Prometheus, Grafana y Evidently. Proyecto final del Curso IV (MLOps) de la especialización en
Machine Learning Engineering, versión **v2.0.0**.

[![CI](https://github.com/diego-Ballesteros/fraud-detection-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/diego-Ballesteros/fraud-detection-mlops/actions/workflows/ci.yml)
[![CD](https://github.com/diego-Ballesteros/fraud-detection-mlops/actions/workflows/cd.yml/badge.svg)](https://github.com/diego-Ballesteros/fraud-detection-mlops/actions/workflows/cd.yml)

| Qué | Dónde |
|---|---|
| API en Render | https://fraud-detection-api-tv2r.onrender.com |
| Swagger, el contrato interactivo | https://fraud-detection-api-tv2r.onrender.com/docs |
| Salud del servicio (**abrir primero**) | https://fraud-detection-api-tv2r.onrender.com/health |
| Imagen en Docker Hub | https://hub.docker.com/r/diegoballesteros/fraud-detection-api |
| Experimentos de MLflow en DagsHub | https://dagshub.com/diego-Ballesteros/fraud-detection-mlops.mlflow/#/experiments/0 |
| Modelo productivo: `fraud-detection-pipeline`, versión 1, alias `production` | https://dagshub.com/diego-Ballesteros/fraud-detection-mlops.mlflow/#/models/fraud-detection-pipeline |
| Carpeta de monitoreo: configuración y evidencia | [`monitoring/`](monitoring/) |

> [!WARNING]
> **Cold start.** La API corre en la instancia gratuita de Render, que se duerme tras 15 minutos
> sin tráfico y, según la documentación de Render, tarda cerca de un minuto en despertar
> ([ADR 0017](docs/adr/0017-cicd-and-deployment.md)). **Conviene abrir `/health` primero** y
> esperar `{"status":"healthy"}` antes de llamar a `/predict` o abrir `/docs`. Lo medido: en los
> logs de Render, unos 29 s desde *Starting service* hasta *Started server process* a 0,1 de CPU, y
> 0,6 s más hasta *Application startup complete* (ADR 0017); un Prometheus que consultó la
> instancia dormida la vio responder 44 s después ([ADR 0018](docs/adr/0018-monitoring-stack.md),
> verificación del turno 8A). En local, con el contenedor limitado a 0,1 de CPU y la configuración
> de la imagen (`OMP_NUM_THREADS=1`), del `docker run` al primer 200 de `/health` pasan 36,2 ± 2,3 s
> en tres corridas ([ADR 0014](docs/adr/0014-serving-architecture.md), nota del turno 7A). Mientras
> despierta, una petición puede tardar ese tiempo: con `curl` conviene un `--max-time 120`.

## Contenido

- [a · El problema de ML y el flujo del proyecto](#a--el-problema-de-ml-y-el-flujo-del-proyecto)
- [b · Diccionario de features para `/predict`](#b--diccionario-de-features-para-predict)
- [c · Flujo de punta a punta, arquitectura y mejor modelo](#c--flujo-de-punta-a-punta-arquitectura-y-mejor-modelo)
- [d · Stack tecnológico estándar](#d--stack-tecnológico-estándar), de
  [d.1](#d1--control-de-versiones) a [d.6](#d6--métricas-del-modelo-y-de-la-aplicación)
- [Despliegue batch](#despliegue-batch)
- [Cómo reproducir](#cómo-reproducir)
- [e · Conclusiones](#e--conclusiones)
- [Versión: por qué v2.0.0](#versión-por-qué-v200)
- [El README del Curso III y la trazabilidad contra el enunciado](#el-readme-del-curso-iii-y-la-trazabilidad-contra-el-enunciado)

---

## a · El problema de ML y el flujo del proyecto

**Aprendizaje supervisado, clasificación binaria.** Dada una transacción de pagos móviles en el
momento en que se solicita, decidir si es fraude (`isFraud`). Los datos son **PaySim**, un
simulador: cada `step` es una hora, del 1 al 743.

**El corte temporal es ley** ([`docs/ENUNCIADO_CURSO_IV.md`](docs/ENUNCIADO_CURSO_IV.md),
sección 7):

| Periodo | Steps | Transacciones | Fraudes | Para qué |
|---|---|---|---|---|
| Referencia | 1–400 | 5.787.030 | 4.477 (0,0774%) | Entrenar, elegir el umbral, construir el baseline de drift |
| Producción | 401–743 | 575.590 | 3.736 (0,6491%) | Medir: ninguna fila de producción influyó en el modelo, el preprocesamiento, el umbral ni ningún estadístico |

Fuentes: [Model Card](docs/MODEL_CARD.md), sección 1, y EVAL-011 en
[`docs/EVALUATION.md`](docs/EVALUATION.md).

**Por qué la exactitud no sirve.** Un clasificador que responde "nunca es fraude" acierta el 99,92%
de las transacciones de referencia y no detecta ninguna (Model Card, sección 4). La métrica que
decide es el **recall con precisión ≥ 0,99**: cuántos fraudes entran a una cola de revisión en la
que, a lo sumo, una de cada cien alertas es legítima
([ADR 0009](docs/adr/0009-evaluation-design.md)).

**El baseline es una regla.** `type ∈ {TRANSFER, CASH_OUT} ∧ amount > 0 ∧ amount == oldbalanceOrg`
("la transacción se lleva el saldo completo") marca 4.385 transacciones de referencia y **las
4.385 son fraude** ([ADR 0007](docs/adr/0007-simulator-signature-baseline.md)). Es una firma del
simulador, y todo el proyecto se mide contra ella.

**Qué agrega este curso.** El modelo no se reentrena: se despliega el artefacto del Curso III y su
sha256 se verifica al cargarlo ([ADR 0010](docs/adr/0010-chosen-configuration.md),
[ADR 0014](docs/adr/0014-serving-architecture.md)). Lo nuevo es el sistema alrededor: la API, la
imagen, el CI/CD, la nube, el monitoreo y el batch.

**El diagrama de flujo del proyecto:**

```mermaid
flowchart LR
    csv["PaySim CSV<br/>(Kaggle, no versionado)"] --> prep["prepare_data.py<br/>valida y corta en el step 400"]
    prep --> ref["reference.parquet<br/>steps 1-400"]
    prep --> prod["production.parquet<br/>steps 401-743"]
    ref --> train["Curso III: AutoML, evaluación temporal,<br/>umbral e interpretabilidad"]
    train --> mlflow[("MLflow en DagsHub<br/>experimentos y registro")]
    mlflow --> alias["fraud-detection-pipeline v1<br/>alias production"]
    train --> pkl["app/model/fraud_detection_pipeline.pkl"]
    ref --> bjson["build_reference_baseline.py<br/>app/model/reference_baseline.json"]
    pkl --> image["Imagen Docker<br/>CI/CD con GitHub Actions"]
    bjson --> image
    image --> hub[("Docker Hub")]
    hub --> api["API en Render<br/>/predict /health /info"]
    api --> client["Cliente"]
    prod --> sim["simulate_traffic.py"]
    sim --> stack["docker compose<br/>API + Prometheus + Grafana"]
    sim --> evid["Evidently HTML"]
    prod --> batchjob["batch_predict.py<br/>CSV + resumen"]
    pkl --> batchjob
```

---

## b · Diccionario de features para `/predict`

`POST /predict` recibe un objeto JSON con **exactamente cinco campos**: las columnas crudas que lee
el artefacto, todas existentes **antes** de la transacción
([`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md), secciones 1 y 5). El contrato ejecutable es
[`src/fraud_detection/serving/contract.py`](src/fraud_detection/serving/contract.py)
(ADR 0014, D8). Las cuatro primeras columnas de esta tabla salen de su esquema
(`uv run python -m tests.test_readme_dictionary` las imprime), y
[`tests/test_readme_dictionary.py`](tests/test_readme_dictionary.py) falla si dejan de coincidir.

| Campo | Tipo JSON | Restricción | Ejemplo | Qué es | Cómo lo usa el modelo |
|---|---|---|---|---|---|
| `step` | integer | ≥ 1 | `450` | Hora de la simulación en que se solicita la transacción | Hora del día (`step mod 24`) → `hour_sin`, `hour_cos` |
| `type` | string | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT` o `TRANSFER` | `"TRANSFER"` | Tipo de operación | One-hot de los cinco tipos |
| `amount` | number | ≥ 0, finito | `181000.0` | Monto que se pide mover | `log1p` + RobustScaler; entra en la firma |
| `oldbalanceOrg` | number | ≥ 0, finito | `181000.0` | Saldo del origen **antes** de la transacción | `log1p` + RobustScaler; entra en la firma |
| `oldbalanceDest` | number | ≥ 0, finito | `0.0` | Saldo del destino **antes** de la transacción (0 en los merchants) | `log1p` + RobustScaler |

- **Los cinco son obligatorios**, y ningún otro campo se acepta (`extra="forbid"`).
- **Calculadas dentro del `Pipeline`, nunca por el cliente:** `amount_equals_origin_balance` (la
  firma: `amount > 0` y `amount == oldbalanceOrg`), `hour_sin` y `hour_cos`.
- **Rechazadas con 422,** porque no existen cuando se decide o no son mediciones: `nameOrig`,
  `nameDest`, `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud` e `isFraud`. La etiqueta llega
  después, si llega, por `/feedback`.
- **El tipo JSON también es contrato** (`strict=True`): `"step": "450"`, `"step": true` o
  `"step": 450.0` dan 422, no se convierten. Un entero en un campo `number` (`"amount": 181000`) se
  acepta, y da la misma probabilidad que `181000.0`.

### Un ejemplo

```bash
curl -s --max-time 120 -X POST https://fraud-detection-api-tv2r.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"step": 450, "type": "TRANSFER", "amount": 181000.0, "oldbalanceOrg": 181000.0, "oldbalanceDest": 0.0}'
```

En PowerShell, donde `curl` es otro comando:

```powershell
$body = '{"step": 450, "type": "TRANSFER", "amount": 181000.0, "oldbalanceOrg": 181000.0, "oldbalanceDest": 0.0}'
Invoke-RestMethod -Method Post -Uri https://fraud-detection-api-tv2r.onrender.com/predict -ContentType "application/json" -Body $body
```

Respuesta, `200 OK` (medida el 2026-12-12 con la API de `docker compose`, la misma imagen que
corre en Render; el `request_id` cambia en cada petición):

```json
{
  "request_id": "0aad3840-5fc6-4bd9-a4eb-04eb7665c7d5",
  "fraud_probability": 0.9999999999876532,
  "is_fraud": true,
  "threshold": 0.42775088540908546,
  "out_of_reference_fields": [],
  "model": {
    "name": "fraud-detection-pipeline",
    "registry_version": "1",
    "sha256": "41869ee0e5239ca66e0024a10bff4b727cf7ba0a6b6a8087a45da010de5d4ebd"
  }
}
```

**Cómo se lee.** La transferencia vacía la cuenta de origen (`amount == oldbalanceOrg`): es la
firma del fraude del simulador, y el modelo la puntúa casi en 1. `is_fraud` es
`fraud_probability ≥ threshold`, con el umbral fijo del modelo (ADR 0011). `fraud_probability` es
un puntaje, **no una probabilidad calibrada** (Model Card, sección 1).
`out_of_reference_fields` lista los montos que superan el percentil 99,9 de referencia
([ADR 0016](docs/adr/0016-online-drift-signal.md)); aquí ninguno. Un `PAYMENT` ordinario
(`"amount": 9839.64, "oldbalanceOrg": 170136.0`, mismo `step` y `oldbalanceDest`) da
`fraud_probability` 0,0000548 e `is_fraud: false`.

### Los 422

Una petición que no cumple el contrato no llega al modelo. El cuerpo del 422 es el de FastAPI, un
error por campo:

```json
{"detail": [{"type": "extra_forbidden", "loc": ["body", "newbalanceOrig"], "msg": "Extra inputs are not permitted", "input": 0.0}]}
```

| La petición del ejemplo, con… | Código | `type` del error |
|---|---|---|
| un campo extra, `"newbalanceOrig": 0.0` | 422 | `extra_forbidden` |
| la etiqueta, `"isFraud": 1` | 422 | `extra_forbidden` |
| `amount` faltante | 422 | `missing` |
| `"type": "WIRE"` | 422 | `value_error` |
| `"amount": -1.0` | 422 | `greater_than_equal` |
| `"amount": NaN` (el token JSON) | 422 | `finite_number` |
| `"step": "450"` o `"step": true` | 422 | `int_type` |

Medidos el 2026-12-12 con `TestClient` sobre la app real. Un 422 con un número no finito ya no
termina en 500 ([ERR-028](docs/ERRORS_AND_LEARNINGS.md)).

### El contrato de `/feedback`

`POST /feedback` recibe la **etiqueta real diferida** de una predicción pasada y devuelve en qué
celda de la matriz de confusión cayó, al umbral de la API (ADR 0014, nota del turno 8B). Su contrato
es `FeedbackRequest`, en el mismo módulo, también estricto:

| Campo | Tipo JSON | Restricción | Qué es |
|---|---|---|---|
| `request_id` | string | Un UUID en texto; el que devolvió `POST /predict` | La predicción a la que corresponde la etiqueta |
| `is_fraud` | boolean | Solo `true` o `false`: `1` da 422 | Si la transacción era fraude de verdad |

```json
POST /feedback
{"request_id": "0aad3840-5fc6-4bd9-a4eb-04eb7665c7d5", "is_fraud": true}

200 OK
{"request_id": "0aad3840-5fc6-4bd9-a4eb-04eb7665c7d5", "outcome": "tp", "predicted_is_fraud": true, "is_fraud": true}
```

| Código | Cuándo |
|---|---|
| 200 | `outcome` es `tp`, `fp`, `fn` o `tn`, y cuenta en `prediction_feedback_total{outcome}` |
| 404 | Esta instancia no emitió ese `request_id`, o ya lo descartó: guarda las últimas 100.000 predicciones, en memoria, y un reinicio las olvida |
| 409 | Esa predicción ya recibió su etiqueta: cuenta una sola vez |
| 422 | El cuerpo no cumple el contrato |
| 503 | Antes de que el modelo termine de cargar |

**Sin autenticación**, y es una limitación declarada (ADR 0014, nota del turno 8B): la mitiga que
solo acepta un `request_id` que la misma instancia emitió, una vez. En este proyecto, el único que
manda etiquetas es el simulador.

### Los demás endpoints

| Método y ruta | Qué devuelve |
|---|---|
| `GET /` (y `HEAD`) | Estado y links a `/docs`, `/health` e `/info`. Render sondea con `HEAD /` al arrancar ([ERR-030](docs/ERRORS_AND_LEARNINGS.md)) |
| `GET /health` (y `HEAD`) | `{"status": "healthy"}` con el modelo cargado; 503 antes |
| `GET /info` | El artefacto (nombre, versión del registro, sha256, algoritmo, bytes), el umbral, los campos de entrada, las features derivadas, la versión de la app (`2.0.0`), el commit (`git_sha`) y el tag de la imagen |
| `GET /monitor` | El resumen JSON al estilo del Lab 10: predicciones, drift y su porcentaje esperado, alertas de fraude, etiquetas recibidas, recall y precisión en línea |
| `GET /metrics` | Las métricas en formato Prometheus (sección d.6). El Lab 10 las expone en `/prometheus` y un JSON en `/metrics`; aquí `/metrics` sigue la convención de Prometheus y el JSON del laboratorio vive en `/monitor` |
| `GET /docs` | Swagger, generado por FastAPI desde el mismo contrato |

---

## c · Flujo de punta a punta, arquitectura y mejor modelo

### Flujo de punta a punta

1. **El modelo.** El Curso III eligió y ajustó el `Pipeline` sobre la referencia, lo registró en el
   Model Registry de MLflow en DagsHub como `fraud-detection-pipeline` versión 1 (ADR 0010), y la
   fase 8 le puso el alias `production`, con las etiquetas de despliegue (plataforma, URL e
   imagen), releído por el alias (ADR 0018, nota del turno 8C; `scripts/promote_model.py`).
2. **El artefacto.** Ese `Pipeline` serializado vive en `app/model/` con su sha256 (sección d.2),
   junto al baseline del drift en línea.
3. **La integración.** Cada fase entra a `develop` por PR, con el CI en verde; `develop` entra a
   `main` por PR (sección d.1).
4. **La entrega.** El push a `main` dispara el CD: construye la imagen, la somete a 20
   verificaciones, publica **esa misma imagen** en Docker Hub, llama al deploy hook de Render con
   su tag y no termina hasta que la URL pública reporta el commit y pasa el smoke test (sección
   d.5).
5. **El servicio.** Render corre la imagen. Al arrancar, la API verifica el sha256 del `.pkl`
   **antes** de deserializarlo y lo carga una vez. Cada petición se valida con el contrato, se
   puntúa con el `Pipeline` entero (ninguna transformación se reimplementa fuera de él), se compara
   con el umbral fijo, se marca si está fuera de referencia y se cuenta en las métricas.
6. **El monitoreo.** Prometheus recolecta `/metrics`, Grafana lo muestra y Evidently compara las
   peticiones contra la referencia; `/feedback` recibe las etiquetas diferidas (sección d.6).
7. **El batch.** `scripts/batch_predict.py` puntúa producción por lotes con el mismo artefacto y el
   mismo umbral ([Despliegue batch](#despliegue-batch)).

### Arquitectura

```mermaid
flowchart TB
    subgraph github["GitHub"]
        repo["Repositorio<br/>feature/* → develop → main"]
        ci["CI · ci.yml<br/>Lint, types and tests<br/>Container image"]
        cd["CD · cd.yml<br/>job image → job deploy"]
    end
    subgraph registries["Registros"]
        hub[("Docker Hub<br/>fraud-detection-api<br/>tags sha-commit, latest, vX.Y.Z")]
        dagshub[("DagsHub · MLflow<br/>fraud-detection-pipeline v1<br/>alias production<br/>mismo sha256 que app/model")]
    end
    subgraph cloud["Render · instancia Free"]
        api["FastAPI + uvicorn<br/>app/model/fraud_detection_pipeline.pkl<br/>/predict /feedback /health /info /monitor /metrics /docs"]
    end
    subgraph localstack["Monitoreo local · docker compose"]
        capi["api:8000<br/>la misma imagen"]
        prom["Prometheus v3.16.0"]
        graf["Grafana 13.4.0"]
        sim["simulate_traffic.py"]
        evid["run_online_drift_report.py<br/>Evidently HTML"]
    end
    repo -->|"pull_request y push"| ci
    repo -->|"push a main o tag v*"| cd
    cd -->|"docker push"| hub
    cd -->|"deploy hook con imgURL"| api
    hub -->|"pull del tag del commit"| api
    cd -->|"espera /info y smoke test"| api
    client["Cliente"] -->|"POST /predict"| api
    sim -->|"POST /predict y /feedback"| capi
    prom -->|"scrape /metrics cada 15 s"| capi
    graf -->|"PromQL"| prom
    sim -->|"log local"| evid
```

La API de Render y la de `docker compose` son **la misma imagen**: un defecto que se ve en local es
un defecto de la imagen (ADR 0018). El monitoreo continuo corre en local; el job de Prometheus que
consulta Render (`fastapi-render`) se activa solo para capturar evidencia, porque mantener
despierta de forma artificial una instancia gratuita va contra el uso esperado de Render (ADR 0018).

### El mejor modelo

**Cuál.** Un **LightGBM** (98 árboles, tasa de aprendizaje 0,0270, 56 hojas, profundidad 7,
`min_child_samples` 249, `reg_lambda` 0,0100, `scale_pos_weight` 34,89) dentro de un único
`Pipeline` con su preprocesamiento ([ADR 0008](docs/adr/0008-preprocessing-pipeline.md)): el
ensayo 5 de la búsqueda con el algoritmo como hiperparámetro (EVAL-009,
[ADR 0010](docs/adr/0010-chosen-configuration.md)).

**Por qué.** En la validación temporal sobre referencia (5 folds, steps 201–400), su recall con
precisión ≥ 0,99 es **0,9970 ± 0,0036**, contra 0,9788 ± 0,0101 de la regla (EVAL-009, EVAL-005).
Cuatro configuraciones empataron a menos de 0,005 del mejor punto, y la regla de desempate,
escrita antes de leer resultados, eligió la más barata de ajustar: 59 s contra 625–960 s de los
Random Forest (ADR 0010). Con tres semillas más, el recall por fold no se mueve (EVAL-010). La
búsqueda se cortó en 8 de 150 ensayos por presión de memoria, y eso queda escrito.

**Sobre producción, que no vio** (EVAL-011), al umbral fijo:

| Steps 401–743, 575.590 filas, 3.736 fraudes | Modelo | Regla (baseline) |
|---|---|---|
| Recall | **0,9976** (3.727) | 0,9724 (3.633) |
| Precisión | **0,9997** (una legítima en 14 días) | 1,000 |
| Recall por día, 14 ventanas completas, media ± desviación | 0,9978 ± 0,0025 | 0,9736 ± 0,0173 |

El modelo no se degradó: su recall fuera de muestra es el de la validación temporal, y el criterio
de degradación declarado antes de medir no dio alerta. La precisión subió porque la prevalencia de
producción es 8,4 veces la de referencia, no porque el modelo mejorara (Model Card, sección 5).

**Su umbral: `0.42775088540908546`** ([ADR 0011](docs/adr/0011-interpretability-design.md)). Es el
que elige la métrica de decisión, recall con precisión ≥ 0,99, sobre los puntajes del artefacto en
las 5.787.030 filas de referencia: in-sample, y por eso optimista en referencia. 0,5 se descartó
porque con `scale_pos_weight` 34,9 el puntaje no está calibrado. En producción se aplica fijo, y la
API usa el mismo (`monitoring/performance.py`, `OPERATING_THRESHOLD`).

**Su limitación principal: la firma del simulador** ([ADR 0007](docs/adr/0007-simulator-signature-baseline.md)).
El modelo se apoya en `amount == oldbalanceOrg`: sin esa bandera ni `oldbalanceOrg`, el mismo
modelo no alcanza precisión 0,99 —ni 0,50— en ninguno de los 5 folds, y su recall de decisión pasa
de 0,9970 a 0 (EVAL-013). En PaySim ninguna transacción legítima vacía una cuenta al centavo; en
datos reales habría transferencias legítimas por el saldo completo, y la firma dejaría de ser
exclusiva del fraude. **Nada de este desempeño transfiere a datos reales sin revalidación**
([Model Card](docs/MODEL_CARD.md), sección 3). El control positivo del monitoreo lo muestra en
vivo: multiplicar `amount` por 10 rompe la firma, y el recall en línea cae de 1,000 a 0,056
(sección d.6).

---

## d · Stack tecnológico estándar

Un stack para que un modelo pase de un merge a producción sin pasos manuales: cada pieza está
declarada en archivos versionados, y cada paso del camino tiene una verificación que puede fallar.

### d.1 · Control de versiones

**Git y GitHub, con GitHub Flow y una rama de integración persistente, `develop`**
([`docs/GIT_STRATEGY.md`](docs/GIT_STRATEGY.md)):

- Una rama por fase, `feature/NN-nombre`, que sale de `develop` y vuelve por pull request.
- Merge commit siempre, nunca squash: el historial es evidencia evaluada.
- `develop` entra a `main` por PR cuando hay algo que desplegar, y **cada merge a `main`
  despliega**. `main` está protegida y exige en verde los dos checks del CI, *Lint, types and
  tests* y *Container image*.
- Commits con Conventional Commits, en inglés.
- Las versiones son tags anotados sobre `main`, con su GitHub Release: `v1.0.0` cerró el Curso III
  y `v2.0.0` cierra este (sección [Versión](#versión-por-qué-v200)).

Las fases del Curso IV en el historial (`git log --graph`): PR #18 (`feature/06-serving`), #19
(`feature/07-cicd-deploy`), #20 (`develop` → `main`, el primer merge a `main` con el CD), #21
(`feature/08-monitoring`) y #22 (`develop` → `main`, el commit `f28328f` que hoy corre en Render).
Este README entra con `feature/09-closing`.

### d.2 · `/app`: el `.pkl` del mejor modelo, y el despliegue desde ahí

```
app/
├── main.py                              ← app = create_app(): solo monta la API
└── model/
    ├── fraud_detection_pipeline.pkl     ← el mejor modelo
    └── reference_baseline.json          ← el baseline del drift en línea
```

| Archivo | Qué es |
|---|---|
| `app/model/fraud_detection_pipeline.pkl` | El `Pipeline` completo (preprocesamiento + LightGBM): **512.224 bytes, sha256 `41869ee0e5239ca66e0024a10bff4b727cf7ba0a6b6a8087a45da010de5d4ebd`** (ADR 0010; verificado otra vez con `sha256sum` el 2026-12-12). Es la versión 1 del registro. Se movió desde `artifacts/` con `git mv`, sin cambiar un byte (ADR 0014, D4) |
| `app/model/reference_baseline.json` | El equivalente al `baseline.pkl` del Lab 10, en JSON: el percentil 99,9 de `amount`, `oldbalanceOrg` y `oldbalanceDest` sobre la referencia, y la tasa esperada de la regla de drift, 0,2827%. Lo escribe `scripts/build_reference_baseline.py`, que lee solo la referencia (ADR 0016) |
| `app/main.py` | `app = create_app()`. La lógica vive en `src/fraud_detection/serving/`, bajo mypy y con tests (ADR 0014, D7) |

**Los pasos de despliegue desde `/app`:**

1. **Una sola ruta.** `settings.ARTIFACT_PATH` (en `config.py`) apunta al `.pkl`; la API, el batch,
   los scripts y los notebooks lo cargan de ahí. No hay una segunda copia.
2. **La imagen.** El `Dockerfile` copia `app/` y `src/` e instala el paquete en modo editable bajo
   `/app`, así que dentro del contenedor el artefacto está en
   `/app/app/model/fraud_detection_pipeline.pkl` (verificado en el CD, sección d.5).
3. **La carga.** Al arrancar, `serving/artifact.py` calcula el sha256 de los bytes y lo compara con
   el declarado **antes** de deserializar: si no coincide, la API no arranca. No importa mlflow:
   la imagen no lo tiene (ADR 0015).
4. **La prueba.** `scripts/smoke_test_api.py` calcula el sha256 del `.pkl` de su propio checkout y
   exige que `/info` reporte el mismo: así prueba que la API sirve el artefacto del repositorio.
5. **La entrega.** El CD publica la imagen en Docker Hub y Render la despliega (sección d.5).

### d.3 · Infraestructura como código y herramientas de despliegue

| Archivo | Qué declara |
|---|---|
| [`Dockerfile`](Dockerfile) | La imagen, en dos etapas sobre `python:3.11-slim`: `uv` 0.13.1 instala solo la base y el grupo `api` desde `uv.lock`; `libgomp1`, que LightGBM necesita; `OMP_NUM_THREADS=1`; usuario no root (uid 10001); `HEALTHCHECK` contra `/health`; el puerto de `PORT`, como lo inyecta Render (ADR 0014) |
| [`.dockerignore`](.dockerignore) | Qué no entra al contexto del build: datos, `.env`, `.venv/`, notebooks, reportes, `monitoring/` |
| [`docker-compose.yml`](docker-compose.yml) | El stack local: `api` (la misma imagen), `prometheus` y `grafana`, con healthchecks, orden de arranque y puertos solo en `127.0.0.1` (ADR 0018) |
| [`monitoring/prometheus/`](monitoring/prometheus/) | `prometheus.yml`, el job `fastapi` cada 15 s; `prometheus.render.yml`, el mismo más el job `fastapi-render` para capturar evidencia |
| [`monitoring/grafana/`](monitoring/grafana/) | Grafana como código: el datasource y el proveedor de dashboards en `provisioning/`, y el dashboard en `dashboards/fraud-api.json`. `docker compose up` lo deja listo sin clics |
| [`.github/workflows/`](.github/workflows/) y [`.github/scripts/`](.github/scripts/) | El pipeline como código: `ci.yml` y `cd.yml`, y la lógica de sus pasos en `container_checks.sh` y `render_deploy.sh` |
| [`pyproject.toml`](pyproject.toml) y [`uv.lock`](uv.lock) | El entorno: dependencias por grupos (base, `ml`, `api`, `dev`) y un solo lock con las versiones exactas ([ADR 0015](docs/adr/0015-dependency-groups.md)) |
| [`Taskfile.yml`](Taskfile.yml) | Atajos opcionales: `task check`, `task docker-build`, `task docker-run` |

**Las herramientas de despliegue:** Docker y Docker Compose para construir y correr; Docker Hub
como registro; GitHub Actions como orquestador; Render como servicio de imagen
(*image-backed service*), redesplegado por su deploy hook.

**Lo que no es código: el servicio de Render.** Se creó una vez, a mano, en el panel de Render
(*New → Web Service → Existing image*, instancia Free, health check `/health`;
[`docs/ROADMAP.md`](docs/ROADMAP.md), sección 9, fase 7). **`render.yaml`, el Blueprint que lo
habría declarado como código, no se hizo: quedó recortado por la regla de corte** del ROADMAP
(sección 9, tercero en el orden de sacrificio), que pone la API en Render, el CD con deploy hook y
el monitoreo con capturas por delante. Kubernetes, visto en clase, quedó fuera de alcance: el
enunciado no lo pide.

### d.4 · Librerías, frameworks y servicios de nube

Las versiones de Python son las de `uv.lock`; las de las imágenes, las de `docker-compose.yml` y el
`Dockerfile`; las de las acciones, las de los workflows.

| Capa | Herramienta | Versión | Papel |
|---|---|---|---|
| Lenguaje | Python | 3.11 (`python:3.11-slim` en la imagen) | Todo el proyecto |
| Entorno y paquetes | uv | 0.13.1 | Un solo `uv.lock`; la imagen instala solo la base y el grupo `api` |
| API | FastAPI · uvicorn | 0.146.0 · 0.54.0 | El servicio REST y Swagger; el servidor ASGI |
| Contrato | Pydantic · pydantic-settings | 2.14.1 · 2.16.0 | La validación estricta de las peticiones; la configuración |
| Métricas | prometheus-client | 0.26.0 | `/metrics`, en un `CollectorRegistry` propio |
| Modelo | scikit-learn · LightGBM | 1.9.1 · 4.7.0 | El `Pipeline` del Curso III |
| Datos | pandas · pyarrow · numpy | 2.3.3 · 25.0.1 · 2.4.6 | Carga del artefacto y de los parquet (numpy 2.3.5 solo en macOS x86_64) |
| Drift | Evidently | 0.7.23 | Los reportes HTML; grupo `ml`, no está en la imagen |
| Experimentos | MLflow sobre DagsHub | 3.17.1 | Tracking, Model Registry y alias `production`; grupo `ml` |
| Curso III | Optuna · SHAP | 5.0.0 · 0.51.0 | La búsqueda y la interpretabilidad; grupo `ml` |
| Observabilidad | Prometheus · Grafana | v3.16.0 · 13.4.0 | Recolección y dashboard, con tag exacto ([ADR 0018](docs/adr/0018-monitoring-stack.md)) |
| Contenedores | Docker · Docker Compose | motor 29.10.1 · Compose v5.8.1 en la máquina de desarrollo (ADR 0018) | Imagen multi-stage y stack local |
| CI/CD | GitHub Actions | `actions/checkout@v7`, `astral-sh/setup-uv@v10.3.0`, `docker/login-action@v4` | `ci.yml` y `cd.yml` |
| Registro de imágenes | Docker Hub | — | `diegoballesteros/fraud-detection-api`: tags `sha-<commit>`, `latest` y `vX.Y.Z` |
| Nube | Render, instancia Free | — | 512 MB de RAM, 0,1 de CPU; servicio de imagen con deploy hook (ADR 0017) |
| Calidad | ruff · mypy · pytest · pre-commit | 0.17.1 · 2.4.0 · 9.1.1 · 4.7.0 | Las mismas del CI |

**La imagen no carga lo que no necesita.** En el CD, `import mlflow`, `shap`, `optuna`,
`evidently` y `matplotlib` fallan dentro de la imagen, y `import lightgbm` funciona (sección d.5).
Un test de la suite falla si la app importa alguno de esos cinco
(`tests/test_serving_artifact.py`).

### d.5 · Solución de CI/CD

**GitHub Actions**, con dos workflows. El "webhook" del stack es el **deploy hook de Render**, que
el CD llama con el tag exacto de la imagen; los eventos de GitHub (pull request, push, tag) son los
que disparan los workflows ([ADR 0017](docs/adr/0017-cicd-and-deployment.md)).

```mermaid
flowchart LR
    pr["pull_request<br/>o push a develop o main"] --> quality
    pr --> container
    subgraph ciwf["CI · ci.yml"]
        quality["Lint, types and tests<br/>uv sync --locked, ruff,<br/>ruff format --check, mypy, pytest"]
        container["Container image<br/>build, inspect, start, memory,<br/>smoke, smoke-negative, port, health"]
    end
    trigger["push a main, tag v*<br/>o workflow_dispatch"] --> image
    subgraph cdwf["CD · cd.yml"]
        image["job image<br/>build con GIT_SHA, las mismas verificaciones;<br/>solo main o v*: push a Docker Hub"]
        deploy["job deploy<br/>deploy hook con imgURL, espera /info<br/>con el commit, smoke contra la URL"]
        image --> deploy
    end
    image -->|"sha-commit y latest"| hub[("Docker Hub")]
    deploy -->|"POST al deploy hook"| render["Render"]
    hub -->|"pull de esa imagen"| render
```

| Workflow | Qué lo dispara | Qué hace | Dónde despliega |
|---|---|---|---|
| **CI** (`ci.yml`) | Todo pull request, sin filtro de rama, y los push a `develop` y `main` | *Lint, types and tests*: `uv sync --locked`, ruff, `ruff format --check`, mypy y pytest. *Container image*, en paralelo: construye la imagen sin publicarla y la verifica con `container_checks.sh` | En ningún lado: es la compuerta de los PRs |
| **CD** (`cd.yml`) | Push a `main`, tags `v*` y `workflow_dispatch`. Una corrida a la vez, en orden, ninguna cancelada (`queue: max`) | Job `image`: build con el commit, las mismas verificaciones del CI y, solo si pasan y la ref es `main` o un tag `v*`, push de **esa misma imagen** como `sha-<7>` y `latest` (y `vX.Y.Z` en un tag). Job `deploy`: deploy hook de Render con `imgURL` = esa imagen, espera hasta que `/info` reporte el commit (límite 600 s) y corre `smoke_test_api.py` contra la URL pública | Docker Hub y Render |

**Las cifras reales: la corrida del CD del commit `f28328f`**, el merge de `develop` a `main` que
hoy corre en Render (resumen de los jobs `image` y `deploy`):

| Job `image` | Resultado |
|---|---|
| Imagen publicada | `docker.io/diegoballesteros/fraud-detection-api:sha-f28328f` y `:latest`, el mismo digest `sha256:5528dc898d19e8c928c684e499415818a55fa2a45c3a5db8f098095ebaf52bf8` |
| Tamaño sin comprimir (suma de las capas) | 715,4 MB (682,3 MiB) |
| Tamaño comprimido (`docker save \| gzip`) | 213,6 MB |
| Tiempo de build | 32,9 s |
| Del `docker run` al primer 200 de `/health` | 1,8 s |
| RSS del proceso (`VmRSS` del PID 1), en reposo y tras 200 predicciones | 217,6 y 220,6 MiB, contra los 512 MB de Render |
| Verificaciones | **20 de 20**: la imagen construye; `ROOT_DIR` es `/app` y el artefacto existe; mlflow, shap, optuna, evidently y matplotlib no importan; el uid no es 0 (10001); lightgbm 4.7.0 importa y `libgomp.so.1` resuelve; el primer 200 de `/health`; 200 predicciones con 200; RSS bajo 512 MiB en los dos momentos; smoke en el puerto 8000 con el commit; **control negativo**: con un commit falso el smoke sale con 1; smoke con `PORT=10000`; `HEALTHCHECK` *healthy* en los dos contenedores |

| Job `deploy` | Resultado |
|---|---|
| Deploy hook | HTTP 200: Render aceptó la imagen |
| Del deploy hook a `/info` reportando `git_sha` `f28328f` | **43,3 s** (límite 600 s) |
| Smoke test contra `https://fraud-detection-api-tv2r.onrender.com` | Pasa todas las verificaciones, con `git_sha` `f28328f` |

**El smoke test** ([`scripts/smoke_test_api.py`](scripts/smoke_test_api.py)) usa solo la librería
estándar, para correr en el runner sin instalar el proyecto, y para en la primera falla: `/health`
responde 200 (espera hasta 120 s, por el cold start); `/info` reporta el sha256 del `.pkl` del
checkout y, si se pide, el commit; la TRANSFER que vacía la cuenta es fraude y el PAYMENT ordinario
no; un campo extra y un monto NaN dan 422; `/metrics` expone `prediction_requests_total` y
`prediction_drift_total`.

| Configuración en GitHub | Tipo | Para qué |
|---|---|---|
| `DOCKERHUB_USERNAME` | Variable | El nombre de la imagen y el login |
| `DOCKERHUB_TOKEN` | **Secret** | El push a Docker Hub |
| `RENDER_DEPLOY_HOOK_URL` | **Secret** | El deploy hook: quien tiene la URL, despliega. El script nunca la imprime |
| `RENDER_SERVICE_URL` | Variable | La espera, el smoke test y el resumen |

### d.6 · Métricas del modelo y de la aplicación

La API publica en `/metrics` un catálogo propio, en un `CollectorRegistry` propio
([`src/fraud_detection/serving/metrics.py`](src/fraud_detection/serving/metrics.py); catálogo
completo en [`docs/ROADMAP.md`](docs/ROADMAP.md), sección 5.4). Las dos familias se ven en filas
distintas del dashboard:

| Familia | Métricas | Herramienta | Dónde se ve |
|---|---|---|---|
| **Aplicación** | `http_requests_total{method,path,status}`, `http_request_duration_seconds` (p50 y p95), `prediction_latency_seconds`, `process_cpu_seconds_total`, `process_resident_memory_bytes`, `model_info{registry_version,sha256,git_sha}` | Prometheus → Grafana | Fila *Aplicación*: peticiones por segundo, latencia, errores por código, RSS contra 512 MiB, qué artefacto y qué commit corren |
| **Modelo, en línea y sin etiquetas** | `prediction_requests_total`, `prediction_drift_total` junto a `prediction_drift_expected_ratio`, `fraud_alerts_total`, `prediction_score` (histograma alrededor del umbral) | Prometheus → Grafana; `/monitor` | Filas *Lab 10* (los tres gauges de la captura del enunciado) y *Modelo*: tasa de alertas, drift observado contra esperado, distribución del score |
| **Modelo, con etiquetas diferidas** | `prediction_feedback_total{outcome}` (tp, fp, fn, tn), desde `/feedback` | Prometheus → Grafana; `/monitor` | Fila *Modelo*: recall y precisión en línea |
| **Datos, por lotes** | Drift por columna de las peticiones contra una muestra de referencia | Evidently | Los HTML de [`reports/deliverables/`](reports/deliverables/) |
| **Modelo, por lotes con etiquetas** | Recall y precisión al umbral, con la regla al lado | `batch_predict.py`; Evidently (Curso III) | `batch_summary.json` y `monitoring_report.html` |

**`prediction_drift_total` no es la regla del Lab 10.** Cuenta las peticiones con algún monto sobre
el percentil 99,9 de referencia, y se lee contra la tasa que la propia regla produce sobre la
referencia: **0,2827%** (ADR 0016). La regla del laboratorio, la distancia a la media mayor que 0,2,
marca 53 de 59 peticiones en la captura del enunciado: un contador que marca casi todo no distingue
nada.

#### La evidencia

Todo se capturó con el stack de `docker compose` y dos corridas del simulador, de 3.000 filas de
producción cada una (las mismas, en el mismo orden), contra `http://localhost:8000`: **A**, tráfico
real; **B**, el control positivo, con `amount` ×10 desde la mitad, **un desplazamiento sintético**
([`docs/analysis/online_monitoring.md`](docs/analysis/online_monitoring.md), sección 0). Cómo
reproducir cada captura está en [`monitoring/README.md`](monitoring/README.md). Los ejes de Grafana
están en hora local, UTC−5.

**Prometheus: las dos consultas del enunciado**, con `job="fastapi"`, después de las dos corridas.

![Prometheus: prediction_requests_total](monitoring/evidence/prometheus_requests.png)

![Prometheus: prediction_drift_total](monitoring/evidence/prometheus_drift.png)

`prediction_requests_total` es 6.000, las dos corridas; `prediction_drift_total` es 48 = 9 de A + 39
de B. Coinciden con lo que contaron el simulador y `/monitor`: la API no se reinició entre las dos
corridas (online_monitoring, sección 0).

**Grafana, corrida A: tráfico real de producción.**

![Grafana: corrida A, filas Lab 10 y Modelo](monitoring/evidence/grafana_traffic.png)

El drift observado queda plano en 0,30% (9 de 3.000), pegado a la esperada, 0,2827%: su intervalo de
95% (0,158%–0,569%) la contiene, y 9 marcas en 3.000 peticiones es lo que la referencia misma produce
(se esperan 8,5). La tasa de alertas es 0,867% (26 de 3.000), y su intervalo contiene la de
producción entera, 0,648%. El score separa sin zona gris: 2.974 legítimas debajo de 0,05 y 26 fraudes
encima de 0,999. **La subida de la tasa de alertas al final no es un evento**: el primer 30% de la
corrida no tiene ningún fraude (los steps 401 a 406 son casi todo volumen legítimo), y la ventana de 5
minutos del panel termina conteniendo solo la cola (online_monitoring, secciones 1.1, 1.3 y 3).

![Grafana: corrida A, filas Modelo y Aplicación](monitoring/evidence/grafana_application.png)

Recall y precisión en línea, 100% de 26 fraudes y de 26 alertas, con las etiquetas que el simulador
manda a `/feedback`. Es consistente con el modelo, pero con 26 fraudes el intervalo del recall baja
hasta 0,871: no distingue 0,997 de 0,9 (online_monitoring, sección 1.4). La aplicación: el pico de
50 peticiones por segundo, ningún error 4xx ni 5xx y el RSS en unos 200 MiB, lejos de la línea de
512 MiB (`monitoring/README.md`).

**Grafana, corrida B: el control positivo, `amount` ×10 desde la mitad.**

![Grafana: corrida B, drift y alertas](monitoring/evidence/grafana_positive_control.png)

El detector por petición dispara en la columna correcta: la mitad desplazada sale marcada 2,400% (36
de 1.500), **8,49 veces la esperada**, con un intervalo de 95% (1,739%–3,305%) entero por encima de
5 veces la esperada. Los gauges muestran 6.000 y 48 porque acumulan desde el arranque de la API
(online_monitoring, secciones 1.1 y 2).

![Grafana: corrida B, recall y precisión en línea](monitoring/evidence/grafana_positive_control_quality.png)

El recall en línea cae a 34,6% de 26 fraudes, y en la mitad desplazada a **0,056 (1 de 18)**. **No es
degradación del modelo:** son las mismas filas que en A salieron 18 de 18. Multiplicar `amount` por
10 rompe la firma `amount == oldbalanceOrg`, y el modelo lee esas filas como lo que parecen,
transacciones sin la firma del fraude de PaySim. Es la limitación de la sección c, vista en vivo
(online_monitoring, sección 2).

**Evidently: los reportes HTML y sus capturas** (el enunciado acepta el HTML del laboratorio,
ambigüedad E). GitHub no muestra los HTML renderizados: se descargan y se abren en el navegador.
Las dos capturas son la tabla *Data Drift Summary* de los dos reportes en línea.

| Reporte | Captura | Qué compara | Columnas con drift |
|---|---|---|---|
| [`online_drift_report.html`](reports/deliverables/online_drift_report.html) | [`evidently_online_drift.png`](monitoring/evidence/evidently_online_drift.png) | Las 3.000 peticiones de A contra 100.000 filas de referencia, puntuadas con el mismo artefacto | `hour` (Jensen-Shannon 0,199) y `score` (Wasserstein normalizada 0,272) |
| [`online_drift_report_shift.html`](reports/deliverables/online_drift_report_shift.html) | [`evidently_positive_control.png`](monitoring/evidence/evidently_positive_control.png) | Las 1.500 filas desplazadas de B, el control positivo | `amount` (2,747, 27 veces el umbral de 0,1), `hour` y `score` |
| [`monitoring_report.html`](reports/deliverables/monitoring_report.html) | — | Del Curso III: producción entera contra referencia, con etiquetas | Ver [`docs/analysis/monitoring.md`](docs/analysis/monitoring.md) |

![Evidently: corrida A, tráfico real](monitoring/evidence/evidently_online_drift.png)

Corrida A: 2 de 6 columnas con drift, `score` (0,272) y `hour` (0,199); montos, saldos y tipo, no
(de 0,024 a 0,050). Evidently declara "Dataset Drift is NOT detected": su regla de conjunto pide
que derive la mitad de las columnas, y aquí deriva un tercio.

![Evidently: corrida B, la mitad desplazada](monitoring/evidence/evidently_positive_control.png)

La mitad desplazada de B: 3 de 6, y **`amount` encabeza la tabla con 2,747**, la columna que el
control desplazó; `hour` (0,158) y `score` (0,107) siguen detrás. Con la mitad de las columnas,
Evidently declara "Dataset Drift is detected".

**Cómo se leen** (online_monitoring, sección 1.2). Montos, saldos y tipos no se movieron en A
(distancias de 0,024 a 0,050). **La hora driftea por el tráfico legítimo**, igual entre las legítimas
solas (0,200): en este simulador el volumen legítimo se corre de hora, y una alerta sobre la hora
dispararía en cada lote. **El score driftea por la mezcla de clases, no por el modelo**: entre las
legítimas solas su distancia cae de 0,272 a 0,018, porque A tiene 10,6 veces más fraude que la
muestra de referencia. En B, Evidently encuentra `amount`, la columna desplazada, y el script sale con
1 si no la encuentra.

**Qué no puede detectar este monitoreo** (online_monitoring, sección 4): lo que pasa en Render
mientras nadie mira (los contadores y la memoria de `/feedback` viven en el proceso, y la instancia
se duerme: al despertar, todo vuelve a 0); las entradas de producción, porque la API no las guarda,
así que el reporte en línea sale del log del simulador; un desempeño sin etiquetas, porque las de este
proyecto son simuladas, llegan todas y correctas; y que la firma deje de significar fraude, que
ningún detector de drift ve.

---

## Despliegue batch

La arquitectura de referencia del curso (Clase 10) incluye un despliegue batch.
[`scripts/batch_predict.py`](scripts/batch_predict.py) puntúa un periodo completo por lotes, con el
**mismo artefacto y el mismo umbral que la API**, sin pasar por HTTP:

```bash
uv run python scripts/batch_predict.py
# Otro archivo, otro destino u otro tamaño de lote:
uv run python scripts/batch_predict.py --input <parquet> --output <csv> --summary <json> --batch-size 50000
```

- **Necesita los datos**, que no están versionados: `data/processed/production.parquet`, que escribe
  `scripts/prepare_data.py` a partir del CSV de Kaggle ([Cómo reproducir](#cómo-reproducir)). El
  archivo **tiene que traer `isFraud`**: se lee con el loader del proyecto, que exige el esquema
  declarado, y un archivo sin etiquetas no está soportado.
- **Escribe** `reports/batch/production_predictions.csv` (no versionado; una fila por transacción,
  con el score y la decisión) y [`reports/deliverables/batch_summary.json`](reports/deliverables/batch_summary.json),
  versionado.
- **Como job programado** (cron o un workflow con `schedule`), el procedimiento está en
  [`monitoring/README.md`](monitoring/README.md#como-job-programado); no está implementado, porque el
  job tiene que correr donde estén los datos.

**El resultado sobre producción reproduce EVAL-011 en conteos enteros** (`batch_summary.json`):

| Steps 401–743 | Batch | EVAL-011 |
|---|---|---|
| Filas y lotes | 575.590, en 12 lotes de 50.000 | 575.590 |
| Fraudes | 3.736 | 3.736 |
| Alertas del modelo | 3.728 (0,648%) | 3.727 verdaderas + 1 falsa |
| Verdaderos positivos / falsos positivos / falsos negativos | 3.727 / 1 / 9 | 3.727 / 1 / 9 |
| Recall y precisión del modelo | 0,99759 y 0,99973 | 0,9976 y 0,9997 |
| La regla, recall y precisión | 0,97243 (3.633) y 1,0 | 0,9724 (3.633) y 1,000 |
| Tiempo: carga, puntuación, CSV, total | 0,236 s, 0,964 s, 2,498 s, 3,709 s | — |

El mismo artefacto, el mismo umbral y las mismas filas dan los mismos conteos por la ruta de la API
(`serving.artifact`) que por la del Curso III: no hay una segunda implementación que pueda
divergir. Los tiempos son de la máquina de desarrollo, no un costo de referencia.

---

## Cómo reproducir

**Requisitos:** git, [uv](https://docs.astral.sh/uv/) (el único gestor de paquetes del proyecto; si
falta Python 3.11, uv lo descarga) y Docker Desktop con Compose v2. Los comandos son de bash; donde
PowerShell difiere, va al lado.

### 1 · El entorno y la suite

```bash
git clone https://github.com/diego-Ballesteros/fraud-detection-mlops.git
cd fraud-detection-mlops
uv sync --locked          # las versiones exactas de uv.lock, como el CI
uv run pytest             # la suite, con cobertura
```

En un clon sin datos la suite pasa: los tests que necesitan el CSV o los parquet se saltan, y en
Windows también el que lee `/proc`, que corre en el CI. Los datos no hacen falta para nada de esta
sección ni de la siguiente.

### 2 · El stack: la API, Prometheus y Grafana

```bash
GIT_SHA=$(git rev-parse --short HEAD) docker compose up -d --build
docker compose ps         # los tres (healthy); Grafana tarda unos segundos más que los otros
```

```powershell
$env:GIT_SHA = git rev-parse --short HEAD; docker compose up -d --build
docker compose ps
```

| Servicio | URL | Qué hay |
|---|---|---|
| API | http://localhost:8000 | `/docs`, `/health`, `/info`, `/predict`, `/feedback`, `/monitor`, `/metrics` |
| Prometheus | http://localhost:9090 | *Status → Target health*: el target `api:8000` del job `fastapi`; *Query*: `prediction_requests_total`, `prediction_drift_total` |
| Grafana | http://localhost:3000 | El dashboard *API de detección de fraude*, sin login |

El smoke test contra la API de compose, el mismo que el CD corre contra Render:

```bash
uv run python scripts/smoke_test_api.py --url http://localhost:8000 --expect-git-sha $(git rev-parse --short HEAD)
```

```powershell
uv run python scripts/smoke_test_api.py --url http://localhost:8000 --expect-git-sha (git rev-parse --short HEAD)
```

### 3 · Llamadas a la API

```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/info
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"step": 450, "type": "TRANSFER", "amount": 181000.0, "oldbalanceOrg": 181000.0, "oldbalanceDest": 0.0}'
curl -s http://localhost:8000/monitor
curl -s http://localhost:8000/metrics | grep -E "^prediction_(requests|drift)_total"
```

En PowerShell, `Invoke-RestMethod http://localhost:8000/health`, y para `/predict` el ejemplo de la
[sección b](#un-ejemplo) con `http://localhost:8000`. Contra Render, las mismas llamadas con
`https://fraud-detection-api-tv2r.onrender.com`, después de abrir `/health` (aviso de cold start,
arriba); el smoke test también sirve contra esa URL, y espera hasta 120 s a que despierte.

### 4 · Con los datos: el simulador, Evidently y el batch

Los datos no están versionados. El CSV es el de
[Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)
en Kaggle; se descarga a mano y se coloca como `data/raw/PS_20174392719_1491204439457_log.csv`.

```bash
uv run python scripts/prepare_data.py                     # valida el CSV y escribe los dos parquet
uv run python scripts/simulate_traffic.py --n 3000 --feedback                     # A: tráfico real
uv run python scripts/simulate_traffic.py --n 3000 --feedback --shift amount=10 --shift-from 0.5   # B
uv run python scripts/run_online_drift_report.py --log reports/simulation/sim_<UTC>.parquet  # Evidently
uv run python scripts/batch_predict.py                    # el despliegue batch
```

Entre A y B conviene esperar 5 minutos, para que las dos corridas no se mezclen en la ventana de los
paneles. El detalle de cada paso, y qué tiene que mostrar, está en
[`monitoring/README.md`](monitoring/README.md). El simulador se niega a pasar de 2 predicciones por
segundo contra Render.

### 5 · Bajar el stack

```bash
docker compose down       # los datos de Prometheus quedan en un volumen; down -v los borra
```

---

## e · Conclusiones

**Qué funciona.**

- **Un merge a `main` termina, sin pasos manuales, en una URL pública que sirve ese commit.** En la
  corrida del commit `f28328f`, Render reportó el commit 43,3 s después del deploy hook, y el smoke
  test pasó contra la URL pública (sección d.5).
- **Lo desplegado es lo verificado.** El CD publica la imagen que acaba de pasar 20 verificaciones,
  incluido un control negativo, y la API se niega a arrancar si el sha256 del `.pkl` no es el
  registrado. El artefacto es el del Curso III, byte a byte.
- **El contrato es estricto y está probado contra este README.** Un campo de más, uno de menos, un
  tipo JSON equivocado o la etiqueta en `/predict` dan 422, y la tabla de la sección b no puede
  divergir del esquema sin que falle un test.
- **El monitoreo tiene un control positivo que dispara.** Con tráfico real, la tasa de drift queda en
  la esperada; con un desplazamiento sintético conocido, el detector por petición y Evidently lo
  encuentran en la columna correcta (sección d.6).
- **El batch reproduce la evaluación del Curso III en conteos enteros**, por la ruta de la API.

**Qué limita.**

- **La firma de PaySim.** El modelo se apoya en `amount == oldbalanceOrg`; sin ella no tiene punto de
  operación (EVAL-013), y el control positivo muestra el recall cayendo a 0,056 cuando la firma se
  rompe. Nada de su desempeño transfiere a datos reales sin revalidación.
- **Render Free.** 0,1 de CPU y 512 MB; la instancia se duerme tras 15 minutos y tarda cerca de un
  minuto en despertar; el disco es efímero. Al despertar, los contadores de Prometheus y la memoria
  de `/feedback` vuelven a 0, y nadie recolecta las métricas del servicio público de forma continua.
- **`/feedback` sin autenticación.** Cualquiera que llegue a la API puede mandar una etiqueta para un
  `request_id` que conoce: el recall en línea vale lo que valen las etiquetas que llegan.
- **Etiquetas simuladas.** Llegan todas, correctas y al instante. En una operación real llegan tarde y
  solo para una parte, y un fraude no alertado puede no etiquetarse nunca.
- **Las entradas no se guardan.** El reporte de Evidently en línea sale del log del simulador, no de
  la API.
- **Recortado por la regla de corte:** `render.yaml`; y fuera de alcance, lo P2: la UI de Evidently
  con snapshots, Alertmanager y Kubernetes.

**Qué seguiría.** Los cuatro primeros pasos van en orden, porque cada uno necesita el anterior
(online_monitoring, sección 5); los dos últimos son independientes:

1. Guardar fuera del proceso lo que la API recibe y responde: los cinco campos, el score, la decisión
   y el `request_id`.
2. Recolectar las métricas de forma continua y persistente: otro plan de Render o un servicio externo
   de métricas, y alertas sobre la tasa de alertas por hora del día.
3. Autenticar `/feedback` y medir el circuito real de etiquetas: con qué demora y qué cobertura
   llegan, con una muestra auditada de transacciones no alertadas.
4. Revalidar con datos reales si la firma sigue siendo el fraude, antes de confiar en el modelo.
5. Declarar el servicio de Render como código (`render.yaml`) y programar el batch donde estén los
   datos.
6. Cerrar la falla conocida en los pisos: con lightgbm 4.1.0, el piso, la app carga matplotlib, y
   un test de la suite lo detecta. Hay que subir el piso de lightgbm o acotar el test
   ([ERR-037](docs/ERRORS_AND_LEARNINGS.md), abierto).

---

## Versión: por qué v2.0.0

Este repositorio **continúa el del Curso III**, que se entregó etiquetado `v1.0.0`: el mismo paquete,
el mismo modelo y el mismo linaje de registro, con el despliegue encima. La nota de versión del
enunciado pide una versión mayor nueva cuando se reutiliza un proyecto
([`docs/ENUNCIADO_CURSO_IV.md`](docs/ENUNCIADO_CURSO_IV.md), sección 9), y en clase se aceptó
continuar sobre este repositorio. La siguiente versión mayor es **`v2.0.0`** (ambigüedad A del
enunciado, sección 12). El número coincide en tres lugares: el tag anotado sobre `main`,
`pyproject.toml` y el `app_version` que reporta `/info`. Si el docente exigiera `3.0.0`, como dice
literalmente la nota, solo cambiaría el tag.

---

## El README del Curso III y la trazabilidad contra el enunciado

El README del Curso III, con los resultados del modelo, cómo leer cada métrica y por qué las cifras
son creíbles, se conserva en [`docs/README_CURSO_III.md`](docs/README_CURSO_III.md). Lo que hace el
modelo, para qué no sirve y sus límites, en línea y fuera de línea, está en el
[Model Card](docs/MODEL_CARD.md).

**Trazabilidad contra la lista de verificación del enunciado**
([`docs/ENUNCIADO_CURSO_IV.md`](docs/ENUNCIADO_CURSO_IV.md), sección 13), contra este commit:

| Ítem | Dónde se cumple | Estado |
|---|---|---|
| Repositorio público en GitHub, con la estructura definida | La estructura, en [`docs/ROADMAP.md`](docs/ROADMAP.md), sección 7, verificada por `tests/test_docs_consistency.py` | Estructura ✅ · que sea público lo verifica el humano |
| Tag y release de la versión acordada | `v2.0.0` ([Versión](#versión-por-qué-v200)) | Pendiente: lo crea el humano después del merge a `main` |
| Ningún commit después del 12 de diciembre de 2026 | — | Pendiente: se cumple al no commitear |
| `.gitignore` con excepciones; `.gitkeep` en las carpetas provisionales | [`.gitignore`](.gitignore) (`!.env.example`, `!/data/**/.gitkeep`, `!/reports/deliverables/**`…); `.gitkeep` en `data/raw/`, `data/processed/`, `reports/`, `monitoring/evidence/` y otras | ✅ |
| Cada PR documentado e integrado con merge commit | Los merges son merge commits (`git log`: PR #18 a #22); [`docs/GIT_STRATEGY.md`](docs/GIT_STRATEGY.md) | Merge commits ✅ · las descripciones se ven en GitHub |
| a. Problema de ML + diagrama de flujo | [Sección a](#a--el-problema-de-ml-y-el-flujo-del-proyecto) | ✅ |
| b. Diccionario de features para `/predict` | [Sección b](#b--diccionario-de-features-para-predict), probada contra el esquema | ✅ |
| c. Flujo E2E, arquitectura y mejor modelo con su justificación | [Sección c](#c--flujo-de-punta-a-punta-arquitectura-y-mejor-modelo) | ✅ |
| d.1 Control de versiones | [d.1](#d1--control-de-versiones) | ✅ |
| d.2 El `.pkl` del mejor modelo en `/app`, y los pasos de despliegue desde ahí | [d.2](#d2--app-el-pkl-del-mejor-modelo-y-el-despliegue-desde-ahí) | ✅ |
| d.3 Infraestructura como código y herramientas de despliegue | [d.3](#d3--infraestructura-como-código-y-herramientas-de-despliegue); `render.yaml` recortado y declarado | ✅ |
| d.4 Librerías, frameworks y servicios de nube | [d.4](#d4--librerías-frameworks-y-servicios-de-nube) | ✅ |
| d.5 Solución de CI/CD | [d.5](#d5--solución-de-cicd) | ✅ |
| d.6 Métricas del modelo y de la aplicación, con Prometheus, Grafana y Evidently | [d.6](#d6--métricas-del-modelo-y-de-la-aplicación) | ✅ |
| e. Conclusiones | [Sección e](#e--conclusiones) | ✅ |
| Carpeta de monitoreo en el repositorio | [`monitoring/`](monitoring/): configuración, evidencia y su README | ✅ |
| Prometheus con `prediction_requests_total` y `prediction_drift_total` (captura) | `monitoring/evidence/prometheus_requests.png` y `prometheus_drift.png` | ✅ |
| Dashboard de Grafana con datos (captura) | Cuatro capturas `monitoring/evidence/grafana_*.png` | ✅ |
| Reporte de drift de Evidently en HTML | Tres HTML en [`reports/deliverables/`](reports/deliverables/), y las capturas de los dos en línea, `monitoring/evidence/evidently_*.png` | ✅ |
| Link público a los experimentos con sus artefactos | El link de la cabecera | El link está · que abra sin credenciales lo verifica el humano |
| Un modelo registrado y marcado como productivo | `fraud-detection-pipeline` v1 con alias `production`, releído por el alias (ADR 0018, nota del turno 8C) | ✅ |
| API pública en Render con `/predict`, `/health` e `/info`, respondiendo | El smoke test del CD contra Render, commit `f28328f` (sección d.5) | ✅ en ese commit · el merge de este README vuelve a desplegar y a verificar |
| Despliegue batch reproducible | [Despliegue batch](#despliegue-batch): el script y su resumen versionado | ✅ (necesita los datos) |
| Link del repositorio en la tarea del classroom | — | Pendiente: el humano |
| Links (repositorio, API, MLflow) por correo y/o WhatsApp al docente | — | Pendiente: el humano |

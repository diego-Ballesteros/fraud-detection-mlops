# Proyecto Curso IV — Fraud Detection MLOps: despliegue y monitoreo

> Llevar a producción el detector de fraude del Curso III: servirlo con una API, empaquetarlo,
> automatizar su entrega y observarlo.
>
> **Especialización MLE 2026 — Curso IV: MLOps e Ingeniería de Software aplicada a ML.**
> Documento de diseño y plan de ejecución. Qué exige el enunciado está en
> [`docs/ENUNCIADO_CURSO_IV.md`](ENUNCIADO_CURSO_IV.md). El plan del Curso III se conserva en
> [`docs/ROADMAP_CURSO_III.md`](ROADMAP_CURSO_III.md).

---

## Tabla de contenidos

1. [El problema](#1-el-problema)
2. [Qué se entrega](#2-qué-se-entrega)
3. [Punto de partida: lo que hereda del Curso III](#3-punto-de-partida-lo-que-hereda-del-curso-iii)
4. [Arquitectura de la solución](#4-arquitectura-de-la-solución)
5. [Diseño](#5-diseño)
6. [Stack técnico](#6-stack-técnico)
7. [Estructura del repositorio](#7-estructura-del-repositorio)
8. [Estrategia de Git](#8-estrategia-de-git)
9. [Plan por fases](#9-plan-por-fases)
10. [Trazabilidad contra el enunciado](#10-trazabilidad-contra-el-enunciado)
11. [Riesgos y mitigaciones](#11-riesgos-y-mitigaciones)
12. [Cómo trabajamos y pendientes](#12-cómo-trabajamos-y-pendientes)

---

## 1. El problema

El Curso III dejó un modelo bueno y medido, pero **solo se puede usar desde un notebook**. El
Curso IV evalúa lo que falta para que sea un sistema:

| Pregunta | Respuesta que tiene que dar el repositorio |
|---|---|
| ¿Cómo lo consume otro sistema? | Una API REST pública, con contrato de entrada explícito |
| ¿Cómo llega a producción? | Una imagen Docker publicada y desplegada por un pipeline, sin pasos manuales |
| ¿Cómo sabemos que sigue sano? | Métricas de la aplicación y del modelo, recolectadas y visualizadas, con drift |
| ¿Qué versión está corriendo? | Un modelo registrado y marcado como productivo, y una API que dice qué artefacto sirve |

**El modelo no se toca.** El artefacto que se despliega es el del Curso III (ADR 0010), byte a
byte: su sha256 se verifica al cargarlo. Reentrenar no es parte de este curso.

---

## 2. Qué se entrega

El detalle punto por punto está en [`ENUNCIADO_CURSO_IV.md`](ENUNCIADO_CURSO_IV.md), y la
trazabilidad completa en la [sección 10](#10-trazabilidad-contra-el-enunciado). En resumen:

| # | Entregable | Cómo se cumple |
|---|---|---|
| E1 | README con las secciones a–e | README v2, reescrito en la fase 9 con la estructura del enunciado |
| E2 | Carpeta de monitoreo | `monitoring/`: Prometheus, Grafana como código, evidencia y reportes |
| E3 | MLflow con un modelo productivo | DagsHub público, versión 1 con alias `production` |
| E4 | Links de despliegue | API en Render, imagen en Docker Hub |
| E5 | El `.pkl` en `/app` | `app/model/fraud_detection_pipeline.pkl` |
| — | Batch (implícito en la Clase 10) | `scripts/batch_predict.py` |

---

## 3. Punto de partida: lo que hereda del Curso III

Medido el 2026-12-08 sobre el tag `v1.0.0`, no supuesto:

| Pieza | Estado | Evidencia |
|---|---|---|
| Modelo | LightGBM dentro de un único `Pipeline` (preprocesamiento + modelo), `artifacts/fraud_detection_pipeline.pkl`, 512.224 bytes, sha256 `41869ee0…d4ebd` | ADR 0010 |
| Registro | `fraud-detection-pipeline` **versión 1** en el Model Registry de DagsHub | ADR 0010 |
| Umbral operativo | `0.42775088540908546`, en `monitoring/performance.py` (`OPERATING_THRESHOLD`) | ADR 0011 |
| Entradas del modelo | **5 columnas crudas:** `step`, `type`, `amount`, `oldbalanceOrg`, `oldbalanceDest` (`registry.MODEL_INPUT_COLUMNS`) | ADR 0006 |
| Desempeño en producción | Recall 0,9976 y precisión 0,9997 al umbral fijo, en los steps 401–743 | EVAL-011 |
| Monitoreo | PSI/KS con bins tomados solo de referencia, ventanas de 24 steps, criterio de degradación, reporte de Evidently 0.7.23 | ADR 0012, ADR 0013 |
| Calidad | CI con ruff, mypy y pytest; pre-commit; ramas por fase con PR y merge commit | `.github/workflows/ci.yml` |

### Lo que se midió al cargar el artefacto fuera del proyecto

Entorno nuevo con Python 3.11 y **sin mlflow, shap, optuna ni evidently**:

| Medición | Resultado |
|---|---|
| Dependencias mínimas para cargarlo | numpy, pandas 2.3.3, scikit-learn 1.9.1, lightgbm 4.7.0, **pyarrow**, pydantic, pydantic-settings y el paquete `fraud_detection` instalado |
| Carga | 0,8 s, sha256 idéntico al del ADR 0010 |
| Tamaño del entorno | ~460 MB, de los cuales 152 MB son de pyarrow |
| Memoria pico puntuando 1.000 filas | ~221 MB, sin la API |
| TRANSFER que vacía la cuenta (181.000 / 181.000) | p = 1,000000 → fraude |
| PAYMENT ordinario | p = 0,000055 → legítima |
| Falta una columna | `KeyError` (hoy terminaría en un error 500) |
| `type` desconocido | `ValueError` (hoy terminaría en un error 500) |

Tres consecuencias para el diseño:

1. **Sin pyarrow no carga.** `data/schema.py` crea un `pd.StringDtype("pyarrow")` al
   importarse, y el pickle importa ese módulo.
2. **El pickle referencia `DerivedFeatures` y `log1p_non_negative` por nombre.** El contenedor
   necesita el paquete instalado; no basta con el `.pkl`.
3. **`models/registry.py` importa mlflow.** La API no puede cargar el modelo a través de él.

---

## 4. Arquitectura de la solución

```
 DESARROLLO (Curso III)              CI/CD — GitHub Actions                     PRODUCCIÓN
┌─────────────────────────┐   PR  ┌──────────────────────────────┐        ┌──────────────────────┐
│ paquete fraud_detection │──────►│ CI: calidad · imagen + smoke │        │ Render (Free)        │
│ MLflow / DagsHub        │       └──────────────────────────────┘        │ servicio de imagen   │
│  v1 · alias production  │ merge ┌──────────────────────────────┐  push  │                      │
│ app/model/              │──────►│ CD: build imagen             │───────►│ FastAPI              │
│  fraud_detection_       │ a main│  → smoke test del contenedor │ Docker │  /  /health  /info   │
│   pipeline.pkl          │       │  → push a Docker Hub         │  Hub   │  /predict  /monitor  │
│  reference_baseline.json│       │  → deploy hook de Render ────┼───────►│  /metrics  /docs     │
└─────────────────────────┘       │  → espera la nueva versión   │webhook └──────────┬───────────┘
                                  │  → smoke test de la URL      │                   │
                                  └──────────────────────────────┘                   │
 MONITOREO (local, docker compose)                                                   │
┌────────────────────────────────────────────────────────────────────┐               │
│ simulate_traffic.py ──► api:8000 ◄── Prometheus ◄── Grafana         │  (opcional:   │
│  filas con step ≥ 401     /metrics    (scrape)      (dashboard      │   scrape de   │
│  + control positivo                                  como código)   │◄──la URL de ──┘
│  + etiquetas diferidas (/feedback)                                  │   Render)
│ run_online_drift_report.py ──► Evidently HTML (peticiones vs ref.)  │
└────────────────────────────────────────────────────────────────────┘
 BATCH: batch_predict.py → puntúa producción por lotes → CSV
```

**Un solo artefacto.** La API, el batch, el monitoreo y los notebooks cargan el mismo `.pkl`
(regla dura de `CLAUDE.md`). Ninguna transformación se reimplementa en la API.

---

## 5. Diseño

### 5.1 Decisiones

Aprobadas por el humano el 2026-12-08. Cada una se formaliza en su ADR durante la fase indicada.

| # | Decisión | Alternativa descartada | ADR · fase |
|---|---|---|---|
| D1 | Continuar en el **mismo repositorio**, una rama por fase desde `feature/06-…`, release **`v2.0.0`** | Repositorio nuevo en `v1.0.0`: duplica el paquete y rompe el linaje del modelo | `GIT_STRATEGY.md` · 6 |
| D2 | **GitHub Actions**: el CI existente más un workflow de CD. El "webhook" del stack es el deploy hook de Render que llama el CD | Jenkins con ngrok: un servidor más que mantener, sin ganancia para el enunciado | 0017 · 7 |
| D3 | **Render despliega la imagen de Docker Hub** (servicio de imagen) con el deploy hook apuntando al tag del commit | Que Render construya desde el repo: Docker Hub quedaría decorativo y lo desplegado no sería la imagen probada | 0017 · 7 |
| D4 | **Mover** el `.pkl` a `app/model/`, con `ARTIFACT_PATH` definido en `config.py` y reexportado por `registry` | Copiarlo: dos artefactos que pueden divergir | 0014 · 6 |
| D5 | **Dependencias por grupos (PEP 735):** base mínima en `[project].dependencies`; grupos `ml` y `api`, instalados por defecto con `[tool.uv] default-groups`; la imagen instala solo base + `api`. Un único `uv.lock` | (a) Un `requirements.txt` para la imagen: dos fuentes de versiones, y `CLAUDE.md` lo prohíbe. (b) Extras opcionales: obligarían a pasar `--all-extras` en el CI, los hooks, el Taskfile y el README, y un `uv run` sin flags rompería los scripts del Curso III | 0015 · 6 |
| D6 | **`prediction_drift_total`** cuenta las peticiones con algún campo monetario sobre el **percentil 99,9 de referencia**. Se publica junto a la tasa esperada bajo referencia | La regla del Lab 10 (distancia a la media > 0,2), que con montos sin estandarizar dispara casi siempre | 0016 · 6 |
| D7 | La lógica de la API vive en `src/fraud_detection/serving/`; `app/main.py` solo la monta | Código en `app/`, fuera de mypy y con menos tests | 0014 · 6 |
| D8 | **Contrato estricto:** 5 campos; un campo extra, un faltante o un `type` desconocido → **422** | Ignorar los campos extra: un cliente que envía `newbalanceOrig` creería que el modelo lo usa | 0014 · 6 |

### 5.2 El contrato de la API

#### Endpoints

| Método y ruta | Qué devuelve | Fase |
|---|---|---|
| `GET /` | Estado y links a `/docs`, `/health` e `/info`. También `HEAD`: Render sondea con `HEAD /` al arrancar el servicio (turno 7A) | 6 |
| `GET /health` | `{"status": "healthy"}` si el modelo está cargado; 503 si no. También `HEAD`, con el mismo código (turno 7A) | 6 |
| `GET /info` | Modelo (nombre, algoritmo, versión del registro, sha256), umbral, campos de entrada, features derivadas, versión de la app, **commit** e imagen | 6 |
| `POST /predict` | La predicción de una transacción | 6 |
| `GET /monitor` | Resumen JSON al estilo del Lab 10: peticiones, drift, % de drift, % esperado, alertas de fraude, % de alertas. Desde el turno 8B, también las etiquetas recibidas por `/feedback` y el recall y la precisión en línea, en [0, 1] (`null` mientras su denominador es 0) | 6 |
| `GET /metrics` | Métricas en formato Prometheus | 6 |
| `POST /feedback` | Recibe la etiqueta real de una predicción pasada (`request_id`, `is_fraud`) y devuelve en qué celda de la matriz de confusión cae (`tp`, `fp`, `fn` o `tn`). 404 si esta instancia no emitió ese `request_id` o ya lo descartó; 409 si ya recibió su etiqueta; 422 si el cuerpo no cumple el contrato. Sin autenticación (ADR 0014, nota del turno 8B) | 8 · P1 |
| `GET /docs` | Swagger, generado por FastAPI | 6 |

El Lab 10 expone Prometheus en `/prometheus` y un JSON en `/metrics`. Aquí `/metrics` sigue la
convención de Prometheus, y el JSON del laboratorio vive en `/monitor`. Se documenta en el
README para que la diferencia no sorprenda.

#### Diccionario de features de la consulta (base de la sección b del README)

| Campo | Tipo JSON | Restricción | Ejemplo | Qué es | Cómo lo usa el modelo |
|---|---|---|---|---|---|
| `step` | integer | ≥ 1 | `450` | Hora de la simulación en que se solicita la transacción | Hora del día (`step mod 24`) → `hour_sin`, `hour_cos` |
| `type` | string | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT` o `TRANSFER` | `"TRANSFER"` | Tipo de operación | One-hot de los cinco tipos |
| `amount` | number | ≥ 0, finito | `181000.0` | Monto que se pide mover | `log1p` + RobustScaler; entra en la firma |
| `oldbalanceOrg` | number | ≥ 0, finito | `181000.0` | Saldo del origen **antes** de la transacción | `log1p` + RobustScaler; entra en la firma |
| `oldbalanceDest` | number | ≥ 0, finito | `0.0` | Saldo del destino **antes** de la transacción (0 en los merchants) | `log1p` + RobustScaler |

**Calculadas dentro del `Pipeline`, nunca por el cliente:** `amount_equals_origin_balance` (la
firma: `amount > 0` y `amount == oldbalanceOrg`), `hour_sin` y `hour_cos`.

**Rechazadas con 422,** porque no existen cuando se decide o no son mediciones: `nameOrig`,
`nameDest`, `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud` e `isFraud`.

#### Ejemplo

```json
POST /predict
{"step": 450, "type": "TRANSFER", "amount": 181000.0, "oldbalanceOrg": 181000.0, "oldbalanceDest": 0.0}

200 OK
{
  "request_id": "5d0c…",
  "fraud_probability": 1.0,
  "is_fraud": true,
  "threshold": 0.42775088540908546,
  "out_of_reference_fields": [],
  "model": {"name": "fraud-detection-pipeline", "registry_version": "1", "sha256": "41869ee0e523…"}
}
```

**Una sola fuente de verdad.** El esquema Pydantic (`serving/contract.py`) es el contrato; la
tabla del README se escribe a partir de él. Un test que compare la tabla con el esquema (P1)
impide que diverjan, con el mismo patrón de `tests/test_docs_consistency.py`.

### 5.3 Drift en línea: qué cuenta `prediction_drift_total`

**Qué se marca.** Una petición es "fuera de referencia" si al menos uno de `amount`,
`oldbalanceOrg` u `oldbalanceDest` supera el **percentil 99,9** de esa columna en el periodo de
referencia (`step ≤ 400`). Los tres campos son no negativos y se acumulan en cero, así que solo
importa la cola superior. Un `type` desconocido no es drift: el contrato lo rechaza antes.

**El baseline.** `scripts/build_reference_baseline.py` lee **solo el parquet de referencia** y
escribe `app/model/reference_baseline.json`, el equivalente al `baseline.pkl` del Lab 10, pero en
JSON (legible y sin ejecución de código al cargarlo). Contiene, por campo, el corte del
percentil, el número de filas, el rango de steps y la **tasa esperada**: la fracción de filas de
referencia que la propia regla habría marcado. Esa tasa se **mide**, no se supone.

**Cómo se lee.** Un contador suelto no dice nada; en la captura del enunciado, 53 de 59
peticiones aparecen como drift. Por eso la API publica también
`prediction_drift_expected_ratio`, y Grafana compara la tasa observada con la esperada:

```
observada = increase(prediction_drift_total[5m]) / increase(prediction_requests_total[5m])
esperada  = prediction_drift_expected_ratio
```

**Qué no es.** No es un test de drift de distribución, sino una señal de **entradas atípicas**
por petición. El drift de distribución lo mide Evidently sobre lotes
([5.5](#55-monitoreo-prometheus-grafana-evidently)), y el PSI/KS del Curso III sobre ventanas.

**Control positivo, obligatorio** (metodología del Curso III, ADR 0012):
- En los tests: un desplazamiento sintético conocido (×3 en `amount`, como el `bmi * 3` del
  laboratorio) tiene que subir la tasa de forma monótona; sobre filas de referencia, la tasa
  tiene que coincidir con la esperada.
- En la simulación: `simulate_traffic.py --shift amount=10 --shift-from 0.5`, desde la mitad
  del tráfico. El factor es el menor de 3, 5 y 10 que lleva la tasa sobre producción a 5 veces la
  esperada, medido en el turno 8B (ADR 0016); con ×3 la tasa llegaba a 2,06 veces la esperada. La
  evidencia muestra la tasa plana sobre producción real y el salto con el desplazamiento,
  declarado como sintético.

### 5.4 Catálogo de métricas de Prometheus

| Métrica | Tipo | Etiquetas | Familia | Qué responde |
|---|---|---|---|---|
| `prediction_requests_total` | Counter | — | Modelo / app | Predicciones atendidas (mismo nombre que el laboratorio) |
| `prediction_drift_total` | Counter | — | Modelo (datos) | Peticiones fuera de referencia (D6) |
| `prediction_drift_expected_ratio` | Gauge | — | Modelo (datos) | Tasa esperada bajo referencia |
| `fraud_alerts_total` | Counter | — | Modelo | Predicciones sobre el umbral |
| `prediction_score` | Histogram | — | Modelo | Distribución del score, con buckets alrededor del umbral |
| `prediction_latency_seconds` | Histogram | — | Aplicación | Tiempo de inferencia del `Pipeline` |
| `http_requests_total` | Counter | `method`, `path`, `status` | Aplicación | Tráfico y errores por código |
| `http_request_duration_seconds` | Histogram | `method`, `path` | Aplicación | Latencia de extremo a extremo (p50, p95) |
| `model_info` | Gauge = 1 | `registry_version`, `sha256`, `git_sha` | — | Qué artefacto y qué commit corren |
| `prediction_feedback_total` | Counter | `outcome` = tp, fp, fn, tn | Desempeño (P1) | Recall y precisión en línea con etiquetas diferidas |
| `process_cpu_seconds_total`, `process_resident_memory_bytes` | Por defecto | — | Infraestructura | CPU y memoria del proceso |

Se usa un `CollectorRegistry` propio, no el global, para que los tests no choquen al crear la
app más de una vez.

**Las métricas, por familia (sección d.6 del README):**

| Familia | Métricas | Herramienta |
|---|---|---|
| Aplicación | Peticiones, latencia p50 y p95, errores 4xx/5xx, CPU y memoria | Prometheus → Grafana |
| Modelo, en línea y sin etiquetas | Tasa de alertas, distribución del score, drift contra lo esperado | Prometheus → Grafana |
| Modelo, con etiquetas diferidas (P1) | Recall y precisión en línea a partir de `/feedback` | Prometheus → Grafana |
| Modelo, con etiquetas, por lotes | Recall y precisión por día al umbral fijo, PR-AUC, criterio de degradación | Curso III (EVAL-011) + Evidently |
| Datos | Drift por feature de las peticiones contra la referencia | Evidently HTML |

### 5.5 Monitoreo: Prometheus, Grafana, Evidently

**`docker-compose.yml` en la raíz** levanta tres servicios:

| Servicio | Imagen | Puerto | Configuración |
|---|---|---|---|
| `api` | La del proyecto (build local) | 8000 | La misma imagen que va a Render |
| `prometheus` | `prom/prometheus` | 9090 | `monitoring/prometheus/prometheus.yml` |
| `grafana` | `grafana/grafana` | 3000 | `monitoring/grafana/provisioning/` + `monitoring/grafana/dashboards/` |

- **Prometheus.** Job `fastapi` sobre `api:8000/metrics` cada 15 s, como el laboratorio pero
  dentro de la red de compose. Un job opcional, `fastapi-render`, consulta por HTTPS el
  `/metrics` de Render; **solo se activa durante la captura de evidencia**, porque mantener
  despierto un servicio gratuito de forma artificial va contra el uso esperado de Render.
- **Grafana como código.** El datasource y el dashboard se provisionan desde archivos
  versionados; `docker compose up` lo deja listo sin clics. Paneles: peticiones, drift total,
  drift observado contra esperado, tasa de alertas, latencia p50/p95, errores, CPU, memoria,
  `model_info` y, si está `/feedback`, recall y precisión en línea.
- **Evidently, dos reportes:**
  1. `reports/deliverables/monitoring_report.html` — el del Curso III: producción completa
     contra referencia, con etiquetas.
  2. `reports/deliverables/online_drift_report.html` — **nuevo**: las peticiones que recibió la
     API en la simulación contra una muestra de referencia, con `DataDriftPreset` sobre los
     campos de entrada, la hora y el score. Columnas declaradas por tipo, como en el ADR 0012.
     Pesa unos 4 MB, así que necesita su propia excepción, por nombre exacto, en el hook
     `check-added-large-files`.
- **La evidencia** va a `monitoring/evidence/`: capturas de Prometheus (las dos consultas del
  enunciado), del dashboard de Grafana (tráfico real y control positivo) y del reporte en línea,
  más un `monitoring/README.md` que dice cómo reproducir cada captura.

**Lo que quedó, al cierre (fase 9, 2026-12-12).** Ocho capturas en `monitoring/evidence/`, de las
dos simulaciones del turno 8D (A, tráfico real; B, `amount` ×10 desde la mitad) contra la API de
compose: `prometheus_requests.png` y `prometheus_drift.png` (las dos consultas del enunciado, 6.000 y
48, con `job="fastapi"`); cuatro de Grafana, `grafana_traffic.png` y `grafana_application.png`
(A) y `grafana_positive_control.png` y `grafana_positive_control_quality.png` (B); y **las dos de
Evidently**, agregadas en el turno 9B: `evidently_online_drift.png` (A) y
`evidently_positive_control.png` (la mitad desplazada de B), la tabla de resumen de los dos HTML en
línea. Los HTML completos son la evidencia de Evidently que pide el enunciado (ambigüedad E):
`reports/deliverables/online_drift_report.html` (A) y `online_drift_report_shift.html` (la mitad
desplazada de B), junto al `monitoring_report.html` del Curso III. El job `fastapi-render` no se
capturó (`prometheus_render.png` era opcional). La lectura de cada captura está en
`docs/analysis/online_monitoring.md`, y el `README.md` las embebe en su sección d.6.

**El simulador** (`scripts/simulate_traffic.py`):
- Muestrea filas de producción (`step ≥ 401`) con `settings.RANDOM_STATE`, en orden de step, y
  envía **solo los 5 campos** a `--url` (local o Render), con una tasa configurable.
- `--shift amount=10 --shift-from 0.5` activa el control positivo (el factor, medido, en el ADR 0016).
- `--feedback` (P1) envía después la etiqueta real a `/feedback`, como etiqueta diferida.
- Escribe un log local (petición, respuesta y etiqueta) en `reports/simulation/`, gitignoreado,
  que alimenta el reporte en línea de Evidently.

### 5.6 CI/CD y despliegue

**El CI existente** (`ci.yml`) no cambia por D5: con `default-groups`, `uv sync --locked`
sigue instalando todo (medido en un proyecto de prueba con uv 0.11). Desde el turno 6D tiene un
segundo job, `container` (*Container image*), en paralelo con el de calidad: construye la imagen
en cada PR y en cada push a `main` y `develop`, sin publicarla, y repite sobre Linux las
mediciones del contenedor (ADR 0014, nota del turno 6D), con el resultado de cada una en el
resumen del job. Así un Dockerfile roto no llega a `main`. La lógica vive en
`.github/scripts/container_checks.sh`, un paso del workflow por verificación; el job `image`
del CD corre el mismo script, parametrizado.

**El CD** (`cd.yml`, turno 7A; ADR 0017):

| Disparador | `push` a `main`, tags `v*` y `workflow_dispatch`. **Solo `main` y los tags `v*` publican y despliegan**: sobre otra ref, el job `image` construye y verifica, no publica y lo dice en su resumen, y `deploy` se salta. Permisos `contents: read`. Grupo de concurrencia `cd` con `queue: max`: las corridas esperan en orden y ninguna se cancela |
|---|---|
| **Job `image`** | `GIT_SHA` = los 7 primeros caracteres del commit e `IMAGE_TAG` = `sha-<7>`, como build args (la versión de la app no es un build arg: sale del paquete) → build y **todas las verificaciones del job `container`** con `container_checks.sh`: inspección, arranque, memoria, smoke con `--expect-git-sha`, control negativo, `PORT` y `HEALTHCHECK` → solo si pasan, y en `main` o un tag `v*`: login en Docker Hub → push de **esa misma imagen** como `sha-<7>`, `latest` y, si es un tag, `vX.Y.Z` → resumen con la imagen, los tags publicados y las verificaciones |
| **Job `deploy`** (necesita `image`; solo en `main` o un tag `v*`) | Llama al deploy hook de Render con `imgURL` = `docker.io/<usuario>/fraud-detection-api:sha-<7>` (URL-encoded; la URL del hook no se imprime) → espera hasta que `/info` reporte ese `git_sha`, con un límite de 600 s desde la llamada → `smoke_test_api.py --expect-git-sha` contra la URL pública → resumen con la URL, el commit, el tiempo hasta servirlo y el smoke. Los pasos viven en `.github/scripts/render_deploy.sh` |

| Configuración en GitHub | Tipo | Contenido |
|---|---|---|
| `DOCKERHUB_USERNAME` | Variable | Usuario de Docker Hub |
| `DOCKERHUB_TOKEN` | **Secret** | Personal Access Token con permiso Read & Write |
| `RENDER_DEPLOY_HOOK_URL` | **Secret** | URL del deploy hook (es una credencial) |
| `RENDER_SERVICE_URL` | Variable | `https://<servicio>.onrender.com` |

**El smoke test** (`scripts/smoke_test_api.py`) usa **solo la librería estándar**, para correr
en el runner sin instalar el proyecto. Verifica: `/health` → 200; `/info` → el sha256 del
artefacto; `/predict` con la TRANSFER que vacía la cuenta → `is_fraud: true`; `/predict` con el
PAYMENT ordinario → `false`; un campo extra → 422; `/metrics` contiene
`prediction_requests_total` y `prediction_drift_total`.

**La imagen** (`Dockerfile`, multi-stage):
- Base `python:3.11-slim`; `uv` copiado de su imagen oficial con versión fijada.
- Primero `uv sync --locked --no-default-groups --group api --no-install-project` (capa de
  dependencias, cacheable): solo la base y el grupo `api`, sin `dev` ni `ml` (comportamiento
  medido en un proyecto de prueba). Después se copian `src/` y `app/` y se instala el proyecto. Queda instalado en
  modo editable bajo `/app`, así `settings.ROOT_DIR` resuelve a `/app` y `ARTIFACT_PATH` apunta
  al `.pkl` real. Verificado con un build real en el turno 6D (ADR 0014): `ROOT_DIR` es `/app`
  dentro del contenedor.
- `libgomp1` en la etapa final: el `lib_lightgbm.so` de la rueda lo pide y la rueda no lo trae.
  Verificado en el build del turno 6D (ADR 0014).
- `OMP_NUM_THREADS=1` en la etapa final: los pools nativos (dos OpenBLAS y dos `libgomp`) se
  dimensionan por las CPU del host, 48 hilos para un servicio de 0,1 de CPU; con 1 son 3. Fijado
  por la regla declarada antes de medir: a `--cpus=0.1`, p95 de 231,3 ms contra 256,9 ms sin
  límite, con la misma p50 (ADR 0014, nota del turno 7A, con la dispersión).
- Usuario no root, `HEALTHCHECK` contra `/health`, `.dockerignore` que excluye `data/`,
  `.venv/`, `notebooks/`, `reports/`, `mlruns/` y `.env`.
- `CMD` con `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}`, porque Render inyecta
  el puerto en `PORT`. Verificado en local con `PORT=10000` en el turno 6D, y en Render con la
  imagen `bootstrap`: smoke 8 de 8 con `git_sha` `03b08f6`.

**Render**, verificado en su documentación el 2026-12-08:
- Un servicio puede correr una imagen ya construida de Docker Hub (*image-backed service*).
- Publicar una imagen nueva **no** redespliega el servicio: lo hace el deploy hook (GET o POST),
  y `imgURL` fija el tag exacto.
- La instancia gratuita tiene 512 MB de RAM y 0,1 de CPU, se duerme tras 15 minutos sin tráfico,
  tarda cerca de un minuto en despertar, y su disco es **efímero**.

**Render**, medido en sus logs con la imagen `bootstrap` (2026-12-09): unos 29 s desde
*"Starting service"* hasta *"Started server process"* a 0,1 de CPU, y 0,6 s más hasta
*"Application startup complete"*. Al arrancar, Render sondea el servicio con `HEAD /`, que hasta
el turno 7A respondía 405; desde el 7A, `/` y `/health` aceptan `HEAD`.

**IaC:**
- `docker-compose.yml` + `monitoring/` (Prometheus y Grafana provisionados) — P0.
- `render.yaml` (Blueprint de Render) que declara el servicio de imagen, el plan, el health check
  y la región — P1. **Verificar su sintaxis contra la especificación de Blueprints.**
  **No se hizo: recortado por la regla de corte** (sección 9); el servicio se creó a mano en el
  panel de Render.
- Kubernetes (visto en clase) queda fuera de alcance: el enunciado no lo pide.

### 5.7 Batch

`scripts/batch_predict.py` puntúa el parquet de producción (`data/processed/production.parquet`)
por lotes con el mismo artefacto y escribe un CSV con el score y la decisión por transacción,
más un resumen. Si el archivo trae `isFraud`, reporta recall y precisión al umbral fijo al lado
de la regla, reutilizando `monitoring/performance.py`. Corre en local porque los datos no están
versionados; el README documenta cómo correrlo como job programado.

**Como quedó (turno 8C):** el batch **exige** `isFraud`. Lee con el loader del proyecto, que valida
el esquema declarado, y ese esquema incluye la etiqueta: un archivo sin `isFraud` no está soportado,
así que el "si el archivo trae" de arriba no se implementó (ADR 0018, nota del turno 8C). Sobre
producción reproduce EVAL-011 en conteos enteros (`reports/deliverables/batch_summary.json`). El
job programado está documentado en `monitoring/README.md`, sin implementar.

### 5.8 MLflow

- `scripts/promote_model.py` pone el alias **`production`** a `fraud-detection-pipeline`
  versión 1, con las etiquetas de despliegue (imagen y URL), y lo verifica releyéndolo.
  Idempotente. **Si DagsHub no soporta alias, el script para y reporta**; la alternativa se
  decide con el humano.
- El repositorio de DagsHub tiene que ser **público**, y el link se verifica en una ventana de
  incógnito.

---

## 6. Stack técnico

| Capa | Herramienta | Versión | Papel |
|---|---|---|---|
| Control de versiones | Git + GitHub | — | GitHub Flow con `develop`, PRs con merge commit |
| Paquetes | **uv** | la del proyecto | Un solo `uv.lock`; grupos `dev`, `ml` y `api` por defecto; la imagen, solo `api` |
| Modelo | scikit-learn · LightGBM | 1.9.1 · 4.7.0 (lock) | El `Pipeline` del Curso III |
| Datos | pandas · pyarrow | 2.3.3 · 25.0.1 (lock) | Carga del artefacto y del parquet |
| API | **FastAPI** · uvicorn · Pydantic | piso por ADR 0003 | Servicio REST, validación, Swagger |
| Métricas | **prometheus-client** | piso por ADR 0003 | Exposición en `/metrics` |
| Contenedores | **Docker** · Docker Desktop | — | Imagen multi-stage, compose local |
| Registro de imágenes | **Docker Hub** | — | `fraud-detection-api`, tags `latest`, `sha-*` y `v*` |
| CI/CD | **GitHub Actions** | — | `ci.yml` (calidad, y build y mediciones de la imagen sin publicarla) + `cd.yml` (imagen publicada y despliegue) |
| Nube | **Render** (Free) | — | Servicio de imagen con deploy hook |
| IaC | docker compose · Grafana provisioning · ~~`render.yaml`~~ (recortado, sección 9) | — | Infraestructura declarada en archivos |
| Observabilidad | **Prometheus** · **Grafana** | imágenes oficiales, tag fijado en `docker-compose.yml` (ADR 0018) | Recolección y dashboards |
| Drift | **Evidently** | 0.7.23 (lock) | Reportes HTML |
| Experimentos | **MLflow** sobre **DagsHub** | 3.17.1 (lock) | Tracking, registro y alias `production` |
| Calidad | ruff · mypy · pytest · pre-commit | lock | Las mismas del Curso III |

---

## 7. Estructura del repositorio

```
fraud-detection-mlops/
├── README.md                      ← v2: las secciones a–e del enunciado
├── pyproject.toml  uv.lock  Taskfile.yml
├── Dockerfile  .dockerignore      ← fase 6
├── docker-compose.yml             ← fase 8: api + prometheus + grafana
├── render.yaml                    ← fase 7 (P1): Blueprint de Render. Recortado: no existe
├── .gitignore  .env.example  .pre-commit-config.yaml
│
├── app/                           ← requisito del enunciado
│   ├── main.py                    ← fase 6: monta la app de serving/
│   └── model/
│       ├── fraud_detection_pipeline.pkl   ← movido desde artifacts/ (D4)
│       └── reference_baseline.json        ← fase 6 (D6)
│
├── monitoring/                    ← la carpeta de monitoreo del enunciado (fase 8)
│   ├── README.md
│   ├── prometheus/prometheus.yml         ← job fastapi: la API de compose
│   ├── prometheus/prometheus.render.yml  ← + job fastapi-render, solo para la evidencia
│   ├── grafana/provisioning/      ← datasource y proveedor del dashboard
│   ├── grafana/dashboards/fraud-api.json ← el dashboard
│   └── evidence/                  ← capturas de Prometheus y Grafana (Evidently: los HTML)
│
├── docs/
│   ├── ENUNCIADO_CURSO_IV.md      ← reemplaza al PDF
│   ├── ROADMAP.md                 ← este documento
│   ├── ROADMAP_CURSO_III.md       ← el plan del Curso III
│   ├── README_CURSO_III.md        ← fase 9: el README del Curso III, movido con git mv
│   ├── METHODOLOGY.md  GIT_STRATEGY.md  DATA_DICTIONARY.md  DEPENDENCIES.md
│   ├── MODEL_CARD.md              ← fase 9: sección de despliegue
│   ├── EVALUATION.md  ERRORS_AND_LEARNINGS.md
│   ├── adr/                       ← 0014–0018 en este curso
│   └── analysis/
│
├── data/raw/.gitkeep  data/processed/.gitkeep
├── notebooks/                     ← los cuatro del Curso III, sin cambios
├── src/fraud_detection/           ← sus módulos y su estado: tabla de abajo
├── scripts/                       ← sus scripts y su estado: tabla de abajo
├── reports/deliverables/          ← los tres reportes HTML de Evidently y el resumen del batch
├── tests/
└── .github/
    ├── workflows/ci.yml  cd.yml
    ├── scripts/container_checks.sh   ← fase 6: las mediciones del job `container` y del job `image` del CD
    └── scripts/render_deploy.sh      ← fase 7: los pasos del job `deploy` del CD
```

### Módulos de `src/fraud_detection/`

Un módulo es un archivo `.py` del paquete, sin contar los `__init__.py`. `existe` quiere decir
que el archivo está en el repositorio; `fase N`, que está planificado para esa fase y todavía
no existe. `tests/test_docs_consistency.py` verifica la tabla contra el código en las dos
direcciones: un módulo sin fila, una fila `existe` sin archivo o una fila planificada cuyo
archivo ya existe hacen fallar el test. **Cada fase que crea un módulo cambia aquí su estado a
`existe`.**

| Paquete | Módulo | Estado |
|---|---|---|
| (raíz) | config | existe |
| data | loader | existe |
| data | schema | existe |
| data | validator | existe |
| data | profiling | existe |
| features | builder | existe |
| features | pipeline | existe |
| models | baseline | existe |
| models | estimators | existe |
| models | search_space | existe |
| models | evaluation | existe |
| models | fit_guard | existe |
| models | tracking | existe |
| models | registry | existe |
| tracking | mlflow_setup | existe |
| explain | global_explain | existe |
| explain | local_explain | existe |
| monitoring | drift | existe |
| monitoring | performance | existe |
| monitoring | report | existe |
| serving | contract | existe |
| serving | artifact | existe |
| serving | baseline | existe |
| serving | metrics | existe |
| serving | app | existe |
| serving | feedback | existe |

Qué hace cada módulo nuevo:

| Módulo | Responsabilidad |
|---|---|
| `serving/contract` | Esquemas Pydantic de petición y respuesta: el contrato de la [sección 5.2](#52-el-contrato-de-la-api) |
| `serving/artifact` | Carga el `.pkl` **sin importar mlflow**, verifica su sha256 contra el del ADR 0010 y expone sus metadatos |
| `serving/baseline` | Construye el baseline a partir de filas de referencia (función pura) y, cargado, marca una petición como fuera de referencia |
| `serving/metrics` | El catálogo de la [sección 5.4](#54-catálogo-de-métricas-de-prometheus) en un `CollectorRegistry` propio |
| `serving/app` | `create_app()`: endpoints, middleware de métricas HTTP y carga única del modelo al arrancar |
| `serving/feedback` | Memoria acotada de predicciones recientes por `request_id`, para cruzarlas con la etiqueta diferida (P1) |

### Scripts de `scripts/`

Mismo vocabulario que la tabla de módulos: `existe` quiere decir que el archivo está en el
repositorio; `fase N`, que está planificado para esa fase y todavía no existe.
`tests/test_docs_consistency.py` verifica esta tabla contra la carpeta en las dos
direcciones, con las mismas reglas.

| Script | Qué hace | Estado |
|---|---|---|
| `prepare_data.py` | CSV → dos parquet, validación y mediciones | existe |
| `run_training.py` | El AutoML: la búsqueda con el algoritmo como hiperparámetro | existe |
| `register_model.py` | Mide la estabilidad de la configuración elegida con tres semillas, la ajusta sobre toda la referencia, la serializa y la registra en MLflow | existe |
| `run_default_models.py` | Los baselines y las tres familias con hiperparámetros por defecto, por los dos splitters | existe |
| `run_ablation.py` | La ablación del ADR 0007: el modelo elegido sin la firma, por el arnés temporal al lado de `full` y de la regla, y sobre producción con su propio umbral de referencia | existe |
| `run_leakage_check.py` | La prueba del objetivo barajado, como test de permutación con el clasificador aleatorio como control; es de la fase 2 porque necesita un modelo contra el que barajar | existe |
| `diagnose_head.py` | Qué tiene la cabeza del ranking de un modelo permutado (ERR-013) | existe |
| `diagnose_ap.py` | De qué bloques de puntaje sale el PR-AUC de un modelo permutado (ERR-013) | existe |
| `run_interpretability.py` | Explica el artefacto: la compuerta de SHAP sobre la firma, las importancias globales lado a lado, ICE y PDP —`amount` también sobre su rango completo—, los cuatro casos locales con las cuentas del caso b, y adjunta figuras y tablas a la versión 1 del Model Registry | existe |
| `run_monitoring.py` | Mide producción: el desempeño por ventanas de 24 steps al umbral fijo junto a la regla, por tipo de transacción, el precio de los fraudes que el modelo pierde, el criterio de degradación, el drift por PSI y KS, el reporte HTML de Evidently y su contraste con los instrumentos propios | existe |
| `build_reference_baseline.py` | Lee solo la referencia y escribe `app/model/reference_baseline.json`: el percentil 99,9 por campo monetario y la tasa esperada de la regla de drift | existe |
| `smoke_test_api.py` | Verifica una API viva (local, contenedor o Render) con casos conocidos; solo librería estándar, para correr en el runner del CD | existe |
| `simulate_traffic.py` | Envía filas de producción a la API, con control positivo opcional y etiquetas diferidas, y guarda un log local | existe |
| `run_online_drift_report.py` | Reporte de Evidently de las peticiones simuladas contra una muestra de la referencia, con el test que elige Evidently por columna; con `--shifted-only`, el control positivo | existe |
| `batch_predict.py` | Despliegue batch: puntúa producción por lotes con el artefacto y el umbral de la API, escribe un CSV y un resumen versionado | existe |
| `promote_model.py` | Pone el alias `production` a la versión 1 del registro, con las etiquetas de despliegue, y lo verifica releyéndolo por el alias | existe |

`run_prediction.py` salió del plan del Curso III porque un script de predicción por lotes no
tenía usuario. En el Curso IV sí lo tiene: la arquitectura de referencia del curso (Clase 10)
incluye un despliegue batch, y ese papel lo cumple `batch_predict.py`.

---

## 8. Estrategia de Git

**Modelo:** el mismo del Curso III, GitHub Flow con `develop` persistente (detalle en
[`GIT_STRATEGY.md`](GIT_STRATEGY.md)).

```
main ────●──────────────●───────────────●──────────► v2.0.0
         ▲ v1.0.0       ▲ primer deploy  ▲ cierre
develop ─●──●──●──●──●──●──●──●──●──●──●─●
             \   /  \   /  \    /  \   /
       feature/06  feature/07 feature/08 feature/09
```

- Una rama por fase: `feature/06-serving`, `feature/07-cicd-deploy`, `feature/08-monitoring`,
  `feature/09-closing`.
- Cada fase entra a `develop` por PR, con Conventional Commits y merge commit (no squash).
- **Cada merge a `main` despliega.** `main` recibe PRs desde `develop` cuando hay algo
  desplegable: el primero al cerrar la fase 7, y el último al cerrar la fase 9. Así el CD queda
  ejercitado varias veces antes del tag, no una sola.
- **Tag `v2.0.0` al final**, con release notes, y la versión de `pyproject.toml` en `2.0.0`
  (desde la fase 9; antes decía `0.1.0`).
- Después del tag, **ningún commit** hasta pasada la fecha de entrega.

---

## 9. Plan por fases

> El avance se mide por hitos, no por días. **Fecha límite inamovible:** último commit el
> sábado 12 de diciembre de 2026. Cada fase termina con su rama mergeada a `develop` vía PR.
> Prioridad de cada tarea: **P0** obligatoria, **P1** debería, **P2** fuera salvo que sobre
> tiempo.

### FASE 6 — Serving · `feature/06-serving`

**Objetivo:** la API corre en un contenedor local y responde con el modelo real.

**Antes del primer prompt (humano):**
- `git mv docs/ROADMAP.md docs/ROADMAP_CURSO_III.md`; agregar este documento como
  `docs/ROADMAP.md` y `docs/ENUNCIADO_CURSO_IV.md`.
- Docker Desktop corriendo.

| Turno | Tareas | P |
|---|---|---|
| 6A | Separar dependencias en base + grupos `ml` y `api` (D5) · mover el `.pkl` a `app/model/` con `ARTIFACT_PATH` en `config.py` (D4) · actualizar `CLAUDE.md` (contexto del Curso IV) y `DEPENDENCIES.md` · ADR 0014 y 0015 | P0 |
| 6B | `build_reference_baseline.py` + el JSON · módulos `serving/` (contract, artifact, baseline, metrics, app) · `app/main.py` · tests con `TestClient`, **incluido uno que falla si la app importa mlflow, shap, optuna o evidently**, y el control positivo del drift · ADR 0016 | P0 |
| 6C | `Dockerfile` + `.dockerignore` · `smoke_test_api.py`. El build quedó para el 6D: la máquina no tenía Docker (ERR-029) | P0 |
| 6D | Build y `docker run` en local, con sus mediciones · `libgomp1` en la imagen · job `container` en `ci.yml`: el build de la imagen en los PRs, adelantado desde el 7B | P0 |

> ✅ **Hito 6:** CI en verde en sus dos jobs, *Lint, types and tests* y *Container image*;
> `docker run` en local y `smoke_test_api.py` pasa contra el
> contenedor; tamaño de la imagen medido y reportado (715,4 MB sin comprimir, 213,6 MB
> comprimida); RSS bajo 512 MiB (220 MiB tras 200 predicciones, ADR 0014); la tabla de la
> sección 7 marca `existe` los módulos y scripts de la fase 6.
>
> **Cumplido** (PR #18, merge `03b08f6`). En Linux, el job `image` del CD del commit `f28328f`
> repite las mediciones: 715,4 MB sin comprimir, 213,6 MB comprimida y un RSS de 217,6 MiB en
> reposo y 220,6 MiB tras 200 predicciones, con sus 20 verificaciones en verde (`README.md`,
> sección d.5).

### FASE 7 — CI/CD y Render · `feature/07-cicd-deploy`

**Objetivo:** un merge a `main` termina en una URL pública que sirve ese commit.

**Antes del prompt (humano):**
1. Cuenta de Docker Hub, repositorio público `fraud-detection-api` y Personal Access Token
   Read & Write.
2. **Primera imagen subida a mano** desde la máquina local, que ya tiene Docker: construida
   desde `develop` y publicada como `bootstrap` y `latest`. Render necesita una imagen existente
   para crear el servicio (paso 3). No la sube el CD porque `workflow_dispatch` exige que el
   workflow esté en `main`, y `cd.yml` llega ahí recién con el primer merge de la fase 7.
3. En Render: *New → Web Service → Existing image* →
   `docker.io/<usuario>/fraud-detection-api:latest`, instancia Free, health check `/health`.
   Copiar el deploy hook. Todo lo que no es el tag tiene que coincidir con el `imgURL` que manda
   el CD, `docker.io/<usuario>/fraud-detection-api:sha-<7>`; si no, Render rechaza el deploy.
4. En GitHub, las variables y secrets de la [sección 5.6](#56-cicd-y-despliegue).

| Turno | Tareas | P |
|---|---|---|
| 7A | `cd.yml` (jobs `image` y `deploy`), con `GIT_SHA` e `IMAGE_TAG` como build args (`/info` ya los reporta desde el 6B) · `HEAD` en `/` y `/health` · pendientes del hito 6: OpenMP a 0,1 de CPU, `*.sh` en LF · ADR 0017 | P0 |
| 7B | `render.yaml`. El build de la imagen en los PRs se adelantó al 6D | P1 |

> ✅ **Hito 7:** PR `develop → main` → CD en verde → `https://<servicio>.onrender.com/info`
> reporta el commit del merge y `/docs` abre Swagger.
>
> **Cumplido** con el 7A (PR #19 a `develop` y #20 a `main`, merge `858d660`, que Render reportaba
> como `git_sha` en la verificación del turno 8A, ADR 0018). En el último merge a `main` antes del
> cierre (PR #22, `f28328f`), el CD publicó `sha-f28328f` y `latest` con el mismo digest, y del deploy
> hook a que `/info` reportara el commit pasaron 43,3 s, con el smoke test en verde contra la URL
> pública. **El 7B, `render.yaml`, no se hizo: recortado por la regla de corte** (abajo).

### FASE 8 — Monitoreo · `feature/08-monitoring`

**Objetivo:** la evidencia que pide la carpeta de monitoreo, con datos reales y un control
positivo.

| Turno | Tareas | P |
|---|---|---|
| 8A | `docker-compose.yml` · `prometheus.yml` y `prometheus.render.yml` · Grafana provisionado y dashboard JSON · `monitoring/README.md` · ADR 0018, sin Evidently | P0 |
| 8B | `simulate_traffic.py` con `--shift` · `/feedback` + `serving/feedback` + panel de recall en línea | P0 · P1 |
| 8C | `run_online_drift_report.py` + excepción en pre-commit · `batch_predict.py` · `promote_model.py` · ADR 0018: Evidently | P0 · P1 · P0 |
| 8D (humano) | Correr compose + simulador; **capturas** de Prometheus (las dos consultas del enunciado), de Grafana (tráfico real y control positivo) y del reporte, con los nombres de `monitoring/README.md`; DagsHub público y verificado en incógnito | P0 |

> ✅ **Hito 8:** `docker compose up` + simulador → dashboard con datos; las capturas en
> `monitoring/evidence/`; los dos HTML en `reports/deliverables/`; alias `production` visible en
> DagsHub sin credenciales.
>
> **Cumplido** (PR #21, merge `6c133aa`), con una salvedad. El dashboard con datos, las ocho
> capturas (las dos de Evidently, del turno 9B), los dos HTML en línea y el alias `production`,
> puesto y releído por el alias, están (sección 5.5; ADR 0018, nota del turno 8C). **Que DagsHub abra sin credenciales no está
> registrado en ningún documento**: lo verifica el humano en una ventana de incógnito (sección 12).
> Se hicieron también los P1 de la fase: `/feedback` con el recall en línea y `batch_predict.py`.

### FASE 9 — Cierre · `feature/09-closing`

| Tarea | P |
|---|---|
| `git mv README.md docs/README_CURSO_III.md` y README v2 con las secciones a–e: problema y diagrama · diccionario de features · flujo E2E, arquitectura y modelo · stack (d.1–d.6) · conclusiones · links (Render, Docker Hub, DagsHub) · aviso de cold start ("abrir `/health` primero") | P0 |
| `MODEL_CARD.md`: sección de despliegue (dónde corre, cómo se llama, umbral, límites en línea) | P0 |
| Versión `2.0.0` en `pyproject.toml`; `DEPENDENCIES.md` y `GIT_STRATEGY.md` al día | P0 |
| Test de la tabla del diccionario contra el esquema Pydantic | P1 |
| **Verificación en clon limpio:** `uv sync`, `pytest`, `docker compose up`, el smoke contra Render y el link de DagsHub en incógnito, siguiendo solo el README | P0 |
| PR `develop → main` (último deploy) → tag **`v2.0.0`** con release notes | P0 |
| Envío: link del repositorio en el classroom; repositorio, API, Docker Hub y DagsHub por correo y/o WhatsApp | P0 |
| Lista de verificación de [`ENUNCIADO_CURSO_IV.md`](ENUNCIADO_CURSO_IV.md#13-lista-de-verificación-de-entrega), marcada | P0 |

> ✅ **Hito 9 — Entregado y congelado.**

### Regla de corte

Si el tiempo no alcanza, se sacrifica en este orden: (1) todo lo P2 (UI de Evidently con
snapshots, PSI en ventana móvil, Alertmanager, Kubernetes); (2) `/feedback` y el recall en
línea; (3) `render.yaml`; (4) `batch_predict.py`. El build de imagen en los PRs ya no está en
la lista: se hizo en el 6D. **Nunca se
sacrifica:** la API en Render, el CD con deploy hook, Prometheus y Grafana con capturas, el
README a–e y el tag. Lo que se corte se declara en el README.

**Lo que se recortó, al cierre (2026-12-12).** Del orden de sacrificio: (1) todo lo P2 —la UI de
Evidently con snapshots, el PSI en ventana móvil, Alertmanager y Kubernetes— y (3) `render.yaml`:
el servicio de Render se creó a mano en su panel y no está declarado como código. (2) `/feedback` y
(4) `batch_predict.py` no se recortaron: están hechos. Fuera de la lista, quedó sin capturar el job
`fastapi-render` (`prometheus_render.png`, opcional). El `README.md` lo declara en sus secciones d.3
y e.

---

## 10. Trazabilidad contra el enunciado

| Requisito (`ENUNCIADO_CURSO_IV.md`) | Dónde se cumple | Fase |
|---|---|---|
| a · Problema y diagrama de flujo | README v2 §a, a partir de la [sección 4](#4-arquitectura-de-la-solución) | 9 |
| b · Diccionario de features para `/predict` | README v2 §b ← `serving/contract.py` | 6 · 9 |
| c · Flujo E2E, arquitectura y mejor modelo | README v2 §c; ADR 0010 (modelo) | 9 |
| d.1 · Control de versiones | Git/GitHub, [sección 8](#8-estrategia-de-git) | 6–9 |
| d.2 · `.pkl` en `/app` | `app/model/fraud_detection_pipeline.pkl` (D4) | 6 |
| d.3 · IaC y despliegue | `Dockerfile`, `docker-compose.yml`, Grafana provisioning; `render.yaml` recortado y declarado en el README | 6 · 7 · 8 |
| d.4 · Librerías, frameworks y nube | [Sección 6](#6-stack-técnico) → README v2 §d | 9 |
| d.5 · CI/CD | `ci.yml` + `cd.yml`, deploy hook | 7 |
| d.6 · Métricas del modelo y de la aplicación | [Sección 5.4](#54-catálogo-de-métricas-de-prometheus), Grafana, Evidently | 6 · 8 |
| e · Conclusiones | README v2 §e | 9 |
| M1 · Prometheus con las dos métricas | `serving/metrics` + `monitoring/prometheus/` + captura | 6 · 8 |
| M2 · Dashboard de Grafana | `monitoring/grafana/` + captura | 8 |
| M3 · Reporte de Evidently | `reports/deliverables/*.html` | 8 |
| M4 · Carpeta de monitoreo | `monitoring/` | 8 |
| F1–F3 · MLflow público con modelo productivo | DagsHub + `promote_model.py` | 8 |
| E4 · Links de despliegue | Render + Docker Hub en el README y en el envío | 7 · 9 |
| Batch (implícito, Clase 10) | `batch_predict.py` | 8 |
| `.gitignore`, `.gitkeep`, PRs con merge | Ya vigentes desde el Curso III | — |
| Versión de entrega | Tag `v2.0.0` (ambigüedad A, pendiente de confirmar) | 9 |

---

## 11. Riesgos y mitigaciones

| Riesgo | Probabilidad | Mitigación |
|---|---|---|
| **Cold start de Render** (~1 min) justo cuando el docente prueba | Alta | Aviso en el README ("abrir `/health` primero"); el smoke del CD ya tolera la espera |
| **El pickle no carga en la imagen** (versiones, pyarrow, `libgomp1`) | Media | Versiones del lock, pyarrow en la base, `libgomp1` en la imagen (turno 6D), y el smoke test del contenedor en cada PR (job `container`) y **antes** de publicar la imagen |
| `ROOT_DIR` mal resuelto dentro del contenedor | Media | Instalación editable bajo `/app`, verificada con un build real (5.6) |
| **La imagen excede la RAM** de la instancia Free (512 MB) | Baja | Medido: ~221 MB sin la API; con la API, en el contenedor, las cifras del ADR 0014 (nota del turno 6D). La imagen no carga mlflow ni shap (test de imports), y el job `container` falla si el RSS del proceso (VmRSS del PID 1), en reposo o tras 200 predicciones, llega a 512 MiB |
| El disco efímero de Render pierde logs | Cierta | El log para Evidently sale de la simulación local |
| DagsHub privado o sin soporte de alias | Media | Verificar en incógnito; `promote_model.py` para y reporta en vez de improvisar |
| Un módulo nuevo rompe `test_docs_consistency` | Alta si se olvida | Los módulos ya están registrados como `fase N`; cada turno los pasa a `existe` |
| El HTML nuevo de Evidently choca con `check-added-large-files` | Cierta | Excepción por nombre exacto, como el del Curso III |
| La versión `v2.0.0` no es la que espera el docente | Media | Confirmarlo; si no se puede, justificarlo en el README. Solo cambia el tag |
| El tiempo | Alta | Regla de corte de la sección 9 |

---

## 12. Cómo trabajamos y pendientes

**Roles (los mismos del Curso III).** Claude en el chat es el **Arquitecto**: analiza, decide
con el humano y escribe los prompts. Claude Code en el repositorio es el **Ejecutor**:
implementa, mide y reporta con evidencia, **sin commitear** y sin decidir entre alternativas.
El humano commitea, abre los PRs y verifica. Los prompts siguen la estructura CONTEXT → TASK →
STRUCTURE TO CREATE → RULES → FILE SPECS → AFTER CREATING ALL FILES, y empiezan con "Modelo: X
· Chat: nuevo/mismo".

**Pendientes del humano:**
- [x] Cuenta de Docker Hub, repositorio público y token (antes de la fase 7): el CD del commit
  `f28328f` publicó `sha-f28328f` y `latest` en `diegoballesteros/fraud-detection-api`
- [ ] Revisar DagsHub en incógnito; hacerlo público si pide login
- [ ] Confirmar la versión de entrega con el docente (ambigüedad A)

---

*Documento vivo: se actualiza al cerrar cada fase.*

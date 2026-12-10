# Monitoreo

La carpeta de monitoreo que pide el enunciado (`docs/ENUNCIADO_CURSO_IV.md`, sección 5): la
configuración del stack local de Prometheus y Grafana, y la evidencia capturada con él. El diseño
está en `docs/ROADMAP.md`, sección 5.5, y las decisiones en el ADR 0018.

```
monitoring/
├── README.md                      ← este documento
├── prometheus/
│   ├── prometheus.yml             ← job "fastapi": la API de docker compose, cada 15 s
│   └── prometheus.render.yml      ← lo mismo + job "fastapi-render", solo para capturar evidencia
├── grafana/
│   ├── provisioning/
│   │   ├── datasources/prometheus.yml   ← el datasource, con uid fijo "fraud-prometheus"
│   │   └── dashboards/fraud-api.yml     ← el proveedor que carga grafana/dashboards/
│   └── dashboards/fraud-api.json        ← el dashboard, con uid fijo "fraud-detection-api"
└── evidence/                      ← las capturas (turno 8D)
```

## Cómo levantar el stack

Requisitos: Docker Desktop con Compose v2. Desde la raíz del repositorio:

```bash
# bash
GIT_SHA=$(git rev-parse --short HEAD) docker compose up -d --build
```

```powershell
# PowerShell
$env:GIT_SHA = git rev-parse --short HEAD; docker compose up -d --build
```

`docker compose up` construye la imagen de la API con el mismo `Dockerfile` que va a Render
(`IMAGE_TAG=compose`) y levanta los tres servicios en orden: Prometheus espera a que la API esté
*healthy*, y Grafana a que lo esté Prometheus. `docker compose ps` tiene que mostrar los tres
como `(healthy)`.

| Variable | Para qué | Si no está definida |
|---|---|---|
| `GIT_SHA` | El commit que reportan `/info` y `model_info` | `unknown`, igual que el `Dockerfile`: compose no puede correr `git` |
| `PROMETHEUS_CONFIG` | Qué archivo de `monitoring/prometheus/` carga Prometheus | `prometheus.yml` |
| `GRAFANA_ADMIN_PASSWORD` | La contraseña del usuario `admin` de Grafana | `admin`. Aceptable solo porque el stack es local |

Las variables salen del shell o de `.env`, que no se versiona; `.env.example` las documenta.

Para bajarlo: `docker compose down`. Los datos de Prometheus quedan en el volumen
`fraud-detection_prometheus-data` y sobreviven a un `down`; `docker compose down -v` los borra.
Grafana no guarda nada: su datasource y su dashboard se cargan de estos archivos en cada arranque.

## Las URLs

Todos los puertos escuchan solo en `127.0.0.1`: el stack es local, y el acceso anónimo y la
contraseña por defecto de Grafana no deben llegar a la red en la que está la máquina.

| Servicio | URL | Qué hay |
|---|---|---|
| API | http://localhost:8000 | `/docs`, `/health`, `/info`, `/predict`, `/feedback`, `/monitor` y `/metrics` |
| Prometheus | http://localhost:9090 | *Status → Target health*: el target `api:8000` del job `fastapi`. *Query*: las consultas del enunciado |
| Grafana | http://localhost:3000 | Abre directo en el dashboard *API de detección de fraude*, sin login |

**Grafana sin login.** Quien abre Grafana entra como anónimo con rol *Viewer*: ve el dashboard
y no puede editarlo ni crear otros. Para administrar, *Sign in* con `admin` y la contraseña de
`GRAFANA_ADMIN_PASSWORD`. El dashboard es provisionado: los cambios se hacen en
`grafana/dashboards/fraud-api.json`, y Grafana los recarga en 30 s.

**Diferencias con el Lab 10.** El laboratorio expone Prometheus en `/prometheus` y Prometheus lo
consulta en `host.docker.internal:8000`, la API corriendo fuera de Docker. Aquí la API expone
Prometheus en `/metrics` (la convención; el JSON del laboratorio vive en `/monitor`) y corre
dentro de compose, así que el target es `api:8000`. El job se llama `fastapi`, como en el
laboratorio, y por eso las consultas del enunciado funcionan igual.

## El job de Render: solo para capturar evidencia

`prometheus.render.yml` agrega el job `fastapi-render`, que consulta por HTTPS el `/metrics` de
la API pública (`https://fraud-detection-api-tv2r.onrender.com/metrics`) cada 30 s. **Se activa
solo para capturar la evidencia y se apaga enseguida.** La instancia gratuita de Render se duerme
tras 15 minutos sin tráfico; un scrape cada 30 s la mantiene despierta de forma artificial, y eso
va contra el uso esperado de un servicio gratuito.

```bash
# Activarlo: solo se recrea Prometheus. La API y Grafana no cambian.
PROMETHEUS_CONFIG=prometheus.render.yml docker compose up -d prometheus
# ... la captura ...
# Apagarlo: vuelve a prometheus.yml.
docker compose up -d prometheus
```

En PowerShell, `$env:PROMETHEUS_CONFIG = "prometheus.render.yml"` antes del primer comando y
`Remove-Item Env:PROMETHEUS_CONFIG` antes del segundo. Si Render estaba dormido, el primer scrape
puede vencer (10 s) mientras despierta, cerca de un minuto: el target queda en *down* hasta el
scrape siguiente que responda. En Grafana, el selector **Job** de arriba cambia el dashboard entre
`fastapi` y `fastapi-render`.

## Qué muestra cada panel

Cada panel tiene su descripción en Grafana (el ícono ⓘ junto al título). Todos filtran por el job
del selector.

| Fila | Panel | Consulta | Cómo se lee |
|---|---|---|---|
| Lab 10 | Peticiones, drift y CPU | `prediction_requests_total`, `prediction_drift_total`, `process_cpu_seconds_total` | Los tres gauges de la captura del enunciado: valores acumulados desde que arrancó la API. Vuelven a 0 si se reinicia |
| Modelo | Tasa de alertas de fraude | `fraud_alerts_total` / `prediction_requests_total`, en 5 min y acumulada | Fracción de predicciones sobre el umbral (0,4278). Sobre producción completa el modelo marcó el 0,648% de las filas (EVAL-011) |
| Modelo | Drift observado contra esperado | `increase(prediction_drift_total[5m]) / increase(prediction_requests_total[5m])` junto a `prediction_drift_expected_ratio` | La consulta de `docs/ROADMAP.md`, sección 5.3. Un desplazamiento es una tasa observada **sostenida** sobre la esperada (0,2827%); con pocas peticiones, una marca suelta no dice nada (ADR 0016) |
| Modelo | Distribución del score | `prediction_score_bucket`, desacumulado | Predicciones por intervalo de score desde el arranque; el límite 0.4277… es el umbral |
| Modelo | Recall en línea | `prediction_feedback_total`, final menos principio del rango: tp / (tp + fn) | Sobre el rango de tiempo elegido, con las etiquetas diferidas del simulador (`--feedback`). Al lado, cuántos fraudes etiquetados hay: con 19, un fraude perdido baja el recall a 0,947. Exacto mientras la API no se reinicie dentro del rango; no usa `increase()`, que extrapola (ERR-034). Sobre producción completa fue 0,9976 (EVAL-011) |
| Modelo | Precisión en línea | Ídem: tp / (tp + fp) | Ídem, con las alertas etiquetadas al lado. Sobre producción completa fue 0,9997 (EVAL-011) |
| Aplicación | Peticiones por segundo | `rate(http_requests_total[...])` por método y ruta | Incluye el piso del scrape (`/metrics`) y del `HEALTHCHECK` (`/health`) |
| Aplicación | Latencia p50 y p95 | `histogram_quantile` sobre `http_request_duration_seconds` por ruta | Latencia dentro de la API, sin la red |
| Aplicación | Errores por código de estado | `http_requests_total{status=~"[45].."}`, acumulado | Un conteo y no una tasa: un error aislado no aparecería en una tasa (ERR-032). Un 422 es el contrato, no un fallo |
| Aplicación | RSS del proceso | `process_resident_memory_bytes` | Contra la línea de 512 MiB, la RAM de la instancia gratuita de Render |
| Aplicación | Qué corre | `model_info` | Versión del registro, sha256 del artefacto y commit de la imagen |

**Un límite de las tasas.** La API crea la serie de cada combinación de método, ruta y código con
su primera petición, y `rate()` no cuenta ese primer valor. Lo que llega en el primer scrape de una
ruta nueva no aparece en *Peticiones por segundo* ni en la latencia; con tráfico continuo es solo
el arranque. Los contadores sin etiquetas (`prediction_requests_total` y los del modelo) existen
desde que arranca la API y no tienen este límite, y tampoco `prediction_feedback_total`: sus
cuatro resultados (`tp`, `fp`, `fn`, `tn`) nacen en 0 al arrancar la API.

## Las dos simulaciones de evidencia

`scripts/simulate_traffic.py` manda filas de producción (`step ≥ 401`) a la API, de a una, con los
cinco campos del contrato y nada más. Con `--feedback`, después de cada predicción manda la
etiqueta real de la fila a `/feedback`, con el `request_id` que devolvió la predicción: es lo que
alimenta los paneles de recall y precisión en línea. Las 3.000 filas son siempre las mismas
(`settings.RANDOM_STATE`), en orden de step. Corre con el entorno del proyecto, no con el de la
imagen:

```bash
# A: tráfico real de producción.
uv run python scripts/simulate_traffic.py --n 3000 --feedback
# Esperar al menos 5 minutos: el panel de drift usa ventanas de 5 minutos, y así las dos
# corridas no se mezclan en el mismo punto.
# B: control positivo. amount ×10 desde la mitad (fila 1.500); los otros campos no cambian.
uv run python scripts/simulate_traffic.py --n 3000 --feedback --shift amount=10 --shift-from 0.5
```

Los mismos comandos sirven en PowerShell. Cada corrida, a 50 predicciones por segundo (`--rps`),
dura alrededor de un minuto, imprime un resumen JSON y deja dos archivos en
`reports/simulation/`, que no se versiona: `sim_<UTC>.parquet`, una fila por transacción (lo
enviado, si se desplazó, el score, la decisión, los campos fuera de referencia, el `request_id`,
la etiqueta y la latencia), y `sim_<UTC>.json`, el resumen. Las horas de inicio y fin del resumen
(`run.started_at`, `run.finished_at`, en UTC) son las que se eligen como rango en Grafana.

Qué tiene que mostrar el resumen:

- **A:** la tasa fuera de referencia observada (`total.out_of_reference.observed_rate`) cerca de
  la esperada, 0,2827%; sobre producción completa es 0,2870%, 1,02 veces la esperada (ADR 0016).
- **B:** en `segments.unshifted`, lo mismo que A; en `segments.shifted`, la tasa claramente sobre
  la esperada. ×10 es el menor factor de 3, 5 y 10 que lleva la tasa sobre producción a 5 veces
  la esperada (ADR 0016, nota del turno 8B). Es un desplazamiento sintético, y así se declara en
  la evidencia. En esa misma mitad, el recall en línea cae: ×10 rompe la firma del fraude,
  `amount = oldbalanceOrg`, y el modelo deja de reconocer fraudes que sin desplazar marcaba. Es
  efecto de las filas sintéticas, no degradación del modelo (ADR 0016, nota del turno 8B).
- **En las dos:** `http` solo con 200, `feedback.disagreements_with_local` en 0 (la API y el
  script cuentan igual cada etiqueta) y `monitor_delta` igual a lo que el script contó: las
  predicciones, las marcas de drift, las alertas y las etiquetas que la API sumó durante la
  corrida.

Contra Render, el script se niega a pasar de 2 predicciones por segundo
(`--url https://fraud-detection-api-tv2r.onrender.com --rps 2`).

## La evidencia (turno 8D)

Las capturas van a `evidence/`, con el stack levantado y el simulador del turno 8B
(`scripts/simulate_traffic.py`) mandando filas de producción a `http://localhost:8000`:

| Archivo | Qué captura | Cómo |
|---|---|---|
| `prometheus_requests.png` | La consulta `prediction_requests_total` en Prometheus, con `job="fastapi"` en el resultado | http://localhost:9090, *Query*, pestaña *Table* |
| `prometheus_drift.png` | La consulta `prediction_drift_total`, igual | Ídem |
| `grafana_traffic.png` | El dashboard con tráfico real de producción: la fila Lab 10 y el drift observado plano cerca del esperado | http://localhost:3000, rango que cubra la simulación |
| `grafana_positive_control.png` | El dashboard con el control positivo (`--shift amount=10` desde la mitad): el drift observado salta sobre el esperado. Declarado como sintético | Ídem, después de la corrida con `--shift` |
| `prometheus_render.png` | Opcional: el target `fastapi-render` en *up* | Con `PROMETHEUS_CONFIG=prometheus.render.yml`, y apagarlo enseguida |
| `evidently_online_drift.png` | El reporte de drift en línea de Evidently (turno 8C) | `reports/deliverables/online_drift_report.html` en el navegador |

Cada captura muestra el rango de tiempo y el job. Si una captura cambia, el archivo se reemplaza
con el mismo nombre.

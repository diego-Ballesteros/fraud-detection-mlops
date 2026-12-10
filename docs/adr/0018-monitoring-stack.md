# ADR 0018 — El stack de monitoreo

- **Estado:** aceptado. Parcial: el turno 8C lo completa con Evidently.
- **Fecha:** 2026-12-09
- **Origen:** decisión del Arquitecto en el prompt del turno 8A, sobre el diseño de
  `docs/ROADMAP.md`, sección 5.5; el Ejecutor la transcribe. Las versiones salen de aplicar el
  criterio del prompt ("la estable actual, con tag exacto") a lo que el Ejecutor verificó en las
  fuentes oficiales el 2026-12-09. Lo construido y medido es del turno 8A.

---

## Contexto

El enunciado pide una carpeta de monitoreo "similar a" tres capturas del Lab 10
(`docs/ENUNCIADO_CURSO_IV.md`, sección 5): Grafana con tres gauges (`prediction_requests_total`,
`prediction_drift_total` y `process_cpu_seconds_total`), Prometheus con las consultas de los dos
contadores y `job="fastapi"`, y un reporte de Evidently. En el laboratorio, Prometheus corre en
Docker y consulta cada 15 s el `/prometheus` de una API que corre en el equipo, en
`host.docker.internal:8000`.

La API de este proyecto expone `/metrics` con el formato negociado (ADR 0014, nota del turno 6C)
y el catálogo de `docs/ROADMAP.md`, sección 5.4. Corre en Render, en la instancia gratuita, que se
duerme tras 15 minutos sin tráfico (ADR 0017).

## Decisión

### Un `docker-compose.yml` en la raíz, con tres servicios

| Servicio | Imagen | Puerto | Configuración |
|---|---|---|---|
| `api` | `fraud-detection-api:compose`, construida con el `Dockerfile` del repositorio, con `GIT_SHA` del commit e `IMAGE_TAG=compose` como build args | 8000 | La misma imagen que corre en Render; solo cambian los build args |
| `prometheus` | `prom/prometheus:v3.16.0` | 9090 | `monitoring/prometheus/`, y un volumen nombrado para los datos |
| `grafana` | `grafana/grafana:13.4.0` | 3000 | `monitoring/grafana/provisioning/` y `monitoring/grafana/dashboards/` |

Healthchecks en los tres servicios, porque las tres imágenes lo permiten, y Prometheus espera a
que la API esté *healthy*.

### Dos archivos de Prometheus

- `prometheus.yml`: el job `fastapi`, con target `api:8000`, `metrics_path: /metrics` y un
  scrape cada 15 s. Es el job del laboratorio, pero dentro de la red de compose.
- `prometheus.render.yml`: el mismo job, más `fastapi-render`, que consulta por HTTPS
  `fraud-detection-api-tv2r.onrender.com/metrics` cada 30 s.

Compose elige el archivo con `PROMETHEUS_CONFIG`, y por defecto usa `prometheus.yml`. **El job de
Render se activa solo para capturar evidencia**, porque mantener despierto de forma artificial un
servicio gratuito va contra el uso esperado de Render (`docs/ROADMAP.md`, sección 5.5).

### Versiones fijadas con tag exacto, nunca `latest`

El criterio del prompt es la versión estable actual. Verificado el 2026-12-09 en los releases de
GitHub de cada proyecto, en la página de ciclo de vida de Prometheus y en Docker Hub, donde los dos
tags existen:

| Imagen | Tag fijado | Publicado | Por qué este | Lo que no se eligió |
|---|---|---|---|---|
| `prom/prometheus` | `v3.16.0` | 2026-11-05 | GitHub lo marca como *latest release*: es la minor estable más reciente | `v3.17.0-rc.1` (2026-12-08), una pre-release. `v3.13.7` (2026-12-09), un parche de la línea **LTS** 3.13, con soporte hasta el 2027-07-31 según prometheus.io |
| `grafana/grafana` | `13.4.0` | 2026-12-08 | GitHub lo marca como *latest release*: es la minor más reciente | 13.3.3, 13.2.8, 13.1.12, 13.0.15 y 12.4.17, parches de minors anteriores publicados el mismo día |

**Para revisión del Arquitecto:** el criterio "la estable actual", aplicado al pie de la letra, da
3.16.0. La alternativa es la LTS 3.13, si lo que importa es la duración del soporte: según
prometheus.io, una minor deja de recibir correcciones cuando sale la siguiente (ciclo de 6
semanas), y la 3.17 ya está en release candidate. Para una entrega congelada el 2026-12-12 no hay
diferencia práctica, y cambiar de versión es cambiar una línea. Se deja señalado, no decidido.

### Grafana como código

El datasource de Prometheus se provisiona con uid fijo (`fraud-prometheus`), un proveedor carga
los dashboards de `monitoring/grafana/dashboards/`, y el dashboard (`fraud-api.json`) tiene uid
fijo (`fraud-detection-api`). `docker compose up` lo deja listo sin clics (`docs/ROADMAP.md`,
sección 5.5).

### Acceso anónimo como Viewer

El acceso anónimo queda activo, con rol Viewer, para que el dashboard se vea sin login. La
contraseña del usuario `admin` sale de `GRAFANA_ADMIN_PASSWORD` en `.env`, documentada en
`.env.example`, y solo si no está definida vale `admin`, documentado como uso local.

## Detalles de implementación del turno 8A

Los eligió el Ejecutor al construir, **para revisión del Arquitecto**. Ninguno cambia las
decisiones de arriba.

- **Los puertos escuchan solo en `127.0.0.1`.** Con acceso anónimo y `admin` como contraseña por
  defecto, Grafana no debe quedar visible en la red de la máquina.
- **`GIT_SHA` sale del shell o de `.env`; si falta, vale `unknown`**, igual que el `Dockerfile`.
  Compose no puede correr `git`. La alternativa, hacerla obligatoria con `${GIT_SHA:?…}`, rompe
  todos los comandos de compose y no solo el build: medido con un compose mínimo, sin la variable,
  `docker compose ps`, `down` y `config` salen con 1, y con ella `ps` sale con 0. El README de
  `monitoring/` da el comando con el commit, para bash y para PowerShell. Cambiar de archivo de
  Prometheus sin `GIT_SHA` no recrea la API: los build args no forman parte de la configuración
  del contenedor (medido con `docker compose --dry-run up -d prometheus`: la API queda
  `Running`).
- **El healthcheck de la API es el de la imagen, con `start_interval: 2s`**. Compose no acepta
  `start_interval` sin `start_period` (*"healthcheck.start_interval requires
  healthcheck.start_period to be set"*), así que declara también el `start_period` de 30 s del
  `Dockerfile`. El contenedor queda con el `test`, el intervalo de 30 s y el timeout de la imagen,
  más el `StartInterval` de 2 s (`docker inspect`). Sin ese campo, la API llegaría a *healthy* en
  el primer sondeo, a los 30 s, y Prometheus esperaría hasta entonces.
- **Los healthchecks de Prometheus y de Grafana** usan `wget`: BusyBox en la imagen de Prometheus
  y Alpine en la de Grafana. Consultan `/-/ready` y `/api/health`.
- **Grafana espera a que Prometheus esté *healthy***, además de que Prometheus espera a la API.
- **Grafana no tiene volumen de datos.** Todo lo que muestra se provisiona en cada arranque, y la
  contraseña de `admin` se aplica en cada recreación.
- **El proveedor no deja editar ni borrar el dashboard desde la interfaz**
  (`allowUiUpdates: false`, `disableDeletion: true`): la fuente es el archivo, que Grafana
  recarga cada 30 s. El dashboard es además la página de inicio de Grafana.
- **El dashboard tiene una variable `job`** (`fastapi` o `fastapi-render`), para que el mismo
  dashboard sirva a los dos jobs sin mezclar sus series.
- **La fila "Lab 10" es un solo panel con tres gauges**, como el único panel de la captura.
- **El panel de errores muestra un conteo acumulado, no una tasa:** con una tasa, un error
  aislado no aparece nunca (ERR-032).
- **`.dockerignore` excluye `monitoring/` y `docker-compose.yml`**: no son parte de la API, y la
  evidencia (capturas) no debe viajar al contexto del build.
- **El proyecto de compose se llama `fraud-detection`**, así que el volumen es
  `fraud-detection_prometheus-data` en cualquier carpeta en la que se clone el repositorio.

## Verificación (turno 8A, 2026-12-09)

Docker Desktop 4.102.0, motor 29.10.1, Compose v5.8.1, con la imagen construida desde el commit
`f3b690e` más el árbol de trabajo del turno.

| Verificación | Resultado |
|---|---|
| `promtool check config`, con el `promtool` de la imagen fijada | Los dos archivos, *SUCCESS*. Control: una copia con `scrape_interval: 30parsecs` falla (*unknown unit "parsecs"*) |
| `docker compose up -d --build`, con las capas de la imagen en caché | Exit 0 en 9 s; los tres servicios *healthy* (Grafana, 5 s después) |
| Target `fastapi` en `/api/v1/targets` | `up`, `lastError` vacío, scrape de 9 ms; ningún `warn` ni `error` en el log de Prometheus |
| El formato negociado | Prometheus/3.16.0 pide OpenMetrics 1.0.0 y la API responde `application/openmetrics-text; version=1.0.0; charset=utf-8; escaping=allow-utf-8` (ADR 0014, nota del turno 8A) |
| 50 predicciones: las 2 del smoke test (8 de 8) y 48 de un bucle, 8 de ellas sintéticas con `amount` sobre el corte | `prediction_requests_total` 50, `prediction_drift_total` 8 y `fraud_alerts_total` 19 en Prometheus, con `job="fastapi"` e `instance="api:8000"`: lo mismo que contaron las respuestas y `/monitor`. Un segundo lote: 98, 16 y 37 |
| Grafana | `/api/health`, `database: ok`, 13.4.0. El datasource `fraud-prometheus` responde *"Successfully queried the Prometheus API"*. El dashboard se encuentra por su uid, provisionado, y un anónimo no puede editarlo |
| Acceso anónimo | Un `POST /api/dashboards/db` anónimo recibe 403 (*"Permissions needed: any of dashboards:create, dashboards:write"*). Control: el mismo `POST` como `admin` da 200; ese dashboard se borró |
| Las 18 consultas de los 9 paneles, por `/api/ds/query`, como anónimo | Todas con 200 y datos. El dashboard se miró renderizado con Edge headless, y así se encontró ERR-032 |
| Control negativo: `docker compose stop api` | El primer scrape fallido, 8 s después: target `down`, `up{job="fastapi"}` = 0, *"lookup api on 127.0.0.11:53: no such host"*. Con `docker compose start api`, la API vuelve a *healthy* y el target a `up` en 10 s, con los contadores en 0 |
| `PROMETHEUS_CONFIG=prometheus.render.yml` | Solo se recrea Prometheus. El target `fastapi-render` queda `up` 44 s después, el tiempo que tarda Render en despertar, con un scrape de 0,43 s; `model_info` de Render reporta `git_sha` `858d660`. El job estuvo activo 63 s y se volvió a `prometheus.yml` |
| El volumen de Prometheus | Después de dos recreaciones de Prometheus, `max_over_time(prediction_requests_total[30m])` sigue dando 98 |

## Consecuencias

- La API de compose es la misma imagen que corre en Render: un defecto que se ve en local es un
  defecto de la imagen.
- Los contadores vuelven a 0 cuando la API se reinicia. Los gauges de la fila "Lab 10" muestran
  lo acumulado desde que arrancó la API, no desde que arrancó el stack.
- Mientras el job de Render está activo, la instancia de Render no se duerme. Por eso se activa
  solo durante la captura.
- **Pendiente para el turno 8C:** Evidently, con su reporte en línea, completa este ADR.

**Nota de estado (2026-12-09, turno 8B): recall y precisión en línea, y un test del dashboard.**

- **Dos paneles nuevos en la fila "Modelo"**: *Recall en línea* y *Precisión en línea*, de tipo
  stat, sobre el rango de tiempo del dashboard: `tp` sobre `tp + fn` (o `tp + fp`), con el conteo
  de fraudes (o alertas) etiquetados al lado. Cada término es el contador
  `prediction_feedback_total` al final del rango menos el del principio
  (`max_over_time - min_over_time`). No sale de `increase()`, que extrapola: infló el conteo y
  sesgó el cociente (ERR-034). Es exacto mientras la API no se reinicie dentro del rango. Las
  etiquetas son las diferidas del simulador (`/feedback`, ADR 0014, nota del turno 8B), y la
  descripción lo dice.
  La fila "Aplicación" baja 6 unidades; el dashboard tiene ahora 11 paneles con datos.
- **`tests/test_dashboard.py`** verifica el JSON sin Grafana: que cada métrica de cada consulta
  exista en el catálogo de `serving/metrics.py` (leído del registro que arma `create_metrics`) o
  entre las métricas de proceso de `ProcessCollector`, que cada panel tenga descripción y unidad,
  y que todo datasource sea el uid provisionado. Cada verificación corre antes contra una copia
  rota del dashboard: una métrica inventada, un panel sin descripción, otro sin unidad y otro uid
  hacen fallar la verificación. La lista de métricas de proceso se comparó con lo que expone
  `ProcessCollector` en el contenedor de la API, en Linux: las seis, iguales. Ese test se salta en
  Windows, porque el colector lee `/proc`, y corre en el CI.

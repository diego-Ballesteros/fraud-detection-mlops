# ADR 0018 — El stack de monitoreo

- **Estado:** aceptado. Completo desde el turno 8C, con Evidently (nota al final); hasta entonces, parcial.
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

**Nota de estado (2026-12-11, turno 8C): Evidently en línea y el despliegue batch.** Con esta nota
el ADR queda completo. Las mediciones y su lectura están en `docs/analysis/online_monitoring.md`;
cómo correr cada cosa, en `monitoring/README.md`.

- **Dos reportes de Evidently en línea**, con `scripts/run_online_drift_report.py`:
  `reports/deliverables/online_drift_report.html` (la corrida A, tráfico real) y
  `online_drift_report_shift.html` (solo la mitad desplazada de la corrida B, el control positivo).
  La actual son las filas que la API respondió, con los campos tal como se enviaron y el score que
  devolvió; la referencia, una muestra del periodo de referencia puntuada con el artefacto que carga
  la API (`serving.artifact`, sha256 verificado), in-sample. La lógica vive en `monitoring/report.py`
  (`online_frame`, `build_online_report`, `column_drift`), junto al reporte de la fase 4.
- **Tipos declarados, test elegido por Evidently**, como pidió el prompt: `amount`,
  `oldbalanceOrg`, `oldbalanceDest` y `score` numéricas; `type` y `hour` (`step % 24`) categóricas.
  En 0.7.23 Evidently elige por el tamaño de la referencia (leído en `_get_default_stattest`): con
  más de 1.000 filas, Wasserstein normalizada por la desviación estándar de la referencia y
  Jensen-Shannon, umbral 0,1; con 1.000 o menos, KS y chi-cuadrado. Un test lo fija con las dos
  referencias. Su veredicto por columna es el estado del test que Evidently asocia a cada métrica de
  drift, así que el reporte corre con `include_tests=True`, y el HTML muestra también esos tests.
- **El control positivo se exige, no se mira.** Con `--shifted-only`, el script sale con 1 si
  `amount` no tiene drift. En los tests, una muestra con `amount` ×10 da drift solo en `amount`, y dos
  muestras de una misma distribución no dan drift en ninguna columna; con cinco semillas, la
  distancia más alta del control negativo es 0,068 y la de `amount` ×10 va de 8,8 a 9,7.
- **Resultado:** A, drift en `hour` (Jensen-Shannon 0,199) y `score` (0,272); B desplazada, en
  `amount` (2,747), `hour` y `score`. Para leerlos, el script repite la comparación sobre las filas
  legítimas solas: la hora sigue (0,200) y el score de A no (0,018), así que el drift del score es la
  mezcla de clases. Los HTML pesan 3.985.162 y 3.985.756 bytes, y tienen su excepción, por nombre
  exacto, en `check-added-large-files`. Evidently los escribe con tres líneas en blanco con sangría,
  16 bytes por archivo, que el hook `trailing-whitespace` recorta: un HTML regenerado falla ese hook
  una vez, y queda bien al volver a agregarlo.
- **El despliegue batch**, con `scripts/batch_predict.py`: producción entera en 12 lotes de 50.000
  filas, con el artefacto y el umbral de la API, un CSV no versionado y un resumen versionado,
  `reports/deliverables/batch_summary.json`. Reproduce EVAL-011 en conteos enteros: 3.727 de 3.736
  fraudes, un falso positivo, y la regla con 3.633 y ninguno. Cómo correrlo como job programado
  (cron o un workflow con `schedule`) está en `monitoring/README.md`, sin implementar, porque los
  datos no están en el repositorio. Lee con el loader del proyecto, que exige `isFraud`: un archivo
  sin etiquetas no está soportado.
- **El alias `production`** quedó en la versión 1 de `fraud-detection-pipeline` en DagsHub, con las
  etiquetas `deployment.platform`, `deployment.url` y `deployment.image`, por
  `scripts/promote_model.py`. DagsHub aceptó el alias. Releído por el alias, vuelve la versión 1, de
  la corrida `e1fb3e9b12ed4dfc9a025a751eb9ff04` (ADR 0010), con el sha256 del artefacto; una segunda
  corrida no escribió nada.
- **Las capturas finales** son seis, listadas en `monitoring/README.md`. La evidencia de Evidently
  son los HTML, no una captura, y el job de Render no se capturó.

**Para revisión del Arquitecto**, detalles que eligió el Ejecutor:

- *La muestra de referencia tiene 100.000 filas.* El prompt pedía un tamaño declarado. Medido sobre
  el log A en una medición ad hoc del Ejecutor, no versionada: con 3.000, 30.000 y 100.000 filas y
  cinco semillas cada una (42 a 46), el veredicto de Evidently es el mismo en todas las columnas; lo
  que se mueve con el tamaño es la distancia del score, entre 0,20 y 0,46 con 3.000 filas y entre
  0,27 y 0,32 con 100.000, porque la referencia tiene 0,077% de fraude y una muestra chica trae uno o
  dos.
- *La comparación sobre las filas legítimas* y la corrida por décimos se imprimen, no van al HTML:
  son para leer los números (como en el script de la fase 4), no parte del entregable.
- *El CSV del batch identifica cada fila por `source_row`*, su posición en el parquet, el mismo
  identificador que usa el log del simulador.
- *Los nombres de las etiquetas de despliegue* siguen el espacio con punto de las etiquetas de datos
  (`data.*`).

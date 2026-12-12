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

**Nota de estado (2026-12-08, turno 6C), decisiones del Arquitecto sobre la API.**

*D8 se endurece: el tipo JSON también es contrato.* `TransactionRequest` pasa a `strict=True` y
mantiene `extra="forbid"`. Medido a través de `TestClient`, es decir por JSON, sobre el modelo
real, antes y después del cambio:

| Petición (el ejemplo de la sección 5.2 con un campo cambiado) | Modo laxo (antes) | `strict=True` (ahora) |
|---|---|---|
| El ejemplo, sin cambios | 200 | 200 |
| `"amount": 181000` (entero en un campo `number`) | 200 | 200, con la misma probabilidad |
| `"step": true` | 200: se puntuó como `step` 1 | 422, `int_type` en `step` |
| `"amount": "100"` | 200: se puntuó como un monto de 100, legítima | 422, `float_type` en `amount` |
| `"step": 450.0` | 200 | 422, `int_type` en `step` |
| `"step": "450"` | 200 | 422, `int_type` en `step` |

En modo laxo un error del cliente se convertía en una predicción con 200. Los cuatro rechazos y
la aceptación del entero los fijan `test_a_value_of_another_json_type_is_422_not_coerced` y
`test_an_integer_in_a_float_field_is_accepted` (`tests/test_serving_app.py`). Un efecto en el
contrato a nivel de esquema: `"NaN"` e `"Infinity"` escritos como texto ya no llegan a la
comprobación de finitud; se rechazan antes, por tipo (`float_type`). Siguen siendo 422. El token
JSON `NaN` sin comillas sigue rechazándose con `finite_number` (ERR-028).

*`/metrics` negocia el formato.* El formato sale de
`prometheus_client.exposition.choose_encoder` aplicado al `Accept` de la petición, y el
content-type de la respuesta es el que devuelve ese encoder (`ServingMetrics.exposition`). Antes,
toda respuesta salía con `CONTENT_TYPE_LATEST` de prometheus-client 0.26,
`text/plain; version=1.0.0; charset=utf-8`, fuera cual fuera el `Accept`. Medido con
prometheus-client 0.26.0:

| `Accept` de la petición | Content-type de la respuesta |
|---|---|
| El de Prometheus 2.x | `application/openmetrics-text; version=1.0.0; charset=utf-8; escaping=underscores`, terminado en `# EOF` |
| El de Prometheus 3.x | `application/openmetrics-text; version=1.0.0; charset=utf-8; escaping=allow-utf-8`, terminado en `# EOF` |
| Vacío, o `*/*` | `text/plain; version=0.0.4; charset=utf-8` |

Los dos `Accept` de Prometheus del test se escribieron a partir del código de scrape de
Prometheus, no se capturaron de un scrape real. `choose_encoder` toma la primera entrada que
soporta, en orden, así que los valores de `q` no cambian qué encoder responde. El scrape real se
ve en la fase 8.

*El contenedor.* El `Dockerfile`, el `.dockerignore` y las tareas `docker-build` y `docker-run`
están escritos, pero **la imagen no se construyó en este turno**: la máquina de desarrollo no
tiene Docker (ERR-029). Las mediciones del contenedor (tamaño, `ROOT_DIR`, ausencia de mlflow,
usuario, smoke test, puerto por variable, memoria y `HEALTHCHECK`) van en la nota del turno que
lo construya. Las decisiones no cambian.

**Nota de estado (2026-12-09, turno 6D): la imagen, construida y medida.** Docker Desktop 4.102.0
con el backend WSL 2 (ERR-029, cerrado), motor 29.10.1 y almacén de imágenes de containerd. La
imagen se construyó del árbol de trabajo de este turno con `GIT_SHA=f8d146e`, el commit `HEAD`.

*`libgomp1` en la etapa final.* El `lib_lightgbm.so` de la rueda 4.7.0 declara `libgomp.so.1`, el
runtime de OpenMP, la rueda no lo trae y `python:3.11-slim` (Debian trixie) tampoco. En la
imagen construida con el `Dockerfile` del 6C, sin el paquete, `import lightgbm` falla con
`OSError: libgomp.so.1: cannot open shared object file`, `ldd` da `libgomp.so.1 => not found`, y
la API no arranca (*"Application startup failed"*), porque deserializar el modelo importa
lightgbm. La rueda de scikit-learn sí trae una copia propia, renombrada por auditwheel
(`scikit_learn.libs/libgomp-e985bcbb.so.1.0.0`), pero el cargador dinámico no la encuentra cuando
busca `libgomp.so.1`. Con `apt-get install --no-install-recommends libgomp1` (14.2.0-19) y las
listas de apt borradas, la capa ocupa 844 kB, `ldd` resuelve
`/lib/x86_64-linux-gnu/libgomp.so.1` y lightgbm 4.7.0 importa.

| Medición | Resultado |
|---|---|
| Build en frío, con la descarga de las imágenes base | 55,8 s, exit 0 |
| Contexto que recibe el build | 42 archivos, 1.230.983 bytes (BuildKit: *"transferring context: 1.23MB"*), igual que la emulación del 6C. Exportado con `--output type=local`: no entran `.env`, `data/`, `.venv/`, `mlruns/`, `notebooks/` ni `.git`. El mismo `find` sobre el árbol de trabajo encuentra `.env`, `.git`, `.venv/` (1,2 GB), `data/` (735 MB) y `notebooks/` |
| Tamaño sin comprimir (suma de las capas de `docker history`) | 715,4 MB (682,2 MiB); el entorno `/app/.venv` ocupa 546 MiB |
| Tamaño comprimido | 215 MB según containerd; 213,6 MB con `docker save \| gzip` |
| Lo que muestra `docker image ls` | 930 MB: con el almacén de containerd suma las capas desempaquetadas y los blobs comprimidos (715,4 + 215). Con el almacén clásico sería solo lo primero, así que esa cifra no se compara entre máquinas |
| `settings.ROOT_DIR` y `ARTIFACT_PATH` | `/app` y `/app/app/model/fraud_detection_pipeline.pkl`, que existe |
| `import` de mlflow, shap, optuna, evidently y matplotlib | Los cinco fallan con `ModuleNotFoundError`. Control: `import fastapi` sale con 0 |
| `id -u` | 10001, el usuario `app` |
| De `docker run -d -p 8000:8000` al primer 200 de `/health` | 3,7 s |
| `smoke_test_api.py --expect-git-sha f8d146e` | 8 de 8 verificaciones, exit 0 |
| Control negativo, `--expect-git-sha 0000000` | Exit 1: *"/info reports git_sha 'f8d146e', expected '0000000'"* |
| `-e PORT=10000 -p 10000:10000` | Smoke 8 de 8; uvicorn escucha en `0.0.0.0:10000`, y dentro del contenedor el 8000 rechaza la conexión |
| Memoria en reposo (`docker stats`) | 140,3 MiB, con el modelo cargado y ninguna predicción |
| Memoria tras 200 predicciones, todas con 200 | 142,3 MiB según `docker stats`; RSS del proceso (`process_resident_memory_bytes`), 220 MiB |
| `HEALTHCHECK` | Los dos contenedores llegan a `healthy`, también el de `PORT=10000` |
| `docker stop` | uvicorn es el PID 1 (*"Started server process [1]"*). `docker stop` tarda 1,2 s, lejos de los 10 s tras los que llega el SIGKILL; el contenedor sale con 0 y el log termina en *"Application shutdown complete"* |

*Las dos cifras de memoria miden cosas distintas.* `docker stats` informa la memoria del cgroup
menos su caché de archivos inactiva: medido, 162.246.656 − 6.160.384 bytes = 148,8 MiB, la misma
cifra que `docker stats` imprimió en ese momento. El RSS del proceso suma 132,6 MiB de memoria
anónima y 87,2 MiB de páginas de archivos mapeados, las bibliotecas compartidas. El cgroup de ese
contenedor solo tenía 12,8 MB de páginas de archivo. Que las demás se cargaran a la cuenta de los
contenedores anteriores de la misma imagen, que las leyeron primero, **se infiere, no se midió**.
Un contenedor nuevo en Render las pagaría, así que la cifra prudente es el RSS: 220 MiB, menos de
la mitad de los 512 MB de la instancia gratuita.

*El tamaño frente al hito 6.* El hito pide "menos de ~700 MB". La imagen pesa 715,4 MB, que son
682,2 MiB: por encima en MB y por debajo en MiB. Este turno no lo resuelve.

*El job `container` de `ci.yml`.* Repite en Linux todas las mediciones de la tabla salvo el
contexto, con `IMAGE_TAG=ci`, y cada verificación hace fallar el job. La memoria falla desde
512 MiB después de las 200 predicciones. El tamaño solo se reporta: decisión del humano
(2026-12-09), porque el ~700 MB del hito es aproximado y la imagen ya está en el borde, y un
umbral ahí sería ruido o un rojo inmediato. Se descartaron un umbral en los dos y ninguno. La
lógica vive en `.github/scripts/container_checks.sh`, un paso del workflow por verificación.
**Sus cifras en Linux, pendientes del log** de la primera corrida del CI. Cerrado en la nota de
estado del turno 9B, al final.

**Nota de estado (2026-12-09, turno 7A): OpenMP a la CPU de Render, y el hito 6.**

*La regla, declarada por el Arquitecto antes de medir:* si con `--cpus=0.1`, `OMP_NUM_THREADS=1`
da una latencia p95 menor o igual que sin limitar los hilos, se fija en el `Dockerfile`; si no,
no se fija. *La agregación, declarada por el Ejecutor antes de medir:* tres corridas por
variante, intercaladas (sin límite, 1, sin límite, 1…), cada una con un contenedor nuevo; la
regla se aplica al p95 de las 600 predicciones de cada variante juntas, con percentil por rango
más cercano.

*El método.* La imagen del árbol de trabajo del turno, la misma en las dos variantes: la segunda
solo agrega `-e OMP_NUM_THREADS=1` al `docker run --cpus=0.1 -p 8000:8000`. El arranque es el
tiempo del `docker run -d` al primer 200 de `/health`, consultado cada 0,2 s. La latencia es el
`time_total` de `curl` de 200 `POST /predict` seguidos, alternando la TRANSFER y el PAYMENT de
`container_checks.sh`, todos con 200. Los hilos son los de `/proc/1/status` y los PIDs de
`docker stats`, en reposo y tras las 200 predicciones. Docker Desktop 4.102.0 sobre WSL 2, con
16 CPU visibles en el contenedor.

| Medición, a `--cpus=0.1` | Sin `OMP_NUM_THREADS` | `OMP_NUM_THREADS=1` |
|---|---|---|
| Del `docker run` al primer 200 de `/health`, por corrida | 39,7 · 39,2 · 37,5 s (38,8 ± 1,2) | 38,0 · 33,6 · 36,9 s (36,2 ± 2,3) |
| p50 por corrida | 59,4 · 59,6 · 60,2 ms | 60,0 · 59,5 · 59,8 ms |
| p95 por corrida | 255,0 · 258,7 · 255,4 ms (256,4 ± 2,0) | 258,7 · 154,6 · 223,0 ms (212,1 ± 52,9) |
| **p50 y p95 de las 600 predicciones** | **59,6 y 256,9 ms** | **59,8 y 231,3 ms** |
| Predicciones sobre 250 ms, por corrida | 15 · 16 · 12 | 16 · 2 · 10 |
| Máximo por corrida | 755 · 658 · 834 ms | 1.042 · 260 · 856 ms |
| Procesos en el contenedor | 1, uvicorn como PID 1 | 1 |
| Hilos del proceso, en reposo y tras 200 predicciones | 48 y 48–49 | 3 y 3–4 |
| Pools nativos (`threadpoolctl`, en el contenedor) | Cuatro de 16 hilos: el OpenBLAS de numpy, el de scipy, el `libgomp` del sistema (LightGBM) y el propio de scikit-learn | Los mismos cuatro, de 1 hilo |

**Decisión: se fija.** 231,3 ms ≤ 256,9 ms, así que la regla se cumple y el `Dockerfile` declara
`ENV OMP_NUM_THREADS=1` en la etapa final.

*Cómo se lee, y por qué la evidencia de latencia es débil.* La p50 es la misma en las dos
variantes: una predicción cuesta la misma CPU. Las latencias se agrupan cada unos 100 ms (la
moda entre 50 y 75 ms, y grupos en 150–175, 250–275 y 350–375 ms), que es el periodo de la cuota
de CPU: con 0,1 de CPU el contenedor recibe 10 ms cada 100 ms, y una petición que agota la cuota
espera al periodo siguiente. Que esos grupos sean la cuota **se infiere** de su espaciado, no se
midió el *throttling* del cgroup. La diferencia está solo en la cola, y no se sostiene corrida a
corrida: en el primer par, la variante de 1 hilo dio un p95 mayor (258,7 contra 255,0 ms) y las
mismas predicciones sobre 250 ms (16 contra 15). La diferencia de p95 agrupado, 25,6 ms, es menor
que la dispersión entre corridas de la variante de 1 hilo (± 52,9 ms). La regla se aplicó tal
como se declaró; lo que **sí es determinista** es el número de hilos, de 48 a 3.

*Por qué LightGBM no cambia de hilos al predecir.* El modelo guarda `n_jobs=-1`. Al predecir,
LightGBM 4.7.0 lo convierte en un número explícito de hilos con `joblib.cpu_count()`, que lee la
cuota del cgroup: con `--cpus=0.1` da 1, aunque `os.cpu_count()` da 16 (medido en el contenedor,
en las seis corridas). Así que en local LightGBM ya predecía con un hilo en las dos variantes. Los
48 hilos son los pools que se crean al cargar las bibliotecas y el modelo; que se repartan como
15 por cada OpenBLAS, unos 15 del `libgomp` de LightGBM al deserializar el modelo y los del
servidor **se infiere** de los tamaños de pool, no se contó hilo por hilo. Con un `num_threads`
explícito, LightGBM no obedece `OMP_NUM_THREADS`: si en Render `joblib.cpu_count()` viera más de
una CPU, LightGBM usaría esa cantidad igual. **No se midió en Render**; la API no expone ese dato.

*El hito 6.* Deja de pedir "menos de ~700 MB" y pasa a pedir tamaño medido y reportado (715,4 MB
sin comprimir, 213,6 MB comprimida) y RSS bajo 512 MiB (220 MiB tras 200 predicciones, en la
nota del turno 6D): decisión del Arquitecto en el prompt del turno 7A. El párrafo *"El tamaño
frente al hito 6"* de la nota anterior queda resuelto así.

*La guardia de memoria pasa a medir el RSS del proceso* (decisión del Arquitecto, 2026-12-09,
antes del commit del turno 7A). Hasta aquí, el paso `memory` de `container_checks.sh` fallaba
según `docker stats`, que según la nota del turno 6D deja fuera las páginas de las bibliotecas
mapeadas, mientras el hito pide RSS bajo 512 MiB: la guardia no medía lo que el hito nombra.
Ahora el paso lee el `VmRSS` del PID 1 del contenedor (uvicorn: `/proc/1/status` dice
`Name: uvicorn`) con `docker exec … cat /proc/1/status`, en reposo y tras las 200 predicciones,
y falla si cualquiera de los dos llega a 512 MiB. Si no puede leer la cifra, también falla.
`docker stats` se sigue reportando al lado, como contexto. La cifra del RSS en `/metrics` dejó de
reportarse: es la misma magnitud, y el control ahora es `/proc`.

| Medición, `container_checks.sh` con los valores del CI | Reposo | Tras 200 predicciones |
|---|---|---|
| `VmRSS` del PID 1, la guardia | 215,8 MiB | 219,1 MiB |
| `docker stats`, contexto | 136,8 MiB | 139,3 MiB |

Control, con `MEMORY_LIMIT_MIB=180`, un límite **entre** las dos cifras: el paso falla en los dos
momentos (`VmRSS` 215,2 y 218,3 MiB) y sale con 1, mientras que `docker stats` (146,5 y 149,6
MiB) lo habría dejado pasar. Así el control prueba además que la decisión sale del RSS.

**Nota de estado (2026-12-09, turno 8A): el scrape real de `/metrics`.** La nota del turno 6C
dejó dicho que los `Accept` de Prometheus del test se escribieron desde el código de scrape y que
el scrape real se vería en la fase 8. Se capturó con `tcpdump` en la interfaz `eth0` del
contenedor de la API del stack de compose, desde un contenedor descartable que comparte su red,
sin tocar la API:

| | Lo capturado |
|---|---|
| Petición | `GET /metrics`, `User-Agent: Prometheus/3.16.0` |
| `Accept` | `application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.7,application/openmetrics-text;version=0.0.1;q=0.6,text/plain;version=1.0.0;escaping=allow-utf-8;q=0.5,text/plain;version=0.0.4;q=0.4,*/*;q=0.3` |
| Content-type de la respuesta | `application/openmetrics-text; version=1.0.0; charset=utf-8; escaping=allow-utf-8`, con 200 |

Frente al `Accept` de Prometheus 3.x de `tests/test_serving_app.py`: las mismas cinco entradas,
en el mismo orden, con otros valores de `q` (0,7 a 0,3 en el real, 0,5 a 0,1 en el test).
`choose_encoder` toma la primera entrada que soporta, en orden, así que el encoder y el
content-type son los que el test espera: la respuesta real es la que la nota del turno 6C
anticipó. Prometheus aceptó la exposición: target `up`, sin `lastError` y sin advertencias en su
log (ADR 0018). La decisión no cambia.

**Nota de estado (2026-12-09, turno 8B): `POST /feedback`, la etiqueta diferida.**

- **Qué hace.** Recibe la etiqueta real de una predicción pasada, identificada por el
  `request_id` que devolvió `/predict`, y responde en qué celda de la matriz de confusión cae, al
  umbral de la API: `tp`, `fp`, `fn` o `tn`. Cuenta cada una en `prediction_feedback_total{outcome}`,
  y `/monitor` agrega `feedback_received`, `recall_online` y `precision_online` (en [0, 1], `null`
  mientras su denominador es 0), leídos de esas mismas muestras. La etiqueta nunca viaja en
  `/predict`: ahí, `isFraud` e `is_fraud` siguen siendo 422.
- **Códigos.** 200 con el resultado; 404 si esta instancia no emitió ese `request_id` o ya lo
  descartó; 409 si la predicción ya recibió su etiqueta (cuenta una sola vez, y la primera
  etiqueta se queda); 422 si el cuerpo no cumple `FeedbackRequest`; 503 antes del arranque. Un 404,
  un 409 o un 422 no mueven ningún contador de `prediction_feedback_total`.
- **El contrato** es estricto (`extra="forbid"`, `is_fraud` solo booleano JSON), salvo
  `request_id`, que acepta el UUID en texto: estricto, FastAPI lo rechazaba siempre
  (docs/ERRORS_AND_LEARNINGS.md, ERR-033).
- **Las cuatro series nacen en 0** al crear la app, así que `rate()` e `increase()` cuentan la
  primera etiqueta (ERR-032). Verificado en el stack: Prometheus tenía las cuatro en 0 antes de
  recibir ninguna etiqueta.
- **La memoria es acotada** (`serving/feedback.py`): las últimas `settings.FEEDBACK_CAPACITY` =
  100.000 predicciones, por `request_id`, en orden de llegada, y al pasarse se descarta la más
  antigua. Una predicción etiquetada sigue ocupando su lugar hasta que la descarta la edad, para
  poder responder 409. No se escribe nada a disco: un reinicio olvida todo, y una predicción
  anterior al reinicio recibe 404. Un candado protege la memoria, porque FastAPI atiende los
  endpoints síncronos en un pool de hilos.
- **Lo que cuesta llena, medido** en el Python de la imagen (3.11.18), en un proceso aparte dentro
  del contenedor de compose, con 101.000 predicciones guardadas (1.000 descartadas):
  `tracemalloc`, 10,05 MiB (105 bytes por predicción); el RSS del proceso, **+10,67 MiB** en las
  tres corridas, medido sin `tracemalloc`, cuya contabilidad propia infla el RSS (con él, +16,46
  MiB). El proceso de la API de compose tenía un `VmRSS` de 217 MiB antes del simulador (215,8 MiB
  en reposo en la nota del turno 6D), así que con la memoria llena quedaría cerca de 228 MiB,
  lejos de los 512 MB de Render. No se llenó la memoria de la API
  real: serían 100.000 predicciones, unos 33 minutos de simulador a las 50 por segundo que
  sostuvo en las corridas del turno.
- **Ventana.** A 50 predicciones por segundo, las 100.000 alcanzan para unos 33 minutos; a las 2
  por segundo que el simulador permite contra Render, para unas 14 horas. Una etiqueta que llega
  después recibe 404.
- **Limitación declarada, no resuelta: `/feedback` no tiene autenticación.** Cualquiera que llegue
  a la API puede mandar etiquetas. Lo mitiga que solo acepta un `request_id` que esta misma
  instancia emitió y todavía recuerda, y cada uno una sola vez. Un `request_id` es un UUID4, con
  122 bits aleatorios, así que no se puede adivinar uno ajeno, pero quien hizo la predicción
  conoce el suyo y puede mandarle una etiqueta falsa: el recall y la precisión en línea valen lo
  que valen las etiquetas que llegan. En este proyecto, el único que las manda es el simulador.
  Autenticar `/feedback` queda fuera del alcance del turno.
- **Una sola instancia.** La memoria vive en el proceso: con más de un worker o más de una
  instancia, una etiqueta podría llegar a un proceso que no emitió su `request_id` y recibir 404.
  Hoy la imagen corre un proceso, en compose y en Render.

**Nota de estado (2026-12-12, turno 9B): las cifras en Linux, del CD.** Cierra el "pendientes del
log" del turno 6D. Las da el job `image` de la corrida del CD del commit `f28328f`, el merge de
`develop` a `main` del PR #22 ([la corrida](https://github.com/diego-Ballesteros/fraud-detection-mlops/actions/runs/48931715602)). Ese job corre el mismo
`container_checks.sh` que el job `container` del CI, con los valores del CD, en el runner de
GitHub y sin límite de CPU:

| Medición en Linux | Resultado |
|---|---|
| Tamaño de la imagen | 715,4 MB sin comprimir y 213,6 MB comprimida: el mismo tamaño sin comprimir que en Docker Desktop (turno 6D) |
| Build | 32,9 s |
| Del `docker run` al primer 200 de `/health` | 1,8 s, sin límite de CPU; a 0,1 de CPU, la cifra es la de la nota del turno 7A |
| RSS del proceso (`VmRSS` del PID 1) | 217,6 MiB en reposo y 220,6 MiB tras 200 predicciones, las 200 con 200; bajo los 512 MiB en los dos momentos |
| Verificaciones | 20 de 20, incluido el control negativo: con un commit falso, el smoke sale con 1 |

La imagen que midió es la que publicó: `sha-f28328f` y `latest`, con el digest
`sha256:5528dc898d19e8c928c684e499415818a55fa2a45c3a5db8f098095ebaf52bf8`. El despliegue de esa
imagen en Render (43,3 s del deploy hook a que `/info` reportara el commit, y el smoke test contra
la URL pública en verde) está en la nota del turno 9B de ADR 0017.

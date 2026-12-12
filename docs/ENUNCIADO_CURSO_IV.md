# Enunciado — Proyecto final del Curso IV

> **Especialización en Machine Learning Engineering · Curso IV: MLOps e Ingeniería de Software
> aplicada a ML.**
>
> Este documento **reemplaza al PDF** *"Proyecto Final - Curso MLE4"*. Contiene, punto por
> punto, todo lo que el PDF exige. Lo que el PDF no dice pero se desprende de sus capturas o de
> los laboratorios y clases del curso va marcado como **[implícito]**, con su fuente. Las notas
> propias del proyecto van marcadas como **[nota]**.
>
> Qué se exige vive aquí. **Cómo** se cumple vive en [`docs/ROADMAP.md`](ROADMAP.md).

---

## Tabla de contenidos

1. [Ficha del proyecto](#1-ficha-del-proyecto)
2. [Objetivo](#2-objetivo)
3. [Qué se entrega](#3-qué-se-entrega)
4. [El README.md, sección por sección](#4-el-readmemd-sección-por-sección)
5. [La carpeta de monitoreo](#5-la-carpeta-de-monitoreo)
6. [La evidencia de MLflow](#6-la-evidencia-de-mlflow)
7. [Indicaciones generales: el problema y los datos](#7-indicaciones-generales-el-problema-y-los-datos)
8. [Sugerencias del docente](#8-sugerencias-del-docente)
9. [Instrucciones de envío](#9-instrucciones-de-envío)
10. [Anexo 1 — Diccionario de datos](#10-anexo-1--diccionario-de-datos)
11. [Lo implícito: lo que muestran el curso y los laboratorios](#11-lo-implícito-lo-que-muestran-el-curso-y-los-laboratorios)
12. [Ambigüedades del enunciado y cómo se resolvieron](#12-ambigüedades-del-enunciado-y-cómo-se-resolvieron)
13. [Lista de verificación de entrega](#13-lista-de-verificación-de-entrega)

---

## 1. Ficha del proyecto

| Campo | Valor |
|---|---|
| Curso | IV — MLOps e Ingeniería de Software aplicada a ML |
| Docente | Julio César Buendía |
| Objetivo del curso | Despliegue de modelos de ML |
| Fecha máxima de entrega | **Sábado 12 de diciembre de 2026** |
| Plazo | Dos semanas desde que se publicó el enunciado |
| Qué se evalúa | **El último commit del 12 de diciembre de 2026** |
| Canales de envío | Tarea en el classroom del curso **y** correo `jucebuendian.22@gmail.com` y/o WhatsApp del docente |
| Dudas | Por los canales de comunicación habituales del curso |

**[implícito] Módulos del curso** (Clases 1–10), cada uno de 6 horas, 30 en total:

| Módulo | Contenido |
|---|---|
| Introducción a MLOps e ingeniería de software | Generalidades de MLOps, modelos de madurez, teoría de despliegues |
| Administración y ciclo de vida de modelos | Creación de experimentos, registro de modelos, entrenamiento continuo |
| Orquestación de pipelines de ML | Automatización del pipeline de machine learning |
| Despliegue de modelos | Despliegue **batch y online** |
| Monitoreo | Monitoreo continuo de modelos de ML |

---

## 2. Objetivo

El proyecto enfrenta al estudiante a:

- **Casos reales** donde priman la experiencia y el liderazgo técnico.
- **La implementación técnica** de soluciones que resuelven problemas de gran escala.

**La prueba evalúa el conocimiento en despliegue de modelos de machine learning.** Ese es el
foco. **[nota]** El modelado se da por hecho: el enunciado pide colocar *"el .pkl del mejor
modelo"* en `/app` y *"continuar con los siguientes pasos de despliegue"*.

---

## 3. Qué se entrega

Un **repositorio de GitHub en la versión 1.0.0** (ver la nota de versión en la
[sección 9](#9-instrucciones-de-envío)) que contenga:

| # | Entregable | Dónde se detalla |
|---|---|---|
| E1 | `README.md` con las secciones a–e | [Sección 4](#4-el-readmemd-sección-por-sección) |
| E2 | Una carpeta de monitoreo con evidencia "similar a" las capturas del PDF | [Sección 5](#5-la-carpeta-de-monitoreo) |
| E3 | Un link a MLflow con los experimentos, sus artefactos y **un modelo productivo** | [Sección 6](#6-la-evidencia-de-mlflow) |
| E4 | Los **links de despliegue**, en Render u otro proveedor | [Sección 9](#9-instrucciones-de-envío) |
| E5 | El `.pkl` del mejor modelo **dentro de la carpeta `/app`** | [Sección 4, punto d](#d-stack-tecnológico-estándar) |

El trabajo se comparte en GitHub, y los links de despliegue se entregan a más tardar el sábado
12 de diciembre de 2026.

---

## 4. El README.md, sección por sección

El PDF enumera las secciones como a, b, c, d y repite la "d" para las conclusiones. Aquí se
numeran a–e. Las secciones **b** y **d** están **resaltadas en amarillo** en el PDF.

### a. Problema de ML y diagrama de flujo del proyecto

- El problema de machine learning que se resuelve. Ver la
  [sección 7](#7-indicaciones-generales-el-problema-y-los-datos): supervisado, de
  clasificación.
- Un **diagrama de flujo del proyecto**.

**Hecho cuando:** el README explica el problema y muestra un diagrama del flujo.

### b. Diccionario de features para consultas de predict en FastAPI

**Resaltado en amarillo en el PDF.**

- El **contrato de entrada** del endpoint `predict` de la API FastAPI: qué campos recibe, de qué
  tipo y con qué valores válidos.

**Hecho cuando:** quien lee el README puede armar una petición válida a `/predict` sin leer el
código.

**[nota]** Este diccionario no es el diccionario del dataset (Anexo 1). Es el de **la
consulta**: lo que el cliente envía.

### c. Flujo end to end, arquitectura y mejor modelo

- El **flujo de punta a punta** del sistema.
- La **arquitectura**.
- El **mejor modelo** de machine learning que se va a usar, y por qué.

**Hecho cuando:** el README muestra el recorrido desde el modelo registrado hasta la
predicción servida y monitoreada, y nombra y justifica el modelo.

### d. Stack tecnológico estándar

**Resaltado en amarillo en el PDF.** Un **stack tecnológico estándar** que permita a los científicos de datos desarrollar modelos y
**llevarlos a producción lo más pronto posible**. El PDF da como ejemplos: GitHub, Webhook,
Jenkins y/o Azure DevOps, Docker, Docker Hub, Render, Prometheus, Grafana, etc.

El stack debe cubrir, **uno por uno**:

| # | Componente que pide el PDF | Hecho cuando el README… |
|---|---|---|
| d.1 | **Control de versiones** de código | …nombra la herramienta y el flujo de ramas |
| d.2 | **La carpeta `/app` con el `.pkl` del mejor modelo**, y desde ahí los pasos de despliegue | …muestra que el `.pkl` está en `/app` y cómo se despliega desde ahí |
| d.3 | **Herramientas de infraestructura como código** y herramientas de despliegue del sistema | …nombra la IaC y los archivos que la contienen |
| d.4 | **Librerías, frameworks y herramientas** usadas en el despliegue (frameworks, servicios en la nube, etc.) | …lista cada una con su papel |
| d.5 | **Solución de CI/CD** | …describe el pipeline: qué lo dispara, qué pasos tiene y dónde despliega |
| d.6 | **Métricas de performance del modelo, métricas de aplicación** y la herramienta de visualización (Prometheus, Grafana y Evidently) | …separa las dos familias de métricas y muestra dónde se ve cada una |

### e. Conclusiones

En el PDF figura como una segunda "d".

**Hecho cuando:** el README cierra con conclusiones sobre el sistema desplegado: qué funciona,
qué limita y qué sigue.

---

## 5. La carpeta de monitoreo

El PDF dice textualmente: *"Carpeta de monitoreo, se espera algo similar a esto"*, seguido de
tres capturas. Esta es su descripción completa, porque son la especificación de facto del
monitoreo.

### Captura 1 — Grafana

- Una vista de Grafana, *Dashboards › Metrics*, con un panel ("New panel") de **tres gauges**.
- Valores: **53**, **59** y **12,4**.
- Leyendas (parcialmente visibles): `prediction_drift_total`, `prediction_requests_total` y
  `process_cpu_seconds_total`, todas con `instance="host.docker.internal:8000"`.
- Rango "Last 6 hours", refresco cada 5 s.

### Captura 2 — Prometheus

- Dos consultas en la UI de Prometheus:

| Consulta | Etiquetas del resultado | Valor |
|---|---|---|
| `prediction_requests_total` | `instance="host.docker.internal:8000"`, `job="fastapi"` | 59 |
| `prediction_drift_total` | `instance="host.docker.internal:8000"`, `job="fastapi"` | 53 |

- **[implícito]** La API expone métricas en formato Prometheus, y Prometheus corre en Docker y
  consulta la API que corre en el equipo anfitrión (`host.docker.internal`). Es exactamente la
  configuración del Lab 10 (ver la [sección 11](#11-lo-implícito-lo-que-muestran-el-curso-y-los-laboratorios)).

### Captura 3 — Evidently

- Un reporte **"Data drifts"** de la UI de Evidently, en un proyecto de ejemplo
  (`grocery-sales-forecasting`) que no es del curso.
- Texto: *"Drift is detected for 77.78% of features (14 out of 18). Dataset Drift is
  detected."*
- Columnas: Feature, Type, Reference Distribution, Current Distribution, Data Drift, Stat Test,
  Drift Score.
- Pruebas: **Wasserstein distance (normed)** sobre features numéricas.
- Un selector de **periodos** (semanas) para comparar ventanas.

### Qué se exige, entonces

| # | Evidencia | Hecho cuando |
|---|---|---|
| M1 | **Prometheus** recolectando métricas de la API, al menos `prediction_requests_total` y `prediction_drift_total` | Una captura de las consultas con datos reales |
| M2 | **Grafana** con un dashboard sobre esas métricas | Una captura del dashboard con datos |
| M3 | **Evidently** con un reporte de drift entre referencia y producción | Un reporte (HTML) en el repositorio |
| M4 | Todo dentro de **una carpeta de monitoreo** del repositorio | La carpeta existe y contiene la configuración y la evidencia |

**[nota]** En la captura 1, 53 de 59 peticiones (el 90%) quedaron marcadas como drift. Es la
señal de que la regla de drift del laboratorio dispara casi siempre. Ver la ambigüedad D en la
[sección 12](#12-ambigüedades-del-enunciado-y-cómo-se-resolvieron).

---

## 6. La evidencia de MLflow

- Un **link** con la evidencia de los **experimentos** realizados en MLflow,
- con sus respectivos **artefactos**,
- y **un modelo productivo** (en negrita en el PDF).
- Ejemplo del docente: `https://dagshub.com/abdala9512/fake-news-poc/experiments`.

| # | Hecho cuando |
|---|---|
| F1 | El link abre los experimentos **sin credenciales** |
| F2 | Las corridas muestran parámetros, métricas y artefactos |
| F3 | Hay un modelo en el Model Registry **marcado como productivo** (alias o etapa), no solo corridas sueltas |

---

## 7. Indicaciones generales: el problema y los datos

1. **El problema:** aprendizaje **supervisado** (resaltado en el PDF), subtipo
   **clasificación** (resaltado).
2. **El dataset:** el CSV `PS_20174392719_1491204439457_log` (PaySim). Su diccionario de datos y
   las sugerencias de feature engineering están en el Anexo 1
   ([sección 10](#10-anexo-1--diccionario-de-datos)).
3. **El corte temporal:**
   - **`step ≤ 400`** → datos de **referencia y/o entrenamiento**.
   - **`step ≥ 401`** hasta el último step → datos de **producción**.

**[nota]** Es el mismo problema, el mismo dataset y el mismo corte del Curso III. El modelo que
se despliega es el del Curso III (`fraud-detection-mlops`, v1.0.0).

---

## 8. Sugerencias del docente

| Sugerencia | Referencia |
|---|---|
| Revisar la guía básica de Markdown para estructurar mejor el README | https://markdown.es/ |
| Agregar excepciones al `.gitignore` para los archivos que se manejan | https://docs.github.com/es/get-started/git-basics/ignoring-files |
| Usar `.gitkeep` en las carpetas provisionales (data, tmp, etc.) | — |
| Documentar cada Pull Request según sus cambios, e integrarlo a `main` con merge. Se recomienda **GitHub Flow** | https://docs.github.com/es/get-started/using-github/github-flow |
| Seguir las lecturas recomendadas si hace falta material adicional | — |

---

## 9. Instrucciones de envío

1. En el classroom se habilita una tarea donde se coloca **el enlace del repositorio de
   GitHub** con la estructura definida.
2. **Para la fecha de entrega final no debe haber ningún commit adicional**, y el repositorio
   debe estar en la **versión 1.0.0\*\***.
3. El enlace se puede compartir desde la creación del repositorio, pero **el entregable se
   evalúa con el último commit del 12 de diciembre de 2026**.
4. Los links de despliegue (Render u otro) se envían también al correo
   `jucebuendian.22@gmail.com` y/o al WhatsApp del docente.

**\*\* Nota de versión del PDF:** *"En caso de querer usar el mismo proyecto y repositorio del
curso 1 de la especialización, crear una versión 3.0.0 en GitHub."*

**[nota]** Este proyecto reutiliza el repositorio del Curso III, ya etiquetado `v1.0.0`; en
clase se aceptó continuar sobre él. Resolución en la ambigüedad A de la
[sección 12](#12-ambigüedades-del-enunciado-y-cómo-se-resolvieron).

---

## 10. Anexo 1 — Diccionario de datos

### 10.1 Columnas

| Columna | Descripción del PDF |
|---|---|
| `step` | Unidad de tiempo del mundo real: **1 step = 1 hora**. Total: 744 steps ("simulación de 30 días") |
| `type` | Tipo de transacción: CASH-IN (depósito), CASH-OUT (retiro), DEBIT (débito), PAYMENT (pago), TRANSFER (transferencia) |
| `amount` | Importe de la transacción en moneda local |
| `nameOrig` | Cliente que inició la transacción |
| `oldbalanceOrg` | Saldo inicial del origen **antes** de la transacción |
| `newbalanceOrig` | Saldo nuevo del origen **después** de la transacción |
| `nameDest` | Cliente destinatario de la transacción |
| `oldbalanceDest` | Saldo inicial del destinatario antes de la transacción. *No hay información para los clientes cuyo nombre empieza con M (merchants)* |
| `newbalanceDest` | Saldo nuevo del destinatario después de la transacción. *Misma nota sobre los merchants* |
| `isFraud` | **Variable target.** Transacciones hechas por agentes fraudulentos de la simulación, que toman el control de cuentas de clientes e intentan vaciarlas transfiriendo a otras cuentas y retirando después |
| `isFlaggedFraud` | Marca del modelo de negocio sobre transferencias masivas: un intento ilegal es una transferencia de **más de 200.000** en una sola transacción |

**[nota]** El CSV escribe los tipos con guion bajo (`CASH_IN`, `CASH_OUT`), no con guion. 744
steps son 31 días, no 30.

### 10.2 Variables disponibles, según el PDF

- **Directas:** `step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`,
  `newbalanceDest`, `isFraud` (target).
- **Categóricas:** `type`, `nameOrig`, `nameDest`. Los nombres no sirven como tal, pero de ellos
  se pueden extraer patrones: clientes frente a merchants.
- **Derivadas sugeridas (feature engineering):**
  1. Diferencia entre `oldbalanceOrg` y `newbalanceOrig` (consistencia de la transacción).
  2. Diferencia entre `oldbalanceDest` y `newbalanceDest`.
  3. Ratio `amount / oldbalanceOrg` (qué porcentaje del saldo se transfiere).
  4. Indicador de destinatario merchant (`nameDest` empieza con "M").
  5. Tipo de transacción (CASH-OUT, TRANSFER) como variables dummy.

### 10.3 Potencial predictivo, según el PDF

Son pocas columnas, pero **la riqueza está en las relaciones**. En el fraude es común que:

- el `newbalanceOrig` no cuadre con el `amount` (inconsistencias);
- se hagan transferencias grandes a merchants o a cuentas vacías;
- **se vacíe la cuenta completa** (`amount ≈ oldbalanceOrg`).

### 10.4 [nota] Cómo se aplicó el Anexo en el modelo que se despliega

El Curso III clasificó cada columna según **cuándo existe** respecto de la transacción. El
detalle está en `docs/DATA_DICTIONARY.md` y en el ADR 0006. De eso depende qué puede pedir la
API:

| Sugerencia del Anexo | Estado en el modelo | Por qué |
|---|---|---|
| Vaciado de la cuenta (`amount ≈ oldbalanceOrg`) | **Adoptada**, como `amount_equals_origin_balance` | Usa solo datos previos a la transacción. Es la firma del simulador (ADR 0007) |
| Tipo de transacción como dummies | **Adoptada**: one-hot de los cinco tipos | Es parte de la solicitud |
| Diferencias con `newbalanceOrig` y `newbalanceDest` | **Rechazada** | Esos saldos **no existen cuando se decide**: son posteriores a la transacción (fuga) |
| Indicador de merchant (`nameDest`) | **Rechazada** | `nameDest` es un identificador, no una medición |
| `isFlaggedFraud` | **Rechazada** | Es la salida de otra regla del sistema, no un dato de entrada |
| Ratio `amount / oldbalanceOrg` | No se construyó | La firma cubre el caso extremo (ratio = 1), y el modelo ve `amount` y `oldbalanceOrg` por separado |

---

## 11. Lo implícito: lo que muestran el curso y los laboratorios

Nada de esto está escrito en el PDF del proyecto, pero el docente lo enseñó y lo muestra como
referencia.

### 11.1 La arquitectura de referencia del proyecto (Clase 10)

La última diapositiva de la Clase 10, *"MLOps End-to-End"*, es el plano del proyecto final:

```
01 Entrenamiento → 02 Artefactos (model.pkl + baseline.pkl) → 03 CI/CD (pipeline, build y
tests automáticos, docker build) → 04 Contenedorización (Dockerfile, imagen) → 05 Despliegue:
    · Online: API REST con FastAPI en Render · Swagger · /predict · /health · /info
    · Batch: job programado o bajo demanda · inferencia con model.pkl · resultados en CSV
→ Monitoreo: drift contra baseline.pkl (alertas, porcentaje) · Prometheus
  (prediction_requests_total, prediction_drift_total) · Grafana (dashboard en tiempo real)
```

**Consecuencia:** el **despliegue batch** forma parte de la arquitectura esperada, aunque el
PDF del proyecto no lo nombre.

### 11.2 El Lab 10: el origen de las capturas

| Pieza del Lab 10 | Qué hace |
|---|---|
| `app/main.py` | FastAPI con `/`, `/health`, `/info`, `/predict`, `/metrics` (JSON), `/monitor` (JSON con el % de drift) y `/prometheus` (formato Prometheus) |
| Contadores | `prediction_requests_total` y `prediction_drift_total`, con `prometheus_client` |
| Regla de drift | Una petición es "drift" si la distancia absoluta media entre sus valores y la media de entrenamiento (`baseline.pkl`) supera 0,2 |
| `prometheus.yml` | `job_name: fastapi`, `metrics_path: /prometheus`, target `host.docker.internal:8000`, cada 15 s |
| `drift_report.py` | Evidently `Report(DataDriftPreset)` a HTML, con drift **forzado** (bmi × 3) como demostración |
| `Jenkinsfile` | Build de la imagen → login → push a Docker Hub → `docker run` local |
| `Dockerfile` | `python:3.11-slim`, `uvicorn app.main:app` en el puerto 8000 |

### 11.3 Las otras herramientas del curso

| Tema | Lo que se vio |
|---|---|
| CI/CD | Jenkins en Docker, webhook de GitHub vía ngrok y un laboratorio con **GitHub Actions** + Docker (Clases 3–7) |
| Registro de imágenes | Docker Hub: `docker tag` y `docker push` (Clase 6–7, fase 9) |
| Orquestación | Kubernetes en Docker Desktop: `deployment.yaml` con 2 réplicas y `service.yaml` NodePort (Clase 6–7) |
| IaC | Plantilla ARM de Azure aplicada desde un pipeline de Azure DevOps (Labs 5–8) |
| Arquitectura MLOps | MLflow (tracking y registry), CI/CD, despliegue batch y online, Prometheus, Grafana, Alertmanager, Evidently, retraining (Clases 8–9) |

---

## 12. Ambigüedades del enunciado y cómo se resolvieron

| # | Ambigüedad | Resolución |
|---|---|---|
| A | **Versión.** Pide v1.0.0; la nota dice 3.0.0 si se reutiliza el proyecto del "curso 1". Este proyecto reutiliza el del Curso III, que ya está en v1.0.0 | Se continúa sobre el mismo repositorio (aceptado en clase) y se publica la **siguiente versión mayor, `v2.0.0`**. Si el docente exige `3.0.0`, solo cambia el tag. **Pendiente de confirmar con el docente** |
| B | **Herramienta de CI/CD.** Nombra Jenkins y/o Azure DevOps como ejemplos | **GitHub Actions**, confirmado como aceptable en clase. Se vio en el laboratorio de CI/CD |
| C | **`/app`.** En el Curso III, `app/` estaba reservada para una app de Streamlit que no se construyó | `app/` aloja ahora el punto de entrada de la API y el `.pkl` |
| D | **Qué cuenta como drift por petición.** El PDF no define `prediction_drift_total`, y la regla del Lab 10 marca drift en casi todas las peticiones (53 de 59 en la captura) | Se define una regla propia, con nombre de métrica idéntico y una tasa esperada bajo referencia para leerla (ADR en la fase 6) |
| E | **Evidently: ¿UI o HTML?** La captura es de la UI con periodos; el laboratorio genera un HTML | Basta con el **reporte HTML**, como en el laboratorio |
| F | **Batch.** No figura en el PDF, sí en la arquitectura de la Clase 10 | Se incluye un despliegue batch por script |
| G | **"Webhook"** figura en el stack de ejemplo | Lo cubre el deploy hook de Render que dispara el pipeline de CD, además de los eventos de GitHub que disparan los workflows |
| H | **Dos canales de envío** (classroom y correo/WhatsApp) | Se usan los dos |

---

## 13. Lista de verificación de entrega

Se marca al cierre, contra el repositorio **en su último commit**.

**[nota] Marcada el 2026-12-12 (fase 9)**, contra el árbol de trabajo de `feature/09-closing`
antes de su commit. Una casilla se marca solo si lo que afirma existe en el repositorio o tiene
evidencia registrada; lo que depende de GitHub, de DagsHub o del envío queda sin marcar, con lo
que falta. La trazabilidad, ítem por ítem, está al final del `README.md`.

**Repositorio y versión**
- [ ] Repositorio público en GitHub, con la estructura definida — la estructura está (ROADMAP,
  sección 7, verificada por `tests/test_docs_consistency.py`); que sea público lo verifica el humano
- [ ] Tag y release de la versión acordada (ambigüedad A) — `v2.0.0`, después del merge a `main`
- [ ] Ningún commit después del 12 de diciembre de 2026
- [x] `.gitignore` con las excepciones de los archivos del proyecto; `.gitkeep` en las carpetas provisionales
- [ ] Cada PR documentado e integrado con merge commit — los merge commits están en `git log`
  (PR #18 a #22); las descripciones de los PR se verifican en GitHub

**README.md**
- [x] a. Problema de ML + diagrama de flujo
- [x] b. Diccionario de features para `/predict`
- [x] c. Flujo E2E, arquitectura y mejor modelo con su justificación
- [x] d.1 Control de versiones
- [x] d.2 El `.pkl` del mejor modelo en `/app`, y los pasos de despliegue desde ahí
- [x] d.3 Infraestructura como código y herramientas de despliegue (`render.yaml`, recortado, declarado)
- [x] d.4 Librerías, frameworks y servicios de nube
- [x] d.5 Solución de CI/CD
- [x] d.6 Métricas del modelo y de la aplicación, con Prometheus, Grafana y Evidently
- [x] e. Conclusiones

**Monitoreo**
- [x] Carpeta de monitoreo en el repositorio
- [x] Prometheus con `prediction_requests_total` y `prediction_drift_total` (captura)
- [x] Dashboard de Grafana con datos (captura)
- [x] Reporte de drift de Evidently en HTML

**MLflow**
- [ ] Link público a los experimentos con sus artefactos — el link está en el README; que abra sin
  credenciales lo verifica el humano en una ventana de incógnito
- [x] Un modelo registrado y marcado como productivo (alias `production`, ADR 0018, nota del turno 8C)

**Despliegue**
- [x] API pública en Render con `/predict`, `/health` e `/info`, respondiendo (smoke test del CD
  contra Render en el commit `f28328f`; el merge de la fase 9 lo repite)
- [x] Despliegue batch reproducible (necesita los datos, que no se versionan)

**Envío**
- [ ] Link del repositorio en la tarea del classroom
- [ ] Links (repositorio, API, MLflow) enviados por correo y/o WhatsApp al docente

# Monitoreo en línea: las dos simulaciones de evidencia

> Medición de registro del turno 8C (2026-12-11), sobre las dos corridas de evidencia que el humano
> hizo con el código del commit `ee87e10`, contra la API de `docker compose` (la misma imagen que
> corre en Render). Artefacto `app/model/fraud_detection_pipeline.pkl` (sha256 `41869ee0…d4ebd`,
> `fraud-detection-pipeline` versión 1, ADR 0010), umbral fijo **0,42775088540908546** (ADR 0011).
> Nada se reajustó para medir.
>
> Se reproduce con:
>
> - `uv run python scripts/simulate_traffic.py --n 3000 --feedback` (A) y lo mismo con
>   `--shift amount=10 --shift-from 0.5` (B), con el stack levantado (`monitoring/README.md`).
>   Cada corrida deja su log y su resumen JSON en `reports/simulation/`, que no se versiona.
> - `uv run python scripts/run_online_drift_report.py --log <log A>` y
>   `--log <log B> --shifted-only`: los reportes de Evidently, la misma comparación sobre las filas
>   legítimas solas y la corrida por décimos.
> - `uv run python scripts/batch_predict.py`: el despliegue batch (sección 6).
>
> Las capturas están en [`monitoring/evidence/`](../../monitoring/evidence/). Los ejes de Grafana
> están en hora local, UTC−5: la corrida A empezó a las 01:39:40 UTC, que en la captura es 20:39:40.
>
> Es la fuente de la sección d.6 del README y de sus conclusiones (fase 9).

---

## 0 · Las dos corridas

| | A · tráfico real | B · control positivo |
|---|---|---|
| Log | `sim_20261212T013937Z` | `sim_20261212T020531Z` |
| Inicio y fin (UTC) | 2026-12-12 01:39:40 a 01:40:40 | 2026-12-12 02:05:33 a 02:06:33 |
| Filas | 3.000 de producción, steps 401 a 735, `settings.RANDOM_STATE` | Las **mismas** 3.000, en el mismo orden |
| Desplazamiento | Ninguno | `amount` ×10 desde la fila 1.500 (la mitad); los otros campos, intactos |
| Ritmo | 49,99 predicciones por segundo | 49,99 |
| HTTP | 3.000 × 200 en `/predict` y en `/feedback` | Ídem |
| Etiquetas | 3.000 enviadas, 0 desacuerdos entre la API y el script | Ídem |
| `/monitor`, antes contra después | +3.000 predicciones, +9 marcas de drift, +26 alertas, +3.000 etiquetas | +3.000, +39, +12, +3.000 |

Lo que contó el cliente y lo que contó la API coinciden en las dos corridas. Prometheus también: después
de B, `prediction_requests_total` es 6.000 y `prediction_drift_total` es 48 = 9 + 39
([`prometheus_requests.png`](../../monitoring/evidence/prometheus_requests.png),
[`prometheus_drift.png`](../../monitoring/evidence/prometheus_drift.png)), con `job="fastapi"`. La API
no se reinició entre las dos corridas, y por eso los gauges de la captura de B muestran 6.000 y 48.

---

## 1 · Qué dice cada señal

### 1.1 Drift por petición contra lo esperado

La API marca una petición si `amount`, `oldbalanceOrg` u `oldbalanceDest` supera el percentil 99,9
de referencia (ADR 0016). La tasa esperada, medida sobre la referencia, es **0,2827%**.

| Tramo | Filas | Fuera de referencia | Tasa (IC 95%, Wilson) | Veces la esperada |
|---|---|---|---|---|
| A, entera | 3.000 | 9 | 0,300% (0,158%–0,569%) | 1,06 |
| B, primera mitad | 1.500 | 3 | 0,200% (0,068%–0,586%) | 0,71 |
| B, mitad desplazada | 1.500 | 36 | 2,400% (1,739%–3,305%) | 8,49 |

- **A está donde tiene que estar.** El intervalo contiene la esperada. En la captura
  ([`grafana_traffic.png`](../../monitoring/evidence/grafana_traffic.png)) la tasa observada queda
  plana en 0,30%, pegada a la línea de 0,2827%.
- **Una marca suelta no es una señal.** Las 9 de A se reparten entre `oldbalanceDest` (6),
  `amount` (2) y `oldbalanceOrg` (2); suman 10 porque una fila superó dos cortes. Con 3.000
  peticiones se esperan 8,5 marcas: 9 es exactamente lo normal.
- **Consecuencia operativa:** con tráfico como el de producción, unas 3 peticiones de cada 1.000
  salen marcadas sin que nada haya cambiado. El contador solo dice algo comparado con esa tasa, y
  por eso la API publica `prediction_drift_expected_ratio` y Grafana dibuja las dos.
- **Qué no ve:** solo mira la cola superior de tres campos. Un desplazamiento hacia abajo, un cambio
  de la mezcla de tipos o de horas, o un cambio dentro del rango de referencia no mueven el contador.
  Eso lo mira Evidently, sobre lotes (1.2).

### 1.2 Evidently por columna

Referencia: 100.000 filas del periodo de referencia (`settings.RANDOM_STATE`), 82 de ellas fraude,
puntuadas con el artefacto. Esas filas estuvieron en el entrenamiento, así que su score es
in-sample: contexto, no baseline. Evidently eligió cada test sin que se le impusiera: con más de
1.000 filas de referencia, **distancia de Wasserstein normalizada** para las numéricas y
**distancia de Jensen-Shannon** para las categóricas, las dos con umbral 0,1 (drift si la
distancia llega a 0,1). La de Wasserstein se divide por la desviación estándar de la referencia.

| Columna | Tipo declarado | Test | A, todas las filas | A, solo legítimas | B desplazada, todas | B desplazada, solo legítimas |
|---|---|---|---|---|---|---|
| `type` | categórica | Jensen-Shannon | 0,026 | 0,023 | 0,038 | 0,031 |
| `amount` | numérica | Wasserstein norm. | 0,024 | 0,031 | **2,747** | **2,539** |
| `oldbalanceOrg` | numérica | Wasserstein norm. | 0,050 | 0,052 | 0,072 | 0,076 |
| `oldbalanceDest` | numérica | Wasserstein norm. | 0,028 | 0,029 | 0,059 | 0,061 |
| `hour` (`step % 24`) | categórica | Jensen-Shannon | **0,199** | **0,200** | **0,158** | **0,158** |
| `score` | numérica | Wasserstein norm. | **0,272** | 0,018 | **0,107** | **0,890** |

En negrita, las columnas con drift. Los reportes:
[`online_drift_report.html`](../../reports/deliverables/online_drift_report.html) (A) y
[`online_drift_report_shift.html`](../../reports/deliverables/online_drift_report_shift.html) (B,
solo la mitad desplazada). La comparación sobre las legítimas solas la imprime el script; no está
en los HTML.

- **Montos, saldos y tipos no se movieron en A**, como sobre producción entera en el Curso III
  (`docs/analysis/monitoring.md`, sección 4): todas las distancias quedan entre 0,024 y 0,050.
- **La hora driftea, y es el tráfico legítimo.** Driftea igual entre las legítimas solas (0,200
  contra 0,199). Es el corrimiento ya medido sobre producción: el volumen legítimo se corre de la
  mañana a las 18–20 h, y el fraude se reparte parejo sobre el día. No es un valor que el modelo no
  vio, porque las 24 horas existen en referencia, y el modelo apenas usa la hora
  (`docs/analysis/interpretability.md`, sección 2). **En este simulador la hora driftea siempre**: una
  alerta sobre ella dispararía en cada lote y no distinguiría nada.
- **El score driftea por la mezcla de clases, no por el modelo.** Entre las legítimas solas su
  distancia cae de 0,272 a 0,018. Lo que cambió es cuánto fraude hay: 0,082% de las filas de
  referencia y 0,867% de las de A, 10,6 veces más, y cada fraude de A tiene score sobre 0,999 (la
  captura del score lo muestra: las 2.974 legítimas debajo de 0,05 y los 26 fraudes encima de
  0,999, sin nada en el medio). Producción tiene 8,4 veces la prevalencia de referencia (EVAL-011);
  un score que driftea cuando la prevalencia sube es lo esperado.

### 1.3 La tasa de alertas

| | Alertas | Tasa (IC 95%) |
|---|---|---|
| A | 26 de 3.000 | 0,867% (0,592%–1,267%) |
| B, primera mitad | 8 de 1.500 | 0,533% (0,270%–1,049%) |
| B, mitad desplazada | 4 de 1.500 | 0,267% (0,104%–0,684%) |
| Producción entera, por lotes (sección 6) | 3.728 de 575.590 | 0,648% |

La tasa de A contiene la de producción entera en su intervalo: es la misma población, muestreada.
Es la única señal del modelo que existe **sin etiquetas** y en el momento: con tráfico como el de
producción, unas 6 a 9 alertas cada 1.000 predicciones. En B cae a la mitad justo cuando la
prevalencia de la mitad desplazada sube al 1,2%: el modelo deja de alertar sobre fraudes que antes
alertaba (sección 2). Su lectura en Grafana tiene una trampa, que es la sección 3.

### 1.4 Recall y precisión en línea

Con las etiquetas diferidas que el simulador manda a `/feedback`, al umbral de la API:

| Tramo | Fraudes | Recall (IC 95%) | Alertas | Precisión (IC 95%) |
|---|---|---|---|---|
| A | 26 | 1,000 (0,871–1,000) | 26 | 1,000 (0,871–1,000) |
| B, primera mitad | 8 | 1,000 (0,676–1,000) | 8 | 1,000 (0,676–1,000) |
| B, mitad desplazada | 18 | 0,056 (0,010–0,258) | 4 | 0,250 (0,046–0,699) |
| B, entera | 26 | 0,346 (0,194–0,538) | 12 | 0,750 (0,468–0,911) |

Baseline al lado: el recall del modelo en la validación temporal de referencia es 0,9970 ± 0,0036
(EVAL-009), y sobre producción entera, 0,9976 con precisión 0,9997 (EVAL-011). Los paneles de
Grafana muestran lo mismo: 100% y 26 en A
([`grafana_application.png`](../../monitoring/evidence/grafana_application.png)), 34,6% de 26 y
75,0% de 12 en B
([`grafana_positive_control_quality.png`](../../monitoring/evidence/grafana_positive_control_quality.png)).

- **A es consistente con el modelo de referencia, pero no lo confirma.** Con 26 fraudes, un recall
  de 1,000 tiene un intervalo que baja hasta 0,871: no separa 0,997 de 0,9.
- **Consecuencia operativa:** un solo fraude perdido de n baja el recall a 1 − 1/n. Para que un
  fraude perdido no cruce la línea de degradación (0,9934, ADR 0012) hacen falta al menos 152
  fraudes etiquetados; a la prevalencia de esta corrida (0,867%), unas 17.500 predicciones. Con
  menos, el panel salta de 100% a algo debajo de la línea con cada fraude perdido, y no se lee
  como degradación.

---

## 2 · El control positivo: qué detectó y por qué cae el recall

**Los dos detectores de drift dispararon, y en la columna correcta.**

- Por petición: la mitad desplazada sale marcada 8,49 veces la esperada, con un intervalo
  (1,739%–3,305%) entero por encima de 5 veces la esperada (1,414%). De sus 36 marcas, 33 son de
  `amount`. En la captura ([`grafana_positive_control.png`](../../monitoring/evidence/grafana_positive_control.png))
  la tasa observada sube a 1,3% (39 de 3.000) y llega al 3% al final.
- Evidently: `amount` con distancia 2,747, 27 veces el umbral; `oldbalanceOrg`, `oldbalanceDest` y
  `type`, que no se tocaron, debajo de 0,08. El script exige el drift de `amount` en este reporte y
  sale con 1 si no lo encuentra.
- `hour` driftea en B como en A (0,158), y por la misma razón: no es efecto del desplazamiento.

**El recall cae de 1,000 a 0,056, y no es degradación del modelo.** Las 1.500 filas de la mitad
desplazada son las mismas de la segunda mitad de A. Sus 18 fraudes, en A, salieron 18 de 18
alertados (los décimos 6 a 10 de la tabla de la sección 3: 18 fraudes y 18 alertas, sin falsos
positivos en A). Desplazados, 1 de 18. Lo único que cambió es `amount` ×10, y eso rompe la firma
del simulador, `amount == oldbalanceOrg`: un `TRANSFER` que vaciaba la cuenta pasa a mover 10 veces
el saldo. 17 de esos 18 fraudes cumplían la firma antes del desplazamiento (ADR 0016, nota del
turno 8B, medido sobre las mismas filas).

El modelo depende de esa firma: las tres features de la firma suman el 89,2% de la importancia
SHAP y la bandera es la primera (`docs/analysis/interpretability.md`, sección 1), y sin la bandera
ni `oldbalanceOrg` el recall de decisión del mismo modelo es 0 (EVAL-013). Las filas desplazadas
son filas que el simulador no produce, y el modelo las lee como lo que parecen: transacciones sin la
firma del fraude de PaySim. **El mundo no cambió; cambiaron las filas, a mano.**

Los 3 falsos positivos salen del mismo lado: legítimas con `amount` ×10 que suben de score. Entre las
legítimas desplazadas el score driftea con distancia 0,890 (1.2). La captura del score lo muestra
como diferencia entre las dos capturas, porque el histograma acumula desde el arranque de la API y
la API no se reinició: A dejó 2 puntuaciones entre 0,01 y 0,999; B agregó 119, entre ellas una
entre 0,4 y 0,4277, justo debajo del umbral.

**Lo que sí enseña, como inferencia y no como medición:** un fraude que deje de vaciar la cuenta
exacta tendría el mismo efecto que este ×10. Las señales sin etiquetas que se movieron juntas en B
son el drift de `amount` y la caída de la tasa de alertas; la que lo confirma es el recall, y
necesita etiquetas.

---

## 3 · Por qué la tasa de alertas sube al final de cada corrida

En las capturas, la tasa de alertas observada en 5 minutos sube después de terminada la corrida: en
A, de 0,87% a cerca de 1,3%; en B, de 0,40% a 0,55%, y la de drift de B, de 1,3% a 3%. Son dos
cosas a la vez, una de los datos y otra del panel.

**Los datos: el primer 30% de la corrida no tiene fraude.** La corrida por décimos, en el orden en
que se envió (300 filas, unos 6 segundos, cada uno):

| Décimo | Steps | Fraudes | Alertas A | Fuera de ref. A | Alertas B | Fuera de ref. B |
|---|---|---|---|---|---|---|
| 1 | 401–402 | 0 | 0 | 0 | 0 | 0 |
| 2 | 402–403 | 0 | 0 | 1 | 0 | 1 |
| 3 | 403–406 | 0 | 0 | 1 | 0 | 1 |
| 4 | 406–451 | 2 | 2 | 0 | 2 | 0 |
| 5 | 451–514 | 6 | 6 | 1 | 6 | 1 |
| 6 | 514–544 | 3 | 3 | 0 | 1 | 9 |
| 7 | 544–570 | 3 | 3 | 0 | 1 | 5 |
| 8 | 570–595 | 1 | 1 | 2 | 0 | 6 |
| 9 | 595–683 | 8 | 8 | 3 | 1 | 7 |
| 10 | 683–735 | 3 | 3 | 1 | 1 | 9 |
| **Total** | 401–735 | 26 | 26 | 9 | 12 | 39 |

Las filas van ordenadas por step, y las primeras 900 salen de 6 steps (401 a 406). Es la forma de
producción: el volumen legítimo por step cae de 8.710 en la primera ventana completa a 175 en la
última, y el fraude por step casi no cambia (`docs/analysis/monitoring.md`, sección 4). Una muestra uniforme de
filas hereda eso: los primeros steps aportan muchas filas, casi todas legítimas, y la proporción de
fraude crece con el step. Medido aquí: **0 fraudes en el primer 30% de la corrida y 1,24% en el
resto** (26 de 2.100). Dentro de ese 70% no hay una tendencia que se pueda leer: los décimos van de
0,33% a 2,67% con 1 a 8 fraudes cada uno.

**El panel: la ventana de 5 minutos termina conteniendo solo la cola.** La tasa observada es
`increase(...[5m])` de alertas sobre `increase(...[5m])` de peticiones. Mientras la ventana cubre la
corrida entera, es la tasa de la corrida. Cinco minutos después del inicio la ventana empieza a
soltar los primeros décimos, y lo que queda es la cola, sin la cabeza sin fraude. Las tasas de las
colas, calculadas de la tabla:

| Desde el décimo | Alertas A | Alertas B | Fuera de ref. B |
|---|---|---|---|
| 1 (la corrida) | 0,867% | 0,400% | 1,300% |
| 4 | 1,238% | 0,571% | 1,762% |
| 6 | 1,200% | 0,267% | 2,400% |
| 8 | 1,333% | 0,222% | 2,444% |
| 10 | 1,000% | 0,333% | 3,000% |

Son los valores que muestran las capturas al final (1,3% y 1,2% en A, 0,55% y 0,29% en B, 3% de
drift en B), entre 4 y 5 minutos después de terminada la corrida. No coinciden al último decimal
porque Prometheus muestrea cada 15 s e `increase()` extrapola (ERR-034).

**Consecuencia:** la subida del final no es un evento. Es la composición de la corrida leída por una
ventana que se queda con su cola. Con tráfico continuo, sin principio ni fin, la ventana siempre
estaría llena y este artefacto no existiría; el que sí existiría es el de los datos, una proporción
de fraude que cambia con el volumen legítimo.

---

## 4 · Qué NO puede detectar este monitoreo

- **Nada de lo que pasa en Render mientras nadie mira.** Los contadores de Prometheus y la memoria
  de `/feedback` viven en el proceso, y el disco de la instancia es efímero. La instancia gratuita se
  duerme tras 15 minutos sin tráfico, y al despertar arranca un proceso nuevo: los contadores vuelven
  a 0 y una etiqueta de una predicción anterior recibe 404 (ADR 0014, nota del turno 8B). El job `fastapi-render` se activa solo para
  capturar evidencia, por decisión (ADR 0018), así que nadie recolecta las métricas del servicio
  público de forma continua. Toda la evidencia de este documento sale de la API de compose, la misma
  imagen.
- **Las entradas de producción.** La API escribe en sus logs el `request_id`, el score, la decisión
  y los campos fuera de referencia, pero no los cinco campos de la petición. El reporte de Evidently
  en línea sale del log local del simulador, no de la API: en una operación real no habría con qué
  armarlo.
- **Un desempeño que no esté etiquetado.** Las etiquetas son simuladas: llegan todas, correctas, un
  instante después de cada predicción. En una operación real llegan tarde y solo para una parte (las
  alertas que alguien revisa, los contracargos que alguien reclama), y un fraude no alertado puede no
  etiquetarse nunca: el recall en línea sería el primero en faltar. Sin etiquetas quedan la tasa de
  alertas, el drift por petición y Evidently, y ninguno de los tres mide desempeño.
- **Que la firma deje de significar fraude.** El modelo y la regla descansan sobre `amount ==
  oldbalanceOrg`, una firma del simulador que no tiene por qué existir en datos reales (ADR 0007).
  Ningún detector de drift ve que una feature conserve su distribución y cambie de significado: la
  bandera de la firma puede seguir igual de frecuente y dejar de ser fraude, o el fraude puede dejar
  de tenerla. Solo las etiquetas lo ven.
- **Drift dentro del rango de referencia, por petición.** El contador por petición mira la cola
  superior de tres campos. La hora drifteó en las dos corridas, y el contador de A quedó en la tasa esperada.
- **Causas.** Que el drift de `amount` y la caída del recall coincidan en B no prueba que uno cause
  el otro; aquí se sabe porque el desplazamiento se hizo a mano (sección 2).

---

## 5 · Lo que habría que mirar primero en producción real

En orden, porque cada punto necesita el anterior:

1. **Guardar lo que la API recibe**, fuera del proceso: los cinco campos, el score, la decisión y el
   `request_id`. Sin eso no hay reporte de Evidently sobre tráfico real, y las etiquetas diferidas no
   sobreviven a un reinicio.
2. **Recolectar las métricas de forma continua y persistente**, no solo durante una captura. Con
   la instancia gratuita, que se duerme, eso significa otro plan de Render o métricas empujadas a un
   servicio externo.
3. **La tasa de alertas contra la capacidad de revisión y contra su propio histórico**, por hora del
   día: es la única señal del modelo disponible en el momento. Una caída como la de B, con el volumen
   estable, es la primera pista de que el fraude cambió de forma.
4. **El circuito de etiquetas:** con qué demora y qué cobertura llegan, y una muestra auditada de
   transacciones **no** alertadas, porque sin ella el recall no se puede estimar.
5. **Si la firma sigue siendo el fraude:** qué parte de las alertas la cumple y qué parte del fraude
   etiquetado no. Es lo que sostiene el 0,9976 de recall, y lo primero que un atacante real no
   respetaría.

La hora no está en la lista: en este simulador driftea siempre, por el volumen legítimo, y alertar
sobre ella sería ruido (1.2).

---

## 6 · El despliegue batch reproduce EVAL-011

`scripts/batch_predict.py` puntúa producción entera por lotes de 50.000 filas, con el artefacto que
carga la API (sha256 verificado) y su umbral. Su resumen está versionado en
[`reports/deliverables/batch_summary.json`](../../reports/deliverables/batch_summary.json).

| Cifra | Batch | EVAL-011 |
|---|---|---|
| Filas | 575.590 (steps 401–743) | 575.590 (steps 401–743) |
| Fraudes | 3.736 | 3.736 |
| Alertas del modelo | 3.728 (0,648%) | — (3.727 verdaderas + 1 falsa) |
| Verdaderos positivos / falsos positivos / falsos negativos | 3.727 / 1 / 9 | 3.727 / 1 / 9 |
| Recall | 0,9975910064239829 (3.727 / 3.736) | 0,9976 (3.727 de 3.736); Evidently 0,997591 |
| Precisión | 0,9997317596566524 (3.727 / 3.728) | 0,9997 (un falso positivo); Evidently 0,999732 |
| Regla (`SignatureRule`), recall y precisión | 0,9724 (3.633 / 3.736) y 1,000 | 0,9724 (3.633 de 3.736) y 1,000 |

**Coinciden cifra por cifra**, en conteos enteros: el mismo artefacto, el mismo umbral y las mismas
filas dan los mismos conteos por la ruta de la API (`LoadedArtifact.fraud_probability` sobre las
filas crudas) que por la del Curso III. Se compararon los conteos, no las decisiones fila por fila:
EVAL-011 no versiona sus puntajes. La dispersión por ventana, 0,9978 ± 0,0025 de recall, está en
EVAL-011; el batch reporta el agregado.

**Costo** (medido en la máquina de desarrollo, no es un costo de referencia; la fuente es
`reports/deliverables/batch_summary.json`, campo `seconds`): 0,24 s de carga, 0,96 s de
puntuación de las 575.590 filas, 2,50 s de escritura del CSV de 41,5 MB; 3,71 s en total.
Puntuar una fila dentro de un lote cuesta unos 1,7 µs; una petición a la API, 11,7 ms de punta a
punta (p50 del cliente en A). Casi todo el costo en línea está fuera de la puntuación de la fila.

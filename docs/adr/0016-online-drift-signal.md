# ADR 0016 — La señal de drift en línea

- **Estado:** aceptado
- **Fecha:** 2026-12-08
- **Origen:** decisión del Arquitecto aprobada por el humano; el Ejecutor la transcribe. Es la
  decisión D6 de la sección 5.1 de `docs/ROADMAP.md`, aprobada el 2026-12-08, con el diseño de la
  sección 5.3. Las mediciones son del turno 6B.

---

## Contexto

El enunciado pide `prediction_drift_total` en Prometheus, pero no define qué cuenta
(`docs/ENUNCIADO_CURSO_IV.md`, ambigüedad D). La regla del Lab 10 marca una petición como drift
si la distancia absoluta media entre sus valores y la media de entrenamiento (`baseline.pkl`)
supera 0,2. En la captura de Grafana del enunciado, **53 de 59 peticiones** (el 90%) aparecen
como drift.

## Decisión

### Qué se marca

Una petición está **fuera de referencia** si al menos uno de `amount`, `oldbalanceOrg` u
`oldbalanceDest` supera **estrictamente** el **percentil 99,9** de esa columna en el periodo de
referencia (`step ≤ 400`). Los tres campos son no negativos y se acumulan en cero, así que solo
importa la cola superior. Un `type` desconocido no es drift: el contrato lo rechaza antes con 422
(ADR 0014, D8). `prediction_drift_total` cuenta las peticiones con algún campo fuera de
referencia, y la respuesta de `/predict` dice cuáles (`out_of_reference_fields`, en el orden de
los campos).

El percentil usa `method="inverted_cdf"`, la convención de `monitoring/drift.py`: el corte es un
valor real de referencia. Un valor igual al corte no se marca.

### El baseline

`scripts/build_reference_baseline.py` lee **solo el parquet de referencia**, con
`loader.read_reference`, y escribe `app/model/reference_baseline.json`: el equivalente al
`baseline.pkl` del Lab 10, pero en JSON, legible y sin ejecución de código al cargarlo. Contiene
la versión del esquema, el percentil y su método, el corte de cada campo, el número de filas, el
rango de steps, las filas marcadas y la **tasa esperada**: la fracción de filas de referencia que
la propia regla marca. Esa tasa se **mide**, no se supone.

### Cómo se lee

Un contador suelto no dice nada. La API publica `prediction_drift_expected_ratio` junto al
contador, y `/monitor` devuelve `drift_percentage` al lado de `expected_drift_percentage`. Grafana
(fase 8) compara la tasa observada con la esperada:

```
observada = increase(prediction_drift_total[5m]) / increase(prediction_requests_total[5m])
esperada  = prediction_drift_expected_ratio
```

### Qué no es

No es un test de drift de distribución, sino una señal de **entradas atípicas** por petición. El
drift de distribución lo miden Evidently sobre lotes y el PSI/KS del Curso III sobre ventanas
(ADR 0012).

### Control positivo, obligatorio

- En los tests (`tests/test_serving_baseline.py`): sobre filas sintéticas con la forma de la
  referencia, `amount` multiplicado por 1, 2, 3 y 5 sube la tasa de forma estrictamente monótona,
  y con el factor 1 la tasa coincide exactamente con la esperada.
- En la simulación (fase 8): `simulate_traffic.py --shift amount=3.0` desde la mitad del tráfico,
  declarado como sintético.

## Alternativa descartada

**La regla del Lab 10** (distancia a la media mayor que 0,2): con montos sin estandarizar dispara
casi siempre. En la captura del enunciado marca 53 de 59 peticiones, y un contador que marca casi
todo no distingue el tráfico normal del desplazado. La tasa de esa regla sobre la referencia no se
midió en este turno.

## Mediciones (turno 6B, 2026-12-08)

`uv run python scripts/build_reference_baseline.py`, sobre `data/processed/reference.parquet`:
**5.787.030 filas, steps 1 a 400**, todo el periodo de referencia.

| Campo | Corte (percentil 99,9) | Filas de referencia sobre el corte | Proporción |
|---|---|---|---|
| `amount` | 9.407.307,96 | 5.787 | 0,1000% |
| `oldbalanceOrg` | 26.952.888,93 | 5.787 | 0,1000% |
| `oldbalanceDest` | 32.992.038,30 | 5.787 | 0,1000% |

| Medición | Resultado |
|---|---|
| Filas marcadas (algún campo sobre su corte) | **16.359** |
| Tasa esperada | **0,2827%** (`0.0028268386374357833`) |

**Lectura.**

- Cada campo marca exactamente 5.787 filas, que es 5.787.030 × 0,001 truncado: **no hay empates
  en ningún corte**, así que la desigualdad estricta no deja afuera ninguna fila.
- Las marcas suman 17.361, pero las filas marcadas son 16.359: **1.002 marcas caen en filas que
  otro campo ya marcaba**. Los tres campos se superponen poco, así que la tasa queda cerca del
  techo de 0,3% que tendrían si fueran disjuntos.
- **Consecuencia operativa:** con tráfico como el de referencia se esperan unas 2,8 peticiones
  marcadas cada 1.000. Una tasa observada cerca de 0,28% no es una señal, porque es lo que la
  referencia misma produce. Un desplazamiento se ve como una tasa observada **sostenida** por
  encima de la esperada.
- **En ventanas chicas, una marca suelta no dice nada.** Calculado con la tasa esperada, sin
  medir tráfico: con 59 peticiones se esperan 0,17 marcas, y la probabilidad de ver al menos una
  es 15,4%; con 100 peticiones, 24,7%; con 1.000, 94,1%.
- **Dato que falta:** la tasa observada sobre producción (`step ≥ 401`). Se mide en la fase 8,
  con el simulador, y no se mide aquí, porque el baseline no puede leer producción.

---

**Nota del Ejecutor: cómo está implementado (turno 6B).**

- La regla vive en `src/fraud_detection/serving/baseline.py`. La comparación es una sola función,
  y la usan la API por petición, la tasa esperada sobre filas y el conteo por campo del script.
  Un test comprueba, fila por fila, que la ruta por petición y la vectorizada coinciden.
- `build_baseline` es una función pura y se niega a construir si alguna fila tiene
  `step > settings.REFERENCE_LAST_STEP`. `read_reference` ya lo impedía; ahora el corte se
  verifica dos veces.
- La carga del JSON rechaza una clave faltante o desconocida, tanto arriba como entre los
  cortes, otra versión del esquema, otro método de percentil y una tasa guardada que no sea las
  filas marcadas sobre las filas. El objeto cargado es inmutable.
- El script vuelve a leer el JSON que escribió y se detiene si no es igual a lo que construyó.
- Los cortes y la tasa del test de cálculo a mano (`tests/test_serving_baseline.py`) se calculan
  en su docstring: 2.000 filas, cortes 1.998, 100 y 6, y 3 filas marcadas.

**Nota de estado (2026-12-09, turno 8B): el factor del control positivo, medido.** El ROADMAP
planeaba multiplicar `amount` por 3. El criterio del turno: el factor es el **menor de 3, 5 y 10**
cuya tasa de filas fuera de referencia, sobre las filas de producción con `amount` multiplicado
por ese factor, llegue al menos a **5 veces la tasa esperada** (0,2827% × 5 = 1,4134%). Se midió
offline, sin pasar por la API: las 575.590 filas de producción (steps 401 a 743, leídas con
`read_production`) pasan por `ReferenceBaseline.flags`, la misma comparación que la API aplica a
cada petición, con los cortes de `app/model/reference_baseline.json`. Nada se recalculó.

| Factor | Filas marcadas | Tasa | Veces la esperada | Filas con `amount` sobre su corte | ¿Llega a 1,4134%? |
|---|---|---|---|---|---|
| Sin desplazamiento | 1.652 | 0,2870% | 1,02 | 238 | — |
| ×3 | 3.356 | 0,5831% | 2,06 | 1.963 | no |
| ×5 | 5.661 | 0,9835% | 3,48 | 4.286 | no |
| ×10 | 13.270 | 2,3055% | 8,16 | 11.947 | sí |

- **Factor elegido: ×10.** Es el que usan `scripts/simulate_traffic.py --shift amount=10
  --shift-from 0.5` y la evidencia del turno 8D.
- **El dato que faltaba**, la tasa observada sobre producción: 0,2870%, 1,02 veces la esperada.
  En estos tres campos, producción se parece a la referencia, así que la corrida sin
  desplazamiento tiene que mostrar la tasa plana cerca de la esperada.
- **Medido contra la API de compose**, con 3.000 filas de producción (las mismas en las dos
  corridas, `settings.RANDOM_STATE`) y la tasa observada en las respuestas de `/predict`:

  | Corrida y tramo | Filas | Fuera de referencia | Tasa (IC 95%, Wilson) | Veces la esperada |
  |---|---|---|---|---|
  | A, sin desplazamiento | 3.000 | 9 | 0,300% (0,158%–0,569%) | 1,06 |
  | B, primera mitad, sin desplazar | 1.500 | 3 | 0,200% (0,068%–0,586%) | 0,71 |
  | B, segunda mitad, `amount` ×10 | 1.500 | 36 | 2,400% (1,739%–3,305%) | 8,49 |

  El intervalo de A y el de la primera mitad de B contienen la esperada, 0,2827%; el de la
  segunda mitad de B queda entero por encima de 5 veces la esperada. Prometheus contó lo mismo que
  las respuestas: `prediction_drift_total` 9 después de A y 48 después de B.
- **El desplazamiento también mueve al modelo, y eso no es degradación.** Multiplicar `amount` por
  10 rompe la firma del fraude del simulador, `amount = oldbalanceOrg`: un `TRANSFER` que vacía la
  cuenta pasa a mover 10 veces el saldo, algo que PaySim no genera. De los 18 fraudes de la mitad
  desplazada de B, 17 cumplían la firma antes del desplazamiento, y el modelo marcó 1, cuando sobre
  las mismas filas sin desplazar (corrida A) había marcado los 18. El recall en línea de esa mitad
  cae a 0,056 (1 de 18) y la precisión a 0,25 (1 de 4 alertas). Es el modelo leyendo filas
  sintéticas imposibles, no un cambio del mundo, y la evidencia del turno 8D lo declara así.

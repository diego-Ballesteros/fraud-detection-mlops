# Errores y aprendizajes

> Contrato: el registro guarda mecanismos que habrían costado un turno, hayan fallado o no,
> y documenta el **mecanismo** —por qué ocurrió— y no solo el síntoma. Un registro que solo
> admite errores que alcanzaron a fallar selecciona contra las buenas atrapadas.

---

## Formato de entrada

Cada entrada se agrega al final de la sección **Entradas**, con un identificador
correlativo.

```markdown
### ERR-NNN · <título corto> · AAAA-MM-DD

- **Síntoma:** qué se observó, con la salida real si la hay.
- **Mecanismo:** por qué ocurrió. La causa, no la descripción del síntoma.
- **Cómo se detectó:** qué comando, test o revisión lo hizo visible.
- **Corrección:** qué se cambió.
- **Defensa:** qué impide que vuelva a ocurrir, y en qué nivel de la jerarquía de
  `docs/METHODOLOGY.md`, sección 6.5: la herramienta lo impide, un test lo detecta, o
  está escrito en un documento.
- **Aprendizaje:** qué haríamos distinto la próxima vez.
- **Referencias:** commit, PR o ADR relacionados.
```

---

## Entradas

### ERR-001 · El CSV del dataset quedó commiteado · 2026-10-18

- **Síntoma:** la verificación de que git no ve el archivo de datos salió en rojo.
  `git check-ignore -v data/raw/PS_20174392719_1491204439457_log.csv` terminó con código 1
  sin imprimir nada, y `git ls-files data/` listó el CSV.
- **Mecanismo:** las reglas de `.gitignore` no se aplican a archivos que git ya rastrea, y
  `git check-ignore` no informa sobre ellos aunque una regla coincida. El CSV entró en el
  commit local `366df40` cuando el repositorio todavía no tenía `.gitignore`; escribir la
  regla después no lo saca del índice. Por eso una regla correcta y un archivo rastreado
  producen la misma salida roja que una regla mal escrita.
- **Evidencia medida:**
  - `366df40` agregó el CSV como 6.362.621 líneas; en ese commit no existía `.gitignore`.
  - `main` y `develop` locales estaban un commit por delante de `origin`, que seguía en el
    commit inicial: ninguna rama remota contenía el CSV.
  - El blob en el commit pesaba 493.534.783 bytes.
- **Cómo se detectó:** `git ls-files` al inicio del turno de andamiaje, antes de escribir
  ningún archivo.
- **Cómo se separaron las dos causas posibles:** `git check-ignore -v --no-index` evalúa
  las reglas sin mirar el índice. Con controles positivos y negativos, el CSV coincidió
  con `/data/**`, los `.gitkeep` y `.env.example` aparecieron re-incluidos por sus reglas
  de negación, y `config.py` y `uv.lock` no coincidieron con ninguna. La regla era
  correcta; la causa era el rastreo.
- **Corrección:** `366df40` fue reemplazado por `0387288`, que no contiene el CSV. Estado
  medido después: ninguna ref alcanza el blob (`git rev-list --all --objects` no lo
  lista) y `main` coincide con `origin/main`.
- **Defensa:** `.gitignore` excluye todo `data/` salvo los `.gitkeep`, y git no agrega
  archivos ignorados (nivel 1: la herramienta lo impide). El hook `check-added-large-files`
  detiene un archivo de más de 1024 KB añadido fuera de `data/` (nivel 1, mientras los
  hooks estén instalados).
- **Aprendizaje:** el `.gitignore` se escribe antes de que cualquier dato entre al árbol
  de trabajo. Una salida roja de `check-ignore` necesita su control con `--no-index` antes
  de tocar la regla: sin él, "regla mal escrita" y "archivo ya rastreado" se leen igual.
- **Referencias:** `366df40` (ya no alcanzable desde ninguna rama), `0387288`.

### ERR-002 · Un dato derivado presentado como medido sostuvo un requisito · 2026-10-18

- **Síntoma:** dos afirmaciones sobre el estado del repositorio se reportaron como hechos
  medidos sin serlo, y una de ellas llegó a un prompt como criterio de aceptación.
  - **Instancia 1, del Ejecutor:** el reporte afirmó que `ruff format` revisaba "4 `.py` +
    `pyproject.toml` + 6 `.md`". En realidad eran 4 `.py` y 7 `.md`; `ruff format` nunca
    revisa `pyproject.toml`. El dato equivocado entró en el prompt siguiente como criterio
    de aceptación: "debe reportar solo archivos Python y pyproject.toml".
  - **Instancia 2, del Arquitecto:** el prompt siguiente dijo que la medición del Ejecutor
    "confirmó" que la copia en disco del CSV tiene finales CRLF. No lo confirmó: la
    diferencia de exactamente un byte por línea entre la copia en disco y el blob es
    evidencia fuerte pero indirecta, y el archivo nunca se abrió.
- **Mecanismo:** un dato derivado se presentó como medido y después sostuvo un requisito.
  En la instancia 1, la lista de archivos de `ruff format` se dedujo de
  `ruff check --show-files`, que incluye `pyproject.toml` por las reglas RUF, en vez de
  contar la salida del propio `format`. En la instancia 2, una inferencia que el reporte
  marcaba como tal se citó como medición.
- **Cómo se detectó:** la instancia 1, al contar las líneas `format_path` de
  `ruff format --check --verbose`. La instancia 2, al contrastar el prompt con el reporte
  original, que decía "inferencia, no medido".
- **Corrección:** las dos se corrigieron como premisas en el turno siguiente, y el
  Arquitecto las aceptó.
- **Defensa:** nivel 3 de la jerarquía de `docs/METHODOLOGY.md`, sección 6.5: está escrito
  en este registro. Ninguna herramienta ni test lo detecta.
- **Aprendizaje:** un dato que se derivó de otra salida se reporta como derivado,
  nombrando de dónde salió. Y el Arquitecto no asciende una inferencia del Ejecutor a
  medición al citarla.
- **Referencias:** ERR-001, por la medición de tamaños del CSV que originó la inferencia
  de la instancia 2.
- **Nota de estado (2026-10-18):** la instancia 2 quedó medida en la fase 1 con
  `scripts/prepare_data.py`. El CSV en disco tiene 6.362.621 bytes `\n`, los 6.362.621
  precedidos por `\r`, y ningún `\r` suelto. La inferencia era correcta, y sigue siendo
  cierto que no estaba medida cuando se citó.

### ERR-003 · La resolución elige en silencio un paquete sin rueda para nuestra plataforma · 2026-10-18

- **Síntoma:** ninguno visible, y eso es lo que importa. La resolución universal de la pila
  completa salió en verde y eligió numba 0.53.1 y llvmlite 0.36.0 para todo Python <3.12.
  Ninguna de las dos tiene rueda cp311-win_amd64.
- **Mecanismo:** tres piezas, y ninguna avisa.
  - uv ignora las cotas superiores de `requires_python` de las dependencias. Por eso numba
    0.53.1, que declara `>=3.6,<3.10`, es elegible en 3.11.
  - El pin `pandas<3` inclina la resolución universal hacia esa versión. El síntoma está
    medido (V0 contra V1); el porqué no.
  - Todo sale en verde: ninguna herramienta compara lo resuelto con las ruedas que existen
    para la plataforma.
- **Cómo se detectó:** **no falló**. La resolución en seco que cerraba otro hallazgo (las
  cotas de pyarrow y mlflow) mostró líneas de numba distintas de las de la primera
  resolución. El verificador de ruedas, que se había construido para medir el pin de Python,
  confirmó que esas versiones no tienen rueda. Ninguna de las dos mediciones buscaba esto.
- **Corrección:** `[tool.uv] constraint-dependencies = ["numba>=0.57"]`. Con la constraint,
  la resolución elige numba 0.68.0 y llvmlite 0.50.0; sin ella (control), 0.53.1 y 0.36.0.
- **Defensa:** para numba, nivel 1 de `docs/METHODOLOGY.md`, sección 6.5: la constraint lo
  impide. Para la clase general, cualquier transitiva sin rueda, nivel 3: ningún test compara
  el lock con las ruedas disponibles.
- **Aprendizaje:** una resolución en verde no prueba que lo resuelto se pueda instalar en
  nuestra plataforma. Eso se mide aparte.
- **Referencias:** ADR 0003, ADR 0004, ADR 0005.

### ERR-004 · Un prompt del Arquitecto llegó truncado a mitad de frase · 2026-10-18

- **Síntoma:** el prompt terminaba en "…así que fijar el intérprete crea pisos", sin cerrar
  la frase y sin las secciones que cierran un prompt.
- **Mecanismo:** una instrucción incompleta se lee igual que una completa, salvo en el punto
  exacto del corte.
- **Defensa que funcionó:** no completar la frase e informar el corte antes de cualquier
  otra cosa. Es la regla de autoría de los ADR (`docs/METHODOLOGY.md`, sección 3) aplicada
  a la instrucción misma.
- **Corrección:** el Arquitecto envió la continuación, con el texto exacto de la frase.
- **Referencias:** ADR 0003, por la frase que llegó cortada.

### ERR-005 · pandas tipa en silencio: enteros que desbordan y categorías que se vuelven nulos · 2026-10-18

- **Síntoma:** ninguno visible, y por eso cuenta. Medido con pandas 2.3.3 antes de escribir
  el loader: `pd.read_csv(..., dtype={"a": "int8"})` leyó `300` como `44`, y
  `dtype={"c": "int16"}` leyó `40000` como `-25536`, sin error ni advertencia, con el motor
  C y con el motor pyarrow. Con `dtype=CategoricalDtype(categories=[...])`, un valor fuera
  de las categorías quedó como `NaN`, también sin aviso.
- **Mecanismo:** el valor resultante es el original módulo 2^n (300 − 256 = 44;
  40000 − 65536 = −25536): una truncación en complemento a dos, sin verificación de rango.
  En qué punto de pandas ocurre no quedó determinado. En la categórica, todo valor ajeno a
  las categorías fijadas se convierte en nulo: es una imputación silenciosa
  (`docs/METHODOLOGY.md`, sección 7.1).
- **Cómo se detectó:** un sondeo previo al código, que buscaba específicamente las
  conversiones capaces de corromper un dato sin fallar.
- **Corrección:** el CSV se parsea con `pyarrow.csv` y un tipo explícito por columna, que
  rechaza `300` en `int8` con un `ArrowInvalid` que nombra la columna. `type` se lee con
  categorías abiertas, y las declaradas se aplican después de validar el dominio, con una
  guarda que se niega a crear nulos.
- **Defensa:** nivel 2 de `docs/METHODOLOGY.md`, sección 6.5: dos tests de
  `tests/test_loader.py`, uno para el entero fuera de rango y otro para el tipo fuera de
  dominio.
- **Aprendizaje:** un dtype explícito no es un dtype verificado. Un entero angosto afirma un
  rango, y alguien tiene que comprobarlo.
- **Referencias:** `src/fraud_detection/data/loader.py`, en el docstring del módulo.

### ERR-006 · `astype` a una categórica no ordenada no reordena, y el síntoma se atribuyó al parquet · 2026-10-18

- **Síntoma:** el test de dtypes del parquet falló: las categorías de `type` volvían en
  orden de aparición (`PAYMENT`, `TRANSFER`, …) y no en el declarado (`CASH_IN`,
  `CASH_OUT`, …). La comparación de dtypes con `==` había pasado.
- **Mecanismo:** para pandas, dos categóricas no ordenadas con las mismas categorías son
  iguales aunque el orden difiera, y `Series.astype(dtype)` no hace nada cuando el dtype
  destino es igual al actual. Medido con pandas 2.3.3: `astype` deja
  `['TRANSFER', 'PAYMENT', 'CASH_IN']` intacto, y `cat.set_categories` lo lleva a
  `['CASH_IN', 'PAYMENT', 'TRANSFER']` conservando los valores.
- **Error de diagnóstico previo:** en el sondeo inicial, el mismo síntoma se atribuyó a la
  ida y vuelta por parquet, y así se informó durante el turno. Era falso: el sondeo hacía
  un `astype` antes de escribir, y ese `astype` nunca había reordenado. Un segundo sondeo,
  que construía la categórica desde cero, mostró que el parquet sí conserva el orden; la
  contradicción entre los dos no se investigó en el momento.
- **Cómo se detectó:** el test, que compara el orden de las categorías por separado
  precisamente porque `==` no lo compara.
- **Corrección:** `apply_declared_dtypes` recodifica con `cat.set_categories`.
- **Defensa:** nivel 2: la aserción de orden en el test de dtypes de `tests/test_loader.py`.
- **Aprendizaje:** dos sondeos que se contradicen son un hallazgo, no ruido. Y la igualdad
  de dos dtypes no prueba que sean el mismo dtype.
- **Referencias:** ERR-005, por la guarda contra nulos que comparte la misma función.

### ERR-007 · Una dependencia opcional de pandas falla solo al llamarse · 2026-10-18

- **Síntoma:** `scripts/prepare_data.py` completó trece mediciones y falló en la catorce con
  `ModuleNotFoundError: No module named 'scipy'`, desde
  `DataFrame.corrwith(..., method="spearman")`.
- **Mecanismo:** pandas importa scipy dentro del método, en el momento de la llamada, no al
  importar pandas. scipy no es dependencia del proyecto. ruff y mypy no pueden verlo, y
  ningún test ejecuta las funciones de medición.
- **Cómo se detectó:** la corrida completa del script.
- **Corrección:** Spearman se calcula por su definición, como Pearson sobre rangos
  promedio, sin scipy. Se verificó contra un caso con empates calculado a mano (3/√18).
- **Defensa:** ninguna automática: nivel 3. Las funciones de medición no tienen tests en
  esta fase, y es la defensa que falta (`docs/METHODOLOGY.md`, sección 7.6). Además, cuando
  entre scikit-learn en la fase 2, scipy llegará como dependencia transitiva y el síntoma
  desaparecerá sin que nadie lo haya decidido.
- **Aprendizaje:** que pandas importe no garantiza que todos sus métodos corran.
- **Referencias:** `src/fraud_detection/data/profiling.py`, en el docstring de la función
  de correlación.
- **Nota de estado (2026-10-18):** la defensa subió a nivel 2 en la misma fase.
  `tests/test_profiling.py` tiene un test por función de medición. El de correlación
  verifica Spearman con empates contra un valor calculado a mano, que se distingue del de
  Pearson, así que volver a `method="spearman"` falla en CI mientras scipy no esté en el
  grafo.
- **Nota de estado (2026-10-18), segunda:** scipy entró al grafo en la fase 1, no en la 2:
  llegó con scikit-learn (scipy 1.17.1 en el lock). Desde entonces, volver a
  `method="spearman"` ya no falla: calcula el mismo valor y el test pasa. El test sigue
  protegiendo la cifra, pero ya no detecta la dependencia oculta, y la nota anterior dejó
  de ser cierta en esa parte.

### ERR-008 · Una lista de inclusión vacía significa "todas las columnas" · 2026-10-18

- **Síntoma:** ninguno visible. Medido antes de corregir: `read_raw_csv` con una lista
  vacía de columnas, sobre un CSV con encabezado `foo,bar`, devolvió las dos columnas, con
  dtypes inferidos `int64` y `string`.
- **Mecanismo:** en `pyarrow.csv.ConvertOptions`, un `include_columns` vacío significa
  "todas las columnas", no "ninguna". El validador lee las columnas declaradas que aparecen
  en el encabezado. Si no aparece ninguna, la lista vacía invierte el significado, y el
  lector infiere tipos sobre columnas que nadie declaró: lo que el loader dice no hacer
  nunca.
- **Cómo se detectó:** al escribir los tests del validador, revisando el camino en que no
  hay nada que leer. Se confirmó con la medición antes de corregir.
- **Corrección:** el validador no lee nada cuando ninguna columna declarada está presente,
  y los chequeos que dependen de la lectura salen omitidos.
- **Defensa:** nivel 2: el test del validador que exige que un chequeo que no puede
  ejecutarse salga omitido cubre un archivo sin columnas declaradas. `loader.read_raw_csv`
  conserva el comportamiento con una lista vacía; quedó fuera del alcance del turno y se
  reportó.
- **Aprendizaje:** el caso vacío de un parámetro se prueba; "vacío" no siempre quiere
  decir "nada".
- **Referencias:** `src/fraud_detection/data/validator.py`, en la lectura con dtypes
  declarados.
- **Nota de estado (2026-10-18):** corregido también del lado del loader, en la misma
  fase. `loader.read_raw_csv` levanta `ValueError` ante una lista vacía, con test en
  `tests/test_loader.py`. Una lista vacía que significa "todas" reabría ERR-005 por el
  costado: columnas no declaradas con tipos inferidos.
- **Nota de estado (2026-10-18), segunda instancia:** `pre-commit run --files` con una lista
  vacía cae a su modo por defecto: guarda los cambios no preparados en un stash y los
  restaura. Ocurrió al pasarle `$(git ls-files --others)` cuando todos los archivos ya
  estaban preparados. Es el mismo mecanismo que `include_columns=[]`: una colección vacía
  significa "nada" para quien llama y "todo", o "el default", para la herramienta. La
  defensa es pasar la lista explícita y verificar que no esté vacía antes de invocar.

### ERR-009 · Un arnés de mutación leyó "no corrió ningún test" como "el mutante sobrevivió" · 2026-10-18

- **Síntoma:** el arnés de mutación del Ejecutor (ad hoc, no versionado) reportó 0 de 12
  mutantes detectados sobre el código de features, baseline y loader. Todos "sobrevivían".
- **Mecanismo:** dos piezas, y ninguna avisa.
  - La plantilla del plugin de pytest era una cadena no cruda con `"\r\n"` adentro. Al
    formatearse, el plugin generado quedó con un salto de línea real dentro de una cadena:
    un `SyntaxError`. pytest falló al cargar el plugin y no ejecutó ningún test.
  - El arnés decidía "detectado" buscando líneas `FAILED` en la salida. Sin tests
    ejecutados no hay líneas `FAILED`, y la ausencia se leyó como supervivencia.
- **Instancia relacionada, del mismo turno:** al generar un archivo desde un comando de
  shell, un `\\n` llegó como `\n` y rompió `scripts/prepare_data.py` con saltos de línea
  dentro de cadenas. Ruff lo detectó antes de cualquier corrida.
- **Cómo se detectó:** 0 de 12 era inverosímil frente a una suite que en el turno anterior
  detectó 17 de 17. Se leyó la plantilla en bytes antes de tocar ningún test.
- **Corrección:** el arnés se reescribió con plantilla cruda. Ahora corre primero un
  control sin mutación, que tiene que ejecutar los tests y pasarlos, y trata como "error
  del arnés" toda corrida en la que pytest no ejecutó tests. Con eso: 12 de 12 detectados.
- **Defensa:** nivel 3: está escrito aquí. El arnés no está versionado.
- **Aprendizaje:** un instrumento que puede fallar sin producir la señal que busca convierte
  su propio fallo en un resultado. Es `docs/METHODOLOGY.md`, sección 7.6, otra vez: la
  ausencia de evidencia de fallo se lee igual que la evidencia de éxito, salvo que haya un
  control que pruebe que el instrumento corrió.
- **Referencias:** ERR-007, por la otra vez que un fallo se manifestó solo al ejecutar.
- **Nota de estado (2026-10-21):** la instancia relacionada se repitió tres veces en el turno de los
  notebooks 02 y 03, todas en código de Python pasado en línea a la shell; la tercera, al generar
  el control positivo del grep de rutas absolutas, terminó en un `SyntaxError` antes de escribir
  nada. Las dos primeras, con el heredoc entre comillas simples. Un `"\\n"` dentro de un f-string llegó al archivo como un salto de línea real, y
  ruff lo detectó antes de ejecutar nada. En la otra, el texto que un reemplazo buscaba contenía
  `\\n`, dejó de coincidir y la aserción del conteo de coincidencias detuvo el reemplazo antes de
  escribir. Dónde se convierte la secuencia no está determinado: un heredoc entre comillas simples
  no la interpreta. La defensa que funcionó fue editar con la herramienta de edición, no por la
  shell, todo texto que lleve barras invertidas.

### ERR-010 · El ejecutor de notebooks corrompió los acentos y todas las verificaciones dieron verde · 2026-10-18

- **Síntoma:** `uv run jupyter execute --inplace notebooks/*.ipynb` salió con código 0, con
  contadores consecutivos, cero errores, cero salidas a stderr y cero rutas absolutas. Pero
  las figuras decían "LegÃtima" y "AutocorrelaciÃ³n": el archivo guardado tenía 214 marcas
  de mojibake y ninguna palabra acentuada correcta.
- **Mecanismo:** `nbclient/cli.py` (0.11.0) abre el notebook con `input_path.open()`, sin
  `encoding`. Sin el modo UTF-8, Python en Windows usa la codificación local, que en esta
  máquina es cp1252. Los bytes UTF-8 se decodifican como cp1252, el kernel ejecuta las
  cadenas corruptas, y `nbformat.write` guarda la corrupción en UTF-8. Ninguna celda falla:
  una cadena mal decodificada sigue siendo una cadena válida.
- **Cómo se detectó:** mirando las figuras; ninguna verificación automática lo vio. Los
  controles del ejecutor (un notebook que debe pasar y otro que debe fallar) eran solo ASCII.
- **Corrección:** la tarea `notebooks` del Taskfile fija `PYTHONUTF8=1`. Un tercer control,
  un notebook que afirma el valor de una cadena acentuada, falla sin el modo UTF-8
  (`AssertionError: 'Leg\xc3\xadtima'`) y pasa con él, y el archivo guardado conserva el
  carácter.
- **Defensa:** nivel 1 para la tarea, porque su entorno fija la variable. Nivel 3 para quien
  ejecute `jupyter execute` a mano sin ella: está escrito aquí y en el Taskfile, y ningún
  test lo detecta.
- **Aprendizaje:** los controles de un arnés tienen que cubrir la clase de dato que el arnés
  procesa; un control solo ASCII no prueba nada sobre un texto en español. Es un sexto caso
  del verde en falso de `docs/METHODOLOGY.md`, sección 7.6.
- **Referencias:** `Taskfile.yml`, tarea `notebooks`; `docs/DEPENDENCIES.md`, fila de
  `nbclient`; ERR-009.

### ERR-011 · Una dependencia nueva invalidó el piso de otra sin tocar su declaración · 2026-10-18

- **Síntoma:** ninguno en el lock, que resolvió en verde (scikit-learn 1.9.1, mlflow
  3.17.1). Solo la verificación en los pisos lo mostró: con mlflow y lightgbm agregados,
  scikit-learn 1.2.0, su piso de entonces, falló al importar
  (`ValueError: numpy.dtype size changed, may indicate binary incompatibility`). Al subir ese
  piso apareció un segundo caso: mlflow 3.0.0, su piso de entonces, falló al abrir el store
  sqlite (`ImportError: cannot import name 'FallbackAsyncAdaptedQueuePool' from
  'sqlalchemy.pool'`). `DEPENDENCIES.md` seguía afirmando que la suite pasaba en los pisos.
- **Mecanismo:** dos piezas, y ninguna avisa.
  - `--resolution lowest-direct` baja solo las dependencias directas; las transitivas, como
    numpy y SQLAlchemy, toman la versión más alta compatible. Agregar mlflow o lightgbm,
    cualquiera de las dos sola, llevó numpy de 1.26.4 a 2.4.6 en la resolución en los pisos,
    aunque ninguna declara `numpy>=2` (mlflow 3.0.0 declara `numpy<3`; lightgbm 4.0.0,
    `numpy` sin cota). El resolvedor sube pandas de 2.2.0 a 2.2.2 en vez de bajar numpy; por
    qué elige ese camino no está determinado.
  - Las dos versiones afectadas declaran una compatibilidad que no tienen: scikit-learn 1.2.0
    y 1.3.0 piden `numpy>=1.17.3` sin techo y no son binariamente compatibles con numpy 2, y
    mlflow 3.0.0 a 3.8.1 piden `sqlalchemy<3` e importan un símbolo que SQLAlchemy 2.1 ya no
    tiene. Es el mismo hecho que registra el ADR 0005: compatibilidad declarada no es
    compatibilidad en ejecución.
- **Cómo se detectó:** el procedimiento de `docs/DEPENDENCIES.md` para verificar un piso,
  corrido porque ese documento se actualiza en el mismo turno que el `uv add`, y corrido con
  la suite completa y no solo con los imports de las dependencias nuevas.
- **Corrección:** los pisos subieron a lo medido: `scikit-learn>=1.4.2` (1.4.2 es la
  primera que importa en esa resolución) y `mlflow>=3.9,<4` (3.8.1 falla, 3.9.0 pasa). Las
  dos subidas no fueron una decisión del turno: las dicta la política del ADR 0003, según la
  cual un piso que admite una configuración que falla sube; la medición mostró que los dos la
  admitían, y el Ejecutor midió hasta dónde y lo aplicó. El lock no se movió. En los pisos
  nuevos, la suite completa pasa (142 tests).
- **Defensa:** nivel 3 de `docs/METHODOLOGY.md`, sección 6.5: está escrita en el
  procedimiento de `docs/DEPENDENCIES.md`. Ningún job de CI corre la suite en los pisos.
- **Aprendizaje:** un `uv add` verifica los pisos de todas las dependencias, no solo los de
  las que entran. El piso de scikit-learn se rompió sin que nadie tocara su línea.
- **Referencias:** ADR 0003, ADR 0005, `docs/DEPENDENCIES.md`.
- **Nota de estado (2026-10-18):** el mismo mecanismo alcanzó dos pisos más, y la suite en
  verde no lo vio. Con numpy 2.4.6 en los pisos, lightgbm 4.0.0 falla al ajustar sobre un
  DataFrame (`np.find_common_type was removed in the NumPy 2.0 release`) y
  `matplotlib.pyplot` 3.7.0 no importa (`numpy.core.multiarray failed to import`). La
  verificación al agregar mlflow y lightgbm había dado 142 tests en verde, porque ningún test
  ajustaba LightGBM ni importaba `pyplot`. Lo encontró la verificación al agregar optuna,
  porque para entonces existía el test de `splits_on`, que ajusta LightGBM. Los pisos subieron
  por la política del ADR 0003 a `lightgbm>=4.1` y `matplotlib>=3.8.4` (los dos medidos), y la
  verificación ahora comprueba aparte lo que la suite no ejerce. **Aprendizaje agregado:** una
  suite en verde en los pisos prueba lo que la suite ejecuta, no la dependencia entera.

### ERR-012 · Una emoji de MLflow dejó una corrida remota en RUNNING · 2026-10-18

- **Síntoma:** la primera corrida contra DagsHub registró sus 49 métricas y sus etiquetas, y
  el script murió al cerrarla: `UnicodeEncodeError: 'charmap' codec can't encode character
  '\U0001f3c3'`, desde `mlflow.end_run`. La corrida quedó en estado RUNNING en el servidor.
- **Mecanismo:** con un servidor remoto, `set_terminated` de MLflow escribe en `sys.stdout`
  una línea que empieza con una emoji ("🏃 View run … at: …"). Con la salida redirigida a una
  tubería (`| tee`), Python en Windows codifica stdout con la codificación local, cp1252, que
  no tiene esa emoji. En `set_terminated` (mlflow 3.17.1) la línea se escribe **antes** de
  `update_run_info`, así que la excepción corta el cierre y el estado nunca llega al servidor.
  Con el store sqlite local no
  ocurre, porque esa línea solo se imprime para servidores remotos: por eso ningún test ni el
  ensayo previo con datos reales lo vieron.
- **Cómo se detectó:** la primera corrida real contra DagsHub. Es `docs/METHODOLOGY.md`,
  sección 6.4: una superficie nueva no se cierra sin un uso real.
- **Corrección:** los dos scripts de la fase 2 reconfiguran stdout a UTF-8 al arrancar.
  Control: un proceso con stdout redirigido que escribe la emoji sale con código 1 sin la
  reconfiguración y con código 0 con ella. La corrida colgada (`2c86f39c…`) no se borró: se
  cerró como FAILED, con la etiqueta `superseded` y su razón, y se repitió.
- **Defensa:** nivel 1 para los dos scripts, porque la reconfiguración está en su código.
  Nivel 3 para cualquier otro proceso que registre en un servidor remoto con stdout
  redirigido. Es la misma familia que ERR-010: en Windows, la codificación por defecto de
  Python no es UTF-8.
- **Aprendizaje:** un store local no ejercita los caminos del store remoto. El primer uso
  contra el servidor real es parte de la verificación, no un trámite.
- **Referencias:** ERR-010, `scripts/run_default_models.py`, `scripts/run_leakage_check.py`.
- **Nota de estado (2026-10-18):** es la tercera vez que la codificación por defecto de
  Python en Windows cuesta una entrada (ERR-009, instancia relacionada; ERR-010; ERR-012). A
  partir de aquí, **la defensa estándar del proyecto es que todo script reconfigure stdout a
  UTF-8 al arrancar**, no que alguien lo recuerde cada vez. Hoy la cumplen los dos scripts de
  la fase 2. `scripts/prepare_data.py` todavía no: queda pendiente, igual que subir la regla
  al nivel 2 con un test que la verifique en cada script de `scripts/`.
- **Nota de estado (2026-10-18), segunda:** `scripts/prepare_data.py` ya reconfigura stdout,
  igual que los dos scripts de diagnóstico nuevos. Subir la regla al nivel 2 sigue pendiente.

### ERR-013 · Un criterio a escala de la prevalencia y una permutación única dieron una alarma de fuga sin fuga · 2026-10-18

- **Síntoma:** el test de objetivo barajado, con una sola permutación, marcó LightGBM en el
  fold 2 con 14,83 veces la prevalencia, por encima del margen de 10, y quedó como bloqueante
  (EVAL-002). En valor absoluto, el PR-AUC era 0,0112, contra los ~0,98 de la firma.
- **Mecanismo:**
  - Un criterio expresado como cociente contra una prevalencia de 7,6e-4 convierte ruido
    indistinguible de cero en una alarma de 14,83×: en absoluto, 0,0112 contra los ~0,98 de
    la firma. Una permutación única es una muestra de tamaño uno y no separa azar de fuga.
  - El nulo tiene que ser el mismo modelo permutado: un ranking aleatorio sobre los mismos
    folds llega a 1,50× como máximo en 100 sorteos, así que la escasez de positivos no
    explica 14,8×.
  - **Mecanismo medido, que contradice la hipótesis inicial del Arquitecto:** el AP no se
    infla por precisión alta en la cabeza: el top 100 tiene **cero** positivos. Se infla por
    saltos grandes de recall con precisión moderada. Tres bloques de puntaje idéntico (50, 20
    y 7 filas), todas fraude y todas con firma, en los puestos ~1.400–1.550 y con precisión de
    5–7%, aportan el 86,6% del AP; el bloque de 50 suma 11% de recall de golpe.
  - **Por qué existen los bloques:** un modelo de árboles parte sobre la feature de la firma
    incluso con etiquetas barajadas, porque el corte se elige por impureza sobre las etiquetas
    de entrenamiento, y un grupo raro y perfectamente puro se ve localmente informativo por
    azar. Puntaje idéntico es camino idéntico en todos los árboles. El valor de la hoja solo
    necesitó quedar apenas encima de la tasa base de entrenamiento (0,001045 contra 0,00085)
    para producir el salto. El bloque es puro fraude en validación por la relación real de la
    firma, que el modelo **no** aprendió: solo agrupó por ella.
  - **Lo que no se midió:** que el exceso de positivos barajados en filas de entrenamiento con
    firma (4 observados contra 2,27 esperados) sea la causa de que esas hojas subieran.
    Exigiría inspeccionar los árboles.
  - **Consecuencia general:** el nulo de permutación de este dataset tiene una cola derecha
    unas 10 veces más gorda que la de un ranking aleatorio, y la engorda la geometría de la
    feature, no información de la etiqueta. El test sigue discriminando porque las etiquetas
    reales dan ~0,98, dos órdenes por encima del peor caso del nulo.
- **Cómo se detectó:** repitiendo el test con 20 permutaciones del mismo modelo y midiendo,
  al lado, el clasificador aleatorio sobre los mismos folds (EVAL-003, EVAL-004). La
  permutación que había fallado resultó ser el máximo de su distribución, reproducido al
  dígito. La cabeza del ranking y la descomposición del AP por bloques las miden
  `scripts/diagnose_head.py` y `scripts/diagnose_ap.py`.
- **Corrección:** el criterio pasó a valor absoluto sobre la distribución de 20
  permutaciones, con el ROC-AUC como segunda condición (ADR 0009, nota de estado). Con él, el
  test pasa.
- **Defensa:** test de permutación con N sorteos; criterio en valor absoluto; el ROC-AUC
  como el discriminador que separa ruido de fuga —una fuga lo empuja hacia 1,0, el ruido lo
  deja alrededor de 0,5 o por debajo—; y el clasificador aleatorio como control que descarta
  la escasez. Nivel 2 de `docs/METHODOLOGY.md`, sección 6.5, cuando se corre
  `scripts/run_leakage_check.py`, que sale con código 1 si el criterio falla. No corre en CI,
  porque necesita los datos.
- **Aprendizaje:** el nulo correcto de un test de objetivo barajado es una permutación del
  mismo modelo, nunca una línea base aleatoria.
- **Referencias:** ADR 0009 (nota de estado), EVAL-002, EVAL-003, EVAL-004.
- **Nota del Ejecutor sobre las cifras (2026-10-18):**
  - Que el modelo parte sobre la firma está medido: el LightGBM de esa permutación tiene 2
    cortes sobre `amount_equals_origin_balance` en sus 100 árboles (`scripts/diagnose_ap.py`).
  - 0,001045 es el puntaje del bloque, el que da el ensamble entero, no el valor de una sola
    hoja.
  - "Unas 10 veces más gorda" vale en el máximo: 0,0112 contra 0,00113, 9,9 veces; en el
    percentil 95 son 4,2 veces (0,00345 contra 0,00083).
  - "Dos órdenes por encima" son, medido, 0,98 / 0,0112 ≈ 87 veces.

### ERR-014 · LightGBM con sus valores por defecto diverge, y un detector que no aprende no detecta · 2026-10-18

- **Síntoma:** con etiquetas reales, LightGBM con sus hiperparámetros por defecto da recall 0 a
  precisión ≥ 0,99 en los 10 folds, con PR-AUC de 0,034 ± 0,072 (temporal) y ROC-AUC de 0,47
  (EVAL-008). Con los mismos folds, la regla da 0,979 y Random Forest, 0,998.
- **Mecanismo:** el entrenamiento diverge. Lo que sigue es una **medición ad hoc, sin
  versionar** (un solo ajuste sobre el fold 5 temporal, con etiquetas reales, evaluado
  iteración por iteración):

  | Iteración | 1 | 5 | 20 | 50 | 100 |
  |---|---|---|---|---|---|
  | PR-AUC de entrenamiento | 0,9956 | 0,9895 | 0,9668 | 0,4443 | 0,0008 |
  | PR-AUC de validación | 0,9978 | 0,9956 | 0,9701 | 0,3866 | 0,0008 |
  | Puntaje crudo máximo en validación, en valor absoluto | 122 | 1.285 | 17.484 | 79.355 | 31 millones |

  En la primera iteración el modelo ya ordena casi perfecto, y después los puntajes crudos
  crecen sin cota y el PR-AUC colapsa **también en entrenamiento**. Por eso no es sobreajuste y
  no es el arnés midiendo mal: es el entrenamiento que se va. Por qué los valores por defecto
  divergen en estos datos (pasos de Newton sin cota sobre una clase rara y casi separable) es
  una hipótesis no medida.
- **Consecuencia sobre el control, que es lo importante:** un modelo que no aprende la
  etiqueta verdadera tampoco aprendería una filtrada, así que **el paso de LightGBM por el test
  de permutación no prueba nada**. El control se sostiene en los dos detectores que sí
  aprenden: la regresión logística (0,0050 permutado contra 0,9967 real) y Random Forest
  (0,00082 contra 0,9983). Está escrito en EVAL-004 (nota de estado) y en EVAL-008.
- **Cómo se detectó:** la evaluación de los modelos con etiquetas reales, corrida después del
  test de permutación. Un resultado de cero en un modelo que debería aprender al menos la firma
  no se registró sin diagnóstico.
- **Corrección:** ninguna en el modelo; ajustar los hiperparámetros es el turno 2B. El
  docstring de `scripts/run_leakage_check.py`, que llamaba a LightGBM "el detector más
  sensible", se corrigió.
- **Defensa:** nivel 3 de `docs/METHODOLOGY.md`, sección 6.5: está escrito aquí. La defensa
  que falta es de método: un detector de fuga se valida antes con las etiquetas reales,
  porque si no aprende, su paso por el test no tiene poder.
- **Aprendizaje:** el control de un test necesita su propio control positivo. Es
  `docs/METHODOLOGY.md`, sección 6.1, aplicada al detector: una métrica que no puede fallar no
  prueba nada, y un detector que no puede detectar, tampoco.
- **Referencias:** EVAL-004, EVAL-008, ERR-013.
- **Pendiente:** versionar la medición por iteración. Hasta entonces, sus cifras son de este
  cuaderno de laboratorio y no sostienen ningún documento entregable.

### ERR-015 · Un ensayo encolado no es un ensayo hecho · 2026-10-19

- **Síntoma:** el ensayo corto de `scripts/run_training.py` imprimió `trials so far 3; this run
  may add 0`, no corrió nada y rotuló como `pruned` los tres puntos de partida.
- **Mecanismo:** `study.enqueue_trial` crea el ensayo en el almacenamiento en estado WAITING.
  El script restaba `len(study.trials)` al tope de ensayos, y por eso contaba los encolados
  como gastados. El resumen leía "sin valor" como "podado". En la búsqueda real, con tope 150,
  habría corrido 147 ensayos y el error habría pasado inadvertido.
- **Cómo se detectó:** el ensayo corto contra almacenamientos descartables, que el Arquitecto
  dejó como requisito antes de la búsqueda, con el tope igual a 3: ahí el error se ve entero.
- **Corrección:** el presupuesto cuenta solo los ensayos terminados (`state.is_finished()`), y
  el resumen informa el estado de cada ensayo, no la ausencia de valor. Control: un ensayo
  recién encolado da `WAITING` y `is_finished() == False`.
- **Defensa:** nivel 3 de `docs/METHODOLOGY.md`, sección 6.5: el ensayo corto es un
  procedimiento y el script no tiene tests.
- **Aprendizaje:** un ensayo corto con el tope igual al número de ensayos encolados no es un
  trámite: es el caso en que un error de conteo se vuelve total y visible.
- **Referencias:** `scripts/run_training.py`, EVAL-009.

### ERR-016 · Dos instrumentos que respondían bien sin medir nada · 2026-10-19

- **Síntoma:** dos verificaciones ad hoc dieron respuestas plausibles y falsas.
  - Un muestreador de memoria con `Get-Counter '\Memory\Available MBytes'` no habría escrito
    ninguna muestra, y un archivo vacío se lee igual que "no hubo swap".
  - Una consulta de procesos que buscaba `*sample_memory.ps1*` contó un proceso vivo cuando ya
    no quedaba ninguno.
- **Mecanismo:**
  - Los nombres de los contadores de rendimiento de Windows están traducidos al idioma del
    sistema, y este Windows está en español. Con `-ErrorAction SilentlyContinue`, el nombre
    en inglés devuelve nada, sin error. Las clases CIM (`Win32_PerfFormattedData_PerfOS_Memory`)
    no dependen del idioma.
  - La línea de comando de la propia consulta contiene el texto que busca, así que la consulta
    se encuentra a sí misma.
- **Cómo se detectó:** el primero, con un control previo (consultar el contador una vez y
  mirar la respuesta) antes de confiar en él. El segundo, mirando qué proceso era: la consulta
  misma.
- **Corrección:** el muestreador usa CIM, y la consulta excluye su propio PID.
- **Defensa:** nivel 3: son instrumentos ad hoc, no versionados.
- **Aprendizaje:** es `docs/METHODOLOGY.md`, sección 7.6, otra vez. Un instrumento se prueba
  primero contra un caso donde la respuesta se conoce, y un detector que busca un texto tiene
  que excluirse a sí mismo de la búsqueda.
- **Referencias:** ERR-009, ERR-010.

### ERR-017 · El entorno mata los procesos largos en segundo plano cuando falta memoria · 2026-10-19

- **Síntoma:** dos procesos en segundo plano murieron sin fallar: una espera del `.env` y la
  búsqueda de hiperparámetros, que se cortó con 8 ensayos terminados, uno a medio ajustar y la
  corrida padre de MLflow en RUNNING.
- **Mecanismo:** Claude Code detiene las shells en segundo plano cuando la memoria del sistema
  está críticamente baja y la sesión está inactiva. No es un fallo del proceso detenido, y el
  aviso lo dice así. En esta máquina la memoria disponible bajó hasta 231 MB durante la
  búsqueda, con otras aplicaciones abiertas.
- **Cómo se detectó:** por el aviso del entorno, y después leyendo el estudio, el log y MLflow
  para saber hasta dónde había llegado.
- **Corrección:** el ensayo cortado se marcó FAIL en el estudio con su motivo, y la corrida
  padre se cerró como KILLED con la etiqueta `cut_reason`. El estudio quedó reanudable, y no se
  reanudó: con 8 ensayos el resultado estaba cerrado (ADR 0010). El trabajo siguiente se corrió
  en primer plano.
- **Defensa:** nivel 3. Un trabajo largo se lanza desde una terminal propia, o con Claude Code
  iniciado con `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`, y con un almacenamiento que
  sobreviva al corte, como el de la búsqueda.
- **Aprendizaje:** que un trabajo largo sea reanudable no es un lujo: es lo que convirtió un
  corte en un resultado parcial en vez de en una pérdida.
- **Referencias:** EVAL-009, ADR 0010.
- **Nota de estado (2026-10-21):** se repitió en el turno de los notebooks 02 y 03. El entorno
  detuvo la ejecución final de los dos, en segundo plano, durante el notebook 02. `nbclient
  --inplace` escribe el archivo solo al terminar, así que el corte no dejó una ejecución a medias:
  dejó los dos notebooks sin salidas, como estaban antes de ejecutarse. Una ejecución que corre más
  de lo que permite el primer plano necesita la terminal propia o la variable de entorno de la
  defensa de arriba.

### ERR-018 · Un medidor de memoria leyó una llamada fallida como "cero" · 2026-10-20

- **Síntoma:** un medidor ad hoc del pico de memoria del proceso, escrito con `ctypes` sobre
  `GetProcessMemoryInfo`, reportó "pico 0 MB" después de cargar las 5.787.030 filas de
  referencia.
- **Mecanismo:** las funciones de `ctypes` sin `restype` ni `argtypes` declarados reciben y
  devuelven `int` de C. El pseudo-handle de `GetCurrentProcess` (−1) no llega como un `HANDLE`
  válido, y `GetProcessMemoryInfo` falla: devuelve 0 y deja el error 6,
  `ERROR_INVALID_HANDLE` (medido). El medidor no miraba el valor de retorno y leyó la
  estructura inicializada en ceros como si fuera el resultado. Que el −1 se trunque a 32 bits
  en el paso es la causa probable del handle inválido, no medida.
- **Cómo se detectó:** el valor era imposible. Un fallo que dejara valores plausibles no se
  habría detectado así.
- **Corrección:** `restype` y `argtypes` declarados, el valor de retorno se verifica, y un
  control positivo antes de confiar en él: asignar 200 MB subió el pico 200 MB.
- **Defensa:** nivel 3: es un instrumento ad hoc, no versionado.
- **Aprendizaje:** es `docs/METHODOLOGY.md`, sección 7.6, otra vez. Una llamada cuyo fallo
  deja un resultado en ceros tiene que verificar su retorno, y el instrumento se prueba contra
  un caso conocido antes de leerlo.
- **Referencias:** ERR-016.

### ERR-019 · El PSI numérico de Evidently arma sus bins con producción, y su docstring dice otra cosa · 2026-10-21

- **Síntoma:** no llegó a fallar. El docstring de `get_binned_data`, en evidently 0.7.23, dice
  "Split variable into n buckets based on reference quantiles"; el código, para una columna
  numérica con más de 20 valores distintos en referencia, arma
  `np.histogram_bin_edges(pd.concat([reference, current]), bins="sturges")`. Medido sobre
  producción: en las tres monetarias, el PSI de Evidently es 0,0059, 0,0123 y 0,0053, y el propio,
  0,0034, 0,0055 y 0,0031.
- **Mecanismo:** el docstring describe un diseño que la implementación no sigue. Los bins de
  ancho igual sobre la unión hacen que los bordes dependan de la muestra actual: un estadístico
  ajustado en parte con filas de producción. Además, el corte de 20 valores distintos se aplica
  a la representación en punto flotante, y `hour_sin` y `hour_cos` tienen 21 y 22 valores
  distintos, no 13: el seno de dos horas simétricas no da el mismo número de máquina. Inferidas,
  las dos habrían tomado el camino de Sturges.
- **Cómo se detectó:** leyendo el código instalado antes de usar su PSI, para saber qué bins usa,
  y midiendo cuántos valores distintos tienen las features de hora.
- **Corrección:** el PSI que decide es el propio, con bordes solo de referencia
  (`monitoring.drift.FeatureProfile`). A Evidently se le declaran los tipos de columna, y en las
  ocho discretas los dos instrumentos tienen que coincidir.
- **Defensa:** nivel 2 para las discretas: `tests/test_report.py` afirma la igualdad, y el script
  se detiene si no se cumple sobre los datos reales. Nivel 3 para las monetarias: está escrito
  en el ADR 0012 y en `docs/analysis/monitoring.md`.
- **Aprendizaje:** el docstring de una dependencia es una afirmación, no una medición. Antes de
  publicar un número que sale de una librería, se lee el camino de código que lo produce.
- **Referencias:** ADR 0012, `docs/analysis/monitoring.md`, sección 5.

### ERR-020 · La política "la minor en uso" dejó un piso que admitía versiones rotas · 2026-10-21

- **Síntoma:** la verificación en los pisos con `evidently>=0.7` resolvió evidently 0.7.1, y
  fallaron 3 tests de `tests/test_report.py`: dos con `KeyError: 'config'` y uno porque el HTML
  no empezaba con `<!doctype html>`.
- **Mecanismo:** para una serie `0.x`, la política del ADR 0003 pone el piso en la minor en uso,
  y eso supone una API estable dentro de la minor. Evidently la cambió entre parches: en la 0.7.15,
  cada métrica del `dict()` de un `Snapshot` trae solo `id`, `metric_id` y `value` (medido), y la
  clave `config` está en la 0.7.16; en la 0.7.1, además, `save_html` escribe un fragmento con
  iframe y no un documento. La 0.7.0 ni siquiera resuelve: declara `numpy<2.1`, y shap 0.51
  exige `numpy>=2`.
- **Cómo se detectó:** la verificación del ADR 0003, que instala el conjunto de los pisos y corre
  la suite. La suite usa la API del `dict()` y escribe el HTML, así que el piso roto no pasaba.
- **Corrección:** el piso sube a 0.7.16, medido: resolviendo los pisos con cada versión
  candidata, fallan 0.7.1, 0.7.12, 0.7.13, 0.7.14 y 0.7.15, y pasan 0.7.16, 0.7.17, 0.7.18 y
  0.7.21. De 0.7.2 a 0.7.11 no se probaron una por una: que fallen es una inferencia, y el piso
  no depende de ella. Con
  `>=0.7.16`, la suite completa pasa en los pisos (244 tests). El lock no cambió.
- **Defensa:** nivel 2: los tests que usan la API corren en la verificación de los pisos. Que la
  verificación se corra es nivel 3: un procedimiento de `docs/DEPENDENCIES.md`.
- **Aprendizaje:** en una serie `0.x`, la minor en uso es el punto de partida de una medición, no
  un piso.
- **Referencias:** ADR 0003, `docs/DEPENDENCIES.md`.

### ERR-021 · Un test del PSI no podía fallar porque su caso era simétrico · 2026-10-21

- **Síntoma:** el mutante que conserva los bins vacíos en los dos lados
  (`kept = (r >= 0)`) sobrevivió a `tests/test_drift.py`: 18 tests en verde.
- **Mecanismo:** el caso del test, `[5, 0, 5]` contra `[5, 0, 5]`, rellena el bin vacío con el
  mismo piso en los dos lados (1e-4, porque la menor proporción no nula es 0,5 en ambos), así que
  conservarlo suma `(1e-4 − 1e-4) · ln(1) = 0`. La rama bajo prueba solo se ve cuando los pisos
  de los dos lados difieren.
- **Cómo se detectó:** una corrida de cuatro mutantes a mano: tres murieron y este sobrevivió.
- **Corrección:** un segundo caso, `[99.999, 1, 0]` contra `[50, 50, 0]`, con pisos 1e-11 y 1e-4:
  conservado, el bin vacío sumaría ~0,0016. El mutante ahora falla.
- **Defensa:** nivel 2, el test. La corrida de mutantes es nivel 3: un procedimiento.
- **Aprendizaje:** es `docs/METHODOLOGY.md`, sección 7.6, otra vez. El caso elegido para mostrar
  que "no pasa nada" era justo un caso donde no podía pasar nada.
- **Referencias:** `tests/test_drift.py`.

### ERR-022 · El último step de producción venía de la documentación, no del archivo · 2026-10-21

- **Síntoma:** el ADR 0006 escribe el soporte de producción como {401..744}, y el prompt de la
  fase 4 hablaba de 344 steps. El pie del parquet de producción dice 401–743: 343 steps.
- **Mecanismo:** el 744 sale de la documentación pública del dataset ("Total steps 744"). El
  ADR 0006 ya avisaba que no estaba medido, y el número pasó igual al prompt como un hecho. Con
  744 las ventanas habrían sido 14 completas y 8 steps sobrantes, no 7: la decisión sobre la
  ventana parcial dependía de esa cifra.
- **Cómo se detectó:** leyendo el mínimo y el máximo de `step` en las estadísticas del pie del
  parquet antes de cortar las ventanas, sin leer ninguna fila.
- **Corrección:** las ventanas se construyen con el step máximo observado, no con un literal. El
  ADR 0006 lleva una nota de estado.
- **Defensa:** nivel 1 para las ventanas: salen de los datos. Nivel 3 para los documentos.
- **Aprendizaje:** la lección de `docs/METHODOLOGY.md`, sección 1, otra vez: un número del
  contexto de un prompt se mide dentro del turno.
- **Referencias:** ADR 0006, ADR 0012.

### ERR-023 · Una política de Windows bloquea un solo lanzador del entorno, y la tarea de notebooks no corre · 2026-10-21

- **Síntoma:** `uv run jupyter execute --inplace notebooks/*.ipynb`, el comando de
  `task notebooks`, falla con `[WinError 4551] Una directiva de Control de aplicaciones bloqueó
  este archivo`. Ejecutado directo, `.venv/Scripts/jupyter-execute.exe` da "Permission denied".
- **Mecanismo:** la política de Control de aplicaciones de Windows de la máquina de desarrollo
  bloquea ese ejecutable, y no otros del mismo entorno: `jupyter.exe` corre. Los dos son
  lanzadores de 47.104 bytes generados por uv; el bloqueado se creó el 2026-10-18 a las 14:42,
  al agregar nbclient, y el que corre, a las 00:02. **Por qué la política distingue uno de otro
  no está determinado.** La tarea `notebooks` (`task`) tampoco está instalada en la máquina.
- **Cómo se detectó:** al ejecutar el notebook 04, antes de dar por buena ninguna salida.
- **Corrección:** ninguna en el proyecto. Se corre el mismo código de nbclient sin pasar por el
  lanzador, con el mismo modo UTF-8:
  `PYTHONUTF8=1 uv run python -c "from nbclient.cli import main; main()" --inplace notebooks/*.ipynb`.
  `Taskfile.yml` no se tocó: para un tercero sin esa política, `jupyter execute` funciona.
- **Defensa:** nivel 3: está escrito aquí.
- **Aprendizaje:** un comando de verificación que depende de un ejecutable del entorno puede
  fallar por la máquina y no por el proyecto; el código que lo respalda se puede llamar sin el
  lanzador.
- **Referencias:** `Taskfile.yml`, ERR-010.

### ERR-024 · Un conteo de dos lados se leyó como de un lado · 2026-10-21

- **Síntoma:** `docs/analysis/interpretability.md` afirma, en las secciones 3 y 6, que "62 de los
  92" fraudes que la regla no cubre "tienen un monto mayor" que el último punto de la grilla del ICE
  de `amount`, 1.621.796,86. El prompt del notebook 03 repitió la cifra como hecho: "62 de los 92
  fraudes fuera de la regla están por encima". Medido: 58 están por encima y 4 por debajo.
- **Mecanismo:** `global_explain.outside_grid` devuelve `valor < primer punto` **o** `valor >
  último punto`, y el script lo imprimía como "rows whose own amount lies outside the grid". El
  documento lo escribió como "mayor". En `amount` la grilla empieza en el cuantil 0,01, 454,22, y
  los 4 fraudes con `amount` 0 —el caso degenerado que el ADR 0006 sacó de la firma— caen por
  debajo. En `oldbalanceOrg` la grilla empieza en 0, nada puede caer por debajo, y la misma lectura
  era correcta (27 de 92): la columna cambió el significado del conteo, y el texto no.
- **Cómo se detectó:** al medir para la figura de rango completo, separando el conteo por lado
  antes de escribir la limitación en el notebook 03.
- **Corrección:** `global_explain.grid_side` dice de qué lado cae cada fila, y su test construye un
  caso con una fila de cada lado, donde "fuera" no es "encima". El script imprime la tabla por lado
  y grupo, y el documento lleva una nota de estado.
- **Defensa:** nivel 2 para la función: su test distingue los dos lados. Nivel 3 para la prosa que
  resume un conteo: está escrito aquí.
- **Aprendizaje:** el nombre de un conteo es parte de la medición. "Fuera" y "encima" son lo mismo
  solo cuando la grilla empieza en el mínimo de la columna. Y otra vez la lección de ERR-022: una
  cifra del contexto de un prompt se mide dentro del turno.
- **Referencias:** `docs/analysis/interpretability.md`, ADR 0006, ADR 0011 (nota de estado),
  ERR-022.

### ERR-025 · El código de salida de una tubería es el del último comando · 2026-10-21

- **Síntoma:** en la verificación del clon limpio, el control que debía fallar —cargar el
  artefacto y compararlo con una probabilidad documentada alterada a propósito— imprimió
  `match False` y, en la línea siguiente, `exit 0 (must be 1)`.
- **Mecanismo:** el comando era `python check.py | tail -1; echo "exit $?"`. En bash, `$?` después
  de una tubería es el código del **último** comando, `tail`, que terminó bien; el de Python, 1, se
  perdió. Sin `set -o pipefail`, cualquier `comando | tail` informa éxito aunque el comando falle,
  y un control que debía fallar se lee como "el instrumento no puede fallar", o al revés, una
  corrida que falló se lee como verde.
- **Cómo se detectó:** por la contradicción entre las dos líneas de la misma salida: `match False`
  no puede salir con código 0 de un script que sale con 1 ante cualquier diferencia. Lo detectó la
  corrida que debe fallar, no la que debe pasar.
- **Corrección:** las dos corridas se repitieron redirigiendo la salida a un archivo, con `$?`
  inmediatamente después de Python: la que debe fallar sale con 1 y la que debe pasar, con 0.
  Donde hace falta la tubería, se lee `${PIPESTATUS[0]}`.
- **Defensa:** nivel 3: está escrito aquí. Las verificaciones del turno que pasaban por `tail`
  —la suite del clon, `uv sync`— leyeron `${PIPESTATUS[0]}`.
- **Aprendizaje:** es `docs/METHODOLOGY.md`, sección 7.6, otra vez, en la capa del intérprete de
  comandos: el instrumento reportaba la señal de otro proceso. Y la corrida que debe fallar no es
  un trámite: fue la única que podía mostrarlo.
- **Referencias:** ERR-009, por el arnés que leyó la ausencia de una señal como un resultado.

### ERR-026 · El canario de la regla se leyó en la cifra equivocada · 2026-10-22

- **Síntoma:** tres textos dijeron que una caída de la **precisión** de la regla avisaría que el
  agente de fraude cambió: el notebook 03 ("vigila la precisión de la regla como canario: si cae,
  el agente cambió"), el notebook 04 ("si cae, algo legítimo empezó a vaciar cuentas o el atacante
  cambió de comportamiento") y el borrador del Model Card de la fase 5.
- **Mecanismo:** la precisión de la regla es `TP / (TP + FP)`. Si el agente deja de vaciar cuentas,
  bajan los verdaderos positivos y los falsos positivos siguen en 0, así que la precisión se queda
  en 1,000: lo que cae es el **recall**. La precisión solo cae con falsos positivos, es decir, si
  alguna legítima empieza a vaciar cuentas. "La regla deja de funcionar" se tradujo como "la regla
  empieza a equivocarse", y son dos cifras distintas que mueven dos poblaciones distintas: el
  recall lo mueve el atacante, la precisión, las legítimas.
- **Cómo se detectó:** al escribir la sección 4 del Model Card, que pide decir qué significaría que
  cada cifra se moviera. La pregunta obligó a escribir el cociente, y el cociente no daba.
- **Corrección:** el Model Card y el markdown de los dos notebooks, sin reejecutarlos, con una nota
  de estado en cada celda corregida.
- **Defensa:** nivel 3: está escrito aquí, y la regla de interpretación (`docs/METHODOLOGY.md`,
  sección 6.7) obliga a la pregunta que lo detectó.
- **Aprendizaje:** antes de usar una cifra como alarma, se escribe qué término de su cociente la
  mueve y qué población está detrás de ese término.
- **Referencias:** `docs/MODEL_CARD.md`, secciones 4 y 9; notebooks 03 y 04.

### ERR-027 · Smart App Control bloquea los lanzadores de pre-commit y una extensión del intérprete · 2026-12-08

- **Síntoma:** dos, en la máquina de desarrollo y antes de cualquier cambio del turno 6A.
  `uv run pre-commit run --all-files` sale con 1: `trailing-whitespace`, `end-of-file-fixer` y
  `check-added-large-files` fallan con `[WinError 4551] Una directiva de Control de aplicaciones
  bloqueó este archivo`, y `check-yaml` pasa. Y `uv run pytest` da 4 fallos en
  `tests/test_registry.py` —los que registran un modelo en MLflow— con
  `ImportError: DLL load failed while importing _lzma: Una directiva de Control de aplicaciones
  bloqueó este archivo`.
- **Mecanismo:** Smart App Control está activo (`Get-MpComputerStatus` da `SmartAppControlState`
  `On`). Es una política de integridad de código que deja cargar un ejecutable o una DLL solo si
  está firmado por un certificado de confianza o si su reputación lo da por bueno; cada bloqueo
  queda en el log `Microsoft-Windows-CodeIntegrity/Operational` (eventos 3033 y 3077, política
  `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`: "did not meet the Enterprise signing level
  requirements"). En pre-commit, un hook con `repo:` remoto y `language: python` se instala en un
  entorno propio (`~/.cache/pre-commit/repo…/py_env-python3`), y pip genera allí **un lanzador
  `.exe` por hook**: un archivo creado en la máquina, sin firma y distinto en cada caso. El log
  nombra a `trailing-whitespace-fixer.exe` y `end-of-file-fixer.exe` como bloqueados. El bloqueo
  es por archivo: en esa misma carpeta, ejecutados directo, `check-yaml.exe` y `python.exe` salen
  con 0, y los otros tres con 126, "Permission denied". **Por qué la política deja pasar a
  `check-yaml.exe` no está determinado**, igual que en ERR-023. En la suite, la DLL bloqueada es
  `_lzma.pyd`, del CPython 3.11.17 que gestiona uv (el log registra a su `python.exe` intentando
  cargarla); `mlflow.pyfunc` importa `lzma` al registrar un modelo, y por eso fallan solo esos 4
  tests. El log conserva unos 1.000 eventos, y el más antiguo es del mismo día, así que **desde
  cuándo se bloquea no se puede saber por el log**; el README registra la suite en verde el
  2026-10-21.
- **Cómo se detectó:** la medición inicial del turno 6A (la suite) y el prompt del Arquitecto
  (pre-commit).
- **Corrección:** para pre-commit, los cuatro hooks pasaron a `repo: local` con
  `language: system`, y `entry: uv run python -m pre_commit_hooks.<módulo>`: corre el mismo código
  con el intérprete del proyecto, que la política deja correr, sin ningún lanzador. Conservan
  nombres, tipos, etapas, `--maxkb=1024` y la excepción del HTML de Evidently. pre-commit-hooks
  entró al grupo `dev` con piso 6.0, la versión de la rev, y queda fijado por el lock. Medido: cada
  módulo, con `python -m`, falla sobre un caso malo y pasa sobre uno bueno, y a través de
  pre-commit los tres hooks de texto fallan sobre archivos con el defecto. Para `_lzma.pyd`,
  **ninguna**: es un archivo del intérprete y una política de la máquina; los 4 tests siguen
  fallando en esta máquina y se verifican en el CI, que corre en Linux.
- **Defensa:** nivel 1 para pre-commit: los hooks ya no dependen de ningún ejecutable generado en
  la máquina. Nivel 3 para `_lzma.pyd`: está escrito aquí.
- **Aprendizaje:** un hook o un test que falla con `WinError 4551` o con "Una directiva de
  Control de aplicaciones" falla por la máquina, no por el proyecto, y el log de CodeIntegrity
  dice qué archivo bloqueó. El código que hay detrás de un lanzador casi siempre se puede llamar
  con `python -m`. Y una suite que falla antes de tocar nada se mide y se reporta antes de
  empezar: de otro modo, esos fallos se le atribuyen al cambio.
- **Referencias:** ERR-023, `.pre-commit-config.yaml`, `docs/DEPENDENCIES.md`, ADR 0015.
- **Nota de estado (2026-12-08, turno 6B):** el bloqueo de `_lzma.pyd`, con la evidencia del log.
  La medición inicial del turno 6B (`uv run pytest`, 4 fallos y 256 tests en verde) dejó en
  `Microsoft-Windows-CodeIntegrity/Operational`, a las 19:03:21, un par de eventos 3033 y 3077:
  *"Code Integrity determined that a process (…\uv\python\cpython-3.11.17-windows-x86_64-none\python.exe)
  attempted to load …\cpython-3.11.17-windows-x86_64-none\DLLs\_lzma.pyd that did not meet the
  Enterprise signing level requirements"*, política `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`. El
  mecanismo es el de arriba: el intérprete que gestiona uv trae `_lzma.pyd` sin una firma que la
  política acepte, y `mlflow.pyfunc` importa `lzma` al registrar un modelo. **Efecto:** fallan en
  local exactamente los 4 tests de `tests/test_registry.py` que registran un modelo; ninguno más.
  **Linux no está afectado:** Smart App Control y la integridad de código son mecanismos de
  Windows, y el CI corre en `ubuntu-latest`. Que esos 4 tests pasen allí no se verificó desde esta
  máquina (no tiene `gh`): lo muestra la corrida del CI del PR de la fase 6.
- **Nota de estado (2026-12-08, turno 6C):** el bloqueo no se reprodujo. La medición inicial del
  turno 6C (`uv run pytest`, a las 20:47) dio **348 tests en verde y ningún fallo**, y
  `tests/test_registry.py` solo dio 10 en verde; `import lzma` carga con el mismo intérprete
  (CPython 3.11.17, la carpeta `cpython-3.11-windows-x86_64-none` es una unión a
  `cpython-3.11.17-windows-x86_64-none`). Smart App Control sigue en `On`. El evento más reciente
  de `Microsoft-Windows-CodeIntegrity/Operational` es de las 19:20:35 (log circular, lleno, 1.022
  registros): las corridas de este turno no dejaron ningún evento. **Por qué la política dejó de
  bloquear `_lzma.pyd` no está determinado.** Mientras no se explique, un fallo de esos 4 tests en
  local se sigue leyendo primero contra este log.

### ERR-028 · Un número no finito en la petición terminaba en 500 en vez de 422 · 2026-12-08

- **Síntoma:** `POST /predict` con el cuerpo crudo `{"amount": NaN, …}` respondía 500. El test
  `test_nan_in_the_raw_body_is_422` falló con `ValueError: Out of range float values are not JSON
  compliant`, lanzado desde `json/encoder.py`, y no con una aserción sobre el código.
- **Mecanismo:** la validación sí funcionaba. `TransactionRequest` declara `allow_inf_nan=False`,
  y Pydantic rechazó el valor con `finite_number`. El 500 nacía después, al escribir el 422: el
  manejador por defecto de FastAPI (`request_validation_exception_handler`) devuelve los errores
  con el valor recibido en `input`, y el `JSONResponse` de Starlette serializa con
  `json.dumps(..., allow_nan=False)`. Con `input` igual a `nan`, renderizar el 422 lanza
  `ValueError`, y el cliente recibe un 500. Pasa con `NaN`, `Infinity`, `-Infinity` y con `1e400`,
  que `json.loads` convierte en `inf` al leer el cuerpo. Un test que valida el modelo Pydantic
  directamente, sin HTTP, no lo puede ver: el rechazo es correcto, y lo que falla es la respuesta.
- **Cómo se detectó:** el test de la API con `TestClient`, escrito para el requisito "NaN e
  infinito se rechazan" a nivel HTTP, además del test del contrato.
- **Corrección:** `serving/app.py` registra para `RequestValidationError` el mismo manejador de
  FastAPI (`422`, `{"detail": jsonable_encoder(exc.errors())}`), con los floats no finitos del eco
  escritos como texto (`json_safe`: `"nan"`, `"inf"`, `"-inf"`). El resto del cuerpo del 422 no
  cambia.
- **Defensa:** nivel 2.
  `test_non_finite_numbers_in_the_raw_body_are_422_not_500` manda los cuatro casos por HTTP y
  exige 422, el campo y el tipo de error, y que el middleware haya contado un 422 y ningún 500.
  Su control: sin el manejador, los cuatro casos fallan (medido).
- **Aprendizaje:** un rechazo correcto no garantiza una respuesta correcta; la respuesta de error
  también se serializa, y lo hace con el valor que provocó el error. Un requisito de validación se
  prueba por la interfaz que usa el cliente, no solo contra el esquema
  (`docs/METHODOLOGY.md`, sección 6.4).
- **Referencias:** ADR 0014 (D8), `src/fraud_detection/serving/app.py`,
  `tests/test_serving_app.py`.

### ERR-029 · Docker no está instalado en la máquina de desarrollo · 2026-12-08

- **Síntoma:** el primer paso del turno 6C, `docker version`, falla en las dos terminales:
  `docker: command not found` en Git Bash y "El término 'docker' no se reconoce" en PowerShell.
  No existe `C:\Program Files\Docker`, ningún programa instalado se llama Docker, y `wsl -l -v`
  responde que el Subsistema de Windows para Linux no está instalado.
- **Mecanismo:** el instalador de Docker Desktop 4.98.0 corrió el 2026-11-10 como instalación por
  usuario y abortó en la comprobación de requisitos. `%LOCALAPPDATA%\Docker\install-log.txt`
  dice: *"Required Windows features are not enabled: VirtualMachinePlatform"* y *"A per-user
  installation cannot enable it, because that requires administrator privileges"*. Docker Desktop
  corre sus contenedores Linux en una máquina virtual (WSL 2), y esa característica de Windows es
  la que la permite. Sin ella el instalador no instaló nada. La carpeta
  `%LOCALAPPDATA%\Docker` existe, pero solo guarda los logs del intento.
- **Cómo se detectó:** la medición inicial que pide el prompt del turno 6C, antes de escribir el
  `Dockerfile`.
- **Corrección:** pendiente, porque necesita privilegios de administrador y un reinicio, y el
  Ejecutor no tiene ninguna de las dos cosas. El propio instalador da dos caminos: correr
  `wsl --install` en una PowerShell de administrador, reiniciar y volver a correr el instalador;
  o elegir la instalación para todos los usuarios, que activa la característica. **Efecto:** el
  `Dockerfile`, el `.dockerignore` y las tareas de Docker están escritos, pero no se
  construyeron. Ninguna medición del contenedor existe todavía (ADR 0014, nota del turno 6C), y
  el hito 6 no está cumplido.
- **Defensa:** nivel 3. La protege la medición inicial de cada turno que usa Docker:
  `docker version`, con cliente **y** servidor.
- **Aprendizaje:** un requisito del plan ("Docker Desktop corriendo", `docs/ROADMAP.md`, fase 6) se
  mide con el comando que lo usa, no se da por cumplido porque se intentó la instalación. Una
  carpeta del instalador no prueba que la instalación terminó.
- **Referencias:** `docs/ROADMAP.md` (fase 6), ADR 0014, `Dockerfile`.
- **Nota de estado (2026-12-09, turno 6D): cerrado.** La causa es la registrada arriba: una
  instalación por usuario no puede habilitar VirtualMachinePlatform, porque hacerlo exige
  privilegios de administrador. **Resolución**, hecha por el humano: `wsl --install
  --no-distribution` en una PowerShell de administrador, un reinicio, y después la instalación
  por usuario de Docker Desktop con el backend WSL 2. Medido desde el repositorio:
  `%LOCALAPPDATA%\Docker\install-log.txt` registra Docker Desktop 4.102.0 instalado con
  `InstallerCli.exe --user -i` el 2026-12-09 entre las 03:37 y las 03:43 UTC, *"Checking
  prerequisites"* sin el error de VirtualMachinePlatform, *"Selected backend mode: wsl-2"* e
  *"Installation succeeded"*. `wsl -l -v` muestra la distribución `docker-desktop` corriendo en
  la versión 2 (WSL 3.0.5), `docker version` responde con cliente y servidor 29.10.1, y `docker
  run --rm hello-world` sale con 0. **El mismo síntoma con otro mecanismo**, en la medición
  inicial de este turno: `docker: command not found` en el shell del Ejecutor, con Docker ya
  instalado. El instalador agrega `%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin` al PATH
  del usuario (el componente `PathAction` del log), y un proceso copia las variables de entorno
  cuando arranca. La sesión del Ejecutor, y cada shell que abre, había arrancado antes de la
  instalación: el PATH del usuario tiene la entrada y el de la sesión no (medido). Con la carpeta
  antepuesta al PATH, `docker` responde. Una terminal nueva no lo necesita. **Aprendizaje
  agregado:** un `command not found` justo después de instalar algo se lee primero contra el
  PATH del proceso, no contra la instalación.

### ERR-030 · `HEAD /` respondía 405, y Render sondea con `HEAD /` · 2026-12-09

- **Síntoma:** en los logs de Render, al arrancar el servicio con la imagen `bootstrap`, Render
  manda `HEAD /` y la API responde 405 *Method Not Allowed*. El servicio igual quedó sirviendo
  (smoke 8 de 8), así que el 405 no tumbó el deploy, pero cada arranque registraba un sondeo
  fallido.
- **Mecanismo:** la ruta se declaraba con `@app.get("/")`. FastAPI 0.146 crea un `APIRoute` con
  exactamente los métodos que recibe; medido, `@app.get("/x")` da `['GET']`. Starlette, la base
  de FastAPI, sí agrega `HEAD` a toda ruta con `GET` (`starlette.routing.Route`, medido: `['GET',
  'HEAD']`), y eso hace esperar que FastAPI también lo haga. No lo hace: `APIRoute` asigna sus
  métodos sin agregar `HEAD`. Un `HEAD` llega a la ruta, no encuentra su método y recibe 405.
  `/health` tenía el mismo defecto.
- **Cómo se detectó:** el humano, en los logs del primer deploy en Render. Ningún test pedía
  `HEAD`, y Docker usa `GET` en el `HEALTHCHECK`, así que nada local lo hacía visible.
- **Corrección:** `/` y `/health` se declaran con `@app.api_route(..., methods=["GET", "HEAD"])`.
  uvicorn descarta el cuerpo de una respuesta a `HEAD`.
- **Defensa:** nivel 2. `test_head_on_the_root_answers_200_like_get` y
  `test_head_on_health_answers_the_status_of_get` (`tests/test_serving_app.py`). Su control: los
  dos se escribieron antes de la corrección y fallaron con 405 (medido).
- **Aprendizaje:** la plataforma sondea con lo que ella decide, no con lo que el `HEALTHCHECK`
  de la imagen usa. Cuando un despliegue real muestra una petición que ningún test hace, esa
  petición pasa a ser un test.
- **Referencias:** ADR 0017, `src/fraud_detection/serving/app.py`, `tests/test_serving_app.py`.

### ERR-031 · Los scripts de shell quedaban con CRLF en la copia de trabajo de Windows · 2026-12-09

- **Síntoma:** al agregar `*.sh text eol=lf` a `.gitattributes`, `git ls-files --eol` mostró
  `.github/scripts/container_checks.sh` como `i/lf w/crlf`: LF en el índice y CRLF en disco, 394
  retornos de carro, uno por línea.
- **Mecanismo:** la configuración de sistema de Git en esta máquina tiene `core.autocrlf=true`
  (`C:/Program Files/Git/etc/gitconfig`), que convierte LF en CRLF al hacer checkout de todo
  archivo de texto. El CI no lo sufre: el runner es Linux y su checkout deja LF. En Windows pasa
  inadvertido porque el bash de Git for Windows tolera el CR: el mismo script de prueba, con
  `set -euo pipefail` y CRLF, sale con 0 en Git Bash y con 2 en el bash de Linux de la imagen
  (*"set: pipefail: invalid option name"*), medidos los dos. Así que el script corre en esta
  máquina y falla en cuanto lo lee un bash de Linux desde esta copia: un contenedor con la carpeta
  montada o WSL. Además, agregar el atributo **no reescribe** la copia existente: `git checkout`
  la saltó, porque su stat coincidía con el índice.
- **Cómo se detectó:** la verificación que pedía el prompt del turno 7A sobre el índice, leída
  también sobre la copia de trabajo (`w/`).
- **Corrección:** `*.sh text eol=lf` en `.gitattributes`, que manda sobre `core.autocrlf` para
  esos archivos, y la copia de trabajo de `container_checks.sh` borrada y restaurada desde el
  índice: queda `i/lf w/lf attr/text eol=lf`, con 0 retornos de carro.
- **Defensa:** nivel 1 para todo checkout nuevo: el atributo decide el final de línea y no la
  configuración de cada máquina. Una copia vieja se arregla restaurándola desde el índice.
- **Aprendizaje:** un cambio de `.gitattributes` se verifica en la copia de trabajo, no solo en
  el índice; y un script que corre bien en Git Bash no prueba que corra en Linux.
- **Referencias:** `.gitattributes`, `.github/scripts/container_checks.sh`.

### ERR-032 · Un error aislado no aparecía en el panel de errores de Grafana · 2026-12-09

- **Síntoma:** en el turno 8A, con el stack de compose arriba, el smoke test y 48 predicciones,
  el panel "Errores por código de estado", que graficaba
  `sum by (status, path) (rate(http_requests_total{status=~"[45].."}[$__rate_interval]))`,
  mostraba la serie `422 /predict` plana en 0, aunque Prometheus tenía
  `http_requests_total{status="422"}` en 2. Lo mismo pasó con `POST /predict` en *Peticiones por
  segundo* y en la latencia después de la primera ráfaga. Medido:
  `max_over_time(sum by (status) (rate(http_requests_total{status=~"[45].."}[1m]))[10m:15s])` dio
  0 para el 422 (2 respuestas) y para un 404 de control (1 respuesta).
- **Mecanismo:** `http_requests_total` tiene etiquetas (`method`, `path`, `status`), y
  prometheus-client crea la serie de cada combinación la primera vez que la incrementa: antes del
  primer 422, esa serie no está en `/metrics`. El primer scrape que la ve ya la encuentra en 1 o
  en 2. `rate()` e `increase()` usan las diferencias entre las muestras de la ventana y no suponen
  que una serie nueva empezó en 0, así que el valor con el que nace no entra nunca en la tasa. Si
  ese código no se repite, su tasa es 0 para siempre. Los contadores sin etiquetas
  (`prediction_requests_total`, `prediction_drift_total`, `fraud_alerts_total`) no tienen el
  problema: existen en 0 desde que arranca la app, y por eso los paneles del modelo sí vieron la
  primera ráfaga. La exposición OpenMetrics trae el momento de creación de cada serie
  (`http_requests_created`), pero Prometheus 3.16.0, con su configuración por defecto, lo ingiere
  como una serie más y no como el 0 inicial del contador: medido, hay siete familias `*_created`
  en su base.
- **Cómo se detectó:** la verificación del turno mandó cada consulta del dashboard a
  `/api/ds/query` de Grafana. El chequeo automático salió en verde, porque la consulta devolvía
  una serie, aunque sus valores eran 0. El defecto se vio al mirar el dashboard renderizado con
  Edge headless.
- **Corrección:** el panel de errores grafica el conteo acumulado por código y ruta, en
  escalones, y no una tasa: un error aislado aparece en el scrape siguiente. Medido con el mismo
  control, el 404 aparece en 1 y el 422 en 2. *Peticiones por segundo* y la latencia siguen con
  `rate()`, que es lo que miden, y declaran el límite en su descripción y en
  `monitoring/README.md`: solo pierden lo que llega en el primer scrape de una serie nueva. La API
  no se tocó, por regla del turno.
- **Defensa:** nivel 3: está escrito aquí, en las descripciones de los paneles y en
  `monitoring/README.md`. Dos caminos lo subirían de nivel y quedan para el Arquitecto: que la API
  inicialice en 0 las combinaciones conocidas de `http_requests_total`, o la opción
  `created-timestamp-zero-ingestion` de Prometheus, que figura en el `--help` de 3.16.0. Si esa
  opción se aplica al formato OpenMetrics de texto que negocia esta API no se verificó.
- **Aprendizaje:** una tasa no muestra el evento con el que nace una serie con etiquetas; para
  eventos raros, como los errores, se grafica el conteo. Y una consulta que "devuelve datos" no
  prueba que el panel muestre lo que tiene que mostrar, porque 0 también es un dato: el panel se
  mira con un caso cuyo valor esperado se conoce (`docs/METHODOLOGY.md`, sección 6.4).
- **Referencias:** ADR 0018, `monitoring/grafana/dashboards/fraud-api.json`,
  `src/fraud_detection/serving/metrics.py`.

### ERR-033 · Un `request_id` válido daba 422 con el contrato estricto · 2026-12-09

- **Síntoma:** en el turno 8B, `FeedbackRequest` se escribió primero estricto entero
  (`strict=True`, como `TransactionRequest`). Probado a través de FastAPI con una app mínima,
  antes de escribir el endpoint, un cuerpo válido (`{"request_id": "<uuid4 en texto>",
  "is_fraud": true}`) recibía **422**, con el tipo de error `is_instance_of`. Los seis cuerpos
  probados dieron 422, el válido incluido.
- **Mecanismo:** FastAPI no valida el cuerpo en modo JSON. Lo parsea con `request.json()` y valida
  el `dict` que resulta con `TypeAdapter.validate_python` (`fastapi/_compat/v2.py`, FastAPI
  0.146.0). En modo estricto, pydantic acepta en modo Python solo una instancia de `uuid.UUID`
  para un campo `UUID`, y el texto solo en modo JSON. Medido con pydantic 2.14.1: el mismo texto
  pasa por `model_validate_json` y falla por `model_validate` con `is_instance_of`. JSON no tiene
  un tipo UUID, así que por esa ruta ningún cliente podía mandar un `request_id` válido.
  `TransactionRequest` no tiene el problema porque sus tipos (entero, número y texto) son los
  mismos en JSON y en Python.
- **Cómo se detectó:** probando el contrato por donde entra el cliente, con `TestClient`. Un test
  con `model_validate_json` habría pasado y habría escondido el defecto.
- **Corrección:** `request_id` es el único campo no estricto (`Field(strict=False)`). Un UUID en
  texto se parsea, y un entero o un texto mal formado siguen dando 422 (`uuid_type`,
  `uuid_parsing`). `is_fraud` sigue estricto: `1` y `"true"` dan 422 (`bool_type`). Medido en la
  misma app mínima.
- **Defensa:** nivel 2. `test_a_label_lands_in_its_outcome` manda el `request_id` en texto, como
  lo manda un cliente: si el campo vuelve a ser estricto, da 422 y el test falla. Los 422 del
  contrato están en `test_an_invalid_feedback_body_is_422_and_counts_nothing`.
- **Aprendizaje:** en el cuerpo de una petición de FastAPI, `strict=True` se evalúa en modo
  Python, no en modo JSON. Un campo cuyo tipo en JSON viaja como texto, como `UUID`, no puede ser
  estricto ahí. Un contrato se prueba por la misma ruta por la que entra el cliente.
- **Referencias:** `src/fraud_detection/serving/contract.py` (`FeedbackRequest`), ADR 0014 (nota
  del turno 8B), `tests/test_serving_app.py`.

### ERR-034 · Los paneles de recall y precisión no daban las cuentas del simulador · 2026-12-09

- **Síntoma:** en el turno 8B, después de la corrida A del simulador (3.000 filas, 26 fraudes, 26
  etiquetas `tp`), el conteo al lado del recall en línea, que era
  `sum(increase(prediction_feedback_total{outcome=~"tp|fn"}[$__range]))`, dio **29,17** por
  `/api/ds/query` de Grafana, con el rango de 04:07:30 a 04:09:30 UTC. Prometheus tenía los
  contadores en 26 y 0, y el resumen del simulador y `/monitor`, 26. Después de la corrida B
  (control positivo), sobre su rango (04:14:00 a 04:15:40), el cociente
  `increase(tp) / increase(tp + fn)` dio un recall de **0,351** y una precisión de **0,754**; las
  cuentas de la corrida son 9 de 26 (0,346) y 9 de 12 (0,750).
- **Mecanismo:** `increase()` no resta el primer valor del rango al último: extrapola la tasa media
  de las muestras hasta los bordes del rango. Las muestras iban de 04:07:32,18 (0) a 04:09:17,18
  (26), 105 s; el rango terminaba 12,82 s después de la última, menos que 1,1 veces el intervalo
  medio (15 s), así que la extrapolación llega hasta el borde: 26 × (105 + 12,82) / 105 = 29,1745,
  el valor exacto que devolvió. Hacia el principio no extrapola, porque la serie empieza en 0
  (nació en 0, ERR-032). La extrapolación supone que el contador siguió creciendo, y el tráfico
  se había detenido 40 s antes del final del rango. **En el cociente el factor no siempre se
  cancela.** En la corrida A sí, porque `tp` y `fn` empezaban el rango en 0 y se extrapolaron por
  el mismo factor. En el rango de B, `tp` empezaba en 26 (los de A) y `fn` en 0: Prometheus no
  extrapola hacia el principio una serie que empieza en 0, porque la tasa media la llevaría
  debajo de 0, y sí extrapola la que empieza en 26. Los dos términos quedan multiplicados por
  factores distintos, y el cociente se sesga.
- **Cómo se detectó:** comparando el valor de cada consulta del panel con el número que la corrida
  conocía, no solo verificando que la consulta devolviera datos. El conteo se vio en la corrida A.
  El sesgo del cociente se vio recién en la B: en la A el cociente coincidía, y la primera
  corrección, que solo cambió el conteo, afirmaba aquí que el cociente era exacto.
- **Corrección:** el conteo y los dos términos del cociente son
  `sum(max_over_time(x[$__range]) - min_over_time(x[$__range]))`: el contador al final del rango
  menos el del principio, sin extrapolar. Medido: en el rango de A, recall 1, precisión 1 y 26 y
  26 etiquetados; en el de B, recall 0,34615, precisión 0,75 y 26 y 12. Son las cuentas del
  simulador. El límite: la cuenta es exacta mientras la API no se reinicie dentro del rango, y
  pierde lo que llegue entre el principio del rango y el primer scrape que cae dentro de él (a lo
  sumo 15 s de tráfico). Los dos límites están en la descripción de los paneles.
- **Defensa:** nivel 3: está escrito aquí y en las descripciones. `tests/test_dashboard.py`
  verifica que las métricas existan, no lo que vale una consulta; eso necesita un Prometheus con
  datos conocidos.
- **Aprendizaje:** `increase()` sobre un rango es una estimación de la tasa por la duración, no un
  conteo, y la extrapolación depende de cada serie. Para mostrar cuántos eventos hubo en un rango,
  y para un cociente de conteos, se resta el contador. Un cociente que coincide en un caso no
  prueba que coincida en otro: se verifica con un caso en el que las series empiecen en valores
  distintos.
- **Referencias:** `monitoring/grafana/dashboards/fraud-api.json` (paneles *Recall en línea* y
  *Precisión en línea*), ERR-032.

### ERR-035 · `uv run` fallaba después de mover el README · 2026-12-12

- **Síntoma:** en el turno de cierre, después de `git mv README.md docs/README_CURSO_III.md` y de
  subir la versión de `pyproject.toml` a `2.0.0`, cualquier `uv run` terminaba con
  `OSError: Readme file does not exist: README.md`, antes de correr el comando.
- **Mecanismo:** el paquete se instala en modo editable, y `pyproject.toml` declara
  `readme = "README.md"`. Al cambiar la versión, uv reconstruye el editable, y hatchling, el backend
  de build, valida que el archivo del campo `readme` exista. Ya no existía: el README se movió
  antes de escribir el nuevo. Con la versión sin cambiar, uv no reconstruía y el error no
  aparecía. El `Dockerfile` copia `README.md` por la misma razón.
- **Cómo se detectó:** el primer `uv run` después de los dos cambios.
- **Corrección:** ninguna en el código. El orden: el README nuevo se escribe antes del primer
  `uv run` o `uv sync`; mientras tanto se usa el intérprete del entorno directamente. Con el README
  nuevo, `uv sync` reinstaló `fraud-detection-mlops==2.0.0`, y `/info` reporta `2.0.0`.
- **Defensa:** nivel 1: hatchling lo impide, y el CI construye el paquete en cada PR. El error no
  puede llegar a `main`; solo interrumpe un trabajo local a medio hacer.
- **Aprendizaje:** el README es una entrada del build, no solo documentación. Moverlo y
  reemplazarlo es una operación en dos pasos que deja el paquete sin construir entre uno y otro.
- **Referencias:** `pyproject.toml` (`readme`), `Dockerfile`.

### ERR-036 · El test del diccionario del README fallaba en los pisos sin que nada difiriera · 2026-12-12

- **Síntoma:** en la verificación en los pisos de la fase 9, 4 de los 13 tests de
  `tests/test_readme_dictionary.py` fallaban con `README '≥ 0, finito', contract '≥ 0.0, finito'`
  para `amount`, `oldbalanceOrg` y `oldbalanceDest`. Con el lock pasaban los 13.
- **Mecanismo:** el test lee la restricción del esquema JSON que pydantic genera para el contrato.
  Para el mismo `Field(ge=0)` en un campo `float`, pydantic 2.9.0, el piso, escribe
  `"minimum": 0.0`, y pydantic 2.14.1, el del lock, escribe `"minimum": 0`. El test formateaba ese
  número tal cual, así que comparaba su grafía, no su valor: la tabla y el contrato coincidían, y
  el test decía que no.
- **Cómo se detectó:** corriendo la suite en los pisos (tarea 4 del turno), que es justamente lo
  que la verificación en los pisos existe para encontrar.
- **Corrección:** el test escribe un mínimo entero como entero (`0.0` y `0` dan `≥ 0`), y deja un
  mínimo fraccionario como está. El modelo sintético del test ganó un campo con `ge=0.5`, como
  control de que la normalización no borra un mínimo real. En los pisos: 451 pasan y 1 falla, la
  de ERR-037.
- **Defensa:** nivel 2: el test sintético fija las dos grafías. La clase general, comparar la
  salida textual de una dependencia, la encuentra solo la verificación en los pisos (nivel 3: es
  un procedimiento manual de `docs/DEPENDENCIES.md`).
- **Aprendizaje:** un instrumento que lee el texto que produce una dependencia hereda las
  variaciones de ese texto entre versiones. Se compara el valor, no la grafía, y se prueba en el
  piso antes de confiar en él.
- **Referencias:** `tests/test_readme_dictionary.py` (`_restriction`), `docs/DEPENDENCIES.md`,
  sección *Última verificación en los pisos*.

### ERR-037 · En el piso de lightgbm, la app carga matplotlib · 2026-12-12

- **Síntoma:** en la verificación en los pisos de la fase 9,
  `tests/test_serving_artifact.py::test_the_app_imports_and_loads_without_the_ml_group` falla con
  `assert ['matplotlib'] == []`: después de construir la app y cargar el modelo, `matplotlib` está
  en `sys.modules`. Con el lock pasa.
- **Mecanismo:** lightgbm 4.1.0, el piso, ejecuta `import matplotlib` al importarse, dentro de un
  `try` que fija `MATPLOTLIB_INSTALLED` (`lightgbm/compat.py`, línea 41). La traza de la primera
  importación lo muestra: `serving/artifact.py:91`, la deserialización del `.pkl`, importa
  lightgbm, y `lightgbm/__init__.py` → `basic.py` → `compat.py` importa matplotlib. En el entorno de
  los pisos matplotlib está instalado, porque lo trae el grupo `ml`, así que la importación
  funciona. lightgbm 4.7.0, el del lock, solo lo importa dentro de las funciones de
  `plotting.py`, y en el mismo sondeo matplotlib no se carga. **No afecta a la imagen:** instala
  solo la base y el grupo `api`, sin matplotlib, así que la importación de `compat.py` falla y
  lightgbm sigue; el CD verifica en cada corrida que `import matplotlib` falla dentro de ella.
- **Cómo se detectó:** corriendo la suite en los pisos por primera vez desde que existe
  `serving/`. La verificación del 2026-12-08 fue parcial y no corrió la suite.
- **Corrección:** ninguna en este turno: **queda abierto**. El prompt de la fase 9 pide documentar las fallas en los
  pisos sin corregirlas, y hay dos caminos: subir el piso de lightgbm hasta una versión que no
  importe matplotlib al cargarse, o que el test excluya lo que lightgbm importa cuando matplotlib
  está instalado. Es una decisión del Arquitecto.
- **Defensa:** ninguna todavía. Mientras tanto, la verificación en los pisos de
  `docs/DEPENDENCIES.md` tiene esta falla conocida.
- **Aprendizaje:** un piso declarado sin la suite corrida en él es una afirmación, no una
  medición: la falla existía desde la fase 6 y nadie la había visto.
- **Referencias:** `tests/test_serving_artifact.py`, `docs/DEPENDENCIES.md`, ADR 0015.

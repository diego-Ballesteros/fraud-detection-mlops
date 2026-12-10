# ADR 0015 — Dependencias por grupos

- **Estado:** aceptado
- **Fecha:** 2026-12-08
- **Origen:** decisión del Arquitecto aprobada por el humano; el Ejecutor la transcribe. Es la
  decisión D5 de la sección 5.1 de `docs/ROADMAP.md`, aprobada el 2026-12-08. Las mediciones son
  del turno 6A.

---

## Contexto

Hasta el Curso III todas las dependencias de ejecución estaban en `[project].dependencies`. La
imagen de la API no necesita entrenar, explicar ni monitorear por lotes, y el Arquitecto midió
fuera del repositorio que el artefacto carga sin mlflow, shap, optuna ni evidently, pero no sin
pyarrow, porque `data/schema.py` crea un `pd.StringDtype("pyarrow")` al importarse
(`docs/ROADMAP.md`, sección 3).

## Decisión

Dependencias por grupos (PEP 735), con un único `uv.lock`:

| Dónde | Qué contiene | Para qué |
|---|---|---|
| `[project].dependencies` (base) | pandas, pyarrow, pydantic, pydantic-settings, scikit-learn, lightgbm | Lo que necesitan el paquete importable y la carga del artefacto |
| Grupo `ml` | evidently, matplotlib, mlflow, optuna, shap | Entrenamiento, búsqueda, interpretabilidad y monitoreo del Curso III |
| Grupo `api` | fastapi, prometheus-client, uvicorn | La API y sus métricas |
| Grupo `dev` | Las herramientas de calidad, más httpx y pre-commit-hooks | Desarrollo y tests |

`[tool.uv] default-groups = ["dev", "ml", "api"]`: `uv sync` y `uv run` sin flags instalan
todo, como antes de separar. La imagen instala solo la base y el grupo `api`, con
`uv sync --locked --no-default-groups --group api`. Las cotas de cada dependencia están en
`docs/DEPENDENCIES.md`.

## Alternativas descartadas

- **Un `requirements.txt` para la imagen:** dos fuentes de versiones, y `CLAUDE.md` lo prohíbe.
- **Extras opcionales:** obligarían a pasar `--all-extras` en el CI, los hooks, el Taskfile y el
  README, y un `uv run` sin flags rompería los scripts del Curso III.

## Mediciones (turno 6A, 2026-12-08, uv 0.13.1)

El Arquitecto había medido el comportamiento de `default-groups` con uv 0.11; la máquina de
desarrollo tiene uv 0.13.1, y estas mediciones son con esa versión.

### El lock no cambió ninguna versión

`uv lock` resolvió 200 paquetes. Comparado paquete por paquete contra el lock anterior (197
entradas, 194 nombres): **0 versiones cambiadas y 0 paquetes eliminados**. El comparador tiene su
control: contra una copia del lock con fastapi alterado a 0.146.1, sale con 1 y lo nombra.

| Paquete nuevo en el lock | Versión | Cómo entra |
|---|---|---|
| `prometheus-client` | 0.26.0 | Directo, grupo `api` |
| `pre-commit-hooks` | 6.0.0 | Directo, grupo `dev` (ERR-027) |
| `ruamel-yaml` | 0.19.1 | Transitivo, lo declara pre-commit-hooks |

Los tres son ruedas `py3-none-any`, sin código compilado. Otros tres pasaron a ser directos y
**ya estaban en el lock** como transitivos, con la misma versión: fastapi 0.146.0 y uvicorn
0.54.0 (los traen mlflow-skinny y, uvicorn, también evidently) y httpx 0.28.1 (lo trae
litestar, vía evidently). En el lock, la sección del proyecto cambió solo en las listas de
requisitos y en `default-groups`.

### Aislamiento: la base y el grupo `api`, solos

Con un entorno aparte, sin tocar el `.venv` del proyecto:

```bash
UV_PROJECT_ENVIRONMENT=<carpeta temporal>/venv-api uv sync --locked --no-default-groups --group api
```

| Medición | Resultado |
|---|---|
| Distribuciones instaladas | 32, el paquete incluido; ninguna del grupo `dev` |
| mlflow, shap, optuna, evidently, matplotlib | Ninguno instalado (`importlib.util.find_spec` es `None` para los cinco) |
| El artefacto, cargado con `pickle` | Carga, con el sha256 del ADR 0010, y predice 1,000000 y 0,000055 para los dos casos de `docs/ROADMAP.md`, sección 3 |
| Tamaño del entorno, **en Windows** | 364 MB, de los cuales scipy son 101 MB y pyarrow 84 MB. No es el tamaño de la imagen: la imagen es Linux y se mide en el turno 6C |

**Control que debe fallar:** el mismo script, con el intérprete del `.venv` del proyecto, sale
con 1 y encuentra los cinco paquetes instalados.

`uv sync --locked` y `uv run` sin flags, en el `.venv` del proyecto, instalan los tres grupos:
191 distribuciones, con mlflow, shap, optuna, evidently, fastapi, prometheus-client, httpx,
pre-commit-hooks y pytest.

### Los comandos del CI, el Taskfile, pre-commit y el README

No cambian. Se corrieron tal cual: `uv sync --locked`, `uv run ruff check .`,
`uv run ruff format --check .`, `uv run mypy src/`, `uv run pytest` y
`uv run pre-commit run --all-files`. La salida está en el reporte del turno. Los fallos de la
suite en la máquina de desarrollo son previos a este turno y no vienen de los grupos (ERR-027).

### La resolución en los pisos eligió otro mlflow

Con el `pyproject.toml` anterior, la resolución en los pisos (`--resolution lowest-direct`) elige
mlflow 3.9.0, el piso declarado. Con los grupos elige **3.10.0**, también sin los requisitos
nuevos de este turno: lo mueve la reorganización sola. Fijando `mlflow==3.9.0` como
restricción, el conjunto nuevo resuelve, así que 3.9.0 sigue siendo alcanzable y la diferencia
es el orden de la resolución, no una incompatibilidad. El piso declarado no cambia. Cómo
ejercerlo en la próxima verificación en los pisos —fijar mlflow en 3.9.0 al resolver, o subir el
piso a 3.10— **queda pendiente de decisión** (`docs/DEPENDENCIES.md`).

---

**Nota de estado (2026-12-08, turno 6B), decisión del humano:** el piso de mlflow sube a
`>=3.10,<4`. Tras la separación en grupos, la resolución en los pisos elige 3.10.0, y el piso
declara lo que la verificación ejerce. Medido al aplicarlo: `uv lock` no cambió la versión de
ningún paquete (200 entradas antes y después; el comparador, contra una copia con fastapi
alterado, sale con 1 y lo nombra), y en el lock solo cambió el especificador del grupo `ml`. La
resolución en los pisos con los tres grupos elige mlflow 3.10.0, el piso nuevo. La suite no se
corrió en los pisos en este turno. Lo pendiente de la sección "La resolución en los pisos eligió
otro mlflow" queda resuelto así. La decisión de los grupos no cambia.

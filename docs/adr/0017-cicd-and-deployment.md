# ADR 0017 — CI/CD y despliegue en Render

- **Estado:** aceptado
- **Fecha:** 2026-12-09
- **Origen:** decisión del Arquitecto aprobada por el humano; el Ejecutor la transcribe. Son las
  decisiones D2 y D3 de la sección 5.1 de `docs/ROADMAP.md`, aprobadas el 2026-12-08, con el
  diseño de la sección 5.6. Lo construido y verificado es del turno 7A.

---

## Contexto

El enunciado pide una solución de CI/CD que diga qué la dispara, qué pasos tiene y dónde despliega
(`docs/ENUNCIADO_CURSO_IV.md`, punto d.5). Su stack nombra un "webhook". La herramienta, GitHub
Actions, quedó confirmada como aceptable en clase (ambigüedad B).

Lo que el Arquitecto verificó en la documentación de Render el 2026-12-08:

- Un servicio puede correr una imagen ya construida de Docker Hub (*image-backed service*), y
  publicar una imagen nueva **no** lo redespliega. Lo redespliega su *deploy hook*, con un `GET`
  o un `POST`.
- El parámetro `imgURL`, URL-encoded, fija el tag que se despliega. Todo lo que no es el tag
  tiene que coincidir con la imagen por defecto del servicio; si no, Render rechaza el pedido.
- La instancia gratuita tiene 512 MB de RAM y 0,1 de CPU, se duerme tras 15 minutos sin tráfico
  y tarda cerca de un minuto en despertar.

Lo que el humano midió en los logs de Render al desplegar a mano la imagen `bootstrap` (commit
`03b08f6`, smoke 8 de 8): unos 29 s desde *"Starting service"* hasta *"Started server process"* a
0,1 de CPU, y 0,6 s más hasta *"Application startup complete"*.

## Decisión

### D2 · GitHub Actions: el CI que ya existe, más un workflow de CD

`ci.yml` sigue igual: calidad (*Lint, types and tests*) y la imagen construida y verificada sin
publicarla (*Container image*, ADR 0014, nota del turno 6D), en cada PR y en cada push a `main` y
`develop`. `cd.yml` es nuevo. El "webhook" del stack es el deploy hook de Render, que llama el CD.

**Alternativa descartada:** Jenkins con ngrok. Es un servidor más que mantener, sin ganancia para
lo que pide el enunciado.

### D3 · Render despliega la imagen de Docker Hub, con el deploy hook apuntando al tag del commit

El servicio de Render es de imagen. El CD publica la imagen en Docker Hub y llama al deploy hook
con `imgURL` = `docker.io/<usuario>/fraud-detection-api:sha-<7>`, el tag del commit.

**Alternativa descartada:** que Render construya la imagen desde el repositorio. Docker Hub
quedaría decorativo, y lo desplegado no sería la imagen probada.

## El flujo

```
feature/NN-*  ──PR──►  develop  ──PR──►  main  ──push──►  CD
   CI: Lint, types and tests · Container image        (checks requeridos de main)

CD, job image                                       CD, job deploy (necesita image)
  nombre: GIT_SHA = 7 caracteres del commit           deploy hook + imgURL = …:sha-<7>
  build con GIT_SHA e IMAGE_TAG = sha-<7>             espera: /info reporta ese git_sha
  las verificaciones de container_checks.sh           smoke_test_api.py contra la URL pública,
    (inspect, start, memoria, smoke con                 con --expect-git-sha
     --expect-git-sha, control negativo,              resumen: URL, commit, tiempo hasta
     PORT, HEALTHCHECK)                                 servirlo y el smoke
  solo si todas pasan y la ref es main o un         solo si la ref es main o un tag v*
    tag v*: login y push de sha-<7>, latest
    y, en un tag v*, vX.Y.Z
  resumen: imagen, tags publicados, verificaciones
    (o "Checked, not published" en otra ref)
```

**Lo publicado es lo verificado.** El job `image` empuja la misma imagen que acaba de verificar,
retageada, no una reconstrucción; y no empuja nada si alguna verificación falla. Las
verificaciones son las del job `container` del CI, con el mismo script
(`.github/scripts/container_checks.sh`), parametrizado: el CI lo corre con sus valores por defecto
(`IMAGE_TAG=ci`, el commit de `git rev-parse --short HEAD`) y el CD le pasa `GIT_SHA`, `IMAGE_TAG`
e `IMAGE`, así que el smoke test del contenedor exige el commit que el CD va a desplegar.

**Lo desplegado es ese commit.** El job `deploy` no termina cuando Render acepta el hook, sino
cuando `/info` de la URL pública reporta el `git_sha` del commit; después corre el smoke test
contra esa URL. La lógica está en `.github/scripts/render_deploy.sh`.

### Disparadores y concurrencia

| Evento | Qué hace |
|---|---|
| `push` a `main` | Imagen `sha-<7>` y `latest`, y deploy. Cada merge a `main` despliega (`docs/GIT_STRATEGY.md`) |
| `push` de un tag `v*` | Lo mismo, y además la imagen con el tag de la versión (`v2.0.0`) |
| `workflow_dispatch` | A mano. GitHub solo lo ofrece cuando el workflow está en la rama por defecto. Sobre `main` o un tag `v*`, lo mismo que el push; sobre cualquier otra ref, construye y verifica la imagen y nada más |

**Solo `main` y los tags `v*` publican y despliegan** (decisión del Arquitecto, 2026-12-09,
antes del commit del turno 7A). `workflow_dispatch` se puede lanzar sobre cualquier rama que
tenga `cd.yml`, y sin esta regla esa rama publicaría `latest` y llegaría a Render. El paso que
nombra la imagen decide `publish`: `true` si la ref es `refs/heads/main` o empieza con
`refs/tags/v`, `false` en cualquier otra. Con `false`, el job `image` construye la imagen y
corre todas las verificaciones, pero no hace login ni push, y su resumen lo dice (*"Checked, not
published"*, con la ref); el job `deploy` se salta.

Permisos: `contents: read`, nada más. Un grupo de concurrencia, `cd`, con `cancel-in-progress:
false` y **`queue: max`**: una corrida no empieza hasta que termina la anterior, y ninguna se
cancela. Verificado en la documentación de GitHub el 2026-12-09: sin `queue: max`, el valor por
defecto (`single`) deja **una sola** corrida pendiente por grupo, y una nueva cancela a la que
esperaba (*"any existing pending job or workflow run in the same group is canceled and
replaced"*). Con `queue: max` esperan hasta 100; *"When the queue is full, any additional jobs or
workflow runs are canceled"*.

Acciones: solo oficiales de GitHub y de Docker. `actions/checkout@v7`, la misma versión que
`ci.yml`, y `docker/login-action@v4`.

### Secrets y variables

| Nombre | Tipo | Contenido | Dónde se usa |
|---|---|---|---|
| `DOCKERHUB_USERNAME` | Variable | Usuario de Docker Hub | El nombre de la imagen y el login |
| `DOCKERHUB_TOKEN` | **Secret** | Personal Access Token con permiso Read & Write | Solo el paso de login |
| `RENDER_DEPLOY_HOOK_URL` | **Secret** | La URL del deploy hook. Es una credencial: quien la tiene despliega | Solo el paso que llama al hook |
| `RENDER_SERVICE_URL` | Variable | `https://<servicio>.onrender.com` | La espera, el smoke test y el resumen |

La URL del hook no se imprime nunca, ni sola ni armada con `imgURL`: el script la pasa a `curl`
y solo muestra el código de estado y el cuerpo de la respuesta de Render. GitHub enmascara el
valor de un secret en el log, pero el script no depende de eso. Validado en local contra un hook
de prueba (ver más abajo).

## Detalles de implementación del turno 7A

Elegidos por el Ejecutor al construir, **para revisión del Arquitecto**; ninguno cambia D2 ni D3.

- **El límite de la espera: 600 s**, contados desde la llamada al hook. Lo medido es el arranque
  en Render, unos 30 s a 0,1 de CPU. El pull de la imagen (213,6 MB comprimida) **no está
  medido**, y tampoco el tiempo de cola de Render ni el cambio de tráfico al servicio nuevo. Con
  1 MB/s, un ritmo pesimista, el pull serían unos 214 s; arranque más pull, unos 245 s, y 600 s es
  más del doble. Es un detector de despliegues trabados, no una meta: un deploy roto se ve en
  rojo a los 10 minutos y no a las 6 horas por defecto de un job. La primera corrida en `main`
  mide el tiempo real, y con él se puede ajustar.
- **El hook se llama con `POST`** (con cuerpo vacío). Render acepta `GET` o `POST`; `POST` es el
  método de una acción que cambia estado.
- **El job `image` corre también la verificación de `PORT`**, aunque la lista del prompt no la
  nombra: el paso `health` verifica los dos contenedores, el del puerto por defecto y el de
  `PORT=10000`, y sin el segundo falla. Es además la que imita a Render.
- **`GIT_SHA` sale de `github.sha`, resuelto a su commit** (`git rev-parse "$GITHUB_SHA^{commit}"`),
  y el job falla si no es el commit del checkout. En un push y en `workflow_dispatch` es
  `github.sha` mismo. Para un tag anotado, la documentación de GitHub no dice si `github.sha` es
  el commit o el objeto del tag (consultada el 2026-12-09: solo dice *"Tip commit pushed to the
  ref"*); así el release `v2.0.0` etiqueta la imagen con el commit en los dos casos.

## Consecuencias

- `latest` en Docker Hub es la imagen del último CD que pasó las verificaciones. `sha-<7>` es
  inmutable en la práctica: el mismo commit produce el mismo tag.
- Un tag `v*` puesto sobre el commit del último merge a `main` dispara un segundo CD sobre el
  mismo commit: publica el tag de la versión y vuelve a desplegar el mismo `sha-<7>`. Su espera
  termina en la primera consulta, porque `/info` ya reporta ese commit.
- El smoke test contra Render manda dos predicciones y dos peticiones inválidas a producción:
  aparecen en `/metrics` y en `/monitor` de Render.
- En un push a `main`, la imagen se construye dos veces: en el job `container` del CI y en el job
  `image` del CD. El CD no reutiliza la del CI porque lo publicado tiene que ser lo que él mismo
  verificó.
- Un `workflow_dispatch` sobre una rama de fase sirve para probar el job `image` en GitHub sin
  publicar nada; el job `deploy` no se puede probar fuera de `main` o de un tag `v*`.

## Lo que el turno 7A no pudo validar

`cd.yml` solo corre en `main`. Se validó en local, sin publicar nada ni llamar a Render:

- `actionlint` (con `shellcheck` sobre los `run:`) y `shellcheck` sobre los dos scripts, con
  controles positivos. actionlint 1.7.12, la última versión publicada, **no conoce `queue`**: su
  parser solo acepta `group` y `cancel-in-progress` en `concurrency`, también en su rama `main`
  (consultada el 2026-12-09). Así que corre ignorando ese único mensaje, y `queue: max` se validó
  aparte contra el esquema de workflows de SchemaStore, que sí lo declara (`single` o `max`): los
  dos workflows pasan, y un `queue: forever` y una clave mal escrita fallan.
- `container_checks.sh` con los valores del CI y con los del CD, contra el Docker local.
- La regla de publicación: el script del paso que nombra la imagen, extraído de `cd.yml` y
  corrido con cinco refs. `refs/heads/main` y `refs/tags/v2.0.0` dan `publish=true`;
  `refs/heads/feature/07-cicd-deploy`, `refs/heads/mainline` y `refs/tags/release-1`, `false`. El
  cableado de los `if` lo verifica actionlint: sin la salida `publish` del job `image`, marca el
  `if` del job `deploy`.
- `render_deploy.sh wait` contra un contenedor con un `GIT_SHA` conocido: llega con el correcto y
  vence el límite con uno falso. `render_deploy.sh trigger` contra un hook de prueba en loopback:
  el `imgURL` llega decodificado igual a la imagen, y la URL del hook no aparece en la salida.

Queda para la primera corrida en `main` (cerrado en la nota de estado del turno 9B, abajo): el
login y el push a Docker Hub, la respuesta real del deploy hook (un `imgURL` que no coincida con
la imagen del servicio da 400), el tiempo real hasta que Render sirve el commit, el smoke test
contra la URL pública, `queue: max` en GitHub y la evaluación de los `if` de la regla de
publicación por GitHub, que en local no se puede correr.

## Nota de estado (2026-12-12, turno 9B): la corrida en `main`, validada

Cierra lo que el turno 7A dejó para la primera corrida en `main`. La primera fue la del commit
`858d660` (PR #20), que Render servía en la verificación del turno 8A (ADR 0018). Las cifras de
aquí son las de la corrida del commit `f28328f`, el merge de `develop` a `main` del PR #22:
[la corrida del CD](https://github.com/diego-Ballesteros/fraud-detection-mlops/actions/runs/48931715602).

| Lo pendiente | Lo que pasó |
|---|---|
| El login y el push a Docker Hub | Publicados `sha-f28328f` y `latest`, con el mismo digest, `sha256:5528dc898d19e8c928c684e499415818a55fa2a45c3a5db8f098095ebaf52bf8`. Antes, el job `image` verificó esa imagen: 20 de 20 verificaciones, 715,4 MB sin comprimir y 213,6 MB comprimida, build de 32,9 s, 1,8 s hasta el primer 200 de `/health` y un RSS de 217,6 y 220,6 MiB (ADR 0014, nota del turno 9B) |
| La respuesta real del deploy hook | HTTP 200, con el id del deploy: Render aceptó el `imgURL`. El 400 de un `imgURL` que no coincide con la imagen del servicio no se ejerció |
| El tiempo real hasta que Render sirve el commit | **43,3 s** del deploy hook a que `/info` reportara `git_sha` `f28328f`, contra un límite de 600 s |
| El smoke test contra la URL pública | En verde contra `https://fraud-detection-api-tv2r.onrender.com`, con `git_sha` `f28328f` |
| La regla de publicación, evaluada por GitHub | En `main`, `publish=true`: la imagen se publicó y el job `deploy` corrió. La rama del tag (`refs/tags/v*`) se ejerce con el tag `v2.0.0` |
| `queue: max` en GitHub | GitHub aceptó el workflow y lo corrió. El encolado de dos corridas a la vez no se observó |

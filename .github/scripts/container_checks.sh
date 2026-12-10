#!/usr/bin/env bash
# The container checks of the CI's `container` job (.github/workflows/ci.yml), and of the CD's
# `image` job (.github/workflows/cd.yml), which runs them before it publishes anything.
#
# They repeat on Linux, on every PR and push, the measurements turn 6D took on the development
# machine (ADR 0014): the image builds, carries no ML library, runs as a non-root user, resolves
# libgomp, answers the smoke test on the default port and on PORT, stays under Render's memory
# and reaches healthy. This script builds and runs the image and never pushes it: the CD pushes
# the image it checked, after every check passed (ADR 0017).
#
# One subcommand per workflow step, so each check is its own red or green step. The steps share
# their measurements through files in STATE_DIR, and `report` turns them into the job summary.
#
#   bash .github/scripts/container_checks.sh <command>
#
#   build           build the image; its size, uncompressed and compressed
#   inspect         ROOT_DIR, the artifact, the absent ML libraries, the user, lightgbm, libgomp
#   start           start the API on 8000; seconds from `docker run` to the first 200 of /health
#   memory          the process RSS at rest and after 200 predictions; fails at MEMORY_LIMIT_MIB
#   smoke           scripts/smoke_test_api.py with this commit's sha
#   smoke-negative  the same with a wrong sha: it must exit 1, and because of the sha
#   port            a second container on PORT=10000, as Render injects it, and its smoke test
#   health          both containers reach `healthy` through the image's HEALTHCHECK
#   report          the containers' logs, and the job summary; never fails because of a check
#   cleanup         stop and remove both containers
#
# It runs locally too, with bash, docker, curl, gzip and a Python 3 for the smoke script: that is
# how it was validated. Outside Actions, STATE_DIR and the summary fall back to a temporary
# folder and to stdout. IMAGE, PYTHON and MEMORY_LIMIT_MIB can be overridden, which is how its
# negative controls run (an image without libgomp1, a limit below the measured RSS).
#
# IMAGE_TAG and GIT_SHA, the build args /info reports, can be overridden too. The CI leaves them
# unset: the tag is `ci` and the commit is `git rev-parse --short HEAD`. The CD sets GIT_SHA to
# the first seven characters of the commit, IMAGE_TAG to sha-<those seven> and IMAGE to the
# Docker Hub name it publishes, so the smoke test expects the commit the CD will deploy.

set -euo pipefail

IMAGE="${IMAGE:-fraud-detection-api:ci}"
IMAGE_TAG="${IMAGE_TAG:-ci}"
GIT_SHA="${GIT_SHA:-}"
PYTHON="${PYTHON:-python3}"
MAIN_CONTAINER="fraud-detection-api-ci"
PORT_CONTAINER="fraud-detection-api-ci-port"
MAIN_PORT=8000
ALT_PORT=10000
PREDICTIONS=200
HEALTH_TIMEOUT_SECONDS=120
HEALTHY_TIMEOUT_SECONDS=150
WRONG_SHA="0000000"
# Render's free instance has 512 MB of RAM (docs/ROADMAP.md, section 5.6). The guard is the RSS
# of the API's process, not `docker stats`, which leaves out the mapped libraries (ADR 0014).
MEMORY_LIMIT_MIB="${MEMORY_LIMIT_MIB:-512}"

STATE_DIR="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/container-checks"
SUMMARY_FILE="${GITHUB_STEP_SUMMARY:-/dev/stdout}"
STEPS=(build inspect start memory smoke smoke-negative port health)

FRAUD_BODY='{"step": 450, "type": "TRANSFER", "amount": 181000.0, "oldbalanceOrg": 181000.0, "oldbalanceDest": 0.0}'
LEGIT_BODY='{"step": 450, "type": "PAYMENT", "amount": 9839.64, "oldbalanceOrg": 170136.0, "oldbalanceDest": 0.0}'

COMMAND=""
FAILED=0

# --- helpers -------------------------------------------------------------------------------

now_ms() { date +%s%3N; }

# seconds_between <start_ms> <end_ms>: the difference in seconds, one decimal.
seconds_between() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", (b - a) / 1000 }'; }

save() { printf '%s\n' "$2" > "$STATE_DIR/$1"; }
load() { cat "$STATE_DIR/$1" 2>/dev/null || printf 'not measured'; }

# record <check> <pass|fail> <detail>: one row of the summary's table of checks. The detail is
# folded into one line: a newline in it (docker's errors start with one) would split the row.
record() {
    local detail
    detail=$(printf '%s' "$3" | tr '\n\t' '  ' | tr -s ' ' | sed 's/^ //; s/ $//')
    printf '%s\t%s\t%s\t%s\n' "$COMMAND" "$1" "$2" "$detail" >> "$STATE_DIR/checks.tsv"
    if [ "$2" = pass ]; then
        echo "PASS  $1: $detail"
    else
        echo "::error title=$1::$detail"
        echo "FAIL  $1: $detail"
        FAILED=1
    fi
}

# http_code <url> [json body]: the status code, or 000 when nothing answered.
http_code() {
    if [ $# -eq 2 ]; then
        curl -s -o /dev/null -w '%{http_code}' --max-time 10 \
            -H 'Content-Type: application/json' -d "$2" "$1" || true
    else
        curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$1" || true
    fi
}

# to_mib <docker stats size, e.g. 142.3MiB>: the size in MiB; fails on a unit it does not know,
# so an unparsed figure can never pass the memory check.
to_mib() {
    awk -v v="$1" 'BEGIN {
        n = v; sub(/[A-Za-z]+$/, "", n); u = v; sub(/^[0-9.]+/, "", u)
        f = (u == "GiB") ? 1024 : (u == "MiB") ? 1 : (u == "KiB") ? 1 / 1024 : (u == "B") ? 1 / 1048576 : -1
        if (f < 0 || n == "") exit 1
        printf "%.1f", n * f
    }'
}

# container_memory <container>: one `docker stats` sample, printed, and its memory usage.
container_memory() {
    local line
    line=$(docker stats --no-stream --format '{{.Name}}|{{.MemUsage}}|{{.MemPerc}}|{{.CPUPerc}}|{{.PIDs}}' "$1")
    echo "docker stats  name|mem usage / limit|mem %|cpu %|pids  ->  $line" >&2
    printf '%s' "$line" | cut -d'|' -f2 | cut -d/ -f1 | tr -d ' '
}

# process_rss <container>: the VmRSS of the container's PID 1, read from /proc inside it, in MiB.
# PID 1 is uvicorn: the image's CMD `exec`s it. VmRSS counts the anonymous memory and the mapped
# files, the shared libraries included. Fails when the line is missing, so an unread figure can
# never pass the check.
process_rss() {
    local status
    status=$(docker exec "$1" cat /proc/1/status) || return 1
    grep -E '^(Name|VmRSS):' <<< "$status" | tr -s ' \t' ' ' | paste -sd ' ' >&2
    awk '$1 == "VmRSS:" { found = 1; printf "%.1f", $2 / 1024 } END { exit !found }' <<< "$status"
}

# check_rss <moment> <rss MiB, or empty> <docker stats sample>: the memory guard at one moment.
check_rss() {
    local check="process RSS $1 under ${MEMORY_LIMIT_MIB} MiB" stats
    if stats=$(to_mib "$3"); then stats="$stats MiB"; else stats="'$3'"; fi
    if [ -z "$2" ]; then
        record "$check" fail "could not read VmRSS of PID 1; docker stats $stats"
    elif awk -v m="$2" -v l="$MEMORY_LIMIT_MIB" 'BEGIN { exit !(m < l) }'; then
        record "$check" pass "VmRSS $2 MiB; docker stats $stats, for context"
    else
        record "$check" fail "VmRSS $2 MiB; docker stats $stats, for context"
    fi
}

git_sha() { load git_sha; }

# --- the checks ----------------------------------------------------------------------------

cmd_build() {
    local sha start end uncompressed compressed
    # The first step starts a new run: no row or exit code of an earlier one survives.
    rm -f "${STATE_DIR:?}"/*
    sha="${GIT_SHA:-$(git rev-parse --short HEAD)}"
    save git_sha "$sha"
    echo "building $IMAGE from commit $sha"
    start=$(now_ms)
    docker build --build-arg GIT_SHA="$sha" --build-arg IMAGE_TAG="$IMAGE_TAG" -t "$IMAGE" .
    end=$(now_ms)
    save build_seconds "$(seconds_between "$start" "$end")"
    docker image ls "$IMAGE"
    # The sum of the layers is the uncompressed size under any image store; `docker image ls`
    # is not (with the containerd store it adds the compressed blobs too, ADR 0014).
    uncompressed=$(docker history --human=false --format '{{.Size}}' "$IMAGE" | awk '{ s += $1 } END { print s }')
    compressed=$(docker save "$IMAGE" | gzip -c | wc -c)
    save size_uncompressed "$(awk -v b="$uncompressed" 'BEGIN { printf "%.1f MB (%.1f MiB)", b / 1e6, b / 1048576 }')"
    save size_compressed "$(awk -v b="$compressed" 'BEGIN { printf "%.1f MB", b / 1e6 }')"
    record "image builds" pass "commit $sha in $(load build_seconds) s"
    echo "uncompressed: $(load size_uncompressed); compressed with gzip: $(load size_compressed)"
}

cmd_inspect() {
    local out rc module uid ldd_out

    out=$(docker run --rm "$IMAGE" python -c \
        'from fraud_detection.config import settings; print(settings.ROOT_DIR)' 2>&1) && rc=0 || rc=$?
    if [ "$rc" -eq 0 ] && [ "$out" = "/app" ]; then
        record "settings.ROOT_DIR is /app" pass "$out"
    else
        record "settings.ROOT_DIR is /app" fail "exit $rc: $out"
    fi

    out=$(docker run --rm "$IMAGE" python -c \
        'from fraud_detection.config import settings; p = settings.ARTIFACT_PATH; print(p, p.is_file())' 2>&1) && rc=0 || rc=$?
    if [ "$rc" -eq 0 ] && [ "${out##* }" = "True" ]; then
        record "ARTIFACT_PATH exists" pass "${out% *}"
    else
        record "ARTIFACT_PATH exists" fail "exit $rc: $out"
    fi

    # Each one must fail, and fail because the module is absent: any other error means it is
    # installed, at least in part.
    for module in mlflow shap optuna evidently matplotlib; do
        out=$(docker run --rm "$IMAGE" python -c "import $module" 2>&1) && rc=0 || rc=$?
        if [ "$rc" -ne 0 ] && grep -q "ModuleNotFoundError: No module named '$module'" <<< "$out"; then
            record "import $module fails" pass "ModuleNotFoundError"
        else
            record "import $module fails" fail "exit $rc: $(tail -n 1 <<< "$out")"
        fi
    done

    uid=$(docker run --rm "$IMAGE" id -u 2>&1) && rc=0 || rc=$?
    if [ "$rc" -eq 0 ] && [[ "$uid" =~ ^[0-9]+$ ]] && [ "$uid" -ne 0 ]; then
        record "id -u is not 0" pass "uid $uid"
    else
        record "id -u is not 0" fail "exit $rc: $uid"
    fi

    out=$(docker run --rm "$IMAGE" python -c 'import lightgbm; print(lightgbm.__version__)' 2>&1) && rc=0 || rc=$?
    if [ "$rc" -eq 0 ]; then
        record "import lightgbm works" pass "lightgbm $out"
    else
        record "import lightgbm works" fail "exit $rc: $(tail -n 1 <<< "$out")"
    fi

    ldd_out=$(docker run --rm "$IMAGE" sh -c 'ldd "$(find /app/.venv -name lib_lightgbm.so)"' 2>&1) && rc=0 || rc=$?
    echo "$ldd_out"
    out=$(grep 'libgomp.so.1' <<< "$ldd_out" || true)
    if [ "$rc" -eq 0 ] && grep -q 'libgomp.so.1 => /' <<< "$out"; then
        record "ldd resolves libgomp.so.1" pass "$out"
    else
        record "ldd resolves libgomp.so.1" fail "exit $rc: ${out:-no libgomp line}"
    fi

    return "$FAILED"
}

cmd_start() {
    local start end code
    start=$(now_ms)
    docker run -d --name "$MAIN_CONTAINER" -p "$MAIN_PORT:$MAIN_PORT" "$IMAGE"
    while :; do
        code=$(http_code "http://127.0.0.1:$MAIN_PORT/health")
        [ "$code" = "200" ] && break
        # A container that exited will never answer: fail now, not after the timeout.
        if [ "$(docker inspect -f '{{.State.Running}}' "$MAIN_CONTAINER" 2>&1)" != "true" ]; then
            record "first 200 of /health" fail \
                "the container exited first: $(docker logs --tail 1 "$MAIN_CONTAINER" 2>&1)"
            return 1
        fi
        if [ $(( $(now_ms) - start )) -gt $(( HEALTH_TIMEOUT_SECONDS * 1000 )) ]; then
            record "first 200 of /health" fail "none within ${HEALTH_TIMEOUT_SECONDS} s; last status $code"
            return 1
        fi
        sleep 0.2
    done
    end=$(now_ms)
    save health_seconds "$(seconds_between "$start" "$end")"
    record "first 200 of /health" pass "$(load health_seconds) s after docker run"
}

cmd_memory() {
    local rest load_mem rest_mib load_mib rest_rss load_rss ok=0 other=0 i body code
    # At rest: the model is loaded, no prediction has been made yet.
    sleep 5
    rest=$(container_memory "$MAIN_CONTAINER")
    rest_rss=$(process_rss "$MAIN_CONTAINER") || rest_rss=""

    for i in $(seq 1 "$PREDICTIONS"); do
        if [ $(( i % 2 )) -eq 0 ]; then body=$FRAUD_BODY; else body=$LEGIT_BODY; fi
        code=$(http_code "http://127.0.0.1:$MAIN_PORT/predict" "$body")
        if [ "$code" = "200" ]; then ok=$(( ok + 1 )); else other=$(( other + 1 )); fi
    done
    if [ "$other" -eq 0 ]; then
        record "$PREDICTIONS predictions answer 200" pass "$ok of $PREDICTIONS"
    else
        record "$PREDICTIONS predictions answer 200" fail "$other of $PREDICTIONS did not"
    fi

    sleep 2
    load_mem=$(container_memory "$MAIN_CONTAINER")
    load_rss=$(process_rss "$MAIN_CONTAINER") || load_rss=""

    # The guard: the process RSS, at both moments. docker stats only goes along, as context.
    if [ -n "$rest_rss" ]; then save rss_rest "$rest_rss MiB"; else save rss_rest "not read"; fi
    if [ -n "$load_rss" ]; then save rss_load "$load_rss MiB"; else save rss_load "not read"; fi
    if rest_mib=$(to_mib "$rest"); then save memory_rest "$rest_mib MiB"; else save memory_rest "$rest"; fi
    if load_mib=$(to_mib "$load_mem"); then save memory_load "$load_mib MiB"; else save memory_load "$load_mem"; fi
    echo "process RSS: ${rest_rss:-?} MiB at rest, ${load_rss:-?} MiB after $PREDICTIONS predictions;" \
        "docker stats: $(load memory_rest) and $(load memory_load)"
    check_rss "at rest" "$rest_rss" "$rest"
    check_rss "after $PREDICTIONS predictions" "$load_rss" "$load_mem"
    return "$FAILED"
}

# smoke_test <port> <sha>: the repository's smoke script, run with the runner's Python.
smoke_test() {
    "$PYTHON" scripts/smoke_test_api.py --url "http://127.0.0.1:$1" --expect-git-sha "$2"
}

cmd_smoke() {
    if smoke_test "$MAIN_PORT" "$(git_sha)"; then
        record "smoke test, port $MAIN_PORT" pass "every check passed, git_sha $(git_sha)"
    else
        record "smoke test, port $MAIN_PORT" fail "see the step log"
    fi
    return "$FAILED"
}

cmd_smoke_negative() {
    local rc errors
    errors="$STATE_DIR/smoke-negative.err"
    smoke_test "$MAIN_PORT" "$WRONG_SHA" 2> "$errors" && rc=0 || rc=$?
    cat "$errors" >&2
    if [ "$(git_sha)" = "$WRONG_SHA" ]; then
        record "negative control: wrong sha exits 1" fail "the commit is $WRONG_SHA itself"
    elif [ "$rc" -eq 1 ] && grep -q "git_sha" "$errors"; then
        record "negative control: wrong sha exits 1" pass "exit 1 on git_sha $WRONG_SHA"
    elif [ "$rc" -eq 0 ]; then
        record "negative control: wrong sha exits 1" fail "exit 0: the smoke test accepted the wrong commit"
    else
        record "negative control: wrong sha exits 1" fail "exit $rc, but not because of the git_sha"
    fi
    return "$FAILED"
}

cmd_port() {
    docker run -d --name "$PORT_CONTAINER" -e PORT="$ALT_PORT" -p "$ALT_PORT:$ALT_PORT" "$IMAGE"
    if smoke_test "$ALT_PORT" "$(git_sha)"; then
        record "smoke test, PORT=$ALT_PORT" pass "every check passed"
    else
        record "smoke test, PORT=$ALT_PORT" fail "see the step log"
    fi
    return "$FAILED"
}

cmd_health() {
    local container state deadline
    deadline=$(( $(date +%s) + HEALTHY_TIMEOUT_SECONDS ))
    for container in "$MAIN_CONTAINER" "$PORT_CONTAINER"; do
        # Waits only while the container runs and its health is `starting`. A missing container,
        # one that exited, or an image without HEALTHCHECK (the template fails) end the wait.
        while :; do
            state=$(docker inspect -f '{{.State.Status}}/{{.State.Health.Status}}' "$container" 2>&1) || break
            [ "$state" = "running/starting" ] || break
            [ "$(date +%s)" -lt "$deadline" ] || break
            sleep 2
        done
        if [ "$state" = "running/healthy" ]; then
            record "HEALTHCHECK healthy: $container" pass "running, healthy"
        else
            record "HEALTHCHECK healthy: $container" fail "$state"
        fi
    done
    docker ps --all --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
    return "$FAILED"
}

cmd_report() {
    local container step code rows mark
    for container in "$MAIN_CONTAINER" "$PORT_CONTAINER"; do
        echo "::group::Logs of $container"
        docker logs "$container" 2>&1 || echo "(no container $container)"
        echo "::endgroup::"
    done

    {
        echo "## Container image"
        echo
        echo "Image \`$IMAGE\`, built from commit \`$(git_sha)\`: the checked-out commit, which on"
        echo "a pull request is GitHub's merge of the PR into its base."
        echo
        echo "| Measurement | Value |"
        echo "|---|---|"
        echo "| Size, uncompressed (sum of the layers) | $(load size_uncompressed) |"
        echo "| Size, compressed (\`docker save \\| gzip\`, about what a registry stores) | $(load size_compressed) |"
        echo "| Build time | $(load build_seconds) s |"
        echo "| From \`docker run\` to the first 200 of \`/health\` | $(load health_seconds) s |"
        echo "| Process RSS at rest (VmRSS of PID 1; the memory guard) | $(load rss_rest) |"
        echo "| Process RSS after $PREDICTIONS predictions (VmRSS of PID 1; the memory guard; Render has 512 MB) | $(load rss_load) |"
        echo "| Memory at rest (\`docker stats\`, context: leaves out the mapped libraries) | $(load memory_rest) |"
        echo "| Memory after $PREDICTIONS predictions (\`docker stats\`, context) | $(load memory_load) |"
        echo
        echo "| Step | Check | Result | Detail |"
        echo "|---|---|---|---|"
        for step in "${STEPS[@]}"; do
            code=$(cat "$STATE_DIR/exit.$step" 2>/dev/null || true)
            rows=$(awk -F '\t' -v s="$step" '$1 == s' "$STATE_DIR/checks.tsv" 2>/dev/null || true)
            if [ -z "$code" ]; then
                echo "| $step | | not run | a step it needs failed |"
                continue
            fi
            while IFS=$'\t' read -r _ check result detail; do
                [ -z "$check" ] && continue
                if [ "$result" = pass ]; then mark="pass"; else mark="**FAIL**"; fi
                echo "| $step | $check | $mark | ${detail//|/\\|} |"
            done <<< "$rows"
            if [ "$code" -ne 0 ] && ! grep -q $'\tfail\t' <<< "$rows"; then
                echo "| $step | | **FAIL** | exit $code before recording a result; see the step log |"
            fi
        done
    } >> "$SUMMARY_FILE"
}

cmd_cleanup() {
    docker rm --force "$MAIN_CONTAINER" "$PORT_CONTAINER" 2>&1 || true
    docker ps --all --format '{{.Names}}\t{{.Status}}'
}

# --- entry point ---------------------------------------------------------------------------

record_exit() {
    local code=$?
    printf '%s\n' "$code" > "$STATE_DIR/exit.$COMMAND"
}

main() {
    COMMAND="${1:-}"
    mkdir -p "$STATE_DIR"
    case "$COMMAND" in
        build | inspect | start | memory | smoke | smoke-negative | port | health)
            trap record_exit EXIT
            "cmd_${COMMAND//-/_}"
            ;;
        report) cmd_report ;;
        cleanup) cmd_cleanup ;;
        *)
            local IFS='|'
            echo "usage: $0 {${STEPS[*]}|report|cleanup}" >&2
            exit 2
            ;;
    esac
}

main "$@"

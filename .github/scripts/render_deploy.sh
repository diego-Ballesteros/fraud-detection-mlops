#!/usr/bin/env bash
# The steps of the CD's `deploy` job (.github/workflows/cd.yml; ADR 0017).
#
# Render does not redeploy an image-backed service when a new image is published: its deploy
# hook does, and the `imgURL` parameter pins the tag. This script calls the hook for the image
# the `image` job checked and published, waits until the public URL serves that commit,
# smoke-tests it there and writes the job summary.
#
#   bash .github/scripts/render_deploy.sh <command>
#
#   trigger  call RENDER_DEPLOY_HOOK_URL with imgURL = IMAGE, URL-encoded
#   wait     poll RENDER_SERVICE_URL/info until it reports GIT_SHA; fail after
#            DEPLOY_TIMEOUT_SECONDS, counted from the call to the hook
#   smoke    scripts/smoke_test_api.py against RENDER_SERVICE_URL with --expect-git-sha
#   report   the job summary: URL, commit, image, seconds until it was served, smoke test
#
# The hook URL is a credential ("Your deploy hook URL is a secret!", Render's documentation). It
# is read from the environment and handed to curl, and nothing here prints it, neither alone nor
# with imgURL appended; only the status code and the body of Render's answer are printed.
#
# It runs locally too, with bash, curl and a Python 3: that is how `wait` was validated, against
# a container with a known GIT_SHA, and `trigger`, against a local stand-in for the hook.
# Outside Actions, STATE_DIR and the summary fall back to a temporary folder and to stdout.

set -euo pipefail

PYTHON="${PYTHON:-python3}"
# The limit of `wait`: Render pulls the image and starts it at 0.1 CPU before it switches the
# traffic. Its logs gave about 30 s from "Starting service" to "Application startup complete";
# the pull of the 213.6 MB compressed image was not measured. The figure is in ADR 0017.
DEPLOY_TIMEOUT_SECONDS="${DEPLOY_TIMEOUT_SECONDS:-600}"
POLL_SECONDS="${POLL_SECONDS:-10}"
REQUEST_TIMEOUT_SECONDS=60

STATE_DIR="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/render-deploy"
SUMMARY_FILE="${GITHUB_STEP_SUMMARY:-/dev/stdout}"
STEPS=(trigger wait smoke)

COMMAND=""

# --- helpers -------------------------------------------------------------------------------

now_ms() { date +%s%3N; }

# seconds_between <start_ms> <end_ms>: the difference in seconds, one decimal.
seconds_between() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", (b - a) / 1000 }'; }

save() { printf '%s\n' "$2" > "$STATE_DIR/$1"; }

# record <check> <pass|fail> <detail>: one row of the summary, and a GitHub error on a failure.
# The detail is folded into one line: a newline in Render's answer would split the row.
record() {
    local detail
    detail=$(printf '%s' "$3" | tr '\n\t\r' '   ' | tr -s ' ' | sed 's/^ //; s/ $//')
    printf '%s\t%s\t%s\t%s\n' "$COMMAND" "$1" "$2" "$detail" >> "$STATE_DIR/checks.tsv"
    if [ "$2" = pass ]; then
        echo "PASS  $1: $detail"
    else
        echo "::error title=$1::$detail"
        echo "FAIL  $1: $detail"
    fi
}

# require <variable>: fail the step, naming the variable, if it is empty.
require() {
    if [ -z "${!1:-}" ]; then
        record "$COMMAND" fail "$1 is empty: set it in the repository's variables or secrets"
        exit 1
    fi
}

# urlencode <text>: every byte outside the unreserved set of RFC 3986 as %XX.
urlencode() {
    local text=$1 out="" char i
    for (( i = 0; i < ${#text}; i++ )); do
        char=${text:i:1}
        case "$char" in
            [A-Za-z0-9._~-]) out+=$char ;;
            *) out+=$(printf '%%%02X' "'$char") ;;
        esac
    done
    printf '%s' "$out"
}

service_url() { printf '%s' "${RENDER_SERVICE_URL%/}"; }

# --- the steps -----------------------------------------------------------------------------

cmd_trigger() {
    local hook separator code body
    # The first step starts a new run: no row or exit code of an earlier one survives.
    rm -f "${STATE_DIR:?}"/*
    require RENDER_DEPLOY_HOOK_URL
    require IMAGE
    hook=$RENDER_DEPLOY_HOOK_URL
    case "$hook" in *\?*) separator='&' ;; *) separator='?' ;; esac
    echo "calling Render's deploy hook with imgURL=$IMAGE"
    save trigger_ms "$(now_ms)"
    code=$(curl -sS -o "$STATE_DIR/hook-response" -w '%{http_code}' \
        --max-time "$REQUEST_TIMEOUT_SECONDS" --data '' \
        "${hook}${separator}imgURL=$(urlencode "$IMAGE")") || true
    body=$(head -c 300 "$STATE_DIR/hook-response" 2>/dev/null || true)
    if [[ "$code" =~ ^2[0-9][0-9]$ ]]; then
        record "deploy hook accepted the image" pass "HTTP $code: $body"
    else
        # Render answers 400 when imgURL does not match the service's image but for the tag.
        record "deploy hook accepted the image" fail "HTTP ${code:-000}: $body"
        return 1
    fi
}

cmd_wait() {
    local url started since deadline reply code reported elapsed
    require RENDER_SERVICE_URL
    require GIT_SHA
    url="$(service_url)/info"
    # From the call to the hook when there was one in this run; from now otherwise.
    if [ -f "$STATE_DIR/trigger_ms" ]; then
        started=$(cat "$STATE_DIR/trigger_ms")
        since="the deploy hook"
    else
        started=$(now_ms)
        since="the start of the wait (no deploy hook in this run)"
    fi
    deadline=$(( started + DEPLOY_TIMEOUT_SECONDS * 1000 ))
    echo "waiting for $url to report git_sha $GIT_SHA, at most ${DEPLOY_TIMEOUT_SECONDS} s"
    while :; do
        # The status code goes on a line of its own after the body; 000 if nothing answered.
        reply=$(curl -s --max-time "$REQUEST_TIMEOUT_SECONDS" -w '\n%{http_code}' "$url" || true)
        code=${reply##*$'\n'}
        reported=$(printf '%s' "${reply%$'\n'*}" \
            | sed -n 's/.*"git_sha"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
        elapsed=$(seconds_between "$started" "$(now_ms)")
        echo "$elapsed s  /info $code  git_sha ${reported:-none}"
        if [ "$code" = 200 ] && [ "$reported" = "$GIT_SHA" ]; then
            save served_seconds "$elapsed"
            record "/info reports git_sha $GIT_SHA" pass "$elapsed s after $since"
            return 0
        fi
        if [ "$(now_ms)" -ge "$deadline" ]; then
            record "/info reports git_sha $GIT_SHA" fail \
                "not within ${DEPLOY_TIMEOUT_SECONDS} s; last: HTTP $code, git_sha ${reported:-none}"
            return 1
        fi
        sleep "$POLL_SECONDS"
    done
}

cmd_smoke() {
    require RENDER_SERVICE_URL
    require GIT_SHA
    if "$PYTHON" scripts/smoke_test_api.py --url "$(service_url)" --expect-git-sha "$GIT_SHA"; then
        record "smoke test against Render" pass "every check passed, git_sha $GIT_SHA"
    else
        record "smoke test against Render" fail "see the step log"
        return 1
    fi
}

cmd_report() {
    local step code rows result served
    served=$(cat "$STATE_DIR/served_seconds" 2>/dev/null || true)
    if [ -n "$served" ]; then served="$served s"; else served="not reached"; fi
    {
        echo "## Deploy to Render"
        echo
        echo "| | |"
        echo "|---|---|"
        echo "| URL | ${RENDER_SERVICE_URL:-not set} |"
        echo "| Commit | \`${GIT_SHA:-not set}\` |"
        echo "| Image | \`${IMAGE:-not set}\` |"
        echo "| From the deploy hook to \`/info\` reporting the commit | $served (limit ${DEPLOY_TIMEOUT_SECONDS} s) |"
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
                [ "$result" = pass ] || result="**FAIL**"
                echo "| $step | $check | $result | ${detail//|/\\|} |"
            done <<< "$rows"
        done
    } >> "$SUMMARY_FILE"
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
        trigger | wait | smoke)
            trap record_exit EXIT
            "cmd_$COMMAND"
            ;;
        report) cmd_report ;;
        *)
            local IFS='|'
            echo "usage: $0 {${STEPS[*]}|report}" >&2
            exit 2
            ;;
    esac
}

main "$@"

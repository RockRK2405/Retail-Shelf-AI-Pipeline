#!/usr/bin/env bash
# Start/stop the pipeline services locally, with PID files and log capture.
#
#   scripts/services.sh start gateway      # single-process mode (default)
#   scripts/services.sh start micro        # gateway + detector + grouping
#   scripts/services.sh stop
#   scripts/services.sh status
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${ROOT}/.run"
PY="${PYTHON:-${ROOT}/.venv/bin/python}"
mkdir -p "${RUN_DIR}"

[[ -x "${PY}" ]] || PY="$(command -v python3)"

_port_in_use() {  # port
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn 2>/dev/null | grep -qE "[:.]${port}\\b"
  elif command -v lsof >/dev/null 2>&1; then
    lsof -iTCP:"${port}" -sTCP:LISTEN >/dev/null 2>&1
  else
    # No inspection tool: fall back to asking the port directly.
    curl -sf -m 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1
  fi
}

_wait_for() {  # url, name, timeout
  local url="$1" name="$2" timeout="${3:-180}"
  for ((i = 1; i <= timeout; i++)); do
    if curl -sf "${url}" >/dev/null 2>&1; then
      echo "  ${name} ready (${i}s)"
      return 0
    fi
    sleep 1
  done
  echo "  ${name} FAILED to become ready in ${timeout}s"
  return 1
}

_spawn() {  # name, module, port, extra_env...
  local name="$1" module="$2" port="$3"; shift 3
  local pidfile="${RUN_DIR}/${name}.pid"

  if [[ -f "${pidfile}" ]] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then
    echo "  ${name} already running (pid $(cat "${pidfile}"))"
    return 0
  fi

  # A previous run may have left a process holding this port without a PID
  # file (a crash, a manual kill, or a deleted .run/). Without this check the
  # new process fails to bind and the caller silently talks to the old one --
  # possibly in a different PIPELINE_MODE.
  if _port_in_use "${port}"; then
    echo "  port ${port} is already in use; stopping the previous pipeline first"
    cmd_stop
    sleep 1
    if _port_in_use "${port}"; then
      echo "  ERROR: port ${port} is still in use by another program." >&2
      return 1
    fi
  fi

  echo "  starting ${name} on :${port}"
  # `exec` replaces the subshell with the interpreter, so $! is the real
  # Python PID and `stop` can never kill the wrong process.
  ( cd "${ROOT}" && exec env "$@" PORT="${port}" "${PY}" -m "${module}" \
      > "${RUN_DIR}/${name}.log" 2>&1 ) &
  echo $! > "${pidfile}"
  disown 2>/dev/null || true
}

cmd_start() {
  local mode="${1:-gateway}"
  case "${mode}" in
    gateway|inproc)
      echo "Starting pipeline in single-process (inproc) mode..."
      _spawn gateway app.gateway.app 8000 PIPELINE_MODE=inproc
      _wait_for http://127.0.0.1:8000/health gateway 300
      ;;
    micro|http)
      echo "Starting pipeline in microservice (http) mode..."
      _spawn detector app.detector.app 8001
      _spawn grouping app.grouping.app 8002
      _wait_for http://127.0.0.1:8001/health detector 300
      _wait_for http://127.0.0.1:8002/health grouping 300
      _spawn gateway app.gateway.app 8000 PIPELINE_MODE=http \
             DETECTOR_URL=http://127.0.0.1:8001 GROUPING_URL=http://127.0.0.1:8002
      _wait_for http://127.0.0.1:8000/health gateway 300
      ;;
    *) echo "usage: $0 start [gateway|micro]" >&2; return 2 ;;
  esac
  echo "Open http://localhost:8000"
}

cmd_stop() {
  local found=0
  for pidfile in "${RUN_DIR}"/*.pid; do
    [[ -e "${pidfile}" ]] || continue
    local name pid
    name="$(basename "${pidfile}" .pid)"
    pid="$(cat "${pidfile}")"
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null
      for _ in {1..10}; do kill -0 "${pid}" 2>/dev/null || break; sleep 0.5; done
      kill -9 "${pid}" 2>/dev/null
      echo "  stopped ${name} (pid ${pid})"
      found=1
    fi
    rm -f "${pidfile}"
  done
  # Safety net: a PID file can go stale (a crash, a manual kill -9, an older
  # checkout). Sweep any pipeline process still bound to our modules.
  for module in app.gateway.app app.detector.app app.grouping.app; do
    while read -r pid; do
      [[ -n "${pid}" ]] || continue
      kill "${pid}" 2>/dev/null && { echo "  stopped stray ${module} (pid ${pid})"; found=1; }
    done < <(pgrep -f "python.* -m ${module}" 2>/dev/null || true)
  done

  [[ "${found}" -eq 1 ]] || echo "  nothing running"
}

cmd_status() {
  for name in gateway detector grouping; do
    local pidfile="${RUN_DIR}/${name}.pid"
    if [[ -f "${pidfile}" ]] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then
      echo "  ${name}: running (pid $(cat "${pidfile}"))"
    else
      echo "  ${name}: stopped"
    fi
  done
}

case "${1:-}" in
  start)  shift; cmd_start "${@:-gateway}" ;;
  stop)   cmd_stop ;;
  status) cmd_status ;;
  restart) cmd_stop; shift; cmd_start "${@:-gateway}" ;;
  *) echo "usage: $0 {start [gateway|micro]|stop|status|restart}" >&2; exit 2 ;;
esac

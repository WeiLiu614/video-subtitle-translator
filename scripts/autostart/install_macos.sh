#!/usr/bin/env bash
set -euo pipefail

# Install a macOS launchd LaunchAgent to auto-start SubGen Web UI on login
# (and automatically when an external drive under /Volumes/ is mounted).

HOST="127.0.0.1"
PORT="8000"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--host 127.0.0.1] [--port 8000]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Usage: $0 [--host 127.0.0.1] [--port 8000]" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SUBGEN_BIN="${PROJECT_DIR}/.venv/bin/subgen"

if [[ ! -x "${SUBGEN_BIN}" ]]; then
  echo "Error: SubGen executable not found at ${SUBGEN_BIN}" >&2
  echo "Please create .venv and install SubGen first (e.g. pip install -e '.[mlx]')." >&2
  exit 1
fi

LABEL="com.subgen.webui"
SUPPORT_DIR="${HOME}/Library/Application Support/SubGen"
WRAPPER_SCRIPT="${SUPPORT_DIR}/start_subgen.sh"
LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
PLIST_PATH="${LAUNCH_AGENTS_DIR}/${LABEL}.plist"
LOG_DIR="${HOME}/Library/Logs"
STDOUT_LOG="${LOG_DIR}/subgen-webui.log"
STDERR_LOG="${LOG_DIR}/subgen-webui.err.log"

mkdir -p "${SUPPORT_DIR}" "${LAUNCH_AGENTS_DIR}" "${LOG_DIR}"

# Detect if project lives on an external macOS volume (/Volumes/<Name>/...)
WATCH_PATHS_BLOCK=""
if [[ "${PROJECT_DIR}" == /Volumes/* ]]; then
  VOLUME_ROOT="$(echo "${PROJECT_DIR}" | awk -F'/' '{print "/"$2"/"$3}')"
  WATCH_PATHS_BLOCK="    <key>WatchPaths</key>
    <array>
      <string>${VOLUME_ROOT}</string>
    </array>"
fi

# Wrapper script stored on internal disk so launchd works even if an external drive mounts late
cat > "${WRAPPER_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
PROJECT_DIR="${PROJECT_DIR}"
SUBGEN_BIN="\${PROJECT_DIR}/.venv/bin/subgen"

# Wait up to 30 seconds for external drives to finish mounting at login
for _ in \$(seq 1 15); do
  if [[ -x "\${SUBGEN_BIN}" ]]; then
    break
  fi
  sleep 2
done

if [[ ! -x "\${SUBGEN_BIN}" ]]; then
  echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Project directory not mounted (\${PROJECT_DIR}); waiting for drive mount."
  exit 0
fi

cd "\${PROJECT_DIR}"
exec "\${SUBGEN_BIN}" web --host "${HOST}" --port "${PORT}" --no-open
EOF

chmod +x "${WRAPPER_SCRIPT}"

cat > "${PLIST_PATH}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key>
    <string>${LABEL}</string>
    <key>ProgramArguments</key>
    <array>
      <string>/bin/bash</string>
      <string>${WRAPPER_SCRIPT}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
      <key>SuccessfulExit</key>
      <false/>
    </dict>
    <key>ThrottleInterval</key>
    <integer>10</integer>
${WATCH_PATHS_BLOCK}
    <key>StandardOutPath</key>
    <string>${STDOUT_LOG}</string>
    <key>StandardErrorPath</key>
    <string>${STDERR_LOG}</string>
  </dict>
</plist>
EOF

GUI_DOMAIN="gui/$(id -u)"
launchctl bootout "${GUI_DOMAIN}" "${PLIST_PATH}" 2>/dev/null || true
launchctl bootstrap "${GUI_DOMAIN}" "${PLIST_PATH}"
launchctl kickstart -k "${GUI_DOMAIN}/${LABEL}" 2>/dev/null || true

echo "✓ Installed and started SubGen Web UI LaunchAgent (${LABEL})"
echo "  Project:  ${PROJECT_DIR}"
echo "  Web UI:   http://${HOST}:${PORT}"
echo "  Plist:    ${PLIST_PATH}"
echo "  Logs:     ${STDOUT_LOG}"
echo "            ${STDERR_LOG}"
echo ""
echo "To uninstall: bash \"${SCRIPT_DIR}/uninstall_macos.sh\""

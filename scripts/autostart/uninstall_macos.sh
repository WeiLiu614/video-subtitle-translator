#!/usr/bin/env bash
set -euo pipefail

# Stop and remove the macOS launchd LaunchAgent for SubGen Web UI.

LABEL="com.subgen.webui"
PLIST_PATH="${HOME}/Library/LaunchAgents/${LABEL}.plist"
SUPPORT_DIR="${HOME}/Library/Application Support/SubGen"
WRAPPER_SCRIPT="${SUPPORT_DIR}/start_subgen.sh"
GUI_DOMAIN="gui/$(id -u)"

if [[ -f "${PLIST_PATH}" ]]; then
  launchctl bootout "${GUI_DOMAIN}" "${PLIST_PATH}" 2>/dev/null || true
  rm -f "${PLIST_PATH}"
  echo "✓ Unloaded and removed ${PLIST_PATH}"
else
  launchctl bootout "${GUI_DOMAIN}/${LABEL}" 2>/dev/null || true
  echo "LaunchAgent plist not found (${PLIST_PATH}); ensured service is stopped."
fi

if [[ -f "${WRAPPER_SCRIPT}" ]]; then
  rm -f "${WRAPPER_SCRIPT}"
  rmdir "${SUPPORT_DIR}" 2>/dev/null || true
  echo "✓ Removed launcher script ${WRAPPER_SCRIPT}"
fi

echo "Done. SubGen Web UI will no longer start automatically on login."

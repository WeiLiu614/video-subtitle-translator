"""Validation tests for cross-platform auto-start scripts."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTOSTART_DIR = ROOT / "scripts" / "autostart"


def test_autostart_scripts_exist_and_have_valid_syntax():
    expected = [
        "install_macos.sh",
        "uninstall_macos.sh",
        "install_windows.ps1",
        "uninstall_windows.ps1",
    ]
    for name in expected:
        script = AUTOSTART_DIR / name
        assert script.is_file(), f"Missing autostart script: {script}"
        content = script.read_text(encoding="utf-8")
        # Ensure scripts resolve project path dynamically rather than hardcoding machine-specific paths
        assert "/Volumes/Lexar" not in content

    # Verify bash syntax of macOS scripts
    for sh_name in ("install_macos.sh", "uninstall_macos.sh"):
        proc = subprocess.run(
            ["bash", "-n", str(AUTOSTART_DIR / sh_name)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for {sh_name}: {proc.stderr}"

    # Verify Windows PowerShell script does not overwrite built-in read-only $Host variable
    install_ps = (AUTOSTART_DIR / "install_windows.ps1").read_text(encoding="utf-8")
    assert "$BindHost" in install_ps
    assert "[string]$Host" not in install_ps

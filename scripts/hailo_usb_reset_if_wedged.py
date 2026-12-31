#!/usr/bin/env python3
"""Reset a wedged Hailo USB accelerator via USBDEVFS_RESET (stdlib-only).

Never resets a healthy device:
- Under systemd ExecStopPost (--from-systemd): skips immediately on clean exit;
  resets on HAILO_OUT_OF_PHYSICAL_DEVICES (exit 74), OOM/SIGKILL, or when
  `hailortcli scan` fails after a non-zero exit.
- Standalone: checks `hailortcli scan` first and resets only if scan fails
  (unless --force or --exit-code 74 is supplied).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import fcntl
import glob
import os
import subprocess
import sys
import time

# Linux <linux/usbdevice_fs.h>: #define USBDEVFS_RESET _IO('U', 20)
USBDEVFS_RESET = (ord("U") << 8) | 20

# Match ASUS UGen300 (0b05:1d6f) or any Hailo Technologies USB device (1e60:*).
HAILO_USB_MATCHERS: tuple[tuple[str, str | None], ...] = (
    ("0b05", "1d6f"),
    ("1e60", None),
)


def find_hailo_usb_nodes(sysfs_root: str = "/sys/bus/usb/devices") -> list[tuple[str, str, str]]:
    """Return list of (dev_path, vendor, product) for matching Hailo USB devices."""
    found: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for dev_dir in sorted(glob.glob(os.path.join(sysfs_root, "*"))):
        v_path = os.path.join(dev_dir, "idVendor")
        p_path = os.path.join(dev_dir, "idProduct")
        b_path = os.path.join(dev_dir, "busnum")
        d_path = os.path.join(dev_dir, "devnum")
        if not (os.path.isfile(v_path) and os.path.isfile(p_path) and os.path.isfile(b_path) and os.path.isfile(d_path)):
            continue
        try:
            vendor = open(v_path, "r", encoding="utf-8").read().strip().lower()
            product = open(p_path, "r", encoding="utf-8").read().strip().lower()
            matched = any(
                vendor == mv and (mp is None or product == mp)
                for mv, mp in HAILO_USB_MATCHERS
            )
            if not matched:
                continue
            busnum = int(open(b_path, "r", encoding="utf-8").read().strip())
            devnum = int(open(d_path, "r", encoding="utf-8").read().strip())
        except (OSError, ValueError):
            continue
        dev_node = f"/dev/bus/usb/{busnum:03d}/{devnum:03d}"
        if dev_node not in seen:
            seen.add(dev_node)
            found.append((dev_node, vendor, product))
    return found


def hailortcli_scan_ok(timeout_s: float = 5.0) -> bool:
    """Return True iff `hailortcli scan` exits 0 and reports at least one Device."""
    try:
        proc = subprocess.run(
            ["hailortcli", "scan"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and ("Device:" in proc.stdout)


def should_reset(
    *,
    from_systemd: bool = False,
    exit_code: int | None = None,
    force: bool = False,
    env: Mapping[str, str] | None = None,
    scan_fn: Callable[[], bool] = hailortcli_scan_ok,
) -> tuple[bool, str]:
    """Pure policy check: return (do_reset, reason). Never resets healthy devices."""
    if force:
        return True, "forced"

    if from_systemd:
        e = os.environ if env is None else env
        res = e.get("SERVICE_RESULT", "").strip().lower()
        code_kind = e.get("EXIT_CODE", "").strip().lower()
        status = e.get("EXIT_STATUS", "").strip().upper()
        if res == "success" or (code_kind == "exited" and status == "0"):
            return False, "clean systemd exit; skipping USB reset"
        if status == "74":
            return True, "systemd EXIT_STATUS=74 (HAILO_OUT_OF_PHYSICAL_DEVICES)"
        if res == "oom-kill" or status in ("KILL", "9"):
            return True, f"hard kill (SERVICE_RESULT={res or 'unknown'} EXIT_STATUS={status or 'unknown'})"
        if scan_fn():
            return False, f"non-zero exit ({res}/{status}) but hailortcli scan healthy; skipping USB reset"
        return True, f"non-zero exit ({res}/{status}) and hailortcli scan failed"

    if exit_code is not None:
        if exit_code == 0:
            return False, "exit_code=0; skipping USB reset"
        if exit_code == 74:
            return True, "exit_code=74 (HAILO_OUT_OF_PHYSICAL_DEVICES)"
        if scan_fn():
            return False, f"exit_code={exit_code} but hailortcli scan healthy; skipping USB reset"
        return True, f"exit_code={exit_code} and hailortcli scan failed"

    if scan_fn():
        return False, "hailortcli scan healthy; skipping USB reset"
    return True, "hailortcli scan failed"


def usb_reset_node(dev_node: str) -> None:
    """Issue ioctl(USBDEVFS_RESET) on a /dev/bus/usb/BBB/DDD device node."""
    flags = os.O_WRONLY
    try:
        fd = os.open(dev_node, flags)
    except OSError:
        fd = os.open(dev_node, os.O_RDWR)
    try:
        fcntl.ioctl(fd, USBDEVFS_RESET, 0)
    finally:
        os.close(fd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reset wedged Hailo USB accelerator via USBDEVFS_RESET.")
    ap.add_argument("--from-systemd", action="store_true", help="Inspect systemd SERVICE_RESULT/EXIT_STATUS env vars")
    ap.add_argument("--exit-code", type=int, default=None, help="Explicit daemon exit code to evaluate")
    ap.add_argument("--force", action="store_true", help="Force USBDEVFS_RESET regardless of scan status")
    ap.add_argument("--wait-seconds", type=float, default=8.0, help="Seconds to wait for re-enumeration after reset")
    ap.add_argument("--dry-run", action="store_true", help="Log decision without issuing USBDEVFS_RESET")
    args = ap.parse_args(argv)

    do_reset, reason = should_reset(
        from_systemd=args.from_systemd,
        exit_code=args.exit_code,
        force=args.force,
    )
    if not do_reset:
        print(f"[hailo-usb-reset] No-op: {reason}", file=sys.stderr)
        return 0

    nodes = find_hailo_usb_nodes()
    if not nodes:
        print(f"[hailo-usb-reset] Reset needed ({reason}) but no matching Hailo USB device found", file=sys.stderr)
        return 1

    for dev_node, vendor, product in nodes:
        print(f"[hailo-usb-reset] Resetting {dev_node} ({vendor}:{product}) reason={reason}", file=sys.stderr)
        if args.dry_run:
            continue
        try:
            usb_reset_node(dev_node)
        except OSError as exc:
            print(f"[hailo-usb-reset] USBDEVFS_RESET failed on {dev_node}: {exc}", file=sys.stderr)
            return 1

    if args.dry_run:
        return 0

    deadline = time.monotonic() + max(0.0, args.wait_seconds)
    time.sleep(1.0)
    while time.monotonic() < deadline:
        after = find_hailo_usb_nodes()
        if after and hailortcli_scan_ok(timeout_s=3.0):
            desc = ", ".join(f"{n} ({v}:{p})" for n, v, p in after)
            print(f"[hailo-usb-reset] Device recovered: {desc}", file=sys.stderr)
            return 0
        time.sleep(0.5)

    print("[hailo-usb-reset] Warning: device did not pass hailortcli scan before timeout", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

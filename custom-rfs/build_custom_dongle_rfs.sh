#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STOCK_IMG="${STOCK_IMG:-/lib/firmware/hailo/hailo10h_usb/core-image-hailo-hailo10-usb-dongle.ext4}"
OUT_IMG="${OUT_IMG:-${SCRIPT_DIR}/core-image-hailo10-ns-fast.ext4}"
DONGLE_BIN="${SCRIPT_DIR}/ns_fast_dongle"
STAGE="${SCRIPT_DIR}/stage"

# Safety guard: NEVER allow OUT_IMG to point at /lib/firmware
case "$(readlink -f "${OUT_IMG}")" in
    /lib/firmware/*)
        echo "REFUSING to write into /lib/firmware: ${OUT_IMG}" >&2
        exit 1
        ;;
esac

[[ -r "${STOCK_IMG}" ]] || { echo "Missing stock image: ${STOCK_IMG}" >&2; exit 1; }
[[ -x "${DONGLE_BIN}" ]] || { echo "Missing compiled dongle binary: ${DONGLE_BIN}" >&2; exit 1; }

echo "=== 1. Verify ns_fast_dongle ABI <= GLIBC_2.35 & zero libstdc++ ==="
if readelf -d "${DONGLE_BIN}" | grep -q "libstdc++"; then
    echo "ERROR: ns_fast_dongle must not link libstdc++" >&2
    exit 1
fi
BAD_VER=$(readelf -V "${DONGLE_BIN}" | grep -oE "GLIBC_2\.[0-9]+" | sort -Vu | awk -F. '$2 > 35 { print }' || true)
if [[ -n "${BAD_VER}" ]]; then
    echo "ERROR: ns_fast_dongle requires glibc > 2.35: ${BAD_VER}" >&2
    exit 1
fi
echo "ABI OK: $(readelf -V "${DONGLE_BIN}" | grep -oE "GLIBC_2\.[0-9]+" | sort -Vu | tr "\n" " ")"

STOCK_SHA_BEFORE=$(sha256sum "${STOCK_IMG}" | awk '{print $1}')

echo "=== 2. Copy stock ext4 -> ${OUT_IMG} ==="
rm -rf "${STAGE}"
mkdir -p "${STAGE}"
cp -f "${STOCK_IMG}" "${OUT_IMG}"
chmod 0644 "${OUT_IMG}"

echo "=== 3. Extract & patch hailort_usb_setup.sh and hailort_server.sh (preserving stock ffs.hailo) ==="
debugfs -R "dump /usr/bin/hailort_usb_setup.sh ${STAGE}/hailort_usb_setup.sh" "${STOCK_IMG}" >/dev/null 2>&1
debugfs -R "dump /etc/init.d/hailort_server.sh ${STAGE}/hailort_server.sh" "${STOCK_IMG}" >/dev/null 2>&1

python3 - "${STAGE}/hailort_usb_setup.sh" "${STAGE}/hailort_server.sh" << 'PY'
import sys

setup_p, init_p = sys.argv[1], sys.argv[2]

s = open(setup_p).read()

anchor_cfg = r'readonly FFS_MOUNT="/dev/ffs-hailo"'
assert anchor_cfg in s, "FFS_MOUNT anchor not found"
s = s.replace(anchor_cfg, anchor_cfg + r"""
readonly NS_FFS_FUNCTION="ffs.ns_fast"
readonly NS_FFS_DEVICE_NAME="${NS_FFS_FUNCTION#ffs.}"
readonly NS_FFS_MOUNT="/dev/ffs-ns-fast"
readonly NS_DESCRIPTOR_WAIT_TIMEOUT=6""", 1)

anchor_create = r'    ln -sf "functions/${FFS_FUNCTION}" "configs/${CONFIG_NAME}/${FFS_FUNCTION}"'
assert anchor_create in s, "create_functionfs_function anchor not found"
s = s.replace(anchor_create, anchor_create + r"""
    if mkdir -p "functions/${NS_FFS_FUNCTION}" 2>/dev/null || [[ -d "functions/${NS_FFS_FUNCTION}" ]]; then
        rm -f "configs/${CONFIG_NAME}/${NS_FFS_FUNCTION}" 2>/dev/null || true
        ln -sf "functions/${NS_FFS_FUNCTION}" "configs/${CONFIG_NAME}/${NS_FFS_FUNCTION}"
    fi""", 1)

anchor_mount = "    mount -t functionfs \"${FFS_DEVICE_NAME}\" \"${FFS_MOUNT}\" || \\\n        die \"Failed to mount FunctionFS. Check dmesg for details.\""
assert anchor_mount in s, "mount_functionfs anchor not found"
s = s.replace(anchor_mount, anchor_mount + r"""
    mkdir -p "${NS_FFS_MOUNT}"
    if ! mountpoint -q "${NS_FFS_MOUNT}"; then
        mount -t functionfs "${NS_FFS_DEVICE_NAME}" "${NS_FFS_MOUNT}" || \
            log_warn "Failed to mount ${NS_FFS_MOUNT}; continuing with stock ffs.hailo only"
    fi""", 1)

anchor_unmount = r'    rmdir "${FFS_MOUNT}" 2>/dev/null || true'
assert anchor_unmount in s, "unmount_functionfs anchor not found"
s = s.replace(anchor_unmount, anchor_unmount + r"""
    if mountpoint -q "${NS_FFS_MOUNT}" 2>/dev/null; then
        umount -f "${NS_FFS_MOUNT}" 2>/dev/null || umount -l "${NS_FFS_MOUNT}" 2>/dev/null || true
        rmdir "${NS_FFS_MOUNT}" 2>/dev/null || true
    fi""", 1)

anchor_wait = r'    wait_for_descriptors'
assert anchor_wait in s, "wait_for_descriptors call anchor not found"
s = s.replace(anchor_wait, anchor_wait + r"""
    if [[ -L "${GADGET}/configs/${CONFIG_NAME}/${NS_FFS_FUNCTION}" ]]; then
        local ns_elapsed=0
        local ns_ready=0
        while (( ns_elapsed < NS_DESCRIPTOR_WAIT_TIMEOUT )); do
            if [[ -e "${NS_FFS_MOUNT}/ep1" ]] && [[ -e "${NS_FFS_MOUNT}/ep2" ]]; then
                log_info "NS_FAST FFS Descriptors written, Interface 5 ready"
                ns_ready=1
                break
            fi
            sleep "${DESCRIPTOR_WAIT_INTERVAL}"
            ns_elapsed=$((ns_elapsed + 1))
        done
        if [[ "${ns_ready}" -eq 0 ]]; then
            log_warn "NS_FAST descriptors not ready; unlinking ${NS_FFS_FUNCTION} so stock ffs.hailo still binds"
            rm -f "${GADGET}/configs/${CONFIG_NAME}/${NS_FFS_FUNCTION}" 2>/dev/null || true
        fi
    fi""", 1)

anchor_rm = r'        rmdir "functions/${FFS_FUNCTION}" 2>/dev/null || true'
assert anchor_rm in s, "remove_functionfs_function anchor not found"
s = s.replace(anchor_rm, anchor_rm + r"""
        rm -f "configs/${CONFIG_NAME}/${NS_FFS_FUNCTION}" 2>/dev/null || true
        rmdir "functions/${NS_FFS_FUNCTION}" 2>/dev/null || true""", 1)

open(setup_p, "w").write(s)

init = open(init_p).read()
anchor_usb = """hrt_server_setup_usb () {
    /usr/bin/hailort_usb_setup.sh setup"""
assert anchor_usb in init, "hrt_server_setup_usb anchor not found"
init = init.replace(anchor_usb, anchor_usb + r"""
    if [ -x /usr/bin/ns_fast_dongle ] && [ -e /dev/ffs-ns-fast/ep0 ]; then
        bash -c "while true; do /usr/bin/ns_fast_dongle /dev/ffs-ns-fast; sleep 1; done &"
    fi""", 1)

anchor_stop = r"""    local pids=`pgrep -f $HRT_SERVER_BIN`"""
assert anchor_stop in init, "hrt_server_stop anchor not found"
init = init.replace(anchor_stop, r"""    pkill -f /usr/bin/ns_fast_dongle > /dev/null 2>&1 || true
""" + anchor_stop, 1)

open(init_p, "w").write(init)
PY

bash -n "${STAGE}/hailort_usb_setup.sh"
bash -n "${STAGE}/hailort_server.sh"
echo "Patched scripts passed bash -n syntax check."

echo "=== 4. Inject ns_fast_dongle + patched scripts into ${OUT_IMG} via debugfs -w ==="
debugfs -w "${OUT_IMG}" << DBG >/dev/null
rm /usr/bin/ns_fast_dongle
write ${DONGLE_BIN} /usr/bin/ns_fast_dongle
set_inode_field /usr/bin/ns_fast_dongle mode 0100755
set_inode_field /usr/bin/ns_fast_dongle uid 0
set_inode_field /usr/bin/ns_fast_dongle gid 0
rm /usr/bin/hailort_usb_setup.sh
write ${STAGE}/hailort_usb_setup.sh /usr/bin/hailort_usb_setup.sh
set_inode_field /usr/bin/hailort_usb_setup.sh mode 0100755
set_inode_field /usr/bin/hailort_usb_setup.sh uid 0
set_inode_field /usr/bin/hailort_usb_setup.sh gid 0
rm /etc/init.d/hailort_server.sh
write ${STAGE}/hailort_server.sh /etc/init.d/hailort_server.sh
set_inode_field /etc/init.d/hailort_server.sh mode 0100755
set_inode_field /etc/init.d/hailort_server.sh uid 0
set_inode_field /etc/init.d/hailort_server.sh gid 0
DBG

echo "=== 5. Verify ext4 integrity with e2fsck -fn ==="
e2fsck -fn "${OUT_IMG}"

echo "=== 6. Verify injected & stock files via debugfs ==="
for p in /usr/bin/ns_fast_dongle /usr/bin/hailort_usb_setup.sh /etc/init.d/hailort_server.sh /usr/bin/hailort_server /usr/lib/libhailort.so.5.3.0; do
    echo "--- stat $p ---"
    debugfs -R "stat $p" "${OUT_IMG}" 2>/dev/null | grep -E "Inode:|Mode:|User:|Size:"
done

echo "=== 7. Verify stock firmware untouched ==="
STOCK_SHA_AFTER=$(sha256sum "${STOCK_IMG}" | awk '{print $1}')
OUT_SHA=$(sha256sum "${OUT_IMG}" | awk '{print $1}')
if [[ "${STOCK_SHA_BEFORE}" != "${STOCK_SHA_AFTER}" ]]; then
    echo "CRITICAL: stock image SHA changed!" >&2
    exit 1
fi
echo "STOCK_IMG untouched SHA256=${STOCK_SHA_AFTER}"
echo "OUT_IMG   verified  SHA256=${OUT_SHA} size=$(stat -c %s "${OUT_IMG}")"

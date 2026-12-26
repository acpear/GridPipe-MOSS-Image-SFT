#!/usr/bin/env bash
# setup_nsight_permissions.sh
#
# Enable NVIDIA Nsight Systems / Nsight Compute for a normal Linux user on
# NVIDIA driver R610+.
#
# R610+ exposes profiling permissions as per-capability device nodes under
# /dev/nvidia-caps. Read access to profiler-device, profiler-context, and
# trace-device grants profiling and tracing to the selected user. The --legacy
# path uses the modprobe setting for drivers without this interface.
#
# Default mode (no reboot):
#   - install /etc/sysctl.d/99-nsight-systems.conf (perf_event_paranoid=1)
#   - create the NVIDIA capability device nodes
#   - grant the chosen user/group (or all users) read ACLs
#   - set DeviceFileModify: 0 so nvidia-modprobe does not later overwrite ACLs
#   - install a tiny /usr/local/sbin/nvidia-profiling-grant helper and a udev
#     rule so the ACLs are re-applied on every boot when nvidia_drm loads
#
# Usage:
#   sudo ./setup_nsight_permissions.sh                 # grant to $SUDO_USER
#   sudo ./setup_nsight_permissions.sh --user "$USER"
#   sudo ./setup_nsight_permissions.sh --group G
#   sudo ./setup_nsight_permissions.sh --all
#   sudo ./setup_nsight_permissions.sh --no-persist    # current boot only
#   sudo ./setup_nsight_permissions.sh --legacy        # modprobe fallback; reboot
#   ./setup_nsight_permissions.sh --check              # read-only status
#
# After applying, test:
#   ncu --target-processes all --launch-count 1 <your-cuda-program>
#   nsys profile --trace=cuda,nvtx,osrt -o /tmp/test .venv/bin/python bench.py ...
#
# Official references:
#   https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters
#   https://docs.nvidia.com/nsight-systems/InstallationGuide/
set -euo pipefail

CAPS=(profiler-device profiler-context trace-device)
SYSCTL_FILE=/etc/sysctl.d/99-nsight-systems.conf
HELPER=/usr/local/sbin/nvidia-profiling-grant
GRANT_CONF=/etc/nvidia-profiling-grant.conf
UDEV_RULE=/etc/udev/rules.d/70-nvidia-profiling.rules
MODPROBE_FILE=/etc/modprobe.d/99-nvidia-profiling.conf

CHECK=0
LEGACY=0
PERSIST=1
GRANT_KIND=""
GRANT_TARGET=""

usage() {
    sed -n '2,38p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "error: $*" >&2
    exit 1
}

log() {
    printf '%s\n' "$*"
}

is_root() {
    [[ ${EUID:-$(id -u)} -eq 0 ]]
}

require_root() {
    is_root || die "must run as root (try: sudo $0 ...)"
}

driver_version() {
    awk -F'  ' '/^NVRM version:/{print $2; exit}' /proc/driver/nvidia/version 2>/dev/null || true
}

rm_profiling_admin() {
    awk -F': ' '/^RmProfilingAdminOnly:/{print $2; exit}' /proc/driver/nvidia/params 2>/dev/null || true
}

perf_paranoid_ok() {
    local val
    val=$(sysctl -n kernel.perf_event_paranoid 2>/dev/null || cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo 99)
    [[ "$val" -le 2 ]]
}

capability_supported() {
    [[ -r /proc/driver/nvidia-caps/sys-minors && -r /proc/driver/nvidia/capabilities/profiler-device ]]
}

cap_minor() {
    awk -v c="$1" '$1==c {print $2; exit}' /proc/driver/nvidia-caps/sys-minors 2>/dev/null || true
}

# Returns 0 if the grant target can read the capability node.
target_can_read() {
    local node="$1"
    case "$GRANT_KIND" in
        user)
            if is_root && id -u "$GRANT_TARGET" >/dev/null 2>&1; then
                if command -v runuser >/dev/null 2>&1; then
                    runuser -u "$GRANT_TARGET" -- test -r "$node" 2>/dev/null
                    return $?
                fi
            elif [[ "$(id -un)" == "$GRANT_TARGET" ]]; then
                test -r "$node"
                return $?
            fi
            getfacl -p "$node" 2>/dev/null | grep -qE "^user:${GRANT_TARGET}:r"
            ;;
        group)
            if [[ "$(id -un)" != "root" ]] && id -nG 2>/dev/null | tr ' ' '\n' | grep -qx "$GRANT_TARGET"; then
                test -r "$node"
                return $?
            fi
            getfacl -p "$node" 2>/dev/null | grep -qE "^group:${GRANT_TARGET}:r"
            ;;
        all)
            if is_root; then
                local mode
                mode=$(stat -c '%A' "$node" 2>/dev/null || true)
                [[ ${mode:7:1} == r ]]
            else
                test -r "$node"
            fi
            ;;
        *)
            return 1
            ;;
    esac
}

apply_cap_acl() {
    local node="$1"
    case "$GRANT_KIND" in
        user)  setfacl -m "u:${GRANT_TARGET}:r" "$node" ;;
        group) setfacl -m "g:${GRANT_TARGET}:r" "$node" ;;
        all)   chmod a+r "$node" ;;
        *) die "internal error: no grant target" ;;
    esac
}

install_sysctl() {
    install -d /etc/sysctl.d
    local tmp
    tmp=$(mktemp)
    cat > "$tmp" <<'SYSCTL'
# Nsight Systems CPU sampling requires perf_event_paranoid <= 2;
# 1 is also what the nsys diagnostic suggests.
kernel.perf_event_paranoid = 1
SYSCTL
    install -m 0644 "$tmp" "$SYSCTL_FILE"
    rm -f "$tmp"

    if command -v sysctl >/dev/null 2>&1; then
        sysctl -w kernel.perf_event_paranoid=1 >/dev/null
    else
        printf '1\n' > /proc/sys/kernel/perf_event_paranoid
    fi
    local val
    val=$(sysctl -n kernel.perf_event_paranoid 2>/dev/null || cat /proc/sys/kernel/perf_event_paranoid)
    [[ "$val" -le 2 ]] || die "perf_event_paranoid is $val; Nsight Systems needs <= 2"
    log "OK  perf_event_paranoid=$val (persisted in $SYSCTL_FILE)"
}

install_grant_persistence() {
    install -d "$(dirname "$HELPER")" /etc/udev/rules.d

    cat > "$GRANT_CONF" <<EOF
# Managed by setup_nsight_permissions.sh
GRANT_KIND='${GRANT_KIND}'
GRANT_TARGET='${GRANT_TARGET}'
EOF
    chmod 0644 "$GRANT_CONF"

    cat > "$HELPER" <<'HELPER'
#!/bin/sh
# Generated by setup_nsight_permissions.sh.
# Re-apply NVIDIA R610+ profiling capability ACLs after nvidia_drm loads.
set -eu
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
[ -r /proc/driver/nvidia/capabilities/profiler-device ] || exit 0
[ -r /etc/nvidia-profiling-grant.conf ] || exit 0
. /etc/nvidia-profiling-grant.conf

for cap in profiler-device profiler-context trace-device; do
    file="/proc/driver/nvidia/capabilities/$cap"
    [ -r "$file" ] || continue

    # Ensure the device node exists. If DeviceFileModify was already 0, allow
    # this one creation attempt by flipping it to 1, then set it back to 0.
    nvidia-modprobe -f "$file" >/dev/null 2>&1 || true
    minor=$(awk -v c="$cap" '$1==c {print $2; exit}' /proc/driver/nvidia-caps/sys-minors 2>/dev/null || true)
    [ -n "${minor:-}" ] || continue
    node="/dev/nvidia-caps/nvidia-cap$minor"
    if [ ! -e "$node" ]; then
        printf 'DeviceFileModify: 1\n' > "$file" 2>/dev/null || true
        nvidia-modprobe -f "$file" >/dev/null 2>&1 || true
    fi
    [ -e "$node" ] || continue

    case "${GRANT_KIND:-}" in
        user)  setfacl -m "u:${GRANT_TARGET}:r" "$node" || true ;;
        group) setfacl -m "g:${GRANT_TARGET}:r" "$node" || true ;;
        all)   chmod a+r "$node" || true ;;
        *)     exit 0 ;;
    esac
    printf 'DeviceFileModify: 0\n' > "$file" 2>/dev/null || true
done
HELPER
    chmod 0755 "$HELPER"

    cat > "$UDEV_RULE" <<'UDEV'
# Re-apply NVIDIA R610+ profiling capability ACLs after the kernel module loads.
# The matching event is the same one nvidia-utils' 60-nvidia.rules uses.
ACTION=="add", SUBSYSTEM=="module", KERNEL=="nvidia_drm", RUN+="/usr/local/sbin/nvidia-profiling-grant"
UDEV
    chmod 0644 "$UDEV_RULE"

    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules >/dev/null 2>&1 || true
    fi
    log "OK  installed $HELPER, $GRANT_CONF and $UDEV_RULE (persistent)"
}

apply_capabilities() {
    require_root
    capability_supported || die "R610+ capability interface not found; use --legacy"
    command -v nvidia-modprobe >/dev/null 2>&1 || die "nvidia-modprobe not found"
    if [[ "$GRANT_KIND" != all ]]; then
        command -v setfacl >/dev/null 2>&1 || die "setfacl not found (install the acl package)"
    fi

    local granted=0
    local cap cap_file minor node
    for cap in "${CAPS[@]}"; do
        cap_file="/proc/driver/nvidia/capabilities/$cap"
        [[ -r "$cap_file" ]] || continue

        nvidia-modprobe -f "$cap_file" >/dev/null 2>&1 || true
        minor=$(cap_minor "$cap")
        [[ -n "$minor" ]] || { log "WARN no sys-minors entry for $cap"; continue; }
        node="/dev/nvidia-caps/nvidia-cap$minor"

        if [[ ! -e "$node" ]]; then
            printf 'DeviceFileModify: 1\n' > "$cap_file" 2>/dev/null || true
            nvidia-modprobe -f "$cap_file" >/dev/null 2>&1 || true
        fi
        if [[ ! -e "$node" ]]; then
            log "WARN capability node missing: $node"
            continue
        fi

        apply_cap_acl "$node"
        printf 'DeviceFileModify: 0\n' > "$cap_file" 2>/dev/null || \
            log "WARN could not write DeviceFileModify for $cap"
        log "OK  $cap -> $node  (grant $GRANT_KIND ${GRANT_TARGET:-all})"
        granted=$((granted + 1))
    done
    [[ "$granted" -gt 0 ]] || die "no profiling capability node was granted"

    if [[ "$PERSIST" -eq 1 ]]; then
        install_grant_persistence
    else
        log "NOTE current-boot only (--no-persist); ACLs will reset at reboot"
    fi
}

write_legacy_modprobe() {
    install -d /etc/modprobe.d
    cat > "$MODPROBE_FILE" <<'MODPROBE'
# Enable non-admin profiling through the modprobe fallback.
# On R610+ the /dev/nvidia-caps capability method is preferred.
options nvidia NVreg_RestrictProfilingToAdminUsers=0
MODPROBE
    chmod 0644 "$MODPROBE_FILE"
}

rebuild_initramfs() {
    if command -v mkinitcpio >/dev/null 2>&1 && [[ -f /etc/mkinitcpio.conf ]]; then
        log "rebuilding initramfs (mkinitcpio -P) so the modprobe option is embedded if nvidia is in the initramfs..."
        mkinitcpio -P >/dev/null
    elif command -v update-initramfs >/dev/null 2>&1; then
        log "rebuilding initramfs (update-initramfs -u -k all)..."
        update-initramfs -u -k all >/dev/null
    elif command -v dracut >/dev/null 2>&1; then
        log "rebuilding initramfs (dracut --regenerate-all -f)..."
        dracut --regenerate-all -f >/dev/null
    else
        log "WARN no known initramfs tool; if nvidia is loaded from initramfs, rebuild it manually"
    fi
}

apply_legacy() {
    require_root
    write_legacy_modprobe
    rebuild_initramfs
    log "OK  wrote $MODPROBE_FILE (legacy NVreg_RestrictProfilingToAdminUsers=0)"
    log "REBOOT required if RmProfilingAdminOnly remains 1."
    log "Immediate workaround without reboot: run 'sudo ncu ...' (root can profile now)."
}

print_check() {
    log "== Profiling environment check =="
    log "host: $(uname -n)   kernel: $(uname -r)   user: $(id -un)"
    log "driver: $(driver_version)   nvidia-open: $(pacman -Q nvidia-open 2>/dev/null | awk '{print $2}' || true)"
    log "RmProfilingAdminOnly: $(rm_profiling_admin)   (1 is OK on R610+ when capabilities grant access)"
    log "perf_event_paranoid: $(sysctl -n kernel.perf_event_paranoid 2>/dev/null || true)   kptr_restrict: $(sysctl -n kernel.kptr_restrict 2>/dev/null || true)"
    log "grant target: $GRANT_KIND ${GRANT_TARGET}"
    log "sysctl file: $SYSCTL_FILE  $( [[ -f $SYSCTL_FILE ]] && echo present || echo missing )"
    log "persistence: helper $( [[ -x $HELPER ]] && echo present || echo missing ), udev rule $( [[ -f $UDEV_RULE ]] && echo present || echo missing )"
    log ""

    local ncu_ready=0
    if capability_supported; then
        local cap cap_file minor node mode modify
        for cap in "${CAPS[@]}"; do
            cap_file="/proc/driver/nvidia/capabilities/$cap"
            [[ -r "$cap_file" ]] || continue
            minor=$(cap_minor "$cap")
            [[ -n "$minor" ]] || continue
            node="/dev/nvidia-caps/nvidia-cap$minor"
            mode=$(stat -c '%A' "$node" 2>/dev/null || echo missing)
            modify=$(awk '/DeviceFileModify/{print $2; exit}' "$cap_file" 2>/dev/null || true)
            if [[ -e "$node" ]] && target_can_read "$node"; then
                log "capability $cap: node=$node  mode=$mode  modify=${modify:-?}  readable_by_target=YES"
                [[ "$cap" == profiler-device ]] && ncu_ready=1
            else
                log "capability $cap: node=$node  mode=$mode  modify=${modify:-?}  readable_by_target=NO"
            fi
        done
    else
        log "R610+ capability interface NOT present (legacy modprobe path only)"
    fi

    log ""
    log "ncu permission ready: $([[ $ncu_ready -eq 1 ]] && echo YES || echo NO)"
    log "nsys perf sampling ready: $(perf_paranoid_ok && echo YES || echo NO)"
    if [[ -f "$MODPROBE_FILE" ]]; then
        log "legacy modprobe file present: $MODPROBE_FILE"
    fi
    log "tools: ncu=$(ncu --version 2>/dev/null | awk '/^Version /{print $2}' || true)  nsys=$(nsys --version 2>/dev/null || true)"
    log ""
    log "Test (as ${GRANT_TARGET:-target user}):"
    log "  ncu --target-processes all --launch-count 1 --set basic <cuda-program>"
    log "  nsys profile --trace=cuda,nvtx,osrt --sample=process-tree -o /tmp/nsys_test <cuda-program>"
}

# ---------------------------------------------------------------- arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check) CHECK=1; shift ;;
        --legacy) LEGACY=1; shift ;;
        --no-persist) PERSIST=0; shift ;;
        --user|--group)
            [[ -z "$GRANT_KIND" ]] || die "--user/--group/--all may be given only once"
            [[ $# -ge 2 ]] || die "$1 needs a value"
            GRANT_KIND="${1#--}"
            GRANT_TARGET="$2"
            shift 2
            ;;
        --all)
            [[ -z "$GRANT_KIND" ]] || die "--user/--group/--all may be given only once"
            GRANT_KIND=all
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

# Default target: the user who invoked sudo, else the current user.
if [[ -z "$GRANT_KIND" ]]; then
    if [[ -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]]; then
        GRANT_KIND=user
        GRANT_TARGET="$SUDO_USER"
    elif [[ "$(id -u)" -ne 0 ]]; then
        GRANT_KIND=user
        GRANT_TARGET="$(id -un)"
    elif [[ "$CHECK" -eq 1 ]]; then
        GRANT_KIND=user
        GRANT_TARGET="$(id -un)"
    else
        die "run with sudo from a normal user, or specify --user USER / --group GROUP / --all"
    fi
fi

case "$GRANT_KIND" in
    user)
        id -u "$GRANT_TARGET" >/dev/null 2>&1 || die "no such user: $GRANT_TARGET"
        ;;
    group)
        getent group "$GRANT_TARGET" >/dev/null 2>&1 || die "no such group: $GRANT_TARGET"
        ;;
    all)
        GRANT_TARGET=""
        ;;
    *)
        die "invalid grant kind: $GRANT_KIND"
        ;;
esac
if [[ "$GRANT_KIND" != all ]]; then
    [[ "$GRANT_TARGET" =~ ^[A-Za-z0-9._-]+$ ]] || die "unsafe user/group name for helper config: $GRANT_TARGET"
fi

# ---------------------------------------------------------------- main
if [[ "$CHECK" -eq 1 ]]; then
    print_check
    exit 0
fi

require_root
if [[ "$LEGACY" -eq 0 ]] && ! capability_supported; then
    log "R610+ capability interface not found; falling back to legacy modprobe method."
    LEGACY=1
fi

install_sysctl
if [[ "$LEGACY" -eq 1 ]]; then
    apply_legacy
else
    apply_capabilities
fi

log ""
log "Done.  Current status:"
if [[ "$LEGACY" -eq 0 ]]; then
    log "  RmProfilingAdminOnly may remain 1; capability ACLs are what grant access on R610+."
    log "  Re-check with: $0 --check"
    log "  If you want an immediate root-run ncu without changing settings: sudo ncu ..."
else
    log "  RmProfilingAdminOnly: $(rm_profiling_admin) after reboot should become 0."
    log "  Re-check after reboot with: $0 --check"
fi

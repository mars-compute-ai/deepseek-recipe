#!/bin/bash
# Checks entrypoint.sh's detect_roce_gid_index on fake /sys/class/infiniband trees: the value a caller captures with
# $(...) must be the bare index (or nothing), whatever the function logs. Then resolve_nccl_ib_gid_index, which turns
# NCCL_IB_GID_INDEX=auto into that index, keeps a number set by docker run, and sets nothing for a non-number.
#   bash deploy/dsv41flash/test_gid_detect.sh
set -uo pipefail
here=$(dirname "$(readlink -f "$0")")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# the entrypoint's log() and the function under test, nothing else of it
eval "$(sed -n '/^log() {/,/^}/p; /^detect_roce_gid_index() {/,/^}/p; /^resolve_nccl_ib_gid_index() {/,/^}/p' "$here/entrypoint.sh")"

num_failed=0

add_port() {
    # $1 tree, $2 device, $3 link layer; then index:type:gid triples (type v1 or v2)
    local port=$1/$2/ports/1 layer=$3 entry index kind gid
    shift 3
    mkdir -p "$port/gids" "$port/gid_attrs/types"
    echo "$layer" > "$port/link_layer"
    for entry in "$@"; do
        IFS=: read -r index kind gid <<< "$entry"
        echo "$gid" > "$port/gids/$index"
        [ "$kind" = v2 ] && echo "RoCE v2" > "$port/gid_attrs/types/$index" || echo "IB/RoCE v1" > "$port/gid_attrs/types/$index"
    done
}

expect() {
    # $1 case name, $2 tree, $3 expected captured value
    local got
    got=$(detect_roce_gid_index "$2" 2>/dev/null)
    if [ "$got" = "$3" ]; then
        echo "PASS $1: '$got'"
    else
        echo "FAIL $1: expected '$3', captured '$got'"
        num_failed=$((num_failed + 1))
    fi
}

ZERO=0000.0000.0000.0000.0000.0000.0000.0000
# ':' separates the triple, so GIDs are written with '.' and turned back here
fix() { find "$1" -path '*/gids/*' -type f -exec sed -i 's/\./:/g' {} +; }

# spheron-b300: one VF, IPv4-mapped RoCE v2 at 4, index 3 empty
t=$work/spheron
add_port "$t" rocep6s0 Ethernet "0:v1:fe80.0000.0000.0000.f816.3eff.fe27.e15f" "1:v2:fe80.0000.0000.0000.f816.3eff.fe27.e15f" \
    "2:v1:0000.0000.0000.0000.0000.ffff.0a00.006d" "3:v1:$ZERO" "4:v2:0000.0000.0000.0000.0000.ffff.0a00.006d"
add_port "$t" ibp7s0 InfiniBand "0:v1:fe80.0000.0000.0000.7425.5403.0086.bc6d"
fix "$t"
expect spheron "$t" 4

# netpreme-0: RoCE ports with no IPv4-mapped GID, a global IPv6 RoCE v2 at 3
t=$work/netpreme
for dev in mlx5_0 mlx5_1; do
    add_port "$t" $dev Ethernet "0:v1:fe80.0000.0000.0000.0000.0000.0000.0001" "1:v2:fe80.0000.0000.0000.0000.0000.0000.0001" \
        "2:v1:fd03.0000.0000.0000.0000.0000.0000.0001" "3:v2:fd03.0000.0000.0000.0000.0000.0000.0001"
done
fix "$t"
expect netpreme "$t" 3

# InfiniBand only: NCCL's default
t=$work/ib
add_port "$t" mlx5_0 InfiniBand "0:v1:fe80.0000.0000.0000.0000.0000.0000.0001"
fix "$t"
expect infiniband_only "$t" ""

# ports that disagree: the majority wins
t=$work/mixed
add_port "$t" a Ethernet "3:v2:0000.0000.0000.0000.0000.ffff.0a00.0001"
add_port "$t" b Ethernet "3:v2:0000.0000.0000.0000.0000.ffff.0a00.0002"
add_port "$t" c Ethernet "5:v2:0000.0000.0000.0000.0000.ffff.0a00.0003"
fix "$t"
expect majority "$t" 3

# a tie: the smallest index, in whichever order the ports are listed
t=$work/tie
add_port "$t" a Ethernet "5:v2:0000.0000.0000.0000.0000.ffff.0a00.0001"
add_port "$t" b Ethernet "3:v2:0000.0000.0000.0000.0000.ffff.0a00.0002"
add_port "$t" c Ethernet "3:v2:0000.0000.0000.0000.0000.ffff.0a00.0003"
add_port "$t" d Ethernet "5:v2:0000.0000.0000.0000.0000.ffff.0a00.0004"
add_port "$t" e Ethernet "12:v2:0000.0000.0000.0000.0000.ffff.0a00.0005"
fix "$t"
expect tie_smallest "$t" 3

# no RDMA device at all
expect no_devices "$work/none" ""

expect_resolved() {
    # $1 case name, $2 NCCL_IB_GID_INDEX before ("" unset), $3 tree, $4 expected after ("" unset), $5 log text expected
    local out after
    out=$(
        if [ -n "$2" ]; then export NCCL_IB_GID_INDEX=$2; else unset NCCL_IB_GID_INDEX; fi
        resolve_nccl_ib_gid_index "$3" 2>&1
        echo "AFTER=${NCCL_IB_GID_INDEX-<unset>}"
    )
    after=$(sed -n 's/^AFTER=//p' <<< "$out")
    if [ "$after" = "${4:-<unset>}" ] && grep -q -- "$5" <<< "$out"; then
        echo "PASS $1: NCCL_IB_GID_INDEX=$after"
    else
        echo "FAIL $1: expected '${4:-<unset>}' and a log with '$5', got '$after':"; sed 's/^/    /' <<< "$out"
        num_failed=$((num_failed + 1))
    fi
}

expect_resolved resolve_auto auto "$work/spheron" 4 "(detected)"
expect_resolved resolve_number_kept 7 "$work/spheron" 7 "(as set)"
expect_resolved resolve_no_roce auto "$work/ib" "" "no RoCE v2 GID"
expect_resolved resolve_unset "" "$work/spheron" "" ""

# a detection that gives something other than a number (stubbed): nothing set, a warning
detect_roce_gid_index() { printf '%s\n' "[log] index 4" 4; }
expect_resolved resolve_not_a_number auto "$work/spheron" "" "WARNING"

[ "$num_failed" -eq 0 ] && echo "ALL PASS" || { echo "$num_failed FAILED"; exit 1; }

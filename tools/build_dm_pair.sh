#!/usr/bin/env bash
# Build the patched ABI in an isolated source tree. No sudo or device access.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
source_dir="${MOTORBRIDGE_SOURCE:-$project/external/motorbridge}"
commit=082cbb8c36dfdc8fbf9baa4cc02c5992ab0dc2ad
if (( $# > 1 )) || [[ ${1:-} != '' && $1 != --check ]]; then
    echo 'Usage: bash tools/build_dm_pair.sh [--check]' >&2
    exit 2
fi
if ! git -C "$source_dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
    echo "Missing MotorBridge v0.5.0 ($commit) in $source_dir. See docs/dm_motorbridge_build.md." >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
git -C "$source_dir" archive "$commit" | tar -x -C "$work"
cd "$work"
patch --batch --forward --fuzz=0 -p1 < "$project/tools/motorbridge_pair.patch"
# Reference hashes of the three files after the original three patches.
sha256sum --check - <<'HASHES'
a94b4167af6f0f49ac3a1aaf392a36c99c70c6fe9699407c91e6046428e8aa8a  motor_vendors/damiao/src/motor.rs
799e2d2aac113f55bb57635a22d2c55bc42a7fbd64088020c2bed2ed1e9af08d  motor_abi/src/state_ffi.rs
0f20af528950f65666859dffac0a0a4c29fab77b653e257b086be89575ddda6b  motor_core/src/dm_serial.rs
HASHES
if [[ ${1:-} == --check ]]; then
    echo "MotorBridge patch verified. No compilation or installation."
    exit 0
fi

rustc --version
export CARGO_TARGET_DIR="$work/target"
export RUSTFLAGS="--remap-path-prefix=$work=/build/dm-pair"
cargo build --locked --release -p motor_abi
lib="$CARGO_TARGET_DIR/release/libmotor_abi.so"
nm -D --defined-only "$lib" > "$work/symbols"
for symbol in rebot_dm_state_age rebot_dm_serial_counts rebot_dm_frame_pair rebot_dm_frame_pair_v2; do
    grep -E " T ${symbol}$" "$work/symbols"
done
dest="$project/.local/dm_pair"
mkdir -p "$dest"
install -m 755 "$lib" "$dest/libmotor_abi.so.new"
mv -f "$dest/libmotor_abi.so.new" "$dest/libmotor_abi.so"
sha256sum "$dest/libmotor_abi.so"

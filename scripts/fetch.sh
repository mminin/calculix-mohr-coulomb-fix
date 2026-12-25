#!/bin/sh
# Fetch the pinned CalculiX sources (see UPSTREAM) into _work/<target>/upstream,
# with src/ and test/ side by side for both targets, and SPOOLES into _work/.
set -eu
USAGE_EXTRA=
. "$(dirname "$0")/common.sh"
target_arg "$@"

cache_reject() {
    echo "invalid source cache $1: $2" >&2
    echo "Move that directory aside (preserving any local work), then rerun scripts/fetch.sh $target." >&2
    exit 1
}

# Record the pins and original extracted files only after extraction succeeds.
# Later build products may be added without invalidating the source manifest.
record_archive() (
    cd "$1"
    find . -type f ! -name '.fetch-*' -print0 | sort -z | xargs -0 sha256sum > .fetch-files.sha256
    printf '%s\n' "$2" > .fetch-pins
)

check_archive() {
    [ -f "$1/.fetch-pins" ] && [ "$(cat "$1/.fetch-pins")" = "$2" ] ||
        cache_reject "$1" "missing or mismatched pin record"
    [ -s "$1/.fetch-files.sha256" ] || cache_reject "$1" "missing source manifest"
    (cd "$1" && sha256sum -c --quiet .fetch-files.sha256) ||
        cache_reject "$1" "extracted source files changed or are incomplete"
}

ccx_pins="$(pin ccx-2.21-src 3)
$(pin ccx-2.21-test 3)"
spooles_pin=$(pin spooles-2.2 3)
src=$WORK/$target/upstream
if [ -d "$src" ]; then
    case $target in
        master)
            [ -d "$src/.git" ] || cache_reject "$src" "not a fetched Git checkout"
            [ "$(git -C "$src" rev-parse HEAD)" = "$(pin ccx-master 3)" ] ||
                cache_reject "$src" "HEAD does not match UPSTREAM"
            [ -z "$(git -C "$src" status --porcelain)" ] ||
                cache_reject "$src" "Git checkout has local changes" ;;
        2.21) check_archive "$src" "$ccx_pins" ;;
    esac
    echo "validated source cache $src"
else
    tmp=$WORK/$target/fetch.tmp
    rm -rf "$tmp"; mkdir -p "$tmp"
    case $target in
        master)
            git -C "$tmp" init -q
            git -C "$tmp" fetch -q --depth 1 "$(pin ccx-master 2)" "$(pin ccx-master 3)"
            git -C "$tmp" checkout -q FETCH_HEAD
            mv "$tmp" "$src" ;;
        2.21)
            download ccx-2.21-src
            download ccx-2.21-test
            tar xjf "$WORK/dl/ccx_2.21.src.tar.bz2" -C "$tmp"
            tar xjf "$WORK/dl/ccx_2.21.test.tar.bz2" -C "$tmp"
            [ -f "$tmp/CalculiX/ccx_2.21/src/mohrcoulomb.f" ] &&
                [ -f "$tmp/CalculiX/ccx_2.21/test/compare" ] ||
                cache_reject "$tmp" "CalculiX archive layout is incomplete"
            record_archive "$tmp/CalculiX/ccx_2.21" "$ccx_pins"
            mv "$tmp/CalculiX/ccx_2.21" "$src"
            rm -rf "$tmp" ;;
    esac
    echo "fetched $target into $src"
fi

if [ -d "$WORK/SPOOLES.2.2" ]; then
    check_archive "$WORK/SPOOLES.2.2" "$spooles_pin"
else
    download spooles-2.2
    tmp=$WORK/spooles-fetch.tmp
    rm -rf "$tmp"; mkdir -p "$tmp"
    tar xzf "$WORK/dl/spooles.2.2.tgz" -C "$tmp"
    [ -f "$tmp/makefile" ] || cache_reject "$tmp" "SPOOLES archive layout is incomplete"
    record_archive "$tmp" "$spooles_pin"
    mv "$tmp" "$WORK/SPOOLES.2.2"
    echo "fetched SPOOLES into $WORK/SPOOLES.2.2"
fi

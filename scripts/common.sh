# Shared by the scripts in this directory; sourced, not run.

ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$ROOT/_work
INSTALL=$ROOT/_install

# pin NAME FIELD: field 2 of UPSTREAM is the URL, field 3 the commit or sha256
pin() {
    awk -v n="$1" -v f="$2" '$1 == n { print $f }' "$ROOT/UPSTREAM"
}

target_arg() {
    case "${1:-}" in
        master|2.21) target=$1 ;;
        *) echo "usage: $(basename "$0") master|2.21 $USAGE_EXTRA" >&2; exit 2 ;;
    esac
}

# download NAME: fetch a pinned tarball into _work/dl and check its sha256
download() {
    url=$(pin "$1" 2)
    file=$WORK/dl/${url##*/}
    mkdir -p "$WORK/dl"
    if [ ! -f "$file" ]; then
        echo "downloading $url"
        curl -fsSL -o "$file.part" "$url"
        mv "$file.part" "$file"
    fi
    echo "$(pin "$1" 3)  $file" | sha256sum -c --quiet || {
        echo "checksum mismatch: $file (delete it to download again)" >&2; exit 1; }
}

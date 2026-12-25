#!/bin/sh
# Apply the series to fresh upstream copies: 0001-0023 without and with 0022, then 0026.
R=$HOME/work/issue025_stabilize
for t in 2.21 master; do
  for with in no yes; do
    d=$R/applytest/$t-$with; rm -rf "$d"; mkdir -p "$R/applytest"
    cp -a "$R/src/_work/$t/upstream" "$d"
    ok=yes
    for p in "$R/src/patches/$t"/*.patch; do
      case $(basename "$p") in 0023*) [ $with = yes ] && { patch -s -p1 -d "$d" < "$R/held/$t/"0022-*.patch || ok="no(0022)"; };; esac
      patch -s -p1 -d "$d" < "$p" || ok="no($(basename "$p"))"
    done
    patch -s -p1 -d "$d" < "$R/out/$t-0026.patch" || ok="no(0026)"
    echo "$t with-0022=$with applies=$ok"
  done
done

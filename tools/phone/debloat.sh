#!/usr/bin/env bash
# Usage: debloat.sh <disable|enable> [adb serial]. Applies debloat.txt to the phone.
set -u
cd "$(dirname "$0")"
action=${1:?disable or enable}
serial=${2:-}
adb_=(adb ${serial:+-s "$serial"})
installed=$("${adb_[@]}" shell pm list packages | sed 's/package://')
while read -r pkg; do
  [[ -z $pkg || $pkg == \#* ]] && continue
  grep -qx "$pkg" <<<"$installed" || { echo "absent   $pkg"; continue; }
  if [[ $action == disable ]]; then
    "${adb_[@]}" shell pm disable-user --user 0 "$pkg" </dev/null | sed "s/^/$pkg: /"
  else
    "${adb_[@]}" shell pm enable "$pkg" </dev/null | sed "s/^/$pkg: /"
  fi
done < debloat.txt

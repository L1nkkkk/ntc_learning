#!/bin/bash
# Compatible with the Bash shipped by macOS. The GPU probe always has a window.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/data"
fail() { echo "$*" >&2; exit 2; }
case "${1:-}" in
  run|test|verify) [ "$#" -eq 1 ] || fail 'Unexpected arguments' ;;
  import) [ "$#" -eq 2 ] || fail 'Usage: run.sh import /path/to/M4-Texture-Probe/result.json' ;;
  *) fail 'Usage: run.sh {test|run|verify|import /path/to/result.json}' ;;
esac

bin="${GODOT:-}"
if [ -z "$bin" ]; then
  for item in /Applications/Godot*.app/Contents/MacOS/Godot "$HOME"/Applications/Godot*.app/Contents/MacOS/Godot; do
    if [ -x "$item" ]; then bin="$item"; break; fi
  done
fi
if [ -z "$bin" ]; then bin=$(command -v godot || true); fi
[ -x "$bin" ] || fail '未找到 Godot，请用 GODOT 指定 Godot 4.7.2 标准版可执行文件。'
version=$("$bin" --version)
echo "Godot $version  $bin"
case "$version" in
  4.7.2.stable.official.*) ;;
  *) fail 'MAC-001 需要 Godot 4.7.2 stable official，请检查 GODOT。' ;;
esac

headless() {
  "$bin" --headless --path "$here" --script "res://$1.gd" -- "${@:2}"
}
verify() { headless verify verify "$out"; }
case "$1" in
  test)
    for script in probe verify test; do
      "$bin" --headless --path "$here" --check-only --script "res://$script.gd"
    done
    headless test
    exit ;;
  verify) verify; exit ;;
esac

if [ -e "$out" ] || [ -L "$out" ]; then
  echo '已有 data，只复核，不覆盖。'
  verify
  exit
fi

if [ "$1" = run ]; then
  [ "$(uname -s)" = Darwin ] || fail '请在 M4 Mac 的本机图形桌面运行。'
  runs="$here/../runs/mac001"
  mkdir -p "$runs"
  session=$(mktemp -d "$runs/session.XXXXXXXX")
  echo "Session $session"
  cp "$here/probe.gd" "$here/project.godot" "$session/"
  code=0
  "$bin" --path "$session" --rendering-driver metal --rendering-method forward_plus \
    --audio-driver Dummy --windowed --script res://probe.gd 2>&1 | tee "$session/godot.log" || code=$?
  [ "$code" -le 1 ] && [ -s "$session/result.json" ] || fail "探针未完成，保留现场 $session"
  headless verify archive "$session" "$out" "$code"
else
  [ -f "$2" ] && [ "$(basename "$2")" = result.json ] || fail '请提供原独立预检目录中的 result.json。'
  session=$(cd "$(dirname "$2")" && pwd)
  headless verify archive "$session" "$out" import
fi
verify

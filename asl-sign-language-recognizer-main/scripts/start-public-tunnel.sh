#!/bin/zsh
set -euo pipefail

PORT="${1:-5134}"
ANTIGRAVITY_TUNNEL="/Applications/Antigravity IDE.app/Contents/Resources/app/bin/code-tunnel"
CURSOR_TUNNEL="/Applications/Cursor.app/Contents/Resources/app/bin/cursor-tunnel"

if [[ -x "$ANTIGRAVITY_TUNNEL" ]]; then
  TUNNEL="$ANTIGRAVITY_TUNNEL"
elif [[ -x "$CURSOR_TUNNEL" ]]; then
  TUNNEL="$CURSOR_TUNNEL"
else
  print -u2 "No compatible code-tunnel executable was found."
  exit 1
fi

print "Starting a public HTTPS tunnel for localhost:${PORT}"
print "Keep this terminal open. Press Ctrl-C to stop publishing the site."

{
  print "[{\"number\":${PORT},\"privacy\":\"public\",\"protocol\":\"http\"}]"
  while true; do sleep 30; done
} | "$TUNNEL" --verbose tunnel forward-internal --provider github

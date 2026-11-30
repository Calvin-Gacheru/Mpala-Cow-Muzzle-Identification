#!/usr/bin/env bash
# Render a Markdown document in report/ to a styled PDF.
#   report/build_report.sh                       -> MPALA_Final_Report.pdf
#   report/build_report.sh SOME_DOC.md           -> SOME_DOC.pdf
# Needs pandoc and Google Chrome / Chromium (headless printing).
set -euo pipefail
cd "$(dirname "$0")"
SRC="${1:-MPALA_Final_Report.md}"
NAME="$(basename "$SRC" .md)"
HTML="$NAME.html"

pandoc "$SRC" --from markdown+pipe_tables+table_captions+implicit_figures+tex_math_dollars \
  --to html5 --standalone --template style/template.html --mathml --resource-path=. \
  --metadata pagetitle="$NAME" -o "$HTML"

CHROME="$(command -v google-chrome || command -v chromium || command -v chromium-browser)"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --run-all-compositor-stages-before-draw \
  --virtual-time-budget=15000 --print-to-pdf="$NAME.pdf" "file://$PWD/$HTML" 2>/dev/null
echo "wrote report/$NAME.pdf"

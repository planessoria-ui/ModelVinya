#!/usr/bin/env bash
# Copia la documentació de ModelVinya a la carpeta d'Obsidian (Windows).
# Ús: bash docs/sync_obsidian.sh [carpeta_destí]
# Per defecte: C:\Users\<usuari>\Documents\Obsidian\ModelVinya
# Només afegeix/actualitza fitxers; no esborra res del vault.
set -euo pipefail
cd "$(dirname "$0")/.."
WINUSER="${WINUSER:-$(basename "$(ls -d /mnt/c/Users/*/Documents 2>/dev/null | grep -v -E 'Public|Default|All Users' | head -1 | xargs dirname)")}"
DEST="${1:-/mnt/c/Users/$WINUSER/Documents/Obsidian/ModelVinya}"
mkdir -p "$DEST"
copy() { mkdir -p "$DEST/$(dirname "$2")"; cp -u "$1" "$DEST/$2"; echo "  $2"; }
echo "Copiant a: $DEST"
copy README.md "README.md"
[ -f GUIA_ESCALAT.md ] && copy GUIA_ESCALAT.md "GUIA_ESCALAT.md"
[ -f local/README.md ] && copy local/README.md "local/README.md"
for f in docs/superpowers/specs/*.md docs/superpowers/plans/*.md; do
  [ -f "$f" ] && copy "$f" "${f#docs/superpowers/}"
done
copy docs/informe/INFORME.md "informe/INFORME.md"
copy docs/informe/ModelVinya_informe_oclusio.pdf "informe/ModelVinya_informe_oclusio.pdf"
copy docs/informe/ModelVinya_cas_estudi.pdf "informe/ModelVinya_cas_estudi.pdf"
for f in docs/informe/figures/*.png; do copy "$f" "informe/figures/$(basename "$f")"; done
echo "Fet. A Obsidian: 'Open folder as vault' -> $DEST"

#!/usr/bin/env bash
# Configura los ganchos de Git que mantienen el grafo de Graphify al día.
#
# Los ganchos viven en .git/hooks/, que Git no comparte; por eso cada
# desarrollador corre este script una vez en su copia. Se puede correr las
# veces que haga falta: nada se duplica y nada que ya exista se borra.
#
# Uso:  scripts/setup_hooks.sh
set -euo pipefail

raiz=$(git rev-parse --show-toplevel)
cd "$raiz"

fuente="scripts/hooks/post-merge"
inicio='# qa-post-merge-start'
fin='# qa-post-merge-end'
linea_driver='graphify-out/graph.json merge=graphify'

# 1. Graphify instalado ---------------------------------------------------------
if ! command -v graphify >/dev/null 2>&1; then
    cat >&2 <<'EOF'
graphify no está instalado. Instálalo con:

    uv tool install --python 3.12 graphifyy

(Python 3.12 a propósito: con versiones más nuevas tree-sitter no trae paquete
compilado y la instalación pide gcc.) Luego vuelve a correr este script.
EOF
    exit 1
fi
echo "graphify encontrado: $(command -v graphify)"

# 2. Ganchos de Graphify ----------------------------------------------------------
# Instala post-commit, post-checkout, post-merge y post-rewrite. Graphify agrega
# su bloque entre marcadores, así que respeta lo que ya haya en cada gancho.
echo
echo "== graphify hook install"
graphify hook install

# `hook install` también registra un merge driver para graph.json (en git config
# y con una línea en .gitattributes). Como graphify-out/ está en .gitignore, no
# sirve, y la línea dejaría un cambio pendiente en un archivo versionado: se quita.
git config --unset-all merge.graphify.name >/dev/null 2>&1 || true
git config --unset-all merge.graphify.driver >/dev/null 2>&1 || true
if [ -f .gitattributes ] && grep -qxF "$linea_driver" .gitattributes; then
    tmp=$(mktemp)
    grep -vxF "$linea_driver" .gitattributes >"$tmp" || true
    cat "$tmp" >.gitattributes
    rm -f "$tmp"
    echo "Quitada de .gitattributes la línea del merge driver (graphify-out/ no se versiona)."
fi

# 3. Bloque post-merge del proyecto -----------------------------------------------
# --git-path respeta core.hooksPath si alguien lo configuró.
dir_ganchos=$(git rev-parse --git-path hooks)
mkdir -p "$dir_ganchos"
gancho="$dir_ganchos/post-merge"

bloque=$(mktemp)
trap 'rm -f "$bloque"' EXIT
sed -n "/^$inicio\$/,/^$fin\$/p" "$fuente" >"$bloque"
if [ ! -s "$bloque" ]; then
    echo "No encontré el bloque marcado en $fuente." >&2
    exit 1
fi

echo
if [ ! -f "$gancho" ]; then
    { echo '#!/bin/sh'; cat "$bloque"; } >"$gancho"
    echo "post-merge del proyecto: instalado en $gancho"
elif grep -qxF "$inicio" "$gancho"; then
    # Reemplaza solo nuestro bloque, en su sitio; el resto del gancho queda igual.
    nuevo=$(mktemp)
    awk -v inicio="$inicio" -v fin="$fin" -v archivo="$bloque" '
        $0 == inicio { while ((getline linea < archivo) > 0) print linea; dentro = 1; next }
        $0 == fin    { dentro = 0; next }
        !dentro      { print }
    ' "$gancho" >"$nuevo"
    cat "$nuevo" >"$gancho"
    rm -f "$nuevo"
    echo "post-merge del proyecto: actualizado en $gancho"
else
    { printf '\n'; cat "$bloque"; } >>"$gancho"
    echo "post-merge del proyecto: agregado al gancho existente $gancho"
fi
chmod +x "$gancho"

# 4. Primer grafo -----------------------------------------------------------------
# Los ganchos de Graphify no hacen nada mientras no exista graphify-out/.
if [ ! -d graphify-out ]; then
    echo
    echo "== Primer grafo (graphify update .)"
    graphify update . || echo "AVISO: 'graphify update .' falló; reinténtalo a mano." >&2
fi

echo
echo "== Estado"
graphify hook status

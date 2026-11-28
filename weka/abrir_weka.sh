#!/usr/bin/env bash
# Lanza la GUI de WEKA Explorer con la configuracion que si funciona en este equipo:
#   - Java 11 (evita el bloqueo de reflexion de Java 17+)
#   - incluye mtj.jar, core.jar y arpack_combined.jar (vienen dentro de weka.jar)
#   - 6 GB de heap (3 GB provocaban OutOfMemoryError al serializar el modelo)
#
# Uso:  ./scripts/abrir_weka.sh
set -e
BASE="$(cd "$(dirname "$0")/.." && pwd)"
JAVA=/usr/lib/jvm/java-11-openjdk/bin/java
JAR=/usr/share/weka/weka.jar
LIBS="$BASE/weka/libs/*"

exec "$JAVA" -Xmx6g -cp "$JAR:$LIBS" weka.gui.explorer.Explorer

#!/bin/bash
# Поддержка MIPI CSI-камер (шлейфы IMX415, Orange Pi 5 Pro).
#
#   ./tools/setup_csi.sh              # собрать dtbo, установить и прописать overlays
#   ./tools/setup_csi.sh --reboot     # то же + перезагрузка (тёплая)
#   ./tools/setup_csi.sh status       # состояние: overlays, /dev, сенсоры
#   ./tools/setup_csi.sh check        # после загрузки: драйвер + media-граф
#   ./tools/setup_csi.sh probe        # отладка шлейфа (i2c, GPIO, dmesg)
#   ./tools/setup_csi.sh probe --watch 2
#   ./tools/setup_csi.sh auto         # enable, если DT ещё выключен
#
# Скрипт не требует собранного Docker-образа: csi_cameras.py использует
# только стандартную библиотеку Python, поэтому настройка камер работает
# сразу после клонирования (в отличие от старого запуска через
# percept-percept:latest, которого до первой сборки ещё нет).
#
# Запускается из Makefile: `make csi-enable|status|check|probe`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CMD="enable"
REBOOT=0
DRY_RUN=0
WATCH=""
PASSTHRU=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        enable|status|check|probe|auto) CMD="$1" ;;
        --reboot)      REBOOT=1 ;;
        --dry-run)     DRY_RUN=1 ;;
        --watch)       shift; WATCH="${1:-}" ;;
        -h|--help)
            # Печатаем только шапку-комментарий (до первой не-комментария).
            awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"
            exit 0
            ;;
        *) PASSTHRU+=("$1") ;;
    esac
    shift
done

die() { echo "ОШИБКА: $*" >&2; exit 1; }

if [ ! -f tools/csi_cameras.py ]; then
    die "не найден tools/csi_cameras.py (запускайте из репозитория)"
fi

# Сборка наших оверлеев нужна только для enable/auto.
if [ "$CMD" = "enable" ] || [ "$CMD" = "auto" ]; then
    command -v dtc >/dev/null 2>&1 || \
        die "нет dtc: установите пакет device-tree-compiler (apt install dtc)"
    make -s -C "$ROOT" csi-dtbo
fi

ARGS=("$CMD")
[ "$DRY_RUN" -eq 1 ] && ARGS+=("--dry-run")
[ -n "$WATCH" ] && ARGS+=("--watch" "$WATCH")
[ "${#PASSTHRU[@]}" -gt 0 ] && ARGS+=("${PASSTHRU[@]}")

# Чтение i2c/media, GPIO, dmesg и запись в /boot требуют root.
if [ "$(id -u)" -ne 0 ]; then
    exec sudo -E python3 "$ROOT/tools/csi_cameras.py" "${ARGS[@]}"
fi
python3 "$ROOT/tools/csi_cameras.py" "${ARGS[@]}"
rc=$?

if [ "$CMD" = "enable" ] && [ "$rc" -eq 0 ] && [ "$REBOOT" -eq 1 ]; then
    echo
    echo "=== Перезагрузка для применения DT-оверлеев ==="
    echo "Если камера не появится — выключите плату полностью и включите снова"
    echo "(тёплый reboot не снимает залипший PDN)."
    sync
    exec reboot
fi

exit "$rc"

#!/bin/bash
# Подготовка RKNN runtime на хосте (Orange Pi 5 Pro, RK3588S).
#
#   ./tools/setup_rknn.sh            # проверить и при необходимости установить
#   ./tools/setup_rknn.sh --check    # только отчёт (без изменений и sudo)
#   ./tools/setup_rknn.sh --force    # переустановить библиотеку и сервер
#   ./tools/setup_rknn.sh --no-service
#                                    # не трогать systemd-юнит rknn_server
#   ./tools/setup_rknn.sh --uninstall
#                                    # снять юнит и восстановить бэкап библиотеки
#
# Скрипт идемпотентен: если librknnrt.so уже не старее минимальной версии,
# скачивания не будет. Бэкап существующих файлов — с меткой времени.
# Запускается из Makefile: `make rknn-setup` / `make rknn-check`.
set -euo pipefail

LIB="${RKNN_LIB:-/usr/lib/librknnrt.so}"
API="${RKNN_API:-/usr/lib/librknn_api.so}"
SERVER="${RKNN_SERVER:-/usr/bin/rknn_server}"
UNIT="${RKNN_UNIT:-/etc/systemd/system/rknn_server.service}"
MIN_VERSION="${RKNN_MIN_VERSION:-2.3.2}"
BASE_URL="${RKNN_BASE_URL:-https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/runtime/Linux}"
LIB_URL="$BASE_URL/librknn_api/aarch64/librknnrt.so"
SERVER_URL="$BASE_URL/rknn_server/aarch64/usr/bin/rknn_server"

CHECK=0
FORCE=0
NO_SERVICE=0
UNINSTALL=0

usage() {
    # Печатаем только шапку-комментарий (строки 2.. до первой не-комментария).
    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"
}

for arg in "$@"; do
    case "$arg" in
        --check)      CHECK=1 ;;
        --force)      FORCE=1 ;;
        --no-service) NO_SERVICE=1 ;;
        --uninstall)  UNINSTALL=1 ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "неизвестный аргумент: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

# Все изменяющие операции — от root. --check работает без sudo.
if [ "$CHECK" -eq 0 ] && [ "$(id -u)" -ne 0 ]; then
    exec sudo -E bash "$0" "$@"
fi

lib_version() {
    [ -r "$1" ] || { echo ""; return; }
    # strings из binutils есть в образе, но на minima-системе может не быть.
    if command -v strings >/dev/null 2>&1; then
        strings "$1" 2>/dev/null \
            | sed -n 's/.*librknnrt version: \([0-9][0-9.]*\).*/\1/p' \
            | head -n1
    else
        grep -aoE 'librknnrt version: [0-9][0-9.]*' "$1" 2>/dev/null \
            | head -n1 | awk '{print $3}'
    fi
}

# version_ge A B — истина, если A >= B (сравнение по версиям, не строкам).
version_ge() {
    [ -n "$1" ] && [ -n "$2" ] || return 1
    [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | tail -n1)" = "$1" ]
}

is_elf() {
    [ -s "$1" ] || return 1
    [ "$(od -An -tx1 -N4 "$1" | tr -d ' \n')" = "7f454c46" ]
}

service_active() {
    systemctl is-active --quiet rknn_server 2>/dev/null
}

service_enabled() {
    systemctl is-enabled --quiet rknn_server 2>/dev/null
}

print_state() {
    local version
    version="$(lib_version "$LIB")"
    echo "библиотека:  $LIB"
    if [ -f "$LIB" ]; then
        echo "  версия:    ${version:-не определена} (минимум $MIN_VERSION)"
    else
        echo "  НЕТ ФАЙЛА"
    fi
    if [ -f "$API" ]; then
        echo "  $API: есть"
    else
        echo "  $API: НЕТ (нужен для rknn-toolkit2; ставится пакетом вендора)"
    fi
    echo "сервер:      $SERVER"
    if [ -x "$SERVER" ]; then
        echo "  файл:      есть"
    else
        echo "  файл:      НЕТ/не исполняемый"
    fi
    echo "systemd:     rknn_server.service"
    if [ -f "$UNIT" ]; then
        echo "  юнит:      есть"
    else
        echo "  юнит:      нет"
    fi
    echo "  enabled:   $(service_enabled && echo да || echo нет)"
    echo "  active:    $(service_active && echo да || echo нет)"
}

if [ "$UNINSTALL" -eq 1 ]; then
    if [ -f "$UNIT" ]; then
        systemctl disable --now rknn_server 2>/dev/null || true
        rm -f "$UNIT"
        systemctl daemon-reload
        echo "юнит rknn_server удалён"
    else
        echo "юнит rknn_server уже отсутствует"
    fi
    backup="$(ls -1t "$LIB".bak-rknn-* 2>/dev/null | head -n1 || true)"
    if [ -n "$backup" ]; then
        cp -a "$backup" "$LIB"
        echo "восстановлена библиотека из $backup"
    else
        echo "бэкап библиотеки не найден — ничего не менялось"
    fi
    exit 0
fi

if [ "$CHECK" -eq 1 ]; then
    print_state
    version="$(lib_version "$LIB")"
    if version_ge "$version" "$MIN_VERSION"; then
        echo "вердикт:     OK (>= $MIN_VERSION)"
        exit 0
    fi
    echo "вердикт:     НУЖНА УСТАНОВКА (make rknn-setup)" >&2
    exit 1
fi

version="$(lib_version "$LIB")"
install_lib=0
if [ "$FORCE" -eq 1 ] || [ ! -f "$LIB" ] || [ -z "$version" ]; then
    install_lib=1
elif ! version_ge "$version" "$MIN_VERSION"; then
    install_lib=1
fi

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

if [ "$install_lib" -eq 1 ]; then
    echo "=== Загрузка librknnrt.so ($LIB_URL) ==="
    curl -fsSL --retry 3 --connect-timeout 20 \
        -o "$tmpdir/librknnrt.so" "$LIB_URL"
    is_elf "$tmpdir/librknnrt.so" || {
        echo "ОШИБКА: скачанный librknnrt.so не является ELF-файлом" >&2
        exit 1
    }
    if [ -f "$LIB" ]; then
        backup="$LIB.bak-rknn-$(date +%Y%m%d-%H%M%S)"
        cp -a "$LIB" "$backup"
        echo "бэкап:       $backup"
    fi
    install -m 0755 "$tmpdir/librknnrt.so" "$LIB"
    echo "установлено: $LIB ($(lib_version "$LIB"))"
    command -v ldconfig >/dev/null 2>&1 && ldconfig || true
else
    echo "librknnrt.so уже $(lib_version "$LIB") (>= $MIN_VERSION) — пропуск"
fi

if [ "$FORCE" -eq 1 ] || [ ! -x "$SERVER" ]; then
    echo "=== Загрузка rknn_server ($SERVER_URL) ==="
    curl -fsSL --retry 3 --connect-timeout 20 \
        -o "$tmpdir/rknn_server" "$SERVER_URL"
    is_elf "$tmpdir/rknn_server" || {
        echo "ОШИБКА: скачанный rknn_server не является ELF-файлом" >&2
        exit 1
    }
    if [ -f "$SERVER" ]; then
        backup="$SERVER.bak-rknn-$(date +%Y%m%d-%H%M%S)"
        cp -a "$SERVER" "$backup"
        echo "бэкап:       $backup"
    fi
    install -m 0755 "$tmpdir/rknn_server" "$SERVER"
    echo "установлено: $SERVER"
else
    echo "rknn_server уже на месте — пропуск"
fi

if [ "$NO_SERVICE" -eq 0 ]; then
    unit_text='[Unit]
Description=RKNN Server (NPU runtime)
After=network.target

[Service]
Type=simple
ExecStart=/usr/bin/rknn_server
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target'
    if [ ! -f "$UNIT" ] || [ "$(cat "$UNIT")" != "$unit_text" ]; then
        printf '%s\n' "$unit_text" > "$UNIT"
        systemctl daemon-reload
        echo "юнит rknn_server записан: $UNIT"
    fi
    systemctl enable rknn_server >/dev/null 2>&1 || true
    if ! service_active; then
        systemctl restart rknn_server 2>/dev/null || true
    fi
    if service_active; then
        echo "rknn_server запущен (systemd, enabled)"
    else
        echo "ВНИМАНИЕ: rknn_server не запустился — смотрите:" >&2
        echo "  systemctl status rknn_server" >&2
        echo "  journalctl -u rknn_server -n 30" >&2
    fi
fi

echo
print_state
version="$(lib_version "$LIB")"
if version_ge "$version" "$MIN_VERSION"; then
    echo "=== RKNN runtime готов ==="
    exit 0
fi
echo "=== RKNN runtime НЕ готов: версия $version < $MIN_VERSION ===" >&2
exit 1

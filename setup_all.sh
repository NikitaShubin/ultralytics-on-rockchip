#!/bin/bash
# Подготовка ЧИСТОЙ Orange Pi 5 Pro одной командой.
#
#   sudo ./setup_all.sh            # поставить всё необходимое (потом — перезагрузка)
#   sudo ./setup_all.sh --reboot   # то же + перезагрузить плату в конце
#   sudo ./setup_all.sh --no-csi   # без камер на шлейфах (USB/GigE)
#   sudo ./setup_all.sh --csi-dev /dev/video11   # сразу выбрать камеру (CAM1)
#   sudo ./setup_all.sh --skip-images            # не собирать образы Docker
#
# Полный порядок первого запуска на чистой плате:
#   git clone <репозиторий> && cd <репозиторий>
#   sudo ./setup_all.sh          # скрипт сам запросит sudo, если запущен без него
#   sudo reboot                  # DT-оверлеи камер применяются только при загрузке
#   ./deploy.sh yolo26n-seg      # конвертация модели + запуск сервиса
#   http://<host>:5000/          # готово
#
# Что делает (все шаги идемпотентны, повторный запуск ничего не ломает):
#   1. системные пакеты (curl, dtc), Docker + compose-плагин, автозапуск
#      docker.service, пользователь в группе docker;
#   2. RKNN runtime: librknnrt.so, rknn_server, systemd-юнит rknn_server;
#   3. DT-оверлеи MIPI CSI: сборка .dtbo и overlays= в /boot/orangepiEnv.txt;
#   4. образы percept-percept:latest и percept-converter:latest (чтобы
#      ./deploy.sh после перезагрузки не тратил время на сборку с нуля).
#
# Перезагрузка обязательна: камеры на шлейфах появляются только после
# применения DT-оверлеев. Если камера не появилась — выключить/включить плату
# полностью (тёплый reboot не снимает залипший PDN). Проверка: make csi-check.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

DO_CSI=1
CSI_DEV=""
DO_IMAGES=1
DO_REBOOT=0

# Аргументы до разбора: после `shift` их уже не передать в sudo-перезапуск.
ORIG_ARGS=("$@")

usage() {
    # Шапка-комментарий файла (до первой строки, не являющейся комментарием).
    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-csi)      DO_CSI=0 ;;
        --csi-dev)     shift; CSI_DEV="${1:-}" ;;
        --skip-images) DO_IMAGES=0 ;;
        --reboot)      DO_REBOOT=1 ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "неизвестный аргумент: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# Проверка значения --csi-dev до любых изменений: /dev/video* проверять нельзя
# (до перезагрузки узлов камер ещё нет), поэтому только формат.
case "$CSI_DEV" in
    ''|auto|/dev/video[0-9]*) ;;
    *) echo "неверный --csi-dev: '$CSI_DEV' (ожидается auto или /dev/videoN)" >&2; exit 2 ;;
esac

# --- root и владелец репозитория ------------------------------------------
if [ "$(id -u)" -ne 0 ]; then
    echo "==> нужны права root, перезапуск через sudo"
    # Без -E: иначе HOME остаётся пользовательским, и docker build от root
    # создаёт root-owned ~/.docker/buildx/current — после этого сборки
    # пользователя падают с «permission denied».
    exec sudo bash "$ROOT/setup_all.sh" "${ORIG_ARGS[@]}"
fi

# Пользователь, которого добавляем в группу docker (и чьи файлы не трогаем).
TARGET_USER="${SUDO_USER:-}"
if [ -z "$TARGET_USER" ] || [ "$TARGET_USER" = "root" ]; then
    TARGET_USER="$(stat -c %U "$ROOT")"
fi

DOCKER_GROUP_ADDED=0
REBOOT_NEEDED=0

say()  { printf '\n=== %s ===\n' "$*"; }
ok()   { printf '  ✓ %s\n' "$*"; }
skip() { printf '  · %s\n' "$*"; }
warn() { printf '  ! %s\n' "$*" >&2; }

# --- 1. системные пакеты, Docker, группа docker ---------------------------
say "1/4 Системные пакеты и Docker"

APT_UPDATED=0
apt_install() {
    if [ "$APT_UPDATED" -eq 0 ]; then
        apt-get update -qq
        APT_UPDATED=1
    fi
    DEBIAN_FRONTEND=noninteractive apt-get install -y "$@"
}

PKGS=()
command -v curl >/dev/null 2>&1 || PKGS+=(curl)
command -v dtc  >/dev/null 2>&1 || PKGS+=(device-tree-compiler)
if [ "${#PKGS[@]}" -gt 0 ]; then
    echo "  ставлю: ${PKGS[*]}"
    apt_install "${PKGS[@]}"
    ok "пакеты установлены"
else
    skip "curl и dtc уже есть"
fi

if command -v docker >/dev/null 2>&1; then
    skip "docker уже установлен: $(docker --version | cut -d, -f1)"
elif apt_install docker.io docker-compose-v2; then
    # Универсальный путь для Debian/Ubuntu: docker.io + плагин compose v2
    # (пакет кладёт /usr/libexec/docker/cli-plugins/docker-compose).
    ok "docker.io + docker-compose-v2 установлены"
elif apt_install docker-ce docker-ce-cli containerd.io docker-compose-plugin; then
    # Если в sources.list уже подключён репозиторий Docker — ставим CE.
    ok "docker-ce + docker-compose-plugin установлены"
else
    warn "Docker поставить не удалось — установите вручную:"
    warn "  https://docs.docker.com/engine/install/"
    exit 1
fi

# Compose — плагин v2 (`docker compose`), а не устаревший `docker-compose`.
if ! docker compose version >/dev/null 2>&1; then
    echo "  ставлю плагин docker compose"
    apt_install docker-compose-v2 2>/dev/null \
        || apt_install docker-compose-plugin 2>/dev/null \
        || warn "не удалось поставить compose-плагин пакетом — поставьте вручную"
fi
docker compose version >/dev/null 2>&1 \
    || { echo "ОШИБКА: \`docker compose\` недоступен" >&2; exit 1; }

systemctl enable --now docker >/dev/null 2>&1 || true
if systemctl is-active --quiet docker; then
    ok "docker.service запущен и включён в автозапуск"
else
    warn "docker.service не запустился: systemctl status docker"
fi

# Без группы docker ./deploy.sh и веб-интерфейс упрутся в permission denied.
if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
    if id -nG "$TARGET_USER" | tr ' ' '\n' | grep -qx docker; then
        skip "$TARGET_USER уже в группе docker"
    else
        usermod -aG docker "$TARGET_USER"
        DOCKER_GROUP_ADDED=1
        ok "$TARGET_USER добавлен в группу docker (применится после перезагрузки)"
    fi
fi

# --- 2. RKNN runtime ------------------------------------------------------
say "2/4 RKNN runtime (librknnrt + rknn_server)"
if bash tools/setup_rknn.sh >/tmp/percept-rknn-setup.log 2>&1; then
    version="$(strings /usr/lib/librknnrt.so 2>/dev/null \
        | sed -n 's/.*librknnrt version: \([0-9][0-9.]*\).*/\1/p' | head -n1)"
    ok "RKNN runtime готов${version:+ (librknnrt $version)}"
else
    warn "RKNN runtime не готов — подробности: /tmp/percept-rknn-setup.log"
    tail -n 5 /tmp/percept-rknn-setup.log >&2 || true
    exit 1
fi

# --- 3. MIPI CSI: DT-оверлеи ---------------------------------------------
say "3/4 MIPI CSI (DT-оверлеи камер)"
if [ "$DO_CSI" -eq 0 ]; then
    skip "пропущено (--no-csi)"
elif [ ! -f /boot/orangepiEnv.txt ]; then
    skip "это не Orange Pi (нет /boot/orangepiEnv.txt) — камеры на шлейфах не настраиваю"
elif bash tools/setup_csi.sh enable; then
    # Оверлеи могли быть уже применены при прошлой загрузке: тогда узлы
    # media/rkcif на месте и перезагрузка не нужна.
    if compgen -G "/dev/media*" >/dev/null 2>&1; then
        skip "оверлеи уже применены (узлы /dev/media* есть) — перезагрузка не нужна"
    else
        REBOOT_NEEDED=1
    fi
else
    warn "DT-оверлеи не применились — смотрите вывод выше"
fi

# --- 4. образы ------------------------------------------------------------
say "4/4 Образы Docker (percept + percept-converter)"
if [ "$DO_IMAGES" -eq 0 ]; then
    skip "пропущено (--skip-images)"
else
    docker compose build percept
    ok "percept-percept:latest собран"
    # Конвертер наследуется от percept-образа, поэтому строго после него.
    docker compose -f convert/docker-compose.yml build convert
    ok "percept-converter:latest собран"
fi

# --- камера в .env (только если выбрана явно) -----------------------------
if [ -n "$CSI_DEV" ]; then
    python3 - "$CSI_DEV" <<'PY'
import sys
import env_file

dev = '' if sys.argv[1] == 'auto' else sys.argv[1]
env_file.update_env({'CAM_MODE': 'csi', 'CAM_CSI_DEV': dev})
print(f'  .env: CAM_MODE=csi CAM_CSI_DEV={dev}')
PY
    # Скрипт работает от root: новый .env иначе останется root-owned и его
    # нельзя будет править с хоста (веб-интерфейс пишет его из контейнера).
    if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
        chown "$TARGET_USER":"$TARGET_USER" .env 2>/dev/null || true
    fi
fi

# --- итог ----------------------------------------------------------------
say "Готово"
cat <<'TXT'
Дальше:
  1) sudo reboot          # обязательна: DT-оверлеи применяются при загрузке
     если камера на шлейфе не появилась — выключить/включить плату полностью
     (тёплый reboot не снимает залипший PDN);
  2) после загрузки:  make csi-check
  3) запуск сервиса:  ./deploy.sh yolo26n-seg
  4) открыть:         http://<host>:5000/   (камера/модель/поворот — меню ⚙)

Опционально: make reid-setup — модель ReID для трекера (~4 мин, скачивает из
GitHub и конвертирует в int8). Без неё трекер работает без распознавания
(в логе одно предупреждение), остальное не зависит.
TXT
if [ "$DOCKER_GROUP_ADDED" -eq 1 ]; then
    cat <<TXT

ВНИМАНИЕ: $TARGET_USER добавлен в группу docker. Права применятся после
перезагрузки (или сразу: newgrp docker). До этого docker — только под sudo.
TXT
fi
if [ "$REBOOT_NEEDED" -eq 1 ]; then
    echo
    echo "Камеры на шлейфах: оверлеи прописаны, нужна перезагрузка."
fi

# Запуск через `sudo -E` (HOME остаётся пользовательским) оставляет root-owned
# ~/.docker/buildx/current, после чего сборки пользователя падают с
# «permission denied». Возвращаем владельца.
if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ] \
   && [ "$(stat -c %U "$HOME" 2>/dev/null)" = "$SUDO_USER" ] && [ -d "$HOME/.docker" ]; then
    chown -R "$SUDO_USER":"$SUDO_USER" "$HOME/.docker" 2>/dev/null || true
fi

if [ "$DO_REBOOT" -eq 1 ]; then
    say "Перезагрузка через 5 секунд (Ctrl+C — отмена)"
    sleep 5
    sync
    exec systemctl reboot
fi

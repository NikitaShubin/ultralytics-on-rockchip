#!/bin/bash
# Общие проверки окружения для deploy.sh и start.sh.
#
# Подключается через `source tools/preflight.sh` — отдельно не запускается.
# Все проверки только читают состояние: ничего не устанавливают и не меняют.
# Смысл — не дать «размытой» ошибке Docker/RKNN выглядеть как проблема
# модели или камеры (ровно так ломался первый запуск на чистой плате).

# Docker создаёт mount-точки от root, если их нет.
# Создаём заранее, чтобы монтировались user-owned директории.
ensure_mountpoints() {
    mkdir -p datasets/coco_val2017 datasets/dotav1 datasets/cityscapes \
        datasets/imagenet model model/reid cache video
}

# Docker без sudo: пользователь должен быть в группе docker, а демон — запущен.
docker_ready() {
    if docker info >/dev/null 2>&1; then
        return 0
    fi
    echo "ОШИБКА: Docker недоступен текущему пользователю." >&2
    if ! systemctl is-active --quiet docker 2>/dev/null; then
        echo "  Демон Docker не запущен:" >&2
        echo "    sudo systemctl enable --now docker" >&2
    elif getent group docker 2>/dev/null | cut -d: -f4 | tr ',' '\n' | grep -qx "$USER"; then
        echo "  Пользователь в группе docker, но текущая сессия её не видит:" >&2
        echo "    newgrp docker        # или перезайдите в сессию" >&2
    else
        echo "  Пользователя нет в группе docker. Выполните:" >&2
        echo "    sudo usermod -aG docker $USER" >&2
        echo "    newgrp docker        # или перезайдите в сессию" >&2
    fi
    return 1
}

# RKNN runtime нужен и сервису (rknnlite), и конвертеру (NPU): оба монтируют
# /usr/lib/librknnrt.so с хоста. Если файла нет, Docker создаст на его месте
# КАТАЛОГ, и ошибка всплывёт позже и невнятно — поэтому проверяем до запуска.
rknn_ready() {
    if [ -x ./tools/setup_rknn.sh ] && ./tools/setup_rknn.sh --check >/dev/null 2>&1; then
        return 0
    fi
    echo "ОШИБКА: RKNN runtime не готов (нет /usr/lib/librknnrt.so или версия < 2.3.2)." >&2
    echo "  Выполните: make rknn-setup" >&2
    return 1
}

#!/bin/bash
# Запуск Перцепта
set -e

cd "$(dirname "$0")"

# Общие проверки окружения (Docker, RKNN, mount-точки).
source tools/preflight.sh

docker_ready
rknn_ready
ensure_mountpoints

echo "Запуск Перцепта..."
docker compose up -d --build

echo "Сервер запущен на http://localhost:5000/"
echo "Просмотр: http://localhost:5000/"
echo "Тестовая страница: http://localhost:5000/test"

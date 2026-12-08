# Надстройка над percept-образом: наследуем python 3.11, rknn-toolkit-lite2,
# cv2/numpy/ffmpeg (реальный NPU через rknnlite), а сверху добавляем только
# тестовые зависимости (ultralytics, pycocotools, onnxruntime, rknn-toolkit2).
FROM percept-percept:latest

# pypi.org (Fastly SNI) в этой сети блокируется — ставим через зеркало.
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ENV PIP_INDEX_URL=${PIP_INDEX_URL} UV_INDEX_URL=${PIP_INDEX_URL}

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget curl unzip libarchive-tools cmake build-essential \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# uv, а не pip: в этой сети HTTP/1.1-загрузки (pip) режутся до ~0.1 МБ/с,
# а uv качает по HTTP/2 (~10 МБ/с) — torch 460 МБ приходит за минуту вместо
# полутора часов. uv уже есть в базовом образе (см. Dockerfile сервиса).
RUN uv pip install --system --no-cache \
    ultralytics \
    rknn-toolkit2 \
    onnxruntime \
    onnxslim \
    pycocotools

COPY . /app/convert
WORKDIR /app/convert

# Нормализация расширений: rknn-toolkit2 поддерживает только .jpg .jpeg .png .bmp
RUN find /app/convert/datasets -name '*.JPEG' -exec sh -c 'mv "$1" "${1%.JPEG}.jpg"' _ {} \; 2>/dev/null || true
RUN find /app/convert/datasets -name '* copy*' -type f -delete 2>/dev/null || true

ENTRYPOINT ["python", "/app/convert/convert.py"]

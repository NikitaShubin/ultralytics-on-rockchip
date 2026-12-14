# Перцепт — YOLO инференс на NPU (RK3588S)

Сервер обнаружения объектов с камеры в реальном времени.
Поддерживает **111 моделей** Ultralytics YOLO (v3/v5/v8/v9/v10/v11/v12/v26)
во всех шести задачах: detect, segment, pose, classify, OBB, semantic segmentation.

**Архитектура**: `CameraSource` → `VideoLoop` (захват → поворот/отражение → Pipeline →
трекер) → Flask HTTP + WebSocket → браузер.

**Целевое железо**: Orange Pi 5 Pro (RK3588S), NPU 6 TOPS.

## Быстрый старт

Чистая плата, только что склонированный репозиторий — три команды:

```bash
git clone <репозиторий> && cd <репозиторий>

sudo ./setup_all.sh       # 1. всё окружение: Docker, RKNN, DT-оверлеи камер, образы
sudo reboot               # 2. камеры на шлейфах появляются только после загрузки
./deploy.sh yolo26n-seg   # 3. конвертация модели в RKNN + запуск сервиса
```

Дальше — `http://<host>:5000/`; камера, модель, точность и поворот
выбираются в меню **⚙** (пишется в `.env`, переживает `docker restart`).

`setup_all.sh` (он же `make setup`) идемпотентен — повторный запуск ничего не
ломает — и сам запрашивает `sudo`:

| шаг | что делает |
|-----|------------|
| 1 | пакеты `curl`/`dtc`; Docker + compose-плагин; автозапуск `docker.service`; пользователь в группе `docker` |
| 2 | RKNN runtime: `librknnrt.so`, `rknn_server`, systemd-юнит (`tools/setup_rknn.sh`) |
| 3 | DT-оверлеи MIPI CSI: сборка `.dtbo` + `overlays=` в `/boot/orangepiEnv.txt` (`tools/setup_csi.sh`); пропускается на не-Orange Pi |
| 4 | образы `percept-percept:latest` и `percept-converter:latest` (чтобы `deploy.sh` после перезагрузки не собирал их с нуля) |

Варианты: `--reboot` (перезагрузить сразу в конце), `--no-csi` (камеры не на
шлейфах), `--csi-dev /dev/video11` (сразу выбрать камеру), `--skip-images`
(без сборки образов), `--help`.

Если после перезагрузки камера на шлейфе не появилась — выключите и включите
плату **полностью** (тёплый reboot не снимает залипший PDN), затем `make csi-check`.

Трекер по умолчанию включён (`TRACKER=on`), а его модель ReID — нет в git
(4.7 МБ бинарник). Без неё трекер работает без распознавания личности; чтобы
включить: `make reid-setup` (скачивает чекпоинт и конвертирует в int8, ~4 мин).

## Статус

| Компонент | Состояние |
|-----------|-----------|
| Инференс на NPU (RKNN) | Работает |
| Инференс на CPU (ONNX) | Работает |
| Конвертация YOLO → RKNN | Конвертируются все задачи |
| Eval точности (eval.py) | Для всех 6 задач (det/seg/pose/cls/obb/sem), варианты ONNX/FP16/INT8/INT8-calib |
| FPS бенчмарк | 111 моделей (ONNX/FP16/INT8/INT8-calib) + per-core CPU/NPU |
| Веб-интерфейс | Live viewer + меню настроек (камера, модель, поворот, отражение) |
| Камеры: MIPI CSI IMX415 | Работает (CAM1 и CAM2, см. «MIPI CSI-камеры») |
| Камеры: USB/UVC | Работает |
| Камеры: GigE Vision (Basler) | Работает |
| Камеры: файл/поток | Работает (`CAM_MODE=file`) |
| Трекинг объектов | Работает (ByteTrack-стиль + ReID, `TRACKER=on` по умолчанию) |
| Полная русификация кода | ✅ Завершена |
| Стресс-тест NPU/CPU/RAM | ✅ bash + python |
| INT8 калибровка | Автозагрузка датасета (COCO/DOTA/Cityscapes/ImageNet) |

## Требования

- Docker Engine, пользователь в группе `docker` (проверка: `docker info` без `sudo`)
- `sudo` — для `make rknn-setup` и `make csi-setup` (пишут в `/usr/lib`, `/boot`)
- `dtc` (`device-tree-compiler`) — для сборки DT-оверлеев камер (`make csi-setup`)
- `python3` (системный) — для оркестратора бенчмарка и скриптов установки
  датасетов (`benchmark/benchmark.py`, `setup_datasets.py`, `stress_test.py`,
  `tools/setup_csi.sh`). Тяжёлые зависимости (ultralytics, rknn-toolkit, torch)
  на хост ставить НЕ нужно — всё выполняется в контейнерах.
- RK3588S с библиотеками NPU: `librknnrt.so`, `librknn_api.so`
  (ставится/проверяется через `make rknn-setup`)
- Камера: USB (MJPEG), GigE Vision (Basler) или MIPI CSI IMX415 (шлейф на CAM1/CAM2)

### Предустановка: RKNN Runtime (версия >= 2.3.2)

Конвертер собирает RKNN тем же `rknn-toolkit2`, что и хостовой runtime
(`librknnrt.so`), поэтому версии должны совпадать. Всё ставится одной командой:

```bash
make rknn-setup          # или ./tools/setup_rknn.sh
make rknn-check          # только проверка, без изменений и sudo
```

Скрипт идемпотентен и сам вызывает `sudo`:

- проверяет версию `/usr/lib/librknnrt.so` и обновляет её только если она
  старше минимальной (`RKNN_MIN_VERSION`, по умолчанию 2.3.2);
- ставит `/usr/bin/rknn_server` и создаёт systemd-юнит `rknn_server.service`
  (`enable --now`), чтобы NPU-runtime поднимался после перезагрузки;
- проверяет наличие `/usr/lib/librknn_api.so` (он приходит с пакетом вендора);
- перед заменой делает бэкап `*.bak-rknn-<дата>`.

Полезные варианты:

```bash
./tools/setup_rknn.sh --force        # переустановить библиотеку и сервер
./tools/setup_rknn.sh --no-service   # только библиотеки, без systemd
./tools/setup_rknn.sh --uninstall    # снять юнит и вернуть последний бэкап
```

Проверка вручную (то же, что делает `make rknn-check`):

```bash
strings /usr/lib/librknnrt.so | grep "librknnrt version"
systemctl is-enabled rknn_server
pgrep -la rknn_server
```

### Что делает `setup_all.sh` (подробно)

| шаг | что делает |
|-----|------------|
| 1 | пакеты `curl`/`dtc`; Docker + compose-плагин (`docker.io`+`docker-compose-v2`, иначе `docker-ce`); `systemctl enable --now docker`; пользователь в группе `docker` |
| 2 | RKNN runtime: `librknnrt.so`, `rknn_server`, systemd-юнит (`tools/setup_rknn.sh`) |
| 3 | DT-оверлеи MIPI CSI: сборка `.dtbo`, копирование в `/boot/dtb/.../overlay/`, `overlays=` в `/boot/orangepiEnv.txt` (`tools/setup_csi.sh`); на не-Orange Pi пропускается |
| 4 | образы `percept-percept:latest` и `percept-converter:latest` (конвертер наследуется от сервиса, поэтому строго после него) |

Модель **не** конвертируется в `setup_all.sh` намеренно: конвертация требует
интернета (веса Ultralytics) и делает шаг 3 независимым от неё; после
перезагрузки её выполнит `./deploy.sh <модель>`.

Варианты:

```bash
sudo ./setup_all.sh --reboot                 # перезагрузить сразу в конце
sudo ./setup_all.sh --csi-dev /dev/video11   # сразу выбрать камеру (CAM1); auto — первый rkcif
sudo ./setup_all.sh --no-csi                 # без камер на шлейфах (USB/GigE)
sudo ./setup_all.sh --skip-images            # без сборки образов (соберёт deploy.sh)
```

### То же по шагам (вручную)

```bash
# 1. Docker без sudo (один раз; после — перезайти в сессию)
sudo usermod -aG docker "$USER"
newgrp docker
sudo systemctl enable --now docker     # автозапуск контейнеров после ребута
docker info                     # не должно быть permission denied

# 2. NPU runtime (librknnrt + rknn_server + systemd)
make rknn-setup

# 3. Камеры на шлейфах (если используются): dtbo + overlays=
make csi-setup
# перезагрузить плату; если камера не появилась — полное выключение/включение
make csi-check                  # драйвер imx415 + media-граф + /dev/video*

# 4. Модель и сервис (соберёт образы и сконвертирует RKNN)
./deploy.sh yolo26n-seg
```

## Запуск и смена модели

Если окружение уже подготовлено (Docker, RKNN runtime, камеры), модель
конвертируется и запускается одной командой:

```bash
# FP16 — быстрый старт, без калибровки и скачивания датасетов
./deploy.sh yolo26n-pose
```

Это сконвертирует модель в RKNN (FP16) и запустит сервис.

После этого можно переключать уже сконвертированные модели без повторной конвертации:

```bash
# Переключить на модель, которая уже лежит в model/ (без перезаписи .env)
curl "http://localhost:5000/reload?model=$(cat model/model_name.txt)"

# Конвертировать + запустить новую модель
./deploy.sh yolo26n-seg

# Просто перезапустить сервис (без конвертации)
./start.sh
```

Модели из `cache/` и точность (`fp16`/`int8`/`int8-calib`) выбираются в меню **⚙**
(пишется в `.env`, переживает `docker restart`).

Просмотр: `http://<host>:5000/`
Тестовая страница: `http://<host>:5000/test`

Остановка:

```bash
./stop.sh
```

## Автозапуск после перезагрузки

Два компонента должны запускаться автоматически: **Docker** (восстановление контейнеров) и **rknn_server** (NPU runtime).

### Docker

```bash
sudo systemctl enable docker
```

### RKNN Server

Юнит `/etc/systemd/system/rknn_server.service` создаёт и включает сам
`make rknn-setup` (идемпотентно, с `enable --now`):

```bash
make rknn-setup
```

Если юнит не нужен (например, используется только локальный `rknnlite`):

```bash
./tools/setup_rknn.sh --no-service
```

### Проверка

```bash
systemctl is-enabled docker          # должен вывести: enabled
systemctl is-enabled rknn_server     # должен вывести: enabled
pgrep -la rknn_server                # должен вывести: ... /usr/bin/rknn_server
```

### Отключение автозапуска

```bash
sudo systemctl disable docker
sudo systemctl disable rknn_server
sudo rm /etc/systemd/system/rknn_server.service
sudo systemctl daemon-reload
```

## Деплой модели

```bash
# FP16 RKNN — быстрый старт (по умолчанию)
./deploy.sh yolo26n-pose
./deploy.sh yolo26n-pose --fp16          # то же

# ONNX на CPU — без NPU
./deploy.sh yolo26n-pose --onnx

# INT8 — автозагрузка нужного датасета
./deploy.sh yolo11n --int8               # COCO val2017 (~19 GB)
./deploy.sh yolo26n-obb --int8           # DOTAv1 (~1.9 GB)
./deploy.sh yolo26n-sem --int8           # Cityscapes val
./deploy.sh yolo26n-cls --int8           # ImageNet val (~6.3 GB)

# INT8 с калибровкой (точнее, но нужен датасет)
./deploy.sh yolo26n-cls --int8-calib     # ImageNet val (~6.3 GB)

# Конвертация + FPS бенчмарк + запуск
./deploy.sh yolo26n-pose --full-test

# Перезапуск текущей модели из model/
./deploy.sh
```

Имя модели и тип квантизации отображаются в заголовке вкладки браузера и в ответе `/objects`.
`model/quantize.txt` хранит текущий тип: `fp16`, `int8`, `int8-calib`, `onnx`.

## Режимы камеры

| `CAM_MODE` | Описание |
|------------|----------|
| `auto` | Автопоиск по приоритету: GigE → USB → MIPI CSI → файл |
| `csi` | MIPI CSI IMX415 (шлейф), узел `CAM_CSI_DEV` |
| `usb` | USB/UVC камера (`CAM_USB_DEV`, иначе первая найденная) |
| `ip` | Только GigE Vision (`CAM_GIGE_DEV` или `CAM_SOURCE`) |
| `file` | Файл/поток из `CAM_SOURCE` (зацикливается) |

```bash
CAM_MODE=auto docker compose up -d
CAM_MODE=ip CAM_SOURCE=192.168.5.1 docker compose up -d
```

Источник удобнее выбирать в веб-интерфейсе: **⚙ → Камера** (список строится по факту:
CSI-узлы `rkcif`, USB/V4L2 с `/dev/v4l/by-id`, GigE через pypylon). Выбор пишется
в `.env`, поэтому переживает `docker restart`.

## MIPI CSI-камеры (IMX415)

На Orange Pi 5 Pro работают оба шлейфовых разъёма: **CAM1** (`i2c-7`, media1,
`/dev/video11`) и **CAM2** (`i2c-3`, media0, `/dev/video0`). Модули — IMX415
(адрес `0x1a`); штатный DTB описывает только OV13850/OV13855, поэтому камера
поднимается нашими DT-оверлеями (`tools/dtbo/*.dts`).

```bash
make csi-setup     # dtbo + overlays= (бэкап env), потом перезагрузить плату
make csi-check     # после загрузки: драйвер imx415 + media-граф + узел rkcif
make csi-status    # состояние: overlays=, csi2-dphy, узлы, обе камеры
make csi-probe     # отладка шлейфа: i2c 0x1a, chip id, GPIO PDN/RST, dmesg
make csi-probe CSI_PROBE_ARGS='--watch 2'   # живой детектор: шевелим шлейф
```

Это те же команды, что `./tools/setup_csi.sh enable|check|status|probe`.
Скрипт работает **на хосте** (стандартная библиотека Python + `sudo`) и
поэтому не требует собранного образа `percept-percept:latest`: раньше
`make csi-enable` запускался в контейнере, которого на чистой системе ещё
нет, и настройка камеры упиралась в `permission denied docker.sock`.
`make csi-dtbo` отдельно нужен только если хочется пересобрать `.dtbo`.

Итоговая строка в `/boot/orangepiEnv.txt` (порядок важен — наши оверлеи последними):

```
overlays=opi5pro-cam1 opi5pro-cam2 imx415-cam1 imx415-cam2
```

Настройки захвата (в `.env` или через `docker compose`):

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `CAM_CSI_DEV` | (первый `stream_cif`) | Узел rkcif при двух камерах: `/dev/video11` (CAM1) или `/dev/video0` (CAM2) |
| `CAM_CSI_SIZE` | `4k` | Режим сенсора: `4k` (3840×2160, 15 fps) или `720p` (1284×720, до 90 fps) |
| `CAM_CSI_GAIN` | `-1` | Усиление 0…240 (шаг 0.3 дБ), `-1` — авто-экспозиция |
| `CAM_CSI_VTS` | `0` | Длина кадра в строках (`0` — значение режима: 2250/1963; больше — длиннее выдержка, ниже fps) |
| `CAM_CSI_AE_TARGET` | `56` | Цель AE — средняя яркость 8-битного кадра (0…255) |
| `CAM_CSI_AE_CLIP` | `0` | Бюджет пересвета, % пикселей ≥250 (`0` — не ограничивать) |

Как это устроено:

- **ISP без rkaiq не годится**: `/dev/video22` (rkisp_mainpath) отдаёт нули — 3A и
  IQ-файла для IMX415 нет. Сервис берёт **сырой Bayer** с `rkcif`
  (`stream_cif_mipi_id0`), режет stride (5888 байт, полезных 5760) и делает
  half-res дебайер GBRG (~36 мс/кадр на 4K). Поэтому рабочее разрешение модели
  (например, 640×640) на fps камеры не влияет — сенсор всегда отдаёт полный кадр.
- **Авто-экспозиция** — три ступени: выдержка (регистр SHR0) → усиление → длина
  кадра (VTS). Для белой стены цель поднимают в `.env` (например, 150), иначе
  кадр уходит в серый.
- **Ориентация шлейфа**: при неверной стороне шлейфа линия PDN не выводится
  в 1, `0x1a` молчит (ENXIO), драйвер пишет `Unexpected sensor id(000000)`.
  Переподключать шлейф только на выключенной плате; «залипший» PDN снимается
  полным выключением/включением, а не тёплым reboot.
- **Состояния i2c**: `EBUSY` = адрес занят драйвером (сенсор жив), `ACK` =
  отвечает без драйвера, `ENXIO` = нет питания/контакта. Без стриминга драйвер
  обесточивает сенсор, поэтому chip id может не читаться — это норма.

Подробности по оверлеям и GPIO — `tools/dtbo/README.md`.

## Если не работает (первый запуск)

| Симптом | Причина и лечение |
|---------|-------------------|
| `permission denied ... /var/run/docker.sock` | нет группы `docker`: `sudo usermod -aG docker "$USER"` + `newgrp docker` (или перезайти) |
| `make csi-*` падал на `percept-percept:latest` | старое поведение (контейнер); теперь камеры настраиваются на хосте через `make csi-setup` |
| `overlays=` НЕ ЗАДАНЫ, `csi2-dphy*` = disabled | `make csi-setup` → перезагрузка; при «залипшем» PDN — полное выключение/включение |
| после перезагрузки нет `/dev/media*` и `stream_cif` | `make csi-check` / `make csi-probe`: шлейф, ориентация, питание |
| `imx415 ... Unexpected sensor id(000000)` | шлейф не до упора / перевёрнут / «залипший» PDN (полное выключение) |
| в меню **⚙** нет камер | проверьте `/cameras`; CSI-узлы появляются только после оверлеев, USB — после `CAM_MODE=usb`/`auto` |
| `no such file: /usr/lib/librknnrt.so` | `make rknn-setup` |
| сервис не вернулся после перезагрузки | `sudo systemctl enable docker`, `make rknn-setup` (юнит rknn_server) |
| сегменты «сплюснуты» и не прижаты к bbox (bbox правильный) | постпроцесс в кеше модели сгенерирован старым конвертером: `make pp-check`, затем `./deploy.sh <модель>` |

Проверка источника камеры и модели в работающем сервисе:

```bash
curl -s http://localhost:5000/settings | python3 -m json.tool
curl -s http://localhost:5000/objects  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("source"), d.get("model"), d.get("fps"))'
```

## Ориентация кадра

Камера может стоять вертикально или вверх ногами, а детектор обучен на
нормальной ориентации. Поворот и отражение применяются **до** инференса, поэтому
координаты детекций, трекера и веб-интерфейса совпадают:

| Переменная | Значения | Описание |
|------------|----------|----------|
| `CAM_ROTATE` | `0`, `90`, `180`, `270` | Поворот кадра (по часовой) |
| `CAM_FLIP` | `''`, `h`, `v`, `hv` | Отражение: горизонталь/вертикаль/оба |

Настраивается в меню **⚙** (поворот и отражение H/V) или в `.env`; живой смены
нет — процесс перезапускается (`os.execv`). Отражение применяется раньше
поворота, чтобы «зеркало» оставалось зеркалом при любой ориентации корпуса.

## Качество изображения (живые настройки)

`image_tuning.py` — мини-ISP сервиса. Настройки лежат в `.env`, правятся в меню
**⚙ → Изображение** и применяются к каждому кадру **без перезапуска** (в отличие от
камеры/модели/ориентации). Порядок обработки:

```
дебайер → баланс белого → [шумоподавление] → матрица цвета →
тон (чёрный уровень, EV, гамма, контраст, яркость) → насыщенность/оттенок →
нейтрализация светов → резкость
```

Для MIPI CSI баланс белого делается в потоке камеры (до статистики AE), для остальных
источников — в цикле сервиса. Цвет/тон/детализация всегда после камеры, поэтому
авто-экспозиция не реагирует на них.

| Группа | Параметр | Env | По умолчанию | Описание |
|--------|----------|-----|--------------|----------|
| Баланс | Баланс белого | `CAM_WB` | `auto` | `auto`, `off`, `2800`…`7500` K, `manual` |
| Баланс | Каналы R/G/B | `CAM_WB_R`/`_G`/`_B` | `1` | Ручные усиления (режим `manual`) |
| Баланс | Зелёный ↔ пурпурный | `CAM_WB_TINT` | `0` | −100…100: вправо меньше зелени |
| Баланс | Сила авто-баланса | `CAM_WB_MIX` | `50` | 0 — нейтральные поверхности, 100 — средний цвет кадра |
| Экспозиция | Экспокоррекция | `CAM_EXPOSURE_EV` | `0` | Цифровая, −3…+3 EV |
| Экспозиция | Цель AE | `CAM_CSI_AE_TARGET` | `56` | Средняя яркость кадра 0…255 (белая стена — выше) |
| Экспозиция | Бюджет пересвета | `CAM_CSI_AE_CLIP` | `0` | % пикселей ≥250, `0` — не ограничивать |
| Экспозиция | Режим замера | `CAM_CSI_AE_METER` | `average` | `average`/`center`/`spot` |
| Экспозиция | Заморозка | `CAM_CSI_AE_LOCK` | `off` | `on` — фиксировать текущую экспозицию |
| Цвет | Матрица цвета | `CAM_CCM` | `none` | `natural`/`vivid`/`warm`/`cool`/`custom` |
| Цвет | Своя матрица | `CAM_CCM_MATRIX` | — | 9 чисел через запятую (строки RGB) |
| Цвет | Нейтрализовать света | `CAM_HL_NEUTRAL` | `0` | % десатурации ярких участков (убирает зелень в светах) |
| Цвет | Насыщенность | `CAM_SATURATION` | `1` | 0…2 |
| Цвет | Оттенок | `CAM_HUE` | `0` | −180…180° |
| Цвет | Гамма | `CAM_GAMMA` | `1` | 0.4…2.5 |
| Цвет | Контраст | `CAM_CONTRAST` | `1` | 0.5…2 |
| Цвет | Яркость | `CAM_BRIGHTNESS` | `0` | −100…100 |
| Цвет | Чёрный уровень | `CAM_BLACK_LEVEL` | `0` | 0…64, срезает шумовой пьедестал |
| Детали | Подавление шума | `CAM_DENOISE` | `0` | 0…100 %, билатеральный фильтр |
| Детали | Резкость | `CAM_SHARPEN` | `0` | 0…2 |

`auto` — «оттенки серого»: опорой служат малонасыщенные пиксели, поэтому нейтральные
поверхности остаются нейтральными даже в кадре с большим цветным объектом. Ползунок
**«Сила авто-баланса»** подмешивает обычный серый мир (средний цвет кадра): на 100 %
исчезает общий оттенок, но цветные объекты сереют. Если в светах остаётся зелень
(частая особенность широкоугольных модулей), её убирает **«Нейтрализовать света»** —
средние тона при этом не меняются.

Кнопки меню: **ОК** — записать в `.env` и применить; **Отмена** — вернуть значения на
момент открытия (тоже вживую); **Сбросить** — вернуть настройки изображения по умолчанию.

Чтобы эффекты можно было оценить, окно настроек открывается **справа** и не размывает
и не затемняет фон: кадр остаётся резким и виден целиком (сервис ужимает и сдвигает его
в левую часть экрана). Левая колонка окна — **превью 1:1**: участок кадра в натуральном
масштабе (1× — пиксель кадра равен пикселю экрана; колесо мыши — плавный зум 1×…8×,
кнопки 1×/2×/4× — привязки, перетаскивание — выбор участка, без сглаживания). По нему
видно шум, мыло и работу резкости.

Вкладка «Изображение» — **один столбец**: превью закреплено сверху и **не уезжает**,
пока прокручивают настройки до нижних групп («Детализация»); ползунки уходят под него,
поэтому картинка всегда перед глазами. Галочка **«оригинал»** показывает тот же участок
кадра **до** цветокоррекции/шумоподавления/резкости (`GET /frame?raw=1`), так что видно
вклад каждого эффекта в сравнении.

## Управление моделями

Активная модель выбирается в веб-интерфейсе: кнопка **⚙** справа сверху → «Модель» +
«Точность» → **ОК**. В списке — модель по умолчанию из `model/` и все готовые модели из
`cache/<модель>/` (у которых есть `postprocess.py` и хотя бы один `.rknn`). ОК пишет в `.env`:

```dotenv
MODEL_DIR=/app/cache/yolo26n-seg   # или /app/model
MODEL=yolo26n-seg
MODEL_QUANT=int8                   # fp16 | int8 | int8-calib (пусто = model.rknn)
```

и перезапускает процесс (`os.execv`). `.env` важнее окружения контейнера, поэтому
`docker restart` выбор не сбрасывает. Вернуть модель по умолчанию — выбрать её в списке
(пишет `MODEL_DIR=/app/model`).

Для совместимости остался и старый способ — `/reload` (только `model/`, без `.env`):

```bash
curl "http://localhost:5000/reload?model=yolo26n-sem&backend=cpu"
curl "http://localhost:5000/reload?model=yolo11n-pose"
```

- `?model=` ищет `<name>.rknn`, `<name>.onnx`, `<name>_postprocess.py` в `model/`
- `?backend=cpu` — форсировать ONNX CPU (если RKNN не нужен)
- Без параметров — перезагружает текущую модель из `model/`
- Выбор точности (`MODEL_QUANT`, суффикс `_fp16`/`_int8`/`_int8-calib`) — через меню **⚙**
  или `deploy.sh`; параметра `rknn_suffix` у `/reload` нет

Полный набор настроек (камера + модель + поворот + отражение) отдаёт `GET /settings`,
принимает `POST /settings` — один перезапуск на все изменения.

## Трекинг объектов

Трекер собственный (без AGPL-зависимостей): Kalman XYAH + двухпроходная ассоциация
в стиле ByteTrack (уверенные детекции → треки, затем слабые 0.1–0.5 → свободные треки),
компенсация движения камеры (CMC) и опциональный ReID.

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `TRACKER` | `on` | Включить трекер (даёт `track_id` в `/objects`) |
| `TRACKER_CONF` | `0.1` | Нижний порог детекций для трекера (ByteTrack-уровень); слабые треки живят ID, но не показываются |
| `TRACKER_CMC` | `sof` | Компенсация движения камеры (`sof` — LK-поток + RANSAC, `off` — для стационарной камеры быстрее) |
| `TRACKER_MAX_AGE` | `30` | Сколько кадров трек живёт в прогнозе Kalman без ассоциации |
| `TRACKER_COAST` | `off` | Отдавать lost-треки в API (пунктирный bbox по прогнозу) |
| `TRACKER_TRAILS` | `on` | Хвосты траекторий (до 24 точек) в API и на канвасе |
| `TRACKER_REID` | `on` | Визуальный ReID: RKNN `osnet_x1_0_market` (int8, NHWC), фолбэк — ONNX CPU |
| `TRACKER_REID_RKNN` | (дефолт) | Переопределить файл ReID-модели (имя в `model/reid/` или абсолютный путь) |

Трекер работает после постпроцесса, ошибки изолированы (не убивают поток камеры).
Веса ReID докачиваются по требованию в `model/reid/` (в git не кладутся); конвертер
рабочего ReID — `convert/reid_market.py`. Без трекера включённых по умолчанию
настроек хватает: `TRACKER=off` полностью отключает.

## Конвертация новой модели

Можно указать имя pretrained-модели или путь к своему файлу `.pt` / `.onnx`:

```bash
cd convert
docker compose run --rm convert my-model.pt                 # свой .pt из weights/
docker compose run --rm convert /app/convert/weights/my.pt  # то же по абсолютному пути
docker compose run --rm convert my-model.onnx               # готовый ONNX (RK-opt или стандартный)
docker compose run --rm convert my-model.pt --int8-calib
```

- Файл должен быть доступен внутри контейнера: положите его в `convert/weights/`
  (каталог смонтирован как `/app/convert/weights`) или в `convert/`.
- Имя модели = имя файла без расширения (путь и расширение отбрасываются); в `cache/<имя>/`
  кешируются исходник, ONNX и RKNN-варианты.
- Для `.pt` постпроцесс генерируется по голове модели; для `.onnx` — по метаданным
  ultralytics (`task/names/imgsz/head`) и формам выходов (strides, reg_max, nm).
- Результат копируется в `model/` (`model.rknn` + `postprocess.py` + `model_name.txt` +
  `quantize.txt`) и сразу становится моделью по умолчанию. `deploy.sh` сбрасывает выбор
  веб-интерфейса (`MODEL_DIR=/app/model`), чтобы он не перекрыл только что сконвертированную
  модель.

Тот же результат через `deploy.sh` (конвертация + перезапуск сервиса):

```bash
./deploy.sh weights/my-model.pt --fp16
./deploy.sh weights/my-model.onnx --int8
```

Конвертер (образ `percept-converter:latest` — надстройка над `percept-percept:latest` с
ultralytics/pycocotools/rknn-toolkit2/onnxruntime/onnxslim, работает на aarch64 Orange Pi 5 Pro,
инференс RKNN на реальном NPU через rknnlite):
1. Применяет RKNN-патчи (YOLO26, fuse bug)
2. Экспортирует ONNX + компилирует RKNN
3. Генерирует `postprocess.py` под задачу
4. Копирует результат в `model/`

## Подготовка датасетов

Датасет **скачивается автоматически** при первом запуске `./deploy.sh --int8` (если отсутствует).
Можно загрузить вручную:

```bash
# Все датасеты
python3 setup_datasets.py --all

# Только нужный
python3 setup_datasets.py --coco        # COCO val2017 (~19 GB) — detect, seg, pose
python3 setup_datasets.py --dota        # DOTAv1 (~1.9 GB) — obb
python3 setup_datasets.py --cityscapes  # Cityscapes val — semantic
python3 setup_datasets.py --imagenet    # ImageNet val (~6.3 GB) — classify
```

Для FP16-моделей датасеты **не нужны** — калибровка не выполняется.

## Бенчмарк (4 фазы)

Оркестратор `benchmark/benchmark.py` запускается на хосте (Orange Pi 5 Pro) и сам поднимает
контейнер `convert` для всех четырёх фаз (в нём есть ultralytics/torch/PIL и доступ к NPU);
persistent-контейнер `percept` на время bench останавливается, чтобы освободить NPU и память,
и запускается обратно. Четыре независимые фазы, можно запускать по отдельности.

Единая точка входа — корневой `Makefile`; главная команда (полный прогон всех моделей из
`models.py` FULL + автогенерация отчёта с графиками) — без параметров:

```bash
make bench                # полный прогон: convert → validate → bench → eval + отчёт

# Фон (по правилам проекта — долгие процессы в tmux/nohup):
tmux new-session -d -s bench 'make bench > /tmp/bench.log 2>&1'

make bench-pilot          # только PILOT-модели (по одной nano на линейку)
make bench-model M=yolo26n  # одна модель
make report               # пересобрать отчёт из готового results.json (без перегона)
```

Флаги `benchmark.py` — это ограничения полного прогона: `--model`, `--phase`, `--quantize`,
`--pilot`, `--force`, `--skip-report`, `--report-dir` (по умолчанию `benchmark/results/report`).
Четыре фазы по отдельности:

```bash
cd benchmark

# Фаза 1: конвертация .pt → .onnx + _fp16.rknn + _int8.rknn + _int8-calib.rknn + _postprocess.py
python benchmark.py --phase convert

# Фаза 2: валидация ONNX vs RKNN FP16+INT8 (реальный NPU, fallback — симулятор)
python benchmark.py --phase validate

# Фаза 3: FPS + нагрузка CPU/NPU per-core (ARM железо)
python benchmark.py --phase bench

# Фаза 4: точность (eval.py через Pipeline: top1/top5 для cls,
#          mAP для det/seg/pose/obb, mIoU для sem), все 4 quantize-варианта
python benchmark.py --phase eval
```

### Мульти-фазы

```bash
# Конвертация + валидация
python benchmark.py --phase convert validate

# Только FPS, только INT8
python benchmark.py --phase bench --quantize int8

# Одна модель
python benchmark.py --model yolo26n
```

### Квантизация

| `--quantize` | Описание |
|-------------|----------|
| `onnx` | Только ONNX CPU |
| `none` | Только FP16 RKNN |
| `int8` | INT8 без калибровки (без скачивания датасета) |
| `int8-calib` | INT8 с калибровкой на датасете |
| `all` | Все варианты (по умолчанию) |

### Resume

Результаты пишутся в `benchmark/results/results.json` по модели. При повторном запуске уже
пройденные модели/фазы/варианты пропускаются (resume по файлам в `cache/<model>/` и по
`results.json`).

### Результаты

- `benchmark/results/results.json` — полные результаты по каждой модели (eval — dict по
  quantize-вариантам: `['eval']['onnx']`, `['eval']['fp16']`, `['eval']['int8']`, `['eval']['int8-calib']`);
  это журнал, по которому работает resume (годится как есть на любой Orange Pi 5 Pro — железо фиксировано)
- `benchmark/results/summary.tsv` — TSV-сводка для просмотра (метрики эталона берутся из onnx-варианта)
- `benchmark/results/report/report.md` — отчёт с графиками (11 PNG): точность vs время на кадр
  по задачам/поколениям; генерируется автоматически в конце прогона (`make report` — вручную)
- `benchmark/results/benchmark.log` — лог со всеми stdout/stderr (не коммитится)

### Точность (eval.py)

eval.py гоняется в convert-контейнере на тех же кэш-файлах, что и FPS (onnx → `--backend cpu`,
rknn → `--backend npu --rknn-suffix _fp16/_int8/_int8-calib`), и считает метрики тем же
Pipeline (letterbox, постпроцесс, NMS), что и в продакшене. Вручную — одной моделью:

```bash
cd benchmark
python eval.py detect ../datasets/coco_val2017 \
    --model-dir ../cache/yolo11n --model-name yolo11n --backend cpu
```

Сопоставление задач (models.py → eval.py): `detect`→`detect`, `seg`→`segment`,
`cls`→`classify`, `pose`→`pose`, `obb`→`obb`, `sem`→`semantic`.

### Сравнение постпроцессов (ref/std/rko)

3-way проверка (`benchmark/run_3way_eval.py`) за один проход гоняет три колонки на
одном и том же тензоре и сравнивает preds с допуском:

- **ref** — эталонный NMS из ultralytics (`non_max_suppression` на том же std-тензоре),
  т.е. ровно то, что даёт штатный `.val()`. Байт-в-байт эталон.
- **std** — наш штатный постпроцесс (тот же, что в продакшен-Pipeline `percept/`);
  предсказания в orig-пространстве, затем перевод в letterboxed через `x*scale+pad_left`.
- **rko** — наш RK-opt постпроцесс (per-stride, формат выхода RKNN-деплоя).

Дальше в коде, конфигах и документации используются только сокращения `ref`/`std`/`rko`;
равенство колонок обозначается как `ref==std==rko`.

## Стресс-тест

Нагрузочный тест CPU + NPU + RAM с мониторингом температур и загрузки.
Не требует root — обычный пользователь из группы `docker` может запускать напрямую.
Root необходим только для режима `--overclock`.

```bash
# TUI-режим (по умолчанию): Unicode-бары, per-core CPU, температуры с градиентом
./stress_test.sh

# Компактный табличный режим (старый формат)
./stress_test.sh --compact

# 5 минут, макс. нагрузка на NPU (16 потоков)
./stress_test.sh -d 300 -s 16

# Только NPU, 10 минут
./stress_test.sh --npu-only -d 600

# С логом в CSV
./stress_test.sh -d 3600 -l stress_results.csv
```

| Опция | По умолчанию | Описание |
|-------|-------------|----------|
| `-d, --duration SEC` | `0` (до Ctrl+C) | Длительность |
| `-c, --npu-cores` | `0,1,2` | NPU ядра |
| `-s, --npu-streams` | `8` | Потоков инференса на ядро |
| `-m, --model` | `model/model.rknn` | RKNN модель |
| `-i, --interval SEC` | `2` | Интервал мониторинга |
| `-l, --log FILE` | — | CSV лог |
| `--npu-only` | — | Только NPU |
| `--cpu-only` | — | Только CPU + RAM |
| `--compact` | — | Компактный табличный режим (без Unicode-баров) |

TUI-режим (по умолчанию):
- Кластеры CPU: policy0 (LIT A55), policy4 (BIG0 A76), policy6 (BIG1 A76) с per-core sub-барами
- NPU: aggregate load bar (debugfs, fallback devfreq)
- RAM: usage bar
- Температуры: 3-цветный градиент (зелёный → жёлтый → красный) + throttle-индикаторы

Ctrl+C корректно останавливает все процессы и выводит финальные температуры.

Также доступен Python-аналог: `python3 stress_test.py` (опции аналогичны).

## Структура

```
percept/                     # Модули приложения
├── inference/               # Загрузка модели и инференс (RKNN/ONNX)
│   └── __init__.py          # ModelBackend: загрузка, infer, detect, reload
├── perception/              # Постпроцесс
│   └── __init__.py          # dfl(), nms()
└── io/                      # Ввод/вывод изображений
    └── __init__.py          # letterbox(), scale_coords()

main.py                      # Точка входа (async)
app.py                       # Flask HTTP: /frame, /objects, /settings, /cameras, /reload, /test
pipeline.py                  # Оркестрация: загрузка постпроцесса + вызов ModelBackend
config.py                    # Конфигурация (CLI/env; .env важнее окружения контейнера)
camera_source.py             # Камеры: USB, MIPI CSI IMX415, GigE, файл
camera_control.py            # Список камер для веб-интерфейса + запись выбора в .env
model_control.py             # Каталог моделей (model/ + cache/) и выбор точности
env_file.py                  # Чтение/правка локального .env (на месте, без rename)
image_tuning.py              # Мини-ISP: баланс белого, CCM, тон, детализация, AE (живые настройки)
video_loop.py                # Захват → изображение → поворот/отражение → detect → трекер → notify
tracker.py                   # Трекер: Kalman XYAH, ByteTrack-стиль, CMC, ReID-фузия
reid.py                      # ReID-эмбеддинги (RKNN osnet / ONNX CPU), докачка весов
websocket_server.py          # WebSocket push для live viewer
detector_frame.py            # DetectorFrame dataclass
docker-compose.yml           # Сервис percept
Dockerfile                   # Образ (rknn-toolkit-lite2 + OpenCV + pypylon)
model/                       # Активная модель (.rknn/.onnx + _postprocess.py + model_name.txt + quantize.txt)
templates/
├── index.html               # Live viewer (HTTP poll + canvas, меню настроек ⚙)
└── test.html                # Тестовая страница (галерея + drag-drop)
test/                        # Тестовые изображения
start.sh                     # Запуск сервера
stop.sh                      # Остановка сервера
deploy.sh                    # Деплой модели (конвертация + запуск, --int8 для калибровки)
setup_datasets.py            # Загрузка датасетов (task --mini/--full, или --coco/--dota/--cityscapes/--imagenet)
tools/
├── csi_cameras.py           # MIPI CSI IMX415: status/enable/check/probe (make csi-*)
└── dtbo/                    # DT-оверлеи камер: .dts + README (сборка make csi-dtbo)
oc_manager.sh                # Менеджер разгона (test/apply/revert/monitor/set)
oc_test.sh                   # Тест разгона (пошаговый переход по частотам)
stress_test.sh               # Стресс-тест NPU/CPU/RAM (bash, Ctrl+C)
stress_test.py               # Стресс-тест NPU/CPU/RAM (python)
bench_overclock.sh           # Бенчмарк с разгоном CPU/NPU/GPU (FPS до → разгон → FPS после)
overclock/
└── rk3588-opi5pro-oc.dts    # Device tree overlay для разгона Orange Pi 5 Pro
benchmark/
├── benchmark.py             # Оркестратор: --phase convert|validate|bench|eval; дефолт — полный прогон
├── convert_bench.py         # Фаза 1: экспорт + компиляция (4 RKNN/ONNX + postprocess на модель)
├── validate_bench.py        # Фаза 2: ONNX vs RKNN FP16+INT8 валидация (NPU/симулятор)
├── fps_bench.py             # Фаза 3: FPS + per-core CPU/NPU нагрузка
├── eval.py                  # Фаза 4: точность (все quantize-варианты, все 6 задач)
├── make_report.py           # Генератор отчёта с графиками (read reports from results.json)
├── models.py                # Списки моделей (FULL: 111, PILOT: 21)
├── run_3way_eval.py         # Interleaved 3-way проверка: ultra-NMS vs std vs RK-opt постпроцесс
└── results/                 # Журнал + отчёт (коммитятся): results.json, summary.tsv, report/
Makefile                     # Точка входа: make bench / bench-pilot / bench-model / report / csi-*
convert/
├── convert.py               # Конвертер YOLO → ONNX → RKNN (с кешем)
├── reid_market.py           # Конвертер рабочего ReID (osnet_x1_0_market → RKNN int8)
├── reid_rknn.py             # Конвертер ReID старого маршрута (x0.25/msmt, для истории)
├── templates/               # Шаблоны постпроцесса (7 задач: det/seg/cls/pose/obb/sem/detr)
├── patches/                 # RKNN-патчи
├── weights/                 # Исходные .pt
├── docker-compose.yml       # Docker compose конвертера
├── Dockerfile               # Образ конвертера (надстройка над percept-percept:latest)
└── model/                   # Активная модель для сервиса (.rknn/.onnx + postprocess)
cache/                       # Кеш конвертера: cache/<model>/{model}.pt|onnx|_fp16.rknn|_int8.rknn|_int8-calib.rknn|_postprocess.py
datasets/                    # Датасеты (скачиваются on-demand)
├── coco_val2017/            # COCO val2017 — detect, seg, pose (~19 GB)
├── dotav1/                  # DOTAv1 — obb (~1.9 GB)
├── cityscapes/              # Cityscapes — semantic
└── imagenet/                # ImageNet val — classify (~6.3 GB)
```

## Конфигурация

Значения по умолчанию — как в `docker-compose.yml`. `.env` в корне проекта
перекрывает окружение контейнера (ключи `LOCAL_ENV_KEYS` в `env_file.py`:
камера, ориентация, модель и все живые настройки изображения) — поэтому
`docker restart` не сбрасывает выбор, сделанный в веб-интерфейсе.

**Сервис и модель**

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `BACKEND` | `npu` | `npu` или `cpu` (`cpu` — ONNX) |
| `MODEL` | (из `model_name.txt`) | Имя модели без расширения |
| `MODEL_DIR` | `/app/model` | Каталог модели (может быть `/app/cache/<модель>`) |
| `MODEL_QUANT` | — | `fp16` / `int8` / `int8-calib` (суффикс файла `<имя>_<точность>.rknn`; пусто — `model.rknn`/`quantize.txt`) |
| `WEB_MODE` | `2` | `0` — без web, `1` — только WebSocket, `2` — WebSocket + HTTP UI |
| `HOST` / `PORT` | `0.0.0.0` / `5000` | Адрес и порт HTTP |
| `TEST_MODE` | `1` | Тестовая страница (файловый ввод) |
| `JPEG_QUALITY` | `85` | Качество JPEG (1–100) |
| `LOG_LEVEL` | `INFO` | Уровень логирования |
| `MASK_FORMAT` | `contour` | Формат масок в API: `contour` (полигоны), `base64` (маска), `none` |

**Камера**

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `CAM_MODE` | `auto` | `auto` / `csi` / `usb` / `ip` / `file` |
| `CAM_SOURCE` | — | Источник: IP/USB/путь к файлу |
| `CAM_W` / `CAM_H` | `0` / `0` | Разрешение кадра (`0` — авто) |
| `CAM_RESOLUTION` | `model` | `model` — рабочее разрешение модели, `source` — максимум камеры |
| `CAM_FPS` | `30` | Целевой fps USB-камеры |
| `CAM_USB_DEV` | — | Конкретная USB/V4L2 камера (`/dev/videoN` или `/dev/v4l/by-id/...`) |
| `CAM_GIGE_DEV` | — | GigE-камера: серийник/IP/имя |
| `CAM_ROTATE` | `0` | Поворот до инференса: `0`/`90`/`180`/`270` |
| `CAM_FLIP` | — | Отражение до инференса: `h`/`v`/`hv` |
| `CAM_CSI_DEV` | — | Узел rkcif при двух камерах (`/dev/video11` CAM1, `/dev/video0` CAM2) |
| `CAM_CSI_SIZE` | `4k` | Режим IMX415: `4k` (15 fps) или `720p` (до 90 fps) |
| `CAM_CSI_GAIN` | `-1` | Усиление 0…240 (`-1` — авто-экспозиция) |
| `CAM_CSI_VTS` | `0` | Длина кадра в строках (`0` — режимная: 2250/1963) |
| `CAM_CSI_AE_TARGET` | `56` | Цель AE по средней яркости кадра |
| `CAM_CSI_AE_CLIP` | `0` | Бюджет пересвета, % пикселей ≥250 (`0` — не ограничивать) |
| `CAM_CSI_AE_METER` | `average` | Режим замера AE: `average`/`center`/`spot` |
| `CAM_CSI_AE_LOCK` | `off` | `on` — заморозить текущую экспозицию |
| `CAM_WB` | `auto` | Баланс белого: `auto`/`off`/`2800`…`7500`/`manual` |
| `CAM_WB_R`/`_G`/`_B` | `1` | Ручные усиления каналов (режим `manual`) |
| `CAM_WB_TINT` | `0` | Зелёный ↔ пурпурный, −100…100 |
| `CAM_WB_MIX` | `50` | Сила авто-баланса: 0 — нейтральные поверхности, 100 — серый мир |
| `CAM_HL_NEUTRAL` | `0` | Нейтрализация светов, % (убирает зелень в ярких участках) |
| `CAM_CCM` | `none` | Матрица цвета: `none`/`natural`/`vivid`/`warm`/`cool`/`custom` |
| `CAM_CCM_MATRIX` | — | Своя матрица 3×3: 9 чисел через запятую |
| `CAM_SATURATION` | `1` | Насыщенность 0…2 |
| `CAM_HUE` | `0` | Оттенок −180…180° |
| `CAM_GAMMA` | `1` | Гамма 0.4…2.5 |
| `CAM_CONTRAST` | `1` | Контраст 0.5…2 |
| `CAM_BRIGHTNESS` | `0` | Яркость −100…100 |
| `CAM_BLACK_LEVEL` | `0` | Чёрный уровень 0…64 |
| `CAM_DENOISE` | `0` | Подавление шума, % (билатеральный фильтр) |
| `CAM_SHARPEN` | `0` | Резкость 0…2 |
| `CAM_EXPOSURE_EV` | `0` | Цифровая экспокоррекция, −3…+3 EV |

**Трекер** — см. раздел «Трекинг объектов» (`TRACKER`, `TRACKER_CONF`, `TRACKER_CMC`,
`TRACKER_MAX_AGE`, `TRACKER_COAST`, `TRACKER_TRAILS`, `TRACKER_REID`, `TRACKER_REID_RKNN`).

## Доступные модели

### Ultralytics YOLO (111 моделей)

| Семейство | Размеры | Задачи | Количество |
|-----------|---------|--------|------------|
| YOLOv3 | u, sppu, tinyu | detect | 3 |
| YOLOv5 | nu/su/mu/lu/xu, n6u/s6u/m6u/l6u/x6u | detect | 10 |
| YOLOv8 | n/s/m/l/x | detect, seg, cls, pose, obb | 25 |
| YOLOv9 | t/s/m/c/e | detect | 5 |
| YOLOv9 | c, e | seg | 2 |
| YOLOv10 | n/s/m/b/l/x | detect | 6 |
| YOLO11 | n/s/m/l/x | detect, seg, cls, pose, obb | 25 |
| YOLO12 | n/s/m/l/x | detect | 5 |
| YOLO26 | n/s/m/l/x | detect, seg, cls, pose, obb, sem | 30 |

## Эндпоинты

| Route | Метод | Описание |
|-------|-------|----------|
| `/` | GET | Live viewer (HTTP poll, SVR/CLT FPS, меню настроек ⚙) |
| `/frame` | GET | Последний обработанный JPEG; `?raw=1` — кадр до цвета/шума/резкости (для сравнения) |
| `/objects` | GET | JSON: детекции, fps, frame_id, модель, источник камеры, ориентация |
| `/settings` | GET | Всё для меню: камеры, модели, точности, ориентация, настройки изображения (22 контрола) |
| `/settings` | POST | Применить настройки. Блок `image` — вживую; камера/модель/ориентация — запись в `.env` и перезапуск |
| `/cameras` | GET | Список камер (совместимость; то же есть в `/settings`) |
| `/camera` | POST | Сменить камеру (совместимость): `{"id": "csi:/dev/video0"}` |
| `/rotation` | POST | Поворот кадра (совместимость): `{"deg": 180}` |
| `/reload` | GET | Перезагрузка модели (`?model=name&backend=cpu`) |
| `/test` | GET | Тестовая страница (галерея + drag-drop) |
| `/test/images` | GET | JSON: список тестовых изображений |
| `/test/images/<name>` | GET | Отдача тестового изображения |
| `/test/images/<name>` | DELETE | Удаление из галереи |
| `/test/upload` | POST | Загрузка изображения в галерею |
| `/process` | POST | Обработка загруженного файла |

## Мониторинг NPU

```bash
# Нагрузка + частота (всегда доступно)
cat /sys/class/devfreq/fdab0000.npu/load
# Вывод: 100@1000000000Hz  (нагрузка% @ частота)

# Только частота
cat /sys/devices/platform/fdab0000.npu/devfreq/fdab0000.npu/cur_freq

# Нагрузка по ядрам (требует debugfs, может быть пусто)
cat /sys/kernel/debug/rknpu/load

# Непрерывный мониторинг
watch -n1 'cat /sys/class/devfreq/fdab0000.npu/load'
```

## Известные ограничения

- YOLO-NAS, YOLOWorld не поддерживаются
- **MIPI CSI (IMX415)**: работает через сырой Bayer с `rkcif`; ISP `rkisp` без
  rkaiq (3A/IQ-файла для IMX415 нет) отдаёт нули, поэтому дебайер свой. Сервис
  использует одну камеру за раз — переключение CAM1/CAM2 в меню настроек.
- Компиляция RKNN на aarch64 медленная для больших моделей (>100 MB)
- RT-DETR runtime init падает на NPU (используется CPU)
- `quantize=16` (default) = float-модель; INT8 только с `quantize=8` + calibration
- INT8 калибровка на 512 изображениях
- GigE камера: первый захват может быть медленным (GVCP discovery)
- USB камера на WiFi: HTTP poll может давать ~5fps из-за RTT
- **RK3588S shared bus**: NPU инференс DMA может вызывать микро-глитчи USB камеры (~50мс). Код `camera_source.py` автоматически повторяет чтение при первом сбое перед закрытием камеры
- **Питание**: слабый БП вызывает brownout при одновременной нагрузке CPU+NPU+камера → перезагрузка. Рекомендуется БП ≥5V/4A
- **ONNX CPU на RK3588S**: инференс через CPU потребляет слишком много энергии и вызывает brownout. Используйте всегда `BACKEND=npu`
- **Конвертер Docker**: конвертация и eval в convert-контейнере идут на реальном NPU (`/dev/dri`), поэтому не запускайте их одновременно с работающим сервисом percept (конфликт NPU). Артефакты лежат в `cache/<model>/`, переносимы между сборками
- **GPU stress**: Mali-G610 использует проприетарный Bifrost kernel driver (DDK g21p0) без userspace библиотеки. Vulkan ICD (Panthor/Panfrost) не работает с проприетарным ядром. EGL Mesa fallback-ит на llvmpipe (CPU). GPU stress недоступен без `libmali.so` от Rockchip той же DDK-версии. CPU+NPU стресс покрывают ~95% peak power по общим power rail'ам

---

## Источники

Патч Detect.head (выход 9 тензоров `[box, cls, score_sum] × 3 strides`, DFL/decode/NMS на CPU) взят из форков airockchip:

- **airockchip/ultralytics_yolov8** — форк ultralytics с RKNN-экспортом для всего семейства YOLO (v5/v8/v9/v10/v11/v12). Основной источник патча Detect.head и конфигурации конвертера (mean=[0,0,0], std=[255,255,255]). См. [RKOPT_README.md](https://github.com/airockchip/ultralytics_yolov8/blob/main/RKOPT_README.md)
- **airockchip/rknn_model_zoo** — референсные постпроцессы (Python + C++) и eval-пайплайн для RKNN-моделей (pycocotools mAP). Источник `score_sum` ранней фильтрации и архитектуры C++ постобработки
- **airockchip/rknn-toolkit2** — конвертер ONNX→RKNN и RKNNLite runtime. Уже используется в проекте для установки `librknnrt.so` и `rknn_server` (см. раздел «Предустановка»)

## Что сделано (июль 2026)

### Полная русификация проекта
Все пользовательские сообщения, логи, docstrings, RuntimeError переведены на русский:
- `convert/convert.py` — конвертер, INT8 калибровка, dataset.txt логирование
- `percept/inference/__init__.py` — пайплайн NPU/CPU
- `pipeline.py`, `main.py`, `video_loop.py`, `camera_source.py`
- `websocket_server.py`, `detector_frame.py`
- `convert/patches/rknn_patch.py` — патч Detect.head для RKNN (по [airockchip/ultralytics_yolov8](https://github.com/airockchip/ultralytics_yolov8))
- `benchmark/convert_bench.py`, `benchmark/fps_bench.py`

**Не переводили:** HTTP ответы в `app.py`, `argparse` help, логи библиотек (ultralytics, RKNN toolkit, waitress).

### Docker
- Образ конвертера: `percept-converter:latest` — **надстройка над `percept-percept:latest`**
  (наследует python 3.11, rknn-toolkit-lite2, cv2/numpy/ffmpeg), сверху только тестовые
  зависимости: ultralytics, rknn-toolkit2, onnxruntime, onnxslim, pycocotools
- Конвертер работает на aarch64 Orange Pi 5 Pro, RKNN-инференс на **реальном NPU** через rknnlite
  (rknn-toolkit2-эмулятор — только fallback для x86)
- Образ прод: `percept-percept:latest` (сервис `percept` в docker-compose.yml)
- `docker-compose.yml`: сервис `percept`, переменные `MODEL`, `WEB_MODE`
- `convert/docker-compose.yml`: `image: percept-converter:latest`, сервис `convert`,
  проброс `/dev/dri` + хостовых `librknnrt.so`/`librknn_api.so`
- `config.py` читает `model/model_name.txt` если `MODEL` не задан

### Калибровка INT8
- Используются **все 5000 изображений** COCO val2017 (`datasets/coco_val2017/images/val2017/`)
- `_make_calib_yaml(task)` генерирует YAML на лету с полным `nc: 80` и `names: [...]` для всех задач (seg/semantic/obb/pose/classify)
- Исправлен баг: для segment/semantic теперь добавляются `nc` и `names` (раньше было `key missing ❌`)
- Ультралитикс `get_int8_calibration_dataloader()` читает **все** изображения из `data[split]`, без лимита, `fraction=1.0`, `batch=16`
- Прогресс-бар RKNN toolkit2 (`270/270`) — это внутренние шаги квантования, **не** количество изображений
- Добавлено логирование `dataset.txt` в `convert.py` (`_log_dataset_txt()`): ищет в `/tmp/dataset.txt`, `dataset.txt`, `calib_dataset.txt`, `*.txt` в рабочей директории — для проверки списка файлов, используемых при калибровке

### Бенчмарк
- Переписан `benchmark/benchmark.py` с флагом `--model` для запуска одной модели
- Resume-логика: `results.json` апсертится по модели; при рестарте завершённые фазы/варианты пропускаются
- Лог-файл в режиме `'a'` (сохраняется история)
- Статусы: ПРОЙДЕНО / ПРОВАЛ
- Сервис в docker-compose: `percept` (не `webcam`)
- `benchmark.py` без параметров = полный прогон (`make bench`), отчёт с графиками — автоматом в `benchmark/results/report/`
- TSV-суммаризация в `benchmark/results/summary.tsv`
- 4 варианта квантизации: onnx/none(fp16)/int8/int8-calib
- Фаза eval: точность через eval.py (top1/top5 для cls, mAP для det/seg/pose/obb, mIoU для sem), все 4 варианта, в convert-контейнере
- Per-core CPU/NPU нагрузка в fps_bench.py

### deploy.sh
Переписан в однокомандный деплой:
```bash
./deploy.sh yolo26n-pose       # FP16 RKNN (быстрый старт)
./deploy.sh yolo26n-pose --fp16       # то же
./deploy.sh yolo26n-pose --onnx       # ONNX на CPU (без NPU)
./deploy.sh yolo26n-pose --int8       # конвертация INT8 + запуск
./deploy.sh yolo26n-cls --int8-calib  # INT8 с калибровкой (ImageNet)
./deploy.sh                    # только запуск (использует .rknn из /model)
./deploy.sh yolo26n-pose --full-test  # конвертация + FPS тест
./deploy.sh weights/my-model.pt --fp16   # своя модель из convert/weights/
./deploy.sh weights/my-model.onnx --int8 # свой ONNX
```
Автозагрузка нужного датасета при первом запуске (COCO/DOTA/Cityscapes/ImageNet).
При конвертации записывает имя модели в `model/model_name.txt` и тип квантизации в `model/quantize.txt`.
Сервис читает оба файла при старте — имя модели и тип отображаются в заголовке вкладки браузера и в ответе `/objects`.
`deploy.sh` сбрасывает выбор модели из веб-интерфейса в `.env` (`MODEL_DIR=/app/model`,
`MODEL=`/`MODEL_QUANT=`), поэтому развёрнутая им модель не перекрывается прежним выбором.
Переменные окружения: `WEB_MODE`, `BACKEND` (для `--onnx`); имя модели берётся из `model_name.txt`.

### Стресс-тест
- `stress_test.sh` — bash-скрипт: NPU (через Python rknnlite) + CPU/RAM (stress), мониторинг температур, NPU load, CPU load
- `stress_test.py` — python-аналог с теми же возможностями
- Ctrl+C корректно останавливает все процессы
- Легенда столбцов выводится в шапке таблицы
- CPU%: расчёт через дельту `/proc/stat` (файл-состояние для обхода subshell)
- NPU: до 100% загрузки (3 ядра × 8 потоков, yolo26x-seg 66 МБ)

### Разгон (`bench_overclock.sh`, `oc_manager.sh`, `oc_test.sh`)

Менеджер разгона с проверкой стабильности по FPS. Автоматически определяет нестабильность.

#### Бенчмарк с разгоном:

```bash
sudo ./bench_overclock.sh                              # текущая модель
sudo ./bench_overclock.sh --model yolo11x-pose         # конкретная модель
sudo ./bench_overclock.sh --measure 30                 # дольше измерение (по умолчанию 20с)
sudo ./bench_overclock.sh --quantize int8              # только INT8
```

> При первом запуске скрипт автоматически устанавливает OC DTB overlay
> (разблокировка 2352/2400 МГц) и перезагружает систему.
> После ребута повторите ту же команду — начнётся бенчмарк.

#### Откат к стоковым частотам:

```bash
sudo ./bench_overclock.sh --revert
```

#### Два типа FPS-замеров:

- **Camera FPS** — реальная работа сервиса с камеры ( замер до и после разгона)
- **Inference FPS** — воспроизводимый замер с файлами с диска ( замеры между частотами, `pause/unpause` сервиса)

Сервис НЕ останавливается — на время inference-замеров делается `docker pause/unpause`.

#### Управление разгоном:

```bash
./oc_manager.sh status              # текущее состояние (без sudo)
sudo ./oc_manager.sh test           # тест всех частот + поиск макс. стабильной
sudo ./oc_manager.sh test --quick   # быстрый тест (стоп на первом FAIL)
sudo ./oc_manager.sh apply          # применить сохранённую конфигурацию
sudo ./oc_manager.sh revert         # откат к стоковым частотам
sudo ./oc_manager.sh set cpu=2400 npu=1000 gpu=800  # установить конкретные частоты
sudo ./oc_manager.sh monitor        # мониторинг + автооткат при нестабильности
sudo ./oc_test.sh --compare         # FPS на всех частотах (до и после DTB OC)
```

**Как работает проверка стабильности:**
- Замеряет FPS на стоковых частотах
- Устанавливает каждую частоту, замеряет FPS
- Если FPS падает >5% от baseline — считается нестабильным
- Разгон оставляется включённым после бенчмарка (откат через `--revert`)

**Откат DTB:**
```bash
sudo cp /boot/dtb/rockchip/rk3588s-orangepi-5-pro.dtb.bak \
         /boot/dtb/rockchip/rk3588s-orangepi-5-pro.dtb
sudo reboot
```

### Удалённые файлы
- `run.sh`, `run_nano.sh`, `benchmark/bench.sh` — заменены корневым `Makefile` (`make bench` и др.)

### Примечания
- `model/` и `cache/` созданы внутри контейнера — файлы принадлежат root; для правки
  (например, `model/postprocess.py`) нужен `sudo` или `docker compose run`.

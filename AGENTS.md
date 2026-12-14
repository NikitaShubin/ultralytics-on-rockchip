Все общение с пользователем должно вестись только на русском языке.
Коммиты и их сообщения — тоже только на русском.

## Правила проекта

### Данные — не в git
Все тестовые данные (датасеты, артефакты бенчмарков, логи) скачиваются скриптами on-demand.
Запрещено коммитить: `benchmark/data/`, `convert/datasets/`, `cache/`, логи (`*.log`, `logs/`),
артефакты eval (`*.pkl`).
**Исключение (коммитится)**: `benchmark/results/results.json` (журнал/resume), `benchmark/results/summary.tsv`
(сводка) и `benchmark/results/report/` (отчёт с графиками) — это аддитивные результаты на фиксированном
железе (Orange Pi 5 Pro), публикуются и позволяют продолжать бенчмарк на любой копии платформы.
Скрипты автозагрузки: `setup_datasets.py`, `benchmark/setup_datasets.py`.
YOLO-labels (detect/seg/pose) для эталонного ultralytics `.val()` генерируются из COCO JSON
скриптом `convert/setup_coco_labels.py` **внутри convert-контейнера** (numpy+cv2+ultralytics;
на хосте numpy нет). Ручной запуск:
`docker compose -f convert/docker-compose.yml run --rm --entrypoint python convert /app/convert/setup_coco_labels.py --all`.
Авто-вызов — из `convert.py:_ensure_coco_labels` (срабатывает при int8-calib для detect/segment/pose).
Калибровке и `eval.py` labels НЕ нужны (читают JSON напрямую). Структура как в ../percept:
`coco_val2017/labels/val2017` (detect, 5 колонок), `coco_pose/labels/val2017` (pose, 56 колонок),
`coco_seg/labels/val2017` (seg, полигоны); images coco_pose/coco_seg — hardlink'и на
`coco_val2017/images/val2017` (одна inode). iscrowd: в detect/pose ВКЛЮЧЁН (eval.py не фильтрует),
в seg отфильтрован. Файл на каждое из 5000 изображений (пустой `\n` без аннотаций).
Формат чисел — полная точность float64 (не %g).

### Относительные пути
Все пути в скриптах и конфигах — относительно корня проекта (`$(dirname "$0")` или `./`).
Исключение: системные хостовые пути (`/boot/dtb/...`, `/dev/...`, `/usr/lib/...`).

### Долгие процессы — в фон
Любые процессы, занимающие больше ~30 секунд (eval, бенчмарки, конвертация моделей, скачивание),
запускать в фон (`& disown`), а не блокируя терминал.
Логировать вывод в файл (`> /tmp/xxx.log 2>&1 & disown`).
Периодически проверять аутпут через `tail` или `grep`.
**ВАЖНО (2026-08-14): `nohup ... &` из bash-инструмента НЕ работает** — инструмент убивает фоновые
процессы своей сессии (eval молча исчезал без traceback, JSON не писался). Для фоновых docker-прогонов
обязательно использовать **tmux**: `tmux new-session -d -s eval 'docker compose ... > /tmp/xxx.log 2>&1'`,
потом `tail -f /tmp/xxx.log` / `ps aux | grep [e]val.py`. Сессию снять: `tmux kill-session -t eval`.

### Точка входа
Единая точка входа — корневой `Makefile`: `make bench` (полный прогон всех моделей + отчёт),
`make bench-pilot`, `make bench-model M=yolo26n`, `make report` (пересборка отчёта из результатов).
`run.sh`/`run_nano.sh`/`benchmark/bench.sh` УДАЛЕНЫ. `benchmark/benchmark.py` без параметров = полный прогон
(convert+validate+bench+eval) с автогенерацией отчёта; флаги (`--phase/--model/--quantize/--pilot/
--force/--report-dir/--skip-report`) — только ограничения. `--report-dir` обязан быть ВНУТРИ
`benchmark/results/` (в контейнер монтируется только results, run_report сам транслирует путь).

## Work State (автообновляемое)

### Objective
**Эквивалентность eval.py vs ultralytics .val (ref/std/rko)**. Проверено для yolo11n (все 5 задач),
yolo26n (все 6 задач), yolo12n (detect) и всей линейки real-time моделей — все три колонки совпадают.
RKNN-деплой (fp16/int8/int8-calib) работает и используется (веб-выбор точности, `deploy.sh --int8`).
Пайплайн и постпроцесс — часть проекта; постпроцесс обязан использоваться в конверторе
(шаблоны `convert/templates/`). Открытых задач по плану эквивалентности нет: регрессия
генерации постпроцесса покрывается фазами eval/3-way, исходный `PLAN.md` закрыт и удалён
(2026-12-06, история в git). Текущее состояние — этот файл (`AGENTS.md`).

### Инфраструктура
- **`setup_all.sh` — подготовка чистой платы одной командой (2026-12-08)**: `sudo ./setup_all.sh`
  (`make setup`) = 4 идемпотентных шага: (1) пакеты `curl`/`dtc`, Docker (`docker.io`+
  `docker-compose-v2`, фолбэк `docker-ce`+`docker-compose-plugin`) + `systemctl enable --now docker`
  + пользователь в группе `docker`; (2) `tools/setup_rknn.sh`; (3) `tools/setup_csi.sh enable`
  (на не-Orange Pi пропускается, перезагрузка требуется только если узлов `/dev/media*` ещё нет);
  (4) образы percept + converter. Модель НЕ конвертируется (это делает `./deploy.sh <модель>`
  после перезагрузки). Флаги `--reboot/--no-csi/--csi-dev/--skip-images`; `ORIG_ARGS` сохраняются
  перед разбором, иначе `exec sudo -E bash "$0" "$@"` терял аргументы. `.env`, созданный под
  root, chown'ится на `SUDO_USER`.
- **Грабли сети (2026-12-08): HTTP/1.1 режется, HTTP/2 — нет.** На этой плате `pip` (HTTP/1.1)
  качал `torch` 483 МБ со скоростью ~0.1 МБ/с (полтора часа, сборка `percept-converter`
  висела), `curl` с HTTP/2 — 9–11 МБ/с (проверено: `curl --http1.1` 88 кБ/с против
  `--http2` 10 МБ/с на одном URL). **Фикс: `convert/Dockerfile` ставит зависимости через
  `uv pip install --system --no-cache`** (uv уже в percept-образе, качает по HTTP/2) —
  весь набор (torch/torchvision/ultralytics/rknn-toolkit2/onnxruntime) скачался за ~60 с.
  Вывод для любых будущих загрузок на этой плате: не `pip`/`urllib`, а `uv` или `curl`.
- **Первичная подготовка хоста — двумя скриптами (2026-12-08)**: `make rknn-setup` →
  `tools/setup_rknn.sh` (идемпотентно: версия `/usr/lib/librknnrt.so` vs `RKNN_MIN_VERSION` 2.3.2,
  бэкап `*.bak-rknn-<ts>`, `/usr/bin/rknn_server`, systemd-юнит `rknn_server.service` с
  `enable --now`; флаги `--check/--force/--no-service/--uninstall`), `make csi-setup` →
  `tools/setup_csi.sh` (сборка `tools/dtbo/*.dtbo` через `dtc` + `python3 tools/csi_cameras.py enable`
  ПОД SUDO НА ХОСТЕ, без Docker-образа). Проверки окружения общие: `tools/preflight.sh`
  (`docker_ready`/`rknn_ready`/`ensure_mountpoints`) подключается из `deploy.sh` и `start.sh`.
  Причина появления: на чистой плате `make csi-enable` запускался в `percept-percept:latest`,
  которого до первой сборки нет, а сборка требовала группы `docker` → замкнутый круг.
  Заодно `sudo systemctl enable docker` (демон был `disabled`, контейнеры не поднимались после ребута).
- **convert-образ = НАДСТРОЙКА над percept-percept:latest (2026-08-09)**: `convert/Dockerfile` теперь
  `FROM percept-percept:latest` (а не `python:3.11-slim`) → наследует rknn-toolkit-lite2, cv2/numpy, ffmpeg,
  тот же python 3.11; сверху добавляются ТОЛЬКО тестовые зависимости (ultralytics, rknn-toolkit2, onnxruntime,
  onnxslim, pycocotools). Ноль дублей с percept: обновления percept (rknnlite и т.п.) попадают в convert
  автоматически при пересборке. **convert-контейнер инферит rknn на РЕАЛЬНОМ NPU**
  (устройство — Orange Pi 5 Pro, RK3588, aarch64, НЕ x86!): в `convert/docker-compose.yml` добавлены
  volumes хостовых `librknnrt.so`/`librknn_api.so` в `/usr/lib/` (как в percept) + проброшен `/dev/dri`.
  `ModelBackend` (percept/inference/__init__.py) берёт `rknnlite` первым → реальный NPU, `rknn-toolkit2`
  (эмулятор) — только fallback, если rknnlite недоступен. **ПОЛЬЗОВАТЕЛЬ ОТКЛОНИЛ дампы preds через npz**
  (долго + износ носителя) — метрики считаются там же, где инференс.
- **Benchmark eval-фаза**: `benchmark/benchmark.py` гоняет `benchmark/eval.py` в convert-контейнере
  (`docker compose run`): `onnx → --backend cpu`, `fp16/int8/int8-calib → --backend npu --rknn-suffix _fp16/_int8/_int8-calib`.
  `results.json['eval']` — dict по вариантам (onnx/fp16/int8/int8-calib); TSV берёт эталон из onnx-варианта.
  `eval_bench.py` УДАЛЁН.
- **Таймауты eval/convert/validate/bench = НЕТ (2026-08-28)**: `CONVERT_TIMEOUT`/`EVAL_TIMEOUT`/`VALIDATE_TIMEOUT`/
  `BENCH_TIMEOUT` в `benchmark.py` — `_read_timeout(env)` → `None` (без потолка) по умолчанию; env-переопределение
  (`BENCH_CONVERT_TIMEOUT`/`BENCH_EVAL_TIMEOUT`/`BENCH_VALIDATE_TIMEOUT`/`BENCH_TIMEOUT`) остаётся. Причина:
  жёсткий 4ч-потолок onnx-eval (CPU) убивал легитимную работу тяжёлых моделей (yolov3u → `{}` → resume по кругу).
  `_run_container` переписан с `subprocess.run` на `Popen+communicate(timeout=...)`: при истечении процесс прибивается
  (`SIGKILL`), а накопленный частичный stdout/stderr логируется хвостом (`_dump_partial`, 50 строк) для дебага.
  Системные таймауты НЕ тронуты: ensure_dataset 7200с (:117), docker inspect/stop/kill/start 10-30с (:149-192),
  cleanup 30с (:434), convert.py датасет 7200с (:326) и DOWNLOAD_TIMEOUT (:505).
- **eval.py CLI**: добавлен `--rknn-suffix` (прокинут в Pipeline → ModelBackend).
- **Сопоставление задач**: models.py (`detect/seg/cls/pose/obb/sem`) → eval.py (`detect/segment/classify/pose/obb/semantic`)
  через `TASK_TO_EVAL`; eval.py ожидает КОРЕНЬ датасета (не images/val2017) → новый `_container_dataset_root()`.
- **`cache/yolo11n/yolo11n.onnx` СЛОМАН (перезаписан std-версией 2026-08-09, 1 выход вместо RK-opt 9)**:
  RK-opt постпроцесс `yolo11n_postprocess.py` (per-stride) с ним падает (IndexError). При необходимости
  восстановить: `ensure_rko_cache('yolo11n', ..., force=True)` (перегенерит RK-opt ONNX через convert).
- **Мини-датасеты**: `datasets/{coco128,coco8-pose,imagenet100,...}` добавлены в `.gitignore`.

### Interleaved runner (benchmark/run_3way_eval.py)
- Один цикл по кадрам: на каждом кадре ref (ultralytics nms на том же std-тензоре), std (наш std
  постпроцесс), rko (наш RK-opt постпроцесс); сразу сравнивать preds, копить только tp-агрегаты и счётчики
  расхождений; при расхождении сохранять только эти изображения (diverged-список).
- Конфликт Pipeline решён: `Pipeline._load_postprocess` грузит глобальный `sys.modules['postprocess_mod']` —
  поэтому работаем с `ModelBackend` напрямую и загружаем постпроцессы под уникальными именами (`pp_std`, `pp_rko`).
- ref = `non_max_suppression(max_time_img=1000)` из `ultralytics.utils.nms` (НЕ ops) на std_raw
  (letterboxed-пространство); std/rko — наш постпроцесс (orig) → перевод в letterboxed через `x*scale+pad_left`.
- Сравнение с допуском: score 1e-6, bbox 1e-3, angle 1e-4, kpts 1e-3, mask 0.01; class_id строго.
- Метрики — инкрементальные per-image tp (`_box/_pose/_seg/_obb_tp_per_image` + `_ap_finalize(prefix=...)`);
  pycoco в интерливе не нужен.
- classify/semantic: ref == std по построению (тот же std_raw); semantic — инкрементальная confusion-матрица
  per-image (OOM-фикс, см. ниже).
- Результат: `cache/3way_results/<model>-<task>_interleaved.json` (ref/std/rko, diverged-счётчики, equal-флаги, preds).
- **ВАЖНО: имена моделей для задач** — std_model_dir/rko_model_dir строятся из МОДЕЛИ, а не task:
  `yolov8n-seg segment`, `yolov8n-pose pose`, `yolov8n-cls classify`, `yolo11n-obb obb`, `yolo26n-sem semantic`
  (иначе загружается detect-кэш `yolov8n_std` → `std_raw[1]` IndexError).
- **НАЙДЕН КРИТИЧЕСКИЙ БАГ nms-мутации**: `non_max_suppression` делает `prediction[..., :4] = xywh2xyxy(...)`
  через `transpose`-вью инплейс; `torch.from_numpy(np.asarray(std_raw[0]))` БЕЗ копии → nms молча портит буфер
  std_raw (xywh→xyxy). `_nms_det` обязан использовать `.copy()` (run_3way_eval.py:678), иначе последующий
  `std_pp.postprocess(std_raw)` применяет xywh2xyxy повторно → сломанные bbox.
- **Diverged-кадры при near-tie**: у ultralytics-NMS и нашего NMS при почти/равном score (разница ≤ 1e-6)
  редкие кадры выбирают разных кандидатов; повторы могут давать разное число preds (недетерминизм torch-NMS).
  Метрики при этом НЕ меняются.

### Инфраструктура docker
- **docker работает без sudo** (группа docker). Ad-hoc команды (eval, smoke-тесты)
  гонять через convert-сервис (тот же `percept-converter:latest`, NPU-доступ):
  `docker compose -f convert/docker-compose.yml run --rm --entrypoint python convert <script> ...`
  (у образа ENTRYPOINT=convert.py — для произвольных команд нужен `--entrypoint`).
  Фоновые прогоны: `nohup ... > /tmp/xxx.log 2>&1` или `docker exec -d` в одноразовом
  контейнере, запущенном `docker compose run`; лог — в bind-папке cache/.
  (bash-инструмент таймаутит 120s и убивает фоновые процессы — запускать через tmux).
  Контейнер `percept` (percept-percept) НЕ подходит (нет ultralytics).
  **segsmoke УДАЛЁН (2026-08-11)** — был дублем convert-сервиса.

### Important Details
- **Прод-образ percept БЕЗ torch/ultralytics (осознанно)**: постпроцессы шаблонов обязаны работать только на
  numpy+cv2. OBB-шаблон раньше импортировал `ultralytics.utils.metrics.batch_probiou` → в проде падал весь
  видеопоток (ModuleNotFoundError в каждом кадре → пайплайн-поток умирал → «камера не подключена»). Теперь
  `_probiou()`: в convert-контейнере (есть ultralytics) — эталон torch, иначе numpy-порт `batch_probiou_np`
  (расхождение пар < 3e-4, float64 vs float32). Урок:.templates НЕ должны тянуть eval-only зависимости.
- **video_loop._capture_loop защищён try/except**: ошибка модели/постпроцесса убивает только объекты кадра
  (кадр отдаётся пустым, лог раз в 10с), НЕ весь поток. Раньше исключение молча убивало _capture_loop →
  frame замирал и сервис показывал заглушку «камера не подключена».
- **Камера: разрешение/формат по умолчанию от модели** (`CAM_RESOLUTION=model`, `CAM_W/H=0`): USBCamera
  выбирает формат MJPG→YUYV, размер = working size модели (input_size); `source` = максимум камеры.
  Logitech C525: MJPG работает всегда (640×480 в «урезанном» режиме, до 1920×1080 в норме), YUYV залипает
  на 176×144 после USB-сбоев (set не применяется даже с хоста) — поэтому MJPG первый кандидат.
- **Камера после USB-сбоев падает на full-speed (12 Мбит/с)**: high-speed-пара порта камере недоступна
  (dmesg: `usb 4-1 ... error -71`, «Maybe the USB cable is bad?»), v4l2 показывает только форматы 160…640px.
  Лечение только физическое: переткнуть камеру в свободный USB-порт (лучше USB3/A — он совместим с USB2-камерой,
  камера получает 480 Мбит/с и весь набор форматов до 1920×1080). Сервис подхватывает переподключение сам
  (watchdog по inode в camera_source). `USBDEVFS_RESET` (ioctl 0x5514 через docker --privileged)
  восстанавливает камеру, но остаётся на full-speed.
- **System freezes under sustained CPU load** (even 2 containers) due to 8GB RAM exhaustion + thermal throttling. Workaround: run 1 container at a time (`mem_limit: 5.5g` в `convert/docker-compose.yml`) or for eval use `--limit 500`.
- **YOLO26 export — end2end по умолчанию**: ультралайтс 8.4.105 экспортирует yolo26 в ONNX с NMS в графе (выход `[1,300,6]`), НЕ raw. `.val()` умеет оба формата: `DetectionPredictor.postprocess` → `non_max_suppression(..., end2end=model.end2end)`. Для честного сравнения (как yolo11) std ONNX экспортируется с `end2end=False` → raw (`benchmark/export_std_onnx.py:58`).
- **YOLO26 — НЕТ DFL**: box = 4 канала (ltrb-отступы) напрямую; `reg_max=1` → `NO_DFL=True` в шаблонах. RK-opt per-stride: тройка [box(4), cls(C, sigmoid), sm(1)] × nl; seg добавляет coeff(32)+proto(160); sem = один выход (см. ниже).
- **yolo26 RK-opt выходы**: detect [1,4]+[1,C]+[1,1] per stride; pose [1,4]+[1,1]+[1,51] (nc=1 person); seg [1,4]+[1,C]+[1,32] ×3 + proto[1,32,160,160]; obb [1,4]+[1,C]+[1,1] (angle в box, GRID [128,64,32], 1024); cls [1,1000] на 224; sem [1,19,1024,1024] (logits) для RK-opt, std sem = argmax-карта [1,1024,1024] (bake_argmax в SemanticSegment). semantic_postprocess обрабатывает ОБА формата (ndim==3 → argmax по каналу; ndim==2 → карта как есть).
- **RK-opt патчи = полная сеть** (airockchip-стиль): головы ОСТАЮТСЯ в графе (NPU), на CPU выносится только декодирование (DFL/dist2bbox/grid) + NMS. Это НЕ «отделение головы от бэкбона».
- **Primary goal: eval.py on std ONNX must give EXACT same metrics as ultralytics .val() on the same model.** RK-opt is secondary priority.
- **RK-opt ONNX models have sigmoid baked into** `cls_scores` outputs (values are in 0-1 range). Postprocess must NOT apply `sigmoid()` to cls_scores. Only kpts confidence needs sigmoid.
- **RK-opt pose keypoint decoding must use YOLO11 standard formula**: `(offset * 2.0 + grid - 0.5) * stride`. The `if True:` branch (simple offset) is wrong.
- **Classify preprocessing**: ultralytics uses PIL Resize(224, bilinear) + CenterCrop(224) + ToTensor(/255). Pipeline's default letterbox is wrong for cls.
- **`/255.0` bug fixed**: `ModelBackend.infer()` no longer applies `/255.0` unconditionally. Instead, `/255.0` is applied only in the default letterbox preprocessing path. `custom_preprocess` returns [0,1] tensor directly.
- **val-NMS ultralytics — multi_label=True**: `models/yolo/detect/val.py postprocess` вызывает `nms.non_max_suppression(..., multi_label=True, nc=self.nc, rotated=True)`. Это даёт per-box-per-class расширение (каждый бокс × каждый класс с conf>thresh), т.е. у val БОЛЬШЕ предсказаний, чем у single-label постпроцесса. eval-постпроцессы detect/obb обязаны использовать multi-label expand (`np.where(cls > CONF_THRESH)` → x=[box[i], cls[i,j], j]) + class-aware NMS (offset `cls_id*MAX_WH`).
- **ЗАПРЕЩЕНО форсировать imgsz при экспорте/валидации** (2026-08-06): рабочее разрешение берётся из исходного .pt (args.imgsz) — конвертер так и делает (export без override), Pipeline детектит вход из модельного файла. Еval НЕ заменяет разрешение: eval.py строит тот же `Pipeline`, input_size из ONNX shape (percept/inference/__init__.py:88-89) или INPUT_SIZE постпроцесса (:93-113).
- **Аудит входов ONNX (2026-08-06)**: все cache-модели на нативном разрешении КРОМЕ obb (640 vs 1024). Мусорные не-нативные ONNX верхнего уровня удалены.
- **ВНИМАНИЕ (2026-08-07): `/tmp/opencode` ОЧИЩЕН при перезагрузке** — все бэкапы и ad-hoc скрипты утеряны. Не полагаться на /tmp/opencode.

### Completed (технические фиксы, без значений метрик)
- **Телеметрия в eval (2026-08-11)**: (1) `benchmark/telemetry.py` НЕ импортировал numpy → eval падал в `summarize()` с `NameError: name 'np' is not defined`. Фикс: добавлен `import numpy as np`. (2) NPU-частота/загрузка НЕ читались внутри контейнера (`/sys/kernel/debug` недоступен) → `npu_freq_avg/load` были null. Фикс: в `convert/docker-compose.yml` добавлен mount `/sys/kernel/debug:/sys/kernel/debug:ro`. Теперь eval возвращает полную телеметрию (freq=1000 МГц, load, temps, cpu_freq_ratio, throttled).
- **ПРОБЛЕМА one2one РЕШЕНА (2026-08-07)**: yolo26 end2end-модели: ультралайтс `model.fuse()` (Exporter, exporter.py:801-817) для end2end-голов УДАЛЯЕТ cv2/cv3 (one2many) и оставляет ТОЛЬКО one2one_cv2/one2one_cv3 → наш патч `_resolve_heads` неявно брал one2one → RK-opt давал другие логиты. **Фикс**: в `export_onnx_only`/`export_and_compile` перед export ставим `m.end2end=False` на всех модулях + `model.end2end=False` → fuse() оставляет cv2/cv3, RK-opt = one2many как std. Переэкспортированы все 6 RK-opt ONNX (проверено: model.23 cv3=30, one2one=0).
- **YOLO12n = стандартная голова Detect** (reg_max=16, DFL, end2end=False, выход [1,84,8400]) — RK-opt патчи и шаблоны yolo11 подошли БЕЗ изменений; отличие только в backbone (A2C2f attention). Официальных весов yolo12 для seg/pose/obb/cls НЕТ — только detect n/s/m/l/x.
- **Pose: GT в letterboxed-пространстве**: у ultralytics `Format(normalize=True)` нормализует bboxes/kpts по letterboxed-изображению 640×640 (LetterBox уже применил scale+pad); `_prepare_batch` умножает на imgsz → GT в letterboxed 640-пространстве. GT маппится как `orig_px*scale + pad` (НЕ `orig_px/iw*640`). letterbox percept `round`→`ceil` (ultralytics использует `min(math.ceil(w*scale), imgsz)`) → входы pixel-идентичны.
- **Segment: mask_overlap=True по умолчанию**: SegValidator val использует `Format(mask_overlap=True)` → `polygons2masks_overlap((640,640), letterboxed_segments, ratio=4)` даёт один (160,160) int-слой со значениями 1..N (1 = инстанс с максимальной площадью, N = минимальной; маленькие рисуются поверх больших через `np.maximum`). Инстансы и cls сортируются по площади (desc). `_prepare_batch` декодирует per-instance: `masks = (overlap == i+1)`. Метрика: `mask_iou` + `match_predictions` + `ap_per_class`. Реализовано в `compute_inmemory_seg_map`.
- **OBB**: GT `rboxes = xyxyxyxy2xywhr` (orig) → letterboxed `bbox[..., :4].mul_(imgsz[[1,0,1,0]])` (cx,cy,w,h×640); метрика `batch_probiou` + `match_predictions` + `ap_per_class`. `ratio_pad` в pbatch = `((gain,gain),(pad_x,pad_y))`. Реализовано в `compute_inmemory_obb_map` + `xyxyxyxy2xywhr_np` (numpy-реплика cv2.minAreaRect, правило w<h swap).
- **obb ref**: ультралайтс NMS имеет time_limit (2.0+max_time_img*bs) и под CPU-нагрузкой урезает preds. Для честного ref задавать max_time_img=1000 (monkeypatch nms.non_max_suppression) или сравнивать по capture preds. Ультралайтс не определяет task для obb-ONNX — нужно `YOLO(onnx, task='obb')`, иначе val идёт как detect (нули).
- **sem-этап**: eval.py semantic ветка реализована (`compute_inmemory_sem_map` — реплика SemanticMetrics: confusion [gt,pred], pad GT=255, mIoU только по present классам, pixacc) + `letterbox_semantic_gt` (NEAREST к new_unpad=isz-pad + copyMakeBorder 255) + `load_cityscapes` + `apply_cityscapes_label_mapping`. Порог определения raw mask: `gt.max() > 18` (trainId всегда 0..18). **ВАЖНО для rko (ИСПРАВЛЕНО 2026-08-07)**: `_rknn_semantic_segment` (convert/patches/rknn_patch.py:96) РАНЬШЕ заменял bilinear-апсэмпл на nearest → rko != std. **Фикс: переведён на bilinear align_corners=False (как std)**.
- **OOM-фикс semantic (исправлен)**: semantic-ветка копила все pred/gt-карты (1024² int64) → OOM-kill; фикс — инкрементальный confusion matrix per-image + `sem_metrics_from_matrix()`.
- **Метод ref sem подтверждён**: `SemanticSegmentationValidator` ЕСТЬ в 8.4.105 (models/yolo/semantic/val.py), `.val()` на std ONNX (task='semantic') работает и даёт mIoU байт-в-байт == eval.py. Ключи результата: 'metrics/mIoU' и 'metrics/pixel_acc'.
- **EVAL_PRECISE=True** (detect/seg/obb): bbox float, БЕЗ `int()`/`clip()` — метрика ultralytics не клипает. eval-режим: `MIN_WH=1, MAX_DET=300, DEDUP_ENABLED=False`.
- **OBB эквивалентность**: фикс multi_label=True NMS в obb-постпроцессе (single-label давал меньше preds и заниженную метрику). GT-маппинг per-axis (sx=(isz-pad_w)/w, sy=(isz-pad_h)/h).
- **Поза equivalence**: исправлены БИТЫЕ yolo-лейблы (регенерация) — прежняя дельта была из них.
- **DETECT эквивалентность**: `EVAL_PRECISE=True` в std-постпроцессе (float bbox без int()/clip — ultralytics метрика не клипает).
- **SEG эквивалентность**: `r.box.map50` — это BOX-метрика, НЕ mask! mask-метрика из tp_m. Pred-маски байтово идентичны.
- **cls std**: two bugs fixed — (1) wrong preprocessing (PIL Resize(224)+CenterCrop(224)+ToTensor vs letterbox), (2) double `/255.0` in `infer()`.
- **detect eval mode**: now sets `MIN_WH=1, MAX_DET=300, DEDUP_ENABLED=False` to match ultralytics postprocessing. Previously `MIN_WH=40` filtered small objects.
- **`load_yolo_as_coco` keypoints**: now extracts 17 keypoints (x,y,v) from YOLO pose labels (56-value format: `class cx cy w h x1 y1 v1 ... x17 y17 v17`). Previously ignored keypoints entirely — caused pose eval to return all -1.0.
- **ref падал с "Dataset ... images not found, missing path .../convert/datasets/coco8/images/val"**: `datasets/coco8` был симлинком на абсолютный хостовый путь → внутри контейнера битый. **Фикс**: заменить симлинк на реальную копию. УРОК: в `datasets/` не должно быть симлинков на абсолютные хостовые пути — только реальные директории.
- **Parallel NMS в eval.py (2026-08-10)**: полный eval fp16/onnx на 5000 кадров упирался в
  torchvision NMS на 30000 кандидатов: при conf=0.001 fp16-шум > 0.001 → expand даёт 672000 кандидатов
  → NMS = **1.35с/кадр** на ARM (у ultralytics `.val()` ТО ЖЕ САМОЕ — тот же `torchvision.ops.nms`
  на тех же 30000; int8 быстрый, т.к. квантование обнуляет шум). **Фикс**: детект-ветка eval.py
  переведена на конвейер — infer (NPU) последовательно в главном потоке, pre-NMS шаги
  (decode/expand/sort) там же, NMS+reverse+format — в `ThreadPoolExecutor` по числу ядер
  (`_big_core_count()` = все ядра из sched_getaffinity, на RK3588 = 8; решение пользователя 2026-08-12:
  прежний замер «8 хуже 4» (11.8с vs 17.2с на 8 кадрах) был артефактом методики — полный прогон
  probe_parallel показал N=4→3.0-3.5x, N=8 ещё +9% на detect и ровную загрузку A55). torchvision NMS
  освобождает GIL → потоки дают реальный параллелизм. Ускорение: 1500→507мс/кадр (2.7x, 93% от
  теоретического предела для 4 ядер), полный fp16 eval yolo26n = **42 мин** вместо ~2ч.
  Результаты байт-в-байт совпадают с шаблонным `postprocess` (сверка в prof_one_frame.py: OK).
  `_detect_pre_nms`/`_detect_nms_finish` — точная копия шагов detect_postprocess.py:137-203.
  Батч-инференс не встроен (см. ниже).
- **Parallel segment NMS (2026-08-12)**: профиль показал, что в segment-ветке при conf=0.001
  узкое место — постпроцесс 2.17с/кадр (NMS на 30000 кандидатов + process_mask_160), infer всего
  77мс, coco-conv 1мс, seg_tp 61мс. **Фикс**: та же схема, что в detect — `_seg_pre_nms`
  (decode→conf-filter→multi-label expand→cap, eval.py) на главном потоке, `_seg_nms_finish`
  (class-aware NMS→process_mask_160→reverse letterbox→формат) в ThreadPool по `_big_core_count()`.
  Проверено: 2.3с → 0.87с/кадр (2.6x); результаты байт-в-байт == шаблонному `postprocess`
  (сверка в prof_seg_pipeline.py: 0/30 расхождений по bbox/score/class/masks_160).
  Pose остаётся последовательным (кандидатов мало).
- **Эксперимент батч-инференса (2026-08-10)**: `benchmark/prof_batch_infer.py` собрал std ONNX batch=8
  → RKNN fp16 static [8,3,640,640] (в /tmp/bs8_test_*, рабочие файлы НЕ тронуты) и замерил на реальном
  NPU: bs8×1 = 470ms на 8 кадров vs bs1×8 = 649ms → **1.38x** на yolo26n (nano — NPU недогружен и на
  batch-1; для x-линейки, где NPU насыщен, прирост больше). Для eval батч дал бы лишь ~1.4x сверху
  (NMS-пул всё равно доминирует ~340мс/кадр); в продакшене (conf=0.25) полезнее: infer 81→59ms/кадр.
  Конвертер под батч НЕ переделывали.

### Interleaved runner — исправленные баги (2026-08-08)
(1) **nms-мутация std_raw**: `_nms_det` без `.copy()` портил буфер std_raw (xywh→xyxy инплейс) → std постпроцесс ломался. Фикс `.copy()` в run_3way_eval.py:678. (2) **'masks' vs 'masks_160'**: canon_ref писал 'masks', а canon_objs/_seg_tp_per_image/compare_preds ждали 'masks_160' → KeyError. Унифицировано на 'masks_160'. (3) **segment/pose постпроцессы клипали bbox ВСЕГДА** (не под `if not EVAL_PRECISE` как detect) → ref vs std bbox diff. Фикс в шаблонах `convert/templates/{segment,pose}_postprocess.py` + патч сгенерированных кэш-файлов. (4) **semantic-ветка** использовала постпроцесс (возвращает orig-пространство) при GT в letterboxed → TypeError 'dict'; переведена на raw argmax (`raw[0][0].argmax(0)`) как eval.py (run_3way_eval.py:633-647).

### Решение пользователя (2026-08-10): старый пайплайн остаётся основным
- **НЕ переходим на новый ultralytics-RKNN пайплайн (B-путь) полностью**: точность int8 в нём падает
  (B fp32=0.542→int8=0.435, −20%) против нашего RK-opt (A fp32=0.523→int8=0.518, −1%).
  Старый пайплайн (`percept/` + RK-opt постпроцесс) — по умолчанию.
- **Производительность НЕ страдает** (замер на yolo11n, 640, NPU, conf=0.25):
  наш infer=43.3ms + постпроцесс=14.7ms (25%) = 57.9ms (~17 fps);
  их infer=47.0ms + NMS=9.0ms = 56.0ms (~18 fps). Разница ~2ms (3%) — узкое место NPU,
  не CPU-постобработка. Их NMS тоже на CPU (декодирование у них в графе).
  Eval-режим (conf=0.001, multi-label) НЕ репрезентативен: постпроцесс раздувается до секунд
  из-за 8400×80 кандидатов → замерять скорость только в продакшен-конфиге (conf=0.25).
- **Восстановимость пайплайна при обновлении ultralytics — высокая**: рантайм `percept/`
  НЕ импортирует ultralytics (только rknnlite+numpy) → продакшен не ломается.
  Зависимость только в экспорте/бенчмарках: `rknn_patch.py` патчит головы по стабильным
  атрибутам (cv2/cv3/nl/proto/one2one), метрики `ultralytics.utils.*` (ap_per_class, box_iou,
  non_max_suppression, polygons2masks_overlap) — стабильный API. Экспорт в фикс. контейнере
  (8.4.105): пока образ не пересобран с новой версией — ничего не сломается.

### Completed (2026-08-08…08-12: параллельность eval, fps_bench, конвертер, полные бенчмарки)

- **probe_parallel.py** — изолированное исследование параллельности eval без правок production-кода:
  воркер-подпроцесс + monkeypatch `_big_core_count` через env `PROBE_WORKERS`, сэмплер CPU per-core /
  NPU / температур, resume (`cache/probe_parallel.json`), охлаждение до 60°C, логи
  `cache/probe_parallel_logs/`. Итог (limit=300, fp16): detect 556с (N=1) → 158 / 146 / 143с
  (N=4/6/8) = **3.5x**; segment 612 → 205 / 207 / 211с = **3.0x**; onnx не параллелится (infer
  занимает все ядра). N>8 вредит (+12% detect, +25–35% segment), N=8 ≈ N=4. Метрики байт-в-байт
  при любом N. Решение: `_big_core_count()` = все 8 ядер.
- **Троттлинг в fps_bench**: NPU freq/temp, `thermal_max_c`, `cpu_freq_ratio` (только по нагруженным
  ядрам), `_wait_no_throttle` перед каждым повтором (`--throttle-timeout` 600с), колонка
  «Троттлинг» в TSV.
- **fps_bench JSON**: rknnlite печатает без `\n` → `run_fps` ищет `rfind('{"model"')` + `raw_decode`.
- **Resume-логика convert**: проверяются ВСЕ варианты (onnx/fp16/int8/int8-calib), `convert_bench.py`
  на кеширующем `run_convert()`, `_build_rknn` собирает во временной папке (иначе `copy2(src, src)`).
- **Инвентаризация real-time**: добавлены yolov3-tinyu, yolov9t, yolov10n (патч v10Detect);
  RT-DETR / YOLOE / YOLO-NAS не включаются.
- **Все 5 шаблонов** обрабатывают оба формата (std + RK-opt per-stride), `_generate_postprocess`
  без плейсхолдеров, py_compile OK.
- **Полные бенчмарки (завершены, `benchmark/results/`)**: yolo26n-det — map50/map50-95: onnx
  0.5684/0.4085, fp16 0.5677/0.4082, int8 0.5590/0.3986, int8-calib 0.5576/0.3961; fps
  5.2 / 12.98 / 17.31 / 17.29. yolo26n-seg — seg50/seg95: onnx 0.5331/0.3321, fp16 0.5320/0.3315,
  int8 0.5206/0.3237, int8-calib 0.5176/0.3207; fps 3.62 / 6.94 / 8.06 / 8.03. Все варианты
  `throttled=false`.

### Completed (2026-08-14: отчётность, OOM-фикс eval, cls NPU)
- **Этап 1 — честная отчётность**: `benchmark.py` теперь проверяет только ОЖИДАЕМЫЕ по сценарию поля
  (`model_is_complete(result, phases, quantize)` + `_eval_done`/`_bench_done`/`_validate_done`/`missing_parts`),
  `recompute_status(results, quantize)` пересчитывает status всех записей, `sys.exit(1)` при FAILURES
  или незавершённых фазах, `processed`-список в `[ИТОГ]`, сценарный resume bench (для onnx-сценария
  ждём только cpu-fps). Код возврата `exit 1` при FAILED>0 (раньше это делал `run_nano.sh`, удалён).
  `convert.py:_calib_img_dir` принимает
  jpg/jpeg/png/bmp (sem int8), `setup_datasets.py` curl `-sS`. run_fps переехал в convert-контейнер
  (cls/obb bench теперь работают: yolo26n-cls CPU_fps=24.73 вместо -1). Лимит памяти — `mem_limit: 5.5g`
  в convert/docker-compose.yml (НЕ `docker compose run --memory=4g` — такого флага нет!); eval/bench
  перезапуск — флаг `--force` в benchmark.py (обходит BOTH скипов: верхний `model_is_complete`
  и пофайловые done_keys). **Почему 5.5g, а не 4g**: при conf=0.001 fp16/pose/seg на 5000 кадров
  дают 1.5M записей (max 300/кадр) → pycoco-накопление требует ~4.2-4.5GB; obb (вход 1024 + torch)
  на старте берёт ~4.2GB. При 4g — OOM-kill (exit 137). Хост 8GB — держать один контейнер за раз.
- **Этап 2 — рефакторинг eval.py (OOM-фикс, exit 137)**: причина OOM — пул копил futures ВСЕХ кадров
  (masks_160 25KB×детекция → seg падал на ~2500/5000). Единый пайплайн: `_Accumulator` (инкрементальные
  tp-агрегаты + pycoco + dump), `_drain_one` — FIFO-окно futures `window=max(2, n_workers*2)`, `_preprocess`,
  `_letter_meta`, `_install_fast_nms`, `_wrap_det_preds`. **GIL-инсайт**: numpy (process_mask_160,
  polygons2masks_overlap, box_iou) в 8 воркерах ДЕГРАДИРУЕТ от GIL-контеншна (segment 2.5с/кадр вместо
  0.98с). Итоговая архитектура: cpu (onnx) — БЕЗ пула (infer занимает все ядра; пул лишь вредил: 143→270с);
  npu detect — пул 8, `_detect_tp_worker` (NMS C++ + box_iou); npu segment — пул 8 только `_seg_nms_only`
  (NMS C++), а masks+tp на ГЛАВНОМ (`_seg_finish` + `_seg_tp_per_image`). Эквивалентность подтверждена
  --limit 300 байт-в-байт vs старый код для onnx det/seg/pose (MATCH). Скорость npu: detect 59с/100,
  segment 165с/100.
- **Этап 3 — cls NPU top1≈0.001 → 0.9**: причина — RKNN-модель собрана с `std=255` (NPU САМ делит вход
  на 255), а custom_preprocess (cls ToTensor) возвращал [0,1] → двойная нормализация (вход≈0 → случайные
  классы). letterbox-путь отдаёт NPU [0,255] — согласован. **Фикс**: `percept/inference/__init__.py:detect()`
  для custom_preprocess при backend != 'cpu' умножает тензор на 255. CPU-путь не тронут (top1=0.71394).
- **Базлайны (старый код, --limit 300 onnx)**: yolo26n det map50=0.6476/inmem 0.6395; seg map50=0.3757/
  inmem_seg 0.6092; pose map50=0.8145/inmem 0.6244/inmem_pose 0.4919. Файлы `/tmp/base_*.json` + скрипт
  `/tmp/cmp_eval.py` (исключает телеметрию). Новый код MATCH по всем трём.
- **Эти пункты ВЫПОЛНЕНЫ (проверено 2026-12-06)**: eval для yolo26n-seg, pose (fp16/int8/int8-calib),
  obb, cls и sem заполнен в `benchmark/results/results.json` — eval есть у 111 из 111 моделей,
  ошибок нет. Ночной прогон вёл `/tmp/phase5.sh` (утрачен при перезагрузке, больше не нужен).

### Трекинг объектов (2026-10-24, Фаза 1)
- **`tracker.py` — свой трекер** (boxmot НЕ используется — только референс; AGPL снимается):
  Kalman XYAH на numpy + двухпроходная ассоциация (ByteTrack-стиль: высокий conf ≥0.5 → треки,
  затем слабые 0.1–0.5 → свободные треки; новые треки только из уверенных), класс-консистентность,
  Hungarian = scipy.optimize.linear_sum_assignment (scipy добавлен в requirements прод-образа).
  CMC (компенсация движения камеры, вкл по умолчанию при TRACKER=on): cv2 LK-поток +
  estimateAffinePartial2D (RANSAC) на даунскейле 320px → аффинный сдвиг mean треков до предсказания.
  Реализация по статьям ByteTrack/Bot-SORT, не copy-paste.
- **Дефолт деплоя не изменился**: `TRACKER=off` (env/CLI `--tracker on|off`, `TRACKER_CMC=sof|off`).
  Трекер живёт в `video_loop._update_tracks` после `pipeline.detect` — постпроцессы/eval-контракт не тронуты.
  Сбросы: зацикливание FileSource (`FileSource.loops`/`CameraManager.loops`), смена модели,
  переоткрытие источника. Ошибка трекера изолирована try/except (асобыный rate-limited лог), не убивает поток.
- **UI**: `templates/index.html` — `colorForTrack` (золотой угол HSL) + `#id` в лейбле при наличии
  track_id; без трекера — прежний цвет по классу.
- **`reid.py` — докачка весов по требованию (ultralytics-стиль)**: osnet_x0_25_msmt17 ONNX (907КБ, HF
  `anriha/osnet_x0_25_msmt17`) → `model/reid/` (compose: вложенный rw-маунт; в гит НЕ кладётся,
  `.gitignore` `model/reid/`), атомарно (.part → rename), зеркало env `TRACKER_REID_URL`.
  ONNX фиксированный батч **[16,3,256,128] → (16,512)** — годится сразу под RKNN-конверсию (Фаза 2).
- Замеры (RK3588): `Tracker.update()` 25 объектов/720p — **2.7 мс** ядро, **4.7 мс** с CMC (~5% кадра
  @11fps); e2e fps 11–12 == baseline без трекера; юнит-тесты/усечённые синтетические — все пройдены
  (ID стабильны, окклюзия 5 кадров удерживает ID, слабые det, OBB→AABB трекается, CMC-панорама 8px/кадр).
- Dockerfile: COPY tracker.py reid.py. knowledge: onnxruntime грузит скачанный osnet (CPU) — проверено.

### Трекинг: Фаза 2 ReID (2026-10-24)
- **ТЕСТИРОВАННЫЙ КОНТРОЛЬ ЛИЦЕНЗИИ**: ultralytics-пакет = **AGPL-3.0** (метаданные pypi-колеса 8.4.182
  подтверждают: `License: AGPL-3.0`). Встроенные трекеры ultralytics нам НЕЛЬЗЯ копировать — привяжет
  весь percept-сервис к AGPL (то же правило, что с boxmot). Режим: читать как референс в convert-контейнере,
  свой код писать по статьям. Прод-образ остаётся БЕЗ torch/ultralytics.
- **`convert/reid_rknn.py` — конвертер ONNX→RKNN** (env `REID_QUANT=int8|fp16`,
  `REID_CALIB_SRC=/app/video/people.mp4` — РЕАЛЬНАЯ калибровка кропами из видео, иначе `.npy`
  (16,3,256,128)); зеркали mkdir; запуск:
  `docker compose -f convert/docker-compose.yml run --rm -v ./video:/app/video:ro --entrypoint python3 convert /app/convert/reid_rknn.py`
- **Результаты NPU-osnet (RK3588, percept-percept:latest, полный /dev)**:
  - fp16 RKNN: 135–178 мс/batch16 (была тоже сравнена с CPU ~76 мс — МЕДЛЕННЕЕ!);
  - int8 RKNN (синт. и с РЕАЛЬНОЙ видео-калибровкой): косина vs fp32 = **0.19** на ИДЕНТИЧНЫЙ вход —
    квантование osnet/rcnn global-conv на RKNN СЛОМАНО (меж-ID-косина 0.999 от 0.983 fp32);
    скорость int8 67–75 мс == CPU-холостной 73–76 мс — NПУ никакого WIN не даёт.
  - вывод: ReID на NPU не целесообразен в текущей форме: единственный жизнеспособный путь — ONNX CPU.
- **`reid.ReidEngine` (Фаза 2)**: `backend='rknn'|'onnx'`; `embed(frame, boxes)` — кропы RGB
  128×256 → (K,512) L2-норм; батч фиксированный 16 (паддинг+слайс); RKNN путь требует
  `/app/model/reid/osnet_x0_25_msmt17.rknn` (конвертация отдельной командой), иначе процессов нет.
- **Интеграция трекера + ReID**: Track._feat (EMA 0.15), фузия стоимости
  `cost = 0.5*(1-IoU) + 0.5*(1-cos)`, гейт по фузии 0.6 (проход 1) / 0.45 (проход 2); у пар без
  эмбеддинга — прежний IoU-гейт. Эмбеддер сбоит/отсутствует → деградация до чистого IoU (прозрачно).
  `video_loop`: `TRACKER_REID=on` создаёт `ReidEngine()` (RKNN-маршрут), сбой → лог+работа без ReID.
- **e2e (people.mp4)**: `TRACKER=on TRACKER_REID=on` → **fps 4.0–4.5** (embed 67–76 мс/кадр +
  yolo-infer ~60 мс + трекер 4.7 мс: NPU-и-CPU-конкурент) vs fps 9–12 без ReID; track_id появились
  (nid ~19 при n ~23, maxid 23–28 — рост спавнов из-за окклюзий/пересечений). По критерию ≤1 fps
  ReID на дефолт НЕ проходит: **дефолт `TRACKER_REID` не активируется, ReID — только опция**.
- Деградация fps при `TRACKER=on` БЕЗ ReID отсутствует (fps 9.5 == baseline).
- **Поиск «квантуемой» ReID-модели (2026-10-24, пилот)**: официальный torchreid zoo (HF
  `kaiyangzhou/osnet`) — собраны и прогнаны int8-RKNN (кропы people.mp4, метрики: pairwise-corr
  = корреляция int8-vs-fp32 pairwise-матриц сходства — главный прогностик для ReID):
  | модель | cos(i8,fp32) | pairwise-corr | int8 NPU speed | CPU fp32 | вывод |
  |---|---|---|---|---|---|
  | osnet_x0_25 | 0.19-0.35 | — | 67-76 мс/b16 | 73-76 мс | коллапс, сломано |
  | osnet_x1_0 | 0.24 | **0.755** | 102 мс/b16 | 974 мс | без дискриминации |
  | osnet_x0_5 | — | **0.918** | 58 мс/b16 | ~450 мс | corr ок, скорость лучшая |
  | osnet_ibn_x1_0 | 0.559→0.96* | 0.962 | 278 мс/b16 | ~910 мс | квантуемо, медленно |
  | osnet_ain_x1_0 | 0.559* | **0.980** | 297 мс/b16 | ~910 мс | квантуемо, медленно |
  (*) per-embed cos смещён (логический сдвиг направлений), но ОТНОШЕНИЯ между персонами
  сохраняются на 92-98% — ReID-структура близка; «same/cross по синт. меткам» невалидны.
  **Плоский head (standard OSBlock, GAP+FC) = ломается на RKNN int8 систематически**
  (x0.25/x1.0), **AIN/IBN (instance-norm, особы от conv1 IN/attention) квантуются**, НО
  NPU не ускоряет их (elementwise-heavy attention/IN ≈ 280-300 мс/b16) — fps-критерий
  «ReID бесплатно» ещё дальше от цели NPU-варианта. Артефакты: `model/reid/alternatives/`
  (onnx+rknn, в гит НЕ кладётся). Скрипты: torchreid osnet.py (MIT) + чекпоинты HF
  kaiyangzhou/osnet; build/convert в `/tmp/opencode/reidq/` (не персистентно).
  `convert/reid_rknn.py` теперь принимает env `REID_SRC`/`REID_DST` (переопределение путей).
- **Split-схема (RK-opt стиль: ствол int8 NPU + голова fp32 CPU) и калибровки (2026-10-24)**:
  trunk (featuremaps.conv1..conv5) → int8 RKNN, голова (GAP+FC+BN) → fp32 CPU ONNX (~11 мс
  batch16). torch checkpoint (kaiyangzhou/osnet combineall ep150) грузится в torchreid
  архитектуру (MIT) чисто (missing=0). Методика сравнения: 16 кропов people.mp4 × 3 кадра,
  e32 = свежий fp32 ONNX (не anriha), метрики cos(int8_i vs fp32_i)/corr pairwise-матриц/разброс.
  | trunk x0.25 int8 + head fp32 | cos | corr | e2e/batch16 |
  |---|---|---|---|
  | normal+channel (4 конфига калибровки ниже — все ~0.90) | 0.34 | 0.898 | 44.6-47.7 мс |
  | **mmse** (24 мин конверт) | 0.309 | 0.904 | 45.0 мс |
  | **kl_divergence** | 0.282 | 0.896 | 46.6 мс |
  | **method=layer** | 0.286 | 0.895 | 44.8 мс |
  | x0.5 trunk split | 0.145 | 0.899 | 60.0 мс |
  **ВЫВОД**: plain-osnet ствол int8 на RK3588 hard-capped corr≈0.90, per-векторный cos 0.1-0.34 —
  никакая калибровка (normal/mmse/kl/layer, x0.25/x0.5/x1.0) не поднимает; голова НЕ виновата
  (user-гипотеза «перенести голову» проверена — не лечит). `w8a16` на rk3588 НЕ поддерживается
  toolkit'ом. Лучший NPU-кандидат остаётся ain_x1_0 int8 (corr 0.98, но 297 мс/b16 — ~7.4x от
  fps-бюджета кадра). Практический деплой ReID = ONNX-CPU fp32 (76 мс/b16, точный), env- knobs
  квантования теперь в `reid_rknn.py` (`REID_QALGO`/`REID_QMETHOD`/`REID_QDTYPE`). Прогонщик
  hmjMENTS: `/tmp/opencode/reidq/` (build_split.py, probe5/6.py, conv5-7.log, watcher.log).
- **Про boxmot**: в актуальном master (v25) ReID-модели = families {osnet (x0.25…x1.0, ain,
  ibn), csl_tinyvit} — полного «зоопарка» больше нет; чекпоинты cualquiera torchreid-совместимы,
  но целенаправленно mobilenetv2/resnet50_fc512 не проверены (torchreid mobilenetv2.py/
  resnet.py есть в boxmot master; могли бы quantize — но boxmot их не распространяет как
  обученные msmt17 (только lmbn_n_*.pt 37MB,uby resnet50 heavy ≈ 300+ мс/b16) — смысл marginal.
- После теста дефолт-деплой восстановлен: `CAM_MODE=file CAM_SOURCE=/app/video/people.mp4`,
  TRACKER/TRACKER_REID=off.

### Трекинг: Фаза 3 — рабочий int8-NPU маршрут ReID (2026-10-24)
- **Прорыв по кейсу пользователя «поищи в интернете»**: готовые решения есть —
  `swdee/go-rknnlite` (production-пример ReID DeepSORT на RK3588, их тест-фото с GT
  в `go-rknnlite-data`: same-person Euclidean 0.42–0.46, different 0.68–0.87 —
  **int8 работает нормально**) + репозиторий рецептов `swdee/go-rknnlite-build/osnet-market1501/`
  (чекпоинт 10.4 МБ + 200 калибровочных картинок Market1501 committed). Ещё референсы:
  `Zhou-sx/yolov5_Deepsort_rknn` (★480, прод-DeepSORT с osnet rknn) и их серия клонов.
- **Рецепт swdee (воспроизводим раз-в-раз)**: torchreid osnet_x1_0 (num_classes=751, MIT
  код torchreid) + чекпоинт `osnet_x1_0_market...` → статический ONNX [1,3,256,128]
  opset 13 → RKNN int8 (`mean=[255*0.485,255*0.456,255*0.406]`, `std=[255*0.229,...]`,
  дефолт-квант normal/channel, калибровка 200 market-картинками, `rknn_batch_size=16`).
- **Проверка на нашем риге (swdee-тест GT кропы A1–A4/B,C,D, RK3588 NPU)**:
  | модель | euc same | euc diff | pairwise-corr vs swdee |
  |---|---|---|---|
  | swdee эталон batch8 | 0.33/0.41/0.44 | 0.93/0.94/0.95 | — |
  | наша реплика batch8 | 0.34/0.41/0.44 | 0.93/0.93/0.95 | **1.0** |
  | наша реплика batch16 | 0.34/0.41/0.44 | 0.93/0.93/0.95 | **1.0** |
  | наш старый int8 x0.25_msmt17 | 0.15/0.15/0.16 | 0.18/0.20/0.22 | 0.69 (collapse) |
  **Виноват чекпоинт, а не пайплайн**: `msmt17_combineall` (ep150 amsgrad, узкие
  активации x0.25) под int8-квантом смерти, plain **market1501 квантуется чисто**.
- **ВНИМАНИЕ: RKNN-модель требует NHWC-вход** [B,256,128,3] uint8 (NCHW даёт
  косы same/diff 0.86/0.85 — нет дискриминации). rknnlite принимает ОДИН стек-батч.
- **Деплой**: `model/reid/osnet_x1_0_market.rknn` (4.7 МБ, batch16) — self-contained
  конвертер `convert/reid_market.py` (скачал pth+картинки из GitHub, собрал onnx+rknn;
  md5 артефакта НЕ стабилен — rknn-компилятор недетерминирован, функциональная
  эквивалентность проверена: pairwise-corr 1.0 против эталона swdee). `reid.py`:
  RKNN-дефолт = osnet_x1_0_market (NHWC), фолбэк ONNX-CPU x0.25_msmt17 (докачка,
  остался); env `TRACKER_REID_RKNN` переопределяет RKNN-файл (имя в model/reid/ или
  абсолютный путь). Старый ломаный int8 x0.25 убран из кандидатов
  (declared в `_RKNN_FILES` комментарий-статус). `convert/reid_market.py` теперь
  поддерживает env `REID_QUANT=fp16` (fp16-вариант `osnet_x1_0_market_fp16.rknn`,
  6.9 МБ, ~193 мс/b16, качество даже чуть лучше int8); файлы model/reid root-owned —
  копировать/убирать только из-под docker.
- **e2e полевой A/B (people.mp4, 60с окно, трекер on)**: `TRACKER_REID=on` (NPU x1.0): fps
  avg **9.99** (min 8, max 11), уникальных track_id 47 (max 46) vs baseline без ReID
  fps **9.42** (min 6.5, max 11), unique 47 (max 47) — **fps-нейтрален** (в отличие от
  CPU-маршрута 4.0–4.5 fps), но ID-хаос в 60с окне НЕ сокращает (спавны те же).
  Простор по кейсу: сравнить на LONG-записи, возможно tune порогов cost-гейтов
  (эмбеддинг x1.0 market: same-person cos 0.89–0.94, diff 0.55).
- **Матрица fps (yolo26n-seg, people.mp4 e2e, 60-с окна, ~20-26 персон, 2026-10-24)**:
  | YOLO | ReID | трекер | CMC | fps avg | fps med |
  |---|---|---|---|---|---|
  | fp16 | — | off | — | 6.48 | 6.5 |
  | fp16 | — | on | sof | 6.11 | 6.0 |
  | fp16 | fp16 | on | sof | 5.88 | 6.0 |
  | fp16 | int8 | on | sof | 6.14 | 6.0 |
  | int8 | — | off | — | 8.18 | 8.0 |
  | int8 | — | on | sof | 7.27 | 7.0 |
  | int8 | int8 | on | sof | 6.87 | 7.0 |
  | fp16 | — | on | off | 6.31 | 6.5 |
  | fp16 | int8 | on | off | 6.23 | 6.0 |
  | int8 | — | on | off | 7.92 | 8.0 |
  | int8 | int8 | on | off | 7.27 | 7.0 |
  Опоры: bench без трекера fp16 6.94 / int8 8.06 (совпадает с №№1/5); вклад ReID-int8
  ~0-0.4 fps (шум), ReID-fp16 до −0.4; трекер −0.4-0.9; int8-YOLO +1.7-1.7 сег-постпроцесс
  критичен. ReID-NPU не проходит полезность в этой coverage (спавны не сокращает).
- **CMC on PEOPLE.MP4 (стабильный фон)**: `TRACKER_CMC=off` стабильно быстрее
  (+0.4…+0.65 fps int8-конфиги, шум на fp16); CMC (LK-поток+RANSAC ~45-60 мс/кадр)
  полезен только при дрожащей камере; для стационара держать `TRACKER_CMC=off`.
- **Дефолт compose changed (решение пользователя)**: `TRACKER=on` И `TRACKER_REID=on`
  — «пусть будет по дефолту, полезность решим по метрикам». Откат: env
  `TRACKER=off` / `TRACKER_REID=off`.

### Трекинг: Фаза 4 — ByteTrack-расширения (2026-10-26)
- **Понижение порога детекции `TRACKER_CONF`** (дефолт 0.1 = ByteTrack-уровень,
  второй проход 0.1–0.5 как в дефолт-трекере ultralytics; >0.24 = без понижения):
  трекер клиента (ByteTrack-стиль) умеет удерживать ID слабыми детекциями
  (0.1–0.5) — но детекции до CONF 0.25 из постпроцесса не выходят: слабые
  «молодые» объекты отвалантаны детектором. При env `TRACKER_CONF=0.1..0.24`
  постпроцесс-модуль патчится runtime (`CONF_THRESH=v` в `sys.modules[
  'postprocess_mod']`, idempotent каждый кадр перед detect в
  `video_loop._ensure_conf()`), а слабые unmatched после ассоциации
  скрываются из API (`video_loop._apply_conf`) — спавнят треки только
  ≥TRACK_HIGH (0.5); «ложняки» (unmatched низкие) не видны и не спавнят.
- **Coast (уход в прогноз)**: трекер и ТАК живёт без ассоциации до
  `MAX_AGE=30` кадров (Kalman продолжает предсказывать) — новые env-кнобы:
  `TRACKER_MAX_AGE` (дефолт 30) и `TRACKER_COAST=on|off` (деф. off) — при on
  lost-треки добавляются в объекты кадра (`_emit_lost` в tracker.py):
  `{bbox(прогноз), score, class_id/class_name, track_id, lost:true, trail}`.
  Прокидывается в UI: пунктирный bbox + «(lost)» в подписи.
- **Хвосты траекторий `TRACKER_TRAILS=on|off`** (деф. off): Track хранит
  deque центров bbox (maxlen TRAIL_LEN=24) — объекту в API добавляется
  `trail: [[x,y]...]`; на фронте рисуется линия (цвет по track_id, alpha
  0.55). Trail живёт и на coast-треках (догоняется прогнозом).
- Реализация: `Tracker(cmc, max_age, trails, coast)`, фильтр слабых после
  ассоциации — в `video_loop._update_tracks`, `DETECT_DEFAULT_CONF=0.25`
  (конф. в video_loop; CONF байтится в постпроцессе от конвертера).
- Проверено (live-камера yolo26n fp16 + TRACKER_CONF=0.15 + trails + coast):
  fps 11.29 (vs baseline CMC=sof 10.69 — σв рамках шума), trail до 24 точек,
  lost-треки (skateboard/car score 0.21) рисуются пунктиром по прогнозу.
- compose прокидывает env: TRACKER_CONF=0.1 (дефолт, 2026-10-26)/TRACKER_MAX_AGE/
  TRACKER_COAST=off/TRACKER_TRAILS=on (дефолт, 2026-10-26) — trails/пониженный
  порог видны в вебморде из коробки (коммит 08b8cc3); coast по желанию.
- **Live-камера**: C525 640x480 MJPG (30 fps фоновый захват), e2e fps с
  трекером+ReID ~10.5-11.0; CMC=sof на живой камере чуть медленнее CMC=off
  (те же ~0.5 fps — как на people.mp4). Поника порога det до 0.1 не менял fps.

### MIPI CSI-камеры (Orange Pi 5 Pro)

- **Зачем нужен DT-оверлей**: шлейфовые камеры (MIPI CSI) не видны как USB-устройства —
  их физика описана в device-tree. Базовый DTB держит `csi2-dphy*` в `disabled`, поэтому
  драйверы сенсоров (`ov13850`/`ov13855` встроены в ядро) не грузятся, i2c-шины камер
  (`i2c-7` = CAM1, `i2c-3` = CAM2 на OPi 5 Pro) не опрашиваются (сенсор без питания/клока
  не отвечает), `/dev/mediaN` и `/dev/videoN` не создаются. Оверлей `rk3588-opi5pro-cam1/2`
  включает i2c/MIPI/rkcif/rkisp и разъёмы камер — после перезагрузки ядро само поднимает
  сенсор и создаёт V4L2-узлы.
- **`tools/csi_cameras.py`** + `make csi-status|csi-setup|csi-enable|csi-check|csi-probe` —
  идемпотентная реконфигурация: `status` (плата, `overlays=`, `csi2-dphy*`, `/dev`, драйверы),
  `enable` (добавляет `overlays=opi5pro-cam1 opi5pro-cam2 imx415-cam1 imx415-cam2` в
  `/boot/orangepiEnv.txt` с бэкапом `.bak-csi-<ts>`), `check` (после ребута: сенсоры + V4L2-узлы),
  `probe` (отладка шлейфа: скан шин камер, `bind` драйвера, хвост dmesg, вердикт;
  `CSI_PROBE_ARGS='--watch 2'` — живой детектор: шевелишь шлейф и видишь ACK на экране).
  **Запуск на ХОСТЕ через `tools/setup_csi.sh` (sudo, Python stdlib)** — раньше это был
  privileged-контейнер `percept-percept:latest`, что ломало первый запуск: образа на чистой
  машине ещё нет, а docker-группы у пользователя нет → замкнутый круг. Контейнер больше не нужен.
- **БАГ i2c-пробы (исправлен 2026-12-05)**: `i2c_probe()` делал `os.write(fd, b'')`
  (zero-length write = «SMBus Quick»), но ядро для `count == 0` возвращает 0 **не выполняя
  транзакцию** → проба ВСЕГДА давала «устройства нет» (проверка на i2c-9/HDMI DDC, который ACK'ает
  на любой адрес: было False). Значит `make csi-check` до этого дня врал в сторону «сенсора нет».
  Фикс: писать один байт (`b'\x00'`). Урок для любой i2c-диагностики: проверяй пробу на заведомо
  отвечающем адресе.
- Штатные оверлеи поддерживают сенсоры OV13850 (i2c 0x10) / OV13855 (0x36) + VCM —
  официальные 13MP «4K» модули Orange Pi (90°/180° FOV). Для других сенсоров нужен
  свой DT-оверлей (драйверы imx415/imx464/gc8034/ov5695 в ядре есть, оверлеев нет).
- **Состояние на 2026-12-05**: оверлеи применены, DT сверен с vendor-DTS
  `rk3588s-orangepi-5-pro-camera1/2.dtsi` (orangepi-xunlong/linux-orangepi, ветка 6.1) — совпадает
  полностью: CAM1 → i2c-7, reset GPIO3_C4, pwdn GPIO3_C6, xvclk `CLK_MIPI_CAMARAOUT_M3`;
  CAM2 → i2c-3, reset GPIO3_A7, pwdn GPIO3_C5, xvclk `CLK_MIPI_CAMARAOUT_M1`; data-lanes 1–2.
  Регуляторов питания камер в DT НЕТ (питание с always-on рельсов) — софт их не отключает.
  **Но сенсоры не отвечают по I2C**: полный скан 0x08–0x77 пуст на i2c-0/2/3/6/7/10, ручной bind →
  `Unexpected sensor id(000000), ret(-5)`; i2c-3 при этом рабочая (ES8323 0x11 ACK). Значит модули
  электрически не видны (питание / контакт шлейфа / сам модуль), а не проблема DT.
- **Разъёмы на нижней стороне OPi 5 Pro**: `CAM1` — горизонтальный справа-снизу, `CAM2` —
  горизонтальный сверху по центру; рядом (в белой рамке в центре-снизу) `LCD` и `TOUCH` — вертикальные,
  это НЕ камеры. Камерные разъёмы 24-pin с контактами с двух сторон слота.
- **Модуль пользователя**: Orange Pi с несъёмным шлейфом `OrangePi 5-4K-100MM-V1` (100 мм), вставляется
  прямо в разъём платы без переходной платы. **Проверено по фото 2026-12-05 (после разворота):**
  модуль стоит в **CAM1** (фото пользователя повёрнуто на 180° относительно эталонного снимка платы;
  положение коннектора с шлейфом совпадает с `Camera1`, а разъём рядом с шелкографией `CAM2` —
  пустой, видны оба ряда золотых контактов). Шлейф в плату входит перпендикулярно, защёлка закрыта,
  перекосов нет. Модуль = металлический держатель + чёрный объектив (фикс-фокус).
  **I2C по-прежнему молчит** (полный скан 0x08–0x77 пуст и на i2c-7, и на i2c-3), т.е. внутри
  разъёма CAM1 контакта нет — либо сторона шлейфа, либо глубина посадки, либо сам модуль/шлейф.
  `make csi-probe` для проверки после каждого шевеления шлейфа.

### MIPI CSI: рабочий сырой путь IMX415 (2026-12-05)

- **Какая камера есть на самом деле**: в CAM1 (i2c-7, адрес 0x1a) определился **IMX415** — драйвер
  `imx415` привязан, поток идёт (3864×2192). В CAM2 (i2c-3, адрес 0x36) DT содержит `ov13855`,
  драйвер в ядре есть, но устройство **не привязано**: сенсор не отвечает по шине. То есть физически
  работает одна камера — в CAM1.
- **Оверлей**: `rk3588-imx415-cam1.dtbo` (свой, CAM1) + штатные `opi5pro-cam1/2`;
  `overlays=opi5pro-cam1 opi5pro-cam2 imx415-cam1` в `/boot/orangepiEnv.txt`.
- **ISP без rkaiq не годится**: `/dev/video22` (rkisp_mainpath) отдаёт нули — 3A нет, IQ-файла imx415 нет.
  Рабочий путь — сырой Bayer с CIF: `/dev/video11` (`stream_cif_mipi_id0`, media1).
- **Формат сырого кадра**: 3840×2160 полезных, **stride 5888** (payload 5760 + 128 нулей выравнивания),
  MIPI packed 12-bit (4 пикселя в 6 байтах). `S_FMT` на узле игнорируется (всегда полный кадр 12.7 МБ).
  Распаковка: `p0=b0|((b1&15)<<8)`, `p1=(b1>>4)|(b2<<4)`, `p2=b3|((b4&15)<<8)`, `p3=(b4>>4)|(b5<<4)`.
  **Обязательно резать stride**: `reshape(H, 5888)[:, :5760]`, иначе строки «съезжают» (косые полосы).
- **Порядок Байера — GBRG** (`cv2.COLOR_BayerGB2BGR`), как объявляет драйвер (`MEDIA_BUS_FMT_SGBRG10_1X10`),
  НЕ по fourcc: rkcif рапортует `RG12`, но при дебайере как RG получается маджента/фиолетовый оттенок.
- **Регистры сенсора** (только во время стриминга, иначе ENXIO; `I2C_SLAVE` даёт EBUSY — работать через
  `I2C_RDWR` с адресом в сообщении): VTS `0x3024` (24-bit LE), SHR0 `0x3050` (выдержка = VTS-SHR0),
  GAIN `0x3090` (16-bit LE, шаг 0.3 дБ, макс 240). Chip id `0x311A`: до старта потока 0xE0, после
  применения mode-таблицы — **0xE7** (обе величины валидны).
- **Скорость обработки (обновлено 2026-12-06)**: распаковка 12-bit сразу в 8 бит + half-res дебайер
  (четыре цветовые плоскости сэмплируются напрямую) = **36 мс/кадр** вместо 72–79; камера отдаёт
  **15 fps**. Потолок — сам сенсорный режим (3864×2192, драйвер объявляет 15 fps); `media-ctl` set
  1920×1080/1280×720 клампится к полному кадру — другого режима у вендорного драйвера нет,
  поэтому понижение рабочего разрешения модели на fps НЕ влияет.
- **Авто-экспозиция** (`CAM_CSI_GAIN=-1`): выдержка (SHR0) → усиление до 240 → VTS до 9000 (длиннее
  кадр и выдержка, ниже fps). Фиксированное усиление — `CAM_CSI_GAIN=0..240` (AE при этом выключен),
  длина кадра — `CAM_CSI_VTS`.
- **Светодиоды платы** (`blue_led`/`green_led`, trigger=heartbeat) на кадр не влияют — проверено
  выключением (`echo none > trigger` из privileged-контейнера); фиолетовый оттенок в вебморде даёт
  наложение маски sem-сегментации (`visualize`, alpha 0.4), а не сенсор.
- **Запуск в сервисе**: `CAM_MODE=csi`, модели из кэша — `MODEL_DIR=/app/cache/<модель>`
  (каталог `./cache` смонтирован в `/app/cache:ro`). Для sem-модели нужен `model.rknn` + `postprocess.py`
  (например, `cache/run_sem/` — симлинк на `yolo26n-sem_fp16.rknn`).

### MIPI CSI: скорость и потолок (2026-12-06)

- **10→15 fps двумя фиксами**: (1) `_CsiRawDevice` теперь `nbuf=4` — при двух буферах rkcif терял
  каждый третий кадр (10 fps), при 4–6 буферах 14.7 fps; нативный `v4l2-ctl --stream-mmap` даёт
  ровно 15.0 fps. (2) `CAM_CSI_VTS=0` = VTS режима (2250 для 4K): VTS 3000 = 8 fps, 2250 = 15 fps.
  Авто-экспозиция трогает VTS только после насыщения выдержки и усиления (в темноте fps снижается сам).
- **Сервис ограничен моделью, а не камерой**: yolo26n-seg fp16 — infer NPU 81–85 мс (медиана) +
  пре/пост 10–11 мс + JPEG 4 мс = **92–95 мс цикла → 10.5–11 fps**; int8 — infer 78.1 мс (+11%).
  Замер: `CsiRawCamera` + `Pipeline.detect` + `imencode` (как в `video_loop`), infer обёрнут таймером.
- **Конвейер уже частично есть, и это видно по цифрам**: захват/дебайер живут в отдельном потоке
  `CsiRawCamera._loop` и перекрываются с инференсом (4K — 56–66 мс на кадр, 720p — 9–13 мс), поэтому
  цикл = detect+JPEG (≈95 мс), а НЕ сумма захвата и инференса. Последовательная часть — только
  пре/пост (10–11 мс) и JPEG (4 мс): при полном их перекрытии было бы 1/0.081 = **11.8–12.3 fps**,
  т.е. потолок ускорения +12–14%, а не 2x — инференс 81–85 мс и есть узкое место.
- **Отбрасывание невостребованных кадров ДО распаковки — не помогает (проверено)**: экономит CPU,
  но заставляет `read()` ждать свежий кадр уже ПОСЛЕ завершения detect → камера перестаёт работать
  «наперёд», fps падает 10.5 → 7–9. Урок: поток камеры обязан опережать потребителя на кадр.
- **Быстрый путь дебайера** (`_to_bgr`): при цели ≤ половины кадра B/R берутся напрямую, G — среднее
  двух зелёных; средняя |diff| к полному пути 3.5/255, визуально идентично.
- **Второй режим сенсора — 720p@90 (2026-12-06)**: в драйвере imx415 для 2 полос есть
  `supported_modes_2lane[1]` = 1284×720, max_fps 90 (8664×2192@15 — первый). Переключение:
  `CAM_CSI_SIZE=4k|720p` (дефолт 4k), `CAM_CSI_VTS=0` = VTS режима (2250 для 4K, 1963 для 720p).
  Ставится ДВУМЯ ioctl: subdev-формат сенсора с `which=ACTIVE` (1; TRY=0 молча ничего не делает!) и
  S_FMT узла rkcif на ТОМ ЖЕ fd, что и буферы (закрытие узла между S_FMT и открытием потока
  возвращает формат режима сенсора). В S_FMT обязателен `pixelformat` (иначе EINVAL) — он берётся из
  G_FMT. Payload строки считается как `width*3/2` (4K: 5760 при stride 5888, 720p: 1926 при 2048;
  прежняя формула `bpl-128` для 720p неверна). Режим 4K узел отдаёт как 3840×2160 (кроп из 3864×2192).
- **Запись видео без нейросети (замер)**: 720p + `cv2.VideoWriter('mp4v', 30)` — 300 кадров за 10.0 с,
  пропусков 0; без лимита 39 fps (кодек 25.5 мс/кадр), т.е. 30 fps с запасом. 4K тем же кодеком —
  210 мс/кадр, без лимита 4.7 fps (для 4K нужен аппаратный/ffmpeg-энкодер). Камера в 720p отдаёт
  89.9 fps (VTS 1963), в 4K — 15.1 fps.
- **720p ≠ бесплатный fps для сервиса**: при 720p сервис тоже 10–11 fps (модель), CPU даже чуть выше
  (камера молотит дебайер 90 раз/с). Плюс 720p в сумерках шумнее: экспозиция ≤ 11 мс против 66 мс в
  4K, авто-экспозиция выкручивает усиление. Реальная польза 720p — запись 30+ fps и меньшая задержка.
- **Авто-экспозиция: пила и пересвет исправлены (2026-12-06)**. Прежний AE управлял только усилением
  и длиной кадра (VTS), а регистр выдержки SHR0 (`0x3050`; выдержка = VTS − SHR0) не трогал: драйвер
  ставит его в 8, т.е. **выдержка всегда максимальная**. В сумерках это давало пилу (усиление 148↔227,
  яркость 15↔180 на 0.5-с выборках), а при включённом свете — упор в пол: gain=0, VTS=2250, выдержка
  2242 строки, яркость 203–207 и **43.8% пикселей в пересвете**. Проверка вручную (двигали только
  SHR0): 1150 строк → 147, 850 → 112, 550 → 77, 350 → 54, 20 → 42 (яркость JPEG; пол ~42 — в кадре
  есть яркий источник, он выжигается при любой выдержке).
  Теперь AE — три ступени: выдержка (SHR0, 16…VTS−8 строк) → усиление (0…240, шаг 0.3 дБ) → длина
  кадра (VTS, 2250…9000), вниз — в обратном порядке (сначала усиление, потом выдержка); демпфер 1.6x
  за шаг, мёртвая зона 0.85–1.18 и пауза 2 тика (тик — каждый 3-й кадр) после записи регистров, иначе
  AE «перелетает» из-за задержки применения регистра. При смене VTS выдержка сохраняется (SHR0
  пересчитывается), а если была на пределе кадра — остаётся на пределе.
  Замеры (свет включён): установившийся режим gain=0, VTS=2250, **выдержка 421–426 строк**
  (12.5 мс), яркость 56.7–58.6, пересвет 0.0%, за 25 с — ни одной записи регистров; переход после
  рестарта сервиса 2242 → 1401 → 875 → 546 → 426 за ~0.6 с, монотонно, без перерегулирования.
  Тёмная ветка проверена принудительно (выдержка вручную укорочена до 60 строк): AE поднял её до 705
  и вернул 455 при gain=0, яркость 59.3 без колебаний. Урок: внешняя запись SHR0 мимо AE даёт
  «перелёт» на один шаг — AE масштабирует от своего состояния (441), а не от регистра; это артефакт
  теста, при обычной работе такого нет.
- **Цель AE — `CAM_CSI_AE_TARGET` (2026-12-06)**: средняя яркость 8-битного кадра (0–255), дефолт 56
  («18% серого»). На этой плате в кадре **белая стена**: на 56 она уходила в серый, поэтому для неё
  цель поднята до **150** — локальный `.env` (в гите его нет), дефолт в compose остаётся 56.
  Замер по перцентилям (живая камера): среднее 150, p50 155, p95 234, p99.9 246, **клиппинга (≥250)
  0%**; при 130 стена серая (p95 199), при 160+ начинается срез. Мёртвая зона сужена до ±3%,
  коррекция неполная (степень 0.7): с допуском ±18% AE застывал в случайной точке — одна и та же
  цель 150 давала то среднее 134, то 171. **Защиту от пересвета по гистограмме (перцентили вместо
  среднего) делать на второй камере** — здесь по решению пользователя сделано исключение: яркая цель
  допустима.
- **Пул потоков numpy/OpenCV (2026-12-06)**: seg-постпроцесс `coeffs @ proto` уходит в OpenBLAS,
  а тот по умолчанию поднимает пул по числу ядер и крутит его в спин-ожидании — сервис постоянно
  держал **6–7 ядер** (load ~7) при 10 fps. Фикс в `main.py` ДО импорта numpy/cv2:
  `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, плюс `cv2.setNumThreads(1)` сразу после
  `import cv2` (после первой операции пул уже создан и настройка не применяется). Итог: ~1.0–1.3 ядра
  (поток камеры + ingest), fps не изменился (10.0), нагрев и риск троттлинга ниже.

### MIPI CSI: CAM2 — что выяснено (2026-12-06)

- **Оба модуля — IMX415** (разные линзы). После перестановки модулей в CAM1 снова определился IMX415
  (`id 0000e0`), т.е. модуль, стоявший в CAM2, тоже IMX415; широкоугольный модуль в CAM1 работает,
  сервис отдаёт ~8 fps.
- **Сделан оверлей `rk3588-imx415-cam2.dtbo`** (`tools/dtbo/rk3588-imx415-cam2.dts`): переописывает
  `ov13850-2@10` → `sony,imx415` (0x1a, reset GPIO3_A7, power GPIO3_C5, клок M1), глушит `ov13855-2@36`.
  В `/boot/orangepiEnv.txt`: `overlays=opi5pro-cam1 opi5pro-cam2 imx415-cam1 imx415-cam2`. Оверлей
  применяется (`fdtoverlay` OK), драйвер пробуется: `imx415 3-001a: Unexpected sensor id(000000), ret(-5)`.
- **ИТОГ (2026-12-06): CAM2 исправен — дело было в ОРИЕНТАЦИИ ШЛЕЙФА**. При вставленном наоборот
  шлейфе линия PDN (GPIO3_C5) физически садилась в 0 (при `out=1`, `EXT_PORT`=0/3000, соседний RST
  A7 при этом 1/3000) — сенсор не включался, i2c-3@0x1a молчал. После разворота шлейфа на 180°
  (на выключенной плате) при загрузке `imx415 3-001a: Detected imx415 id 0000e0`, сервис
  `CAM_MODE=csi MODEL_DIR=/app/cache/run_seg TRACKER=off` отдаёт **10 fps**. Узел захвата CAM2 —
  media0, `/dev/video0` (`stream_cif_mipi_id0`), тот же rkcif, Bayer GBRG, stride 5888;
  `CsiRawCamera` находит узел сам (перебор `video*` по имени `stream_cif` + i2c-скан 0x1a).
  **Признак неверной ориентации: PDN-пад (C5 для CAM2 / C6 для CAM1) не выводится в 1 при
  вставленном шлейфе** — это не «сгоревшая» линия.
- **Прежний ошибочный вывод «CAM2 электрически мёртв»**: 40 проб с непрерывным сканом всех i2c-шин
  (0,2,3,6,7,9,10) по адресам 0x10/0x1a/0x36/... ничего не находили, хотя клок M1 включался
  (prepare=1, enable=2, 27 МГц) — причина была в ориентации шлейфа, а не в разъёме/питании.
- **НЕ ДЕЛАТЬ `unbind` драйвера imx415**: `imx415_remove` в вендорном ядре падает (oops, NULL pointer),
  после чего `bind` залипает в D-state навсегда — лечится только перезагрузкой. Повторная проба —
  `echo 3-001a > /sys/bus/i2c/drivers/imx415/bind` (устройство без драйвера, безопасно).
- **Схема платы (`tmp/OPI_5_PRO_Schematic.pdf`) ЧИТАЕТСЯ** (устаревшее «текст не извлекается» — неверно):
  `docker run --rm -v "$PWD/tmp:/w" python:3.11-slim sh -c 'pip install pymupdf; python3 -c "..."'`,
  `pymupdf` извлекает имена цепей (`page.get_text("words")`) и рендерит кропы в PNG. Лист 18 (стр. 17) —
  разъём «Cam1» (I2C7), лист 19 (стр. 18) — «Cam2» (I2C3).

### MIPI CSI: разводка PDN/RST и зажатая линия CAM1 (2026-12-06)

- **Разводка по схеме V1.2** (имена цепей не совпадают с шелкографией — верить цепям):
  наш CAM1 (i2c-7) = цепи `MIPI_CAM3_*`: CLKOUT = GPIO3_B0 (M3), RST = GPIO3_C4, **PDN = GPIO3_C6**
  (контакт 8 разъёма), I2C7 = GPIO1_C0/C1; наш CAM2 (i2c-3) = `MIPI_CAM1_*`: CLKOUT = GPIO3_A6 (M1),
  RST = GPIO3_A7, PDN = GPIO3_C5. Сопоставление с DTS подтверждено (SoC-лист 9).
- **PDN/RST идут НАПРЯМУЮ от ножки SoC до разъёма**: ни последовательных резисторов, ни ESD-сборок,
  ни подтяжек нет (питание разъёма — `VCC_3V3_S3`, always-on). Т.е. «0» на линии = внешняя нагрузка/КЗ
  либо мёртвый пад, промежуточной логики нет.
- **Диагноз (программно доказано)**: GPIO3_C6 (CAM1 PDN, gpio118) не выводится в 1 — при `direction=out`,
  `value=1` регистры `SWPORT_DR` и `SWPORT_DDR` = 1, а `EXT_PORT` = 0 (>7 млн сэмплов `/dev/mem`
  `0xFEC40000+0x070`). Контроль: GPIO3_C4 (116), GPIO3_C5 (117, разъём CAM2 пуст), GPIO3_C7 (119)
  дают `1/1`, клок M3 = 27 МГц, pinmux GPIO везде 0 → **софт (оверлей, DT, pinmux, клок) исправен**,
  линия посажена в 0 физически. Проверка пада без модуля — решающий тест (модуль vs плата).
- **ИТОГ (2026-12-06): это было защёлкнутое состояние пада, а не обрыв/КЗ.** После ПОЛНОГО выключения
  (`systemctl poweroff` из `chroot /host`, затем включение) сенсор снова определился
  (`imx415 7-001a: Detected imx415 id 0000e0`), сервис `CAM_MODE=csi MODEL_DIR=/app/cache/run_seg
  TRACKER=off` отдаёт **9 fps**. Тёплые перезагрузки (`systemctl reboot`) состояние НЕ снимали.
  Практика: шлейф переподключать только на выключенной плате; если линия PDN «залипла» в 0 —
  полное выключение/включение (не ребут).
- **УТОЧНЕНИЕ (2026-12-08): цикл питания сам по себе CAM1 НЕ лечит — виновата ориентация шлейфа.**
  После тёплого ребута CAM1 перестал определяться (`Unexpected sensor id(000000)`, PDN в 0 при
  выходе в 1), полный `systemctl poweroff` + включение кнопкой дал ТУ ЖЕ картину. После
  переворота шлейфа CAM1 на 180° (на выключенной плате) сенсор поднялся сразу при загрузке
  (`imx415 7-001a: Detected imx415 id 0000e0`). Т.е. «PDN физически 0 при DR=1» — это в первую
  очередь признак ПЕРЕВЁРНУТОГО/неплотно вставленного шлейфа (тот же симптом был у CAM2), и лишь
  во вторую — защёлкнутого пада. Правильный порядок действий: 1) выключить, перевернуть шлейф,
  включить; 2) если не помогло — проверить посадку/модуль. Не доверять «poweroff лечит» из
  итога 2026-12-06 без проверки шлейфа.
- **Не забывать**: `power-gpios` = PDN (active-high), `reset-gpios` для imx415 — `GPIO_ACTIVE_LOW`
  (драйвер ставит 0 → физически 1 = снят сброс).

### MIPI CSI: две камеры и защита светов (2026-12-06)

- **Обе камеры живые, узлы различаются**: CAM2 (бывш. рабочий) — media0, `/dev/video0`, i2c-3;
  CAM1 — media1, `/dev/video11`, i2c-7. `CAM_CSI_DEV` выбирает узел rkcif (пусто = первый
  `stream_cif`, т.е. CAM2). У IMX415 на обеих шинах адрес 0x1a.
- **AE привязан к сенсору ВЫБРАННОГО узла** (`_imx415_i2c_for_node`): шина берётся из media-графа по
  имени сущности (`m00_b_imx415 7-001a`), а не «первая отвечающая шина» (`_find_imx415_i2c` остался
  фолбэком). Иначе при двух камерах AE крутил бы регистры чужого сенсора, и картинка бы не менялась.
  Проверено: `/dev/video0 → i2c-3`, `/dev/video11 → i2c-7`.
- **AE считает статистику по ВИДИМОМУ кадру** (BGR после дебайера и баланса белого), а не по сырому
  Байеру: на Байере выборка `[::8, ::8]` попадала только в зелёный канал, и «клиппинг» завышался
  (1.5% против 0.01% в картинке) — AE упирался в мнимый пересвет и замирал на gain=24 при среднем 63.
- **`CAM_CSI_AE_CLIP` — бюджет пересвета** (% пикселей ≥250, 0 = выключено, дефолт 0): AE не светлеет,
  когда бюджет исчерпан (стоит на 80–100% бюджета), и укорачивает экспозицию при его превышении
  (пропорционально перебору, ≤15% за тик). Около границы шаг ≤1.12x — иначе один скачок 1.5x
  перелетает бюджет и AE раскачивается. С бюджетом 0 поведение прежнее (цель по среднему).
- **Замеры на CAM1 (шкаф + белый кабель, цель 150, 8 с)**: без бюджета — среднее 153, клиппинг 16%;
  бюджет 2% → 71.7/1.2%, 5% → 82.6/3.5%, 10% → 107.6/8.3%. Во всех случаях среднее/усиление
  НЕ шевелятся (например, 82.6..82.7 при бюджете 5%) — колебаний нет. Т.е. параметр задаёт честный
  обмен «яркость ↔ сохранность светов»; для этой сцены разумно 5–10%.
- **CAM2 (белая стена, цель 150, бюджет 0) после перехода на BGR-статистику**: среднее 152.9, p95 237,
  p99.9 248, клиппинг 0% — прежний результат сохранён, fps не изменился (сервис ~11).
- **Как отличить «AE качается» от «сцена мерцает»**: запустить камеру с фиксированным усилением
  (`CsiRawCamera(gain=100, ...)`, AE выключен) и параллельно читать регистры (`_IMX_REG_SHR0`,
  `_IMX_REG_VTS`, `_IMX_REG_GAIN`). В замере 2026-12-06 яркость скакала 20.8 → 65 → 20.8 при
  НЕИЗМЕННЫХ регистрах — это мерцает свет/сцена, а не контроллер. На статичной сцене AE стоит
  ровно (шкаф: 82.6..82.7 за 8 с).
- **Узел CAM2 по умолчанию отдаёт `GB10` (10 бит), CAM1 — `RG12` (2026-12-08)**: `_video_set_fmt`
  читал текущий формат узла и менял только размер, поэтому на `/dev/video0` оставался несовместимый
  `GB10` → S_FMT падал EINVAL → сервис молча считал источник недоступным («источник изображения
  недоступен»), хотя `v4l2-ctl --list-formats` показывает RG12/BA12/GB12/BG12/Y12. Теперь при
  не-12-битном текущем fourcc код явно ставит первый подходящий 12-битный Bayer (RG12→GB12→BG12→BA12).
  Проверка вручную: `v4l2-ctl -d /dev/video0 --set-fmt-video=width=3840,height=2160,pixelformat=GB12`
  → stride 5888 → поток идёт. После фикса CAM2: 12 fps, `CSI: /dev/video0 3864x2160 GB12 stride=5888`.

### Выбор камеры в веб-интерфейсе (2026-12-06)

- **`camera_control.py`** — перечисление всех источников для выпадающего списка (`GET /cameras`):
  `auto` + MIPI CSI (только узлы `stream_cif_mipi_id0`, чтобы id1–id3 не дублировались; сенсор и
  i2c-шина берутся из media-графа, метки CAM1/CAM2 по шине: i2c-7 = CAM1, i2c-3 = CAM2) +
  USB/V4L2 (все `/dev/video*`, кроме rkcif/rkisp и metadata-узлов `index=1`; предпочитается
  стабильный путь `/dev/v4l/by-id/...`) + GigE Vision (pypylon; нет pypylon/устройств — пусто).
  Список ничего не открывает: только sysfs/media-граф/pypylon (i2c-регистры вне стриминга недоступны).
- **`POST /camera {"id": "csi:/dev/video11" | "auto" | "usb:/dev/..." | "gige:<SN|IP|имя>"}`** —
  пишет выбор в `.env` (`CAM_MODE`/`CAM_CSI_DEV`/`CAM_USB_DEV`/`CAM_GIGE_DEV`) и перезапускает
  процесс через `os.execv`: PID 1 жив, контейнер не пересоздаётся, камера/NPU/потоки инициализируются
  заново, `Config` перечитывает `.env`. Задержка `PERCEPT_RESTART_DELAY` (0.8 с), чтобы HTTP-ответ
  успел уйти; `PERCEPT_ENTRY` переопределяет точку входа. Неизвестный/недоступный id → 400.
- **`.env` — источник истины для выбора камеры**: `env_file.apply_local_env()` вызывается в начале
  `Config.__init__` и перекрывает env контейнера (иначе `docker restart`/execv сохраняет старый
  `CAM_MODE`). Файл правится НА МЕСТЕ (bind-mount: `os.replace` даёт EBUSY), комментарии сохраняются,
  недостающие ключи дописываются блоком `# --- Выбор камеры (веб-интерфейс) ---`.
- **Монтирование**: `./:/host:rw` + `PERCEPT_ENV_FILE=/host/.env` (прямой bind `./.env:/app/.env`
  нельзя: при отсутствии файла Docker создаёт каталог). Остальные файлы проекта по-прежнему
  смонтированы точечно.
- **`CAM_USB_DEV` / `CAM_GIGE_DEV`** — явный выбор камеры (`USBCamera(dev=...)`, `GigECamera(dev=...)`
  по серийнику/IP/имени); действуют в режимах `usb`/`ip`, в `auto` источник ищется по приоритету
  GigE → USB → CSI.
- **UI** (`templates/index.html`): список камер — панель слева (`#cam-panel`), поворот кадра —
  справа (`#rot-panel`); `<optgroup>` по типам, недоступные камеры заблокированы; при смене — POST,
  ожидание смены `started_at` из `/objects` и `location.reload()`; список обновляется каждые 10 с
  (не мешая открытому списку). `/objects` также отдаёт `source` (например `csi:/dev/video0`) и
  `rotation`. Панели полупрозрачны (`opacity: .38`), полностью проявляются по `:hover`/`:focus-within`,
  а на тач-устройствах (`hover: none`) — по тапу (класс `.expanded`, снимается тапом мимо панели).
- **Проверено (2026-12-06)**: `csi:/dev/video0` (CAM2) ↔ `csi:/dev/video11` (CAM1) ↔ `auto`
  переключаются через API/веб, `.env` сохраняет комментарии, fps 10–12, execv поднимает сервис за
  ~1.5 с. USB/GigE-камер на плате сейчас нет — соответствующие ветки списка пустые (код готов).

### Поворот кадра CAM_ROTATE (2026-12-06)

- **`CAM_ROTATE=0|90|180|270`** — поворот кадра ПЕРЕД инференсом (`VideoLoop._orient_frame`,
  сразу после чтения камеры): детектор, постпроцесс, трекер и UI работают уже в правильной
  ориентации, координаты совпадают. Нужен, когда камера закреплена вертикально или вверх ногами:
  НС обучалась на нормальной ориентации и на перевёрнутом кадре косячит.
- Читается из `.env` при старте (`apply_local_env` → `Config.cam_rotate`, мусор → 0), есть CLI
  `--cam-rotate`. Живой смены НЕТ — по аналогии со сменой камеры: `POST /rotation {"deg": 90}`
  пишет `CAM_ROTATE` в `.env` и перезапускает процесс через `os.execv`; UI ждёт смену `started_at`
  и перезагружает страницу. Неверный угол → 400.
- **Проверено**: 90/270 дают кадр 480×640, 180/0 — 640×480 (исходный 640×480); `.env` сохраняет
  комментарии; после `docker restart` (env контейнера `CAM_ROTATE=0`) сервис поднялся с 90 из
  `.env` — выбор из `.env` важнее окружения контейнера.

### Единое меню настроек: шестерёнка, модель, отражение (2026-12-06)

- **UI**: одна полупрозрачная кнопка **⚙** справа сверху (проявляется по наведению/фокусу) →
  модальное меню: камера, модель, точность, поворот 0/90/180/−90, отражение H/V, ОК/Отмена.
  Изменения копятся локально и применяются только по **ОК** (Отмена закрывает без записи);
  при открытии меню списки заново запрашиваются из `GET /settings`. После ОК UI ждёт смену
  `started_at` в `/objects` и перезагружает страницу.
- **`GET/POST /settings`** (`app.py`) — единая точка: камера + модель + поворот + отражение;
  один `update_env` и один перезапуск `os.execv` (`camera_control.schedule_restart`).
  Старые `/camera`, `/rotation`, `/cameras` оставлены для совместимости.
- **Отражение `CAM_FLIP`** (`''/h/v/hv`, CLI `--cam-flip`): применяется в `VideoLoop`
  **до поворота** (`_orient_frame`), чтобы «зеркало» оставалось зеркалом при любой ориентации
  корпуса.
- **Модель**: `MODEL_DIR` + `MODEL` + `MODEL_QUANT` (`fp16`/`int8`/`int8-calib`) в `.env`.
  `Config.model_quant` → `rknn_suffix='_fp16'` и т.п. → `ModelBackend` ищет
  `<имя>_<точность>.rknn`; постпроцесс — `<имя>_postprocess.py` → `postprocess.py`.
  Список моделей — `model_control.py`: `model/` («по умолчанию») + все `cache/<модель>/`
  с postprocess и хотя бы одним `.rknn` (сейчас 113 + default; `run_seg`/`run_sem` — bundle
  с `model_name.txt`). Ничего не копируется: `cache` смонтирован ro, модель берётся на месте.
- **`.env` — источник истины**: `env_file.apply_local_env()` в начале `Config.__init__`
  перекрывает env контейнера (иначе `docker restart` вернул бы старый выбор). Compose
  пробрасывает `MODEL_DIR/MODEL/MODEL_QUANT/CAM_ROTATE/CAM_FLIP`.
- **`deploy.sh` сбрасывает выбор модели** (`MODEL_DIR=/app/model`, `MODEL=`, `MODEL_QUANT=`)
  перед `docker compose up`: старый способ деплоя в `model/` снова главный и не перекрывается
  прежним выбором из веб-интерфейса. `MODEL` больше не передаётся в compose — имя берётся из
  `model/model_name.txt`.
- **Кастомные модели (`convert/convert.py`)**: путь `.pt`/`.onnx` нормализуется в имя
  (stem; у `.rknn` срезается `_fp16`/`_int8`/`_int8-calib`), исходник копируется в
  `cache/<имя>/`, поэтому работают `./deploy.sh weights/my.pt` и
  `./deploy.sh weights/my.onnx`. Для `.onnx` параметры постпроцесса берутся из метаданных
  ultralytics (`task/names/imgsz/kpt_shape/head`) + форм выходов (strides, reg_max, nm):
  `_detect_onnx_info`. `_check_collision` сравнивает файл с кешем ТОГО ЖЕ расширения
  (иначе повторная конвертация своего `.pt` падала на «другом расширении»).
- **Обход бага rknn-toolkit2 2.5.0**: фьюз `fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa`
  падает `IndexError` на attention YOLO26 (classify 224: `[2,32,1,49]`). `_build_rknn` при
  ошибке повторяет сборку с `disable_rules=[...]` — конверсия проходит.
- **Проверено (2026-12-06)**: `/settings` 114 моделей; переключение default → `cache:yolo26n-seg`
  int8 (model/quant/flip/rotation видны в `/objects`, 15 fps) → обратно default fp16 (10 fps,
  CAM1 `/dev/video11`, поворот 180). Неверные значения (45°, flip=x, неизвестная
  камера/модель/точность) → 400 без записи `.env`.
- **БАГ: чёрный экран в вебморде (исправлен 2026-12-06)**. После замены панелей на меню в конце
  скрипта остался вызов `loadCameras()` — функция была удалена вместе со старым UI. В браузере
  top-level `ReferenceError` обрывает скрипт ДО `setTimeout(poll, 100)` → канвас не рисуется,
  видна только шестерёнка (она в HTML/CSS). Симптом: «камера работает, а в вебморде чернота».
  Диагностика: `curl /frame` отдаёт нормальный JPEG (26 КБ, средняя яркость 152) и `/objects`
  показывает fps 12 — значит сервер жив, проблема в JS. Проверка страницы без браузера:
  headless chromium (`apk add chromium` в alpine + `--screenshot`) — снимок показал чёрный
  экран с одной шестерёнкой; после фикса — кадр с детекциями. Урок: `node --check` ловит только
  синтаксис, а не обращения к удалённым функциям/элементам — после правок UI проверять страницу
  headless-снимком. Меню проверено через CDP (`openSettings()` → снимок): 3 камеры, 114 моделей,
  поворот 180 активен.
- **`TEMPLATES_AUTO_RELOAD = True`** в `create_app`: шаблоны смонтированы в контейнер, но Jinja
  при `debug=False` кеширует скомпилированный шаблон навсегда — правка UI не была видна без
  перезапуска процесса (именно так «старый» шаблон мог отдаваться после правок).

### Живые настройки изображения: мини-ISP (2026-12-10)

- **`image_tuning.py`** — единый модуль: `GROUPS`/`CONTROLS` (22 контрола, 4 группы: баланс
  белого, экспозиция, цвет и тон, детализация), `ImageSettings` (frozen dataclass, env `CAM_*`),
  `ImageTuner` (потокобезопасные настройки + обработка кадра). Один экземпляр живёт в `VideoLoop`
  (`loop.tuner`, ленивое свойство: HTTP стартует раньше камеры) и передаётся в
  `CameraManager`/`CsiRawCamera`. `controls_document()` — единственный источник для UI.
- **Порядок обработки**: дебайер → WB → [шумоподавление] → CCM → тон (чёрный уровень, EV, гамма,
  контраст, яркость) → насыщенность/hue → нейтрализация светов → резкость. Для CSI баланс белого
  делается в потоке камеры (`CsiRawCamera._to_bgr` → `tuner.white_balance`), т.к. AE считает
  статистику по видимому кадру — иначе цвет/тон попадали бы в обратную связь AE. Для остальных
  источников WB — в `_capture_loop` перед `tuner.apply`. Применение ДО `_orient_frame`.
- **Живое применение** (`POST /settings`, блок `image`): `apply_updates` (валидация без
  частичного применения) → `update_env` → `tuner.set_settings` → ответ `restart: false`.
  Порядок в `app.py` принципиален: изображение проверяется ПЕРВЫМ, но применяется ТОЛЬКО после
  успешной записи `.env` (иначе при ошибке камеры/модели картинка бы изменилась, а `.env` нет).
  Перезапуск (`os.execv`) остаётся только для камеры/модели/поворота/отражения.
- **Авто-WB = «оттенки серого»** (`_estimate_auto`, каждый 2-й кадр, EMA 0.2): опора —
  малонасыщенные пиксели (S<40, luma 24…245), запасной вариант — серый мир по кадру.
  Ползунок `CAM_WB_MIX` (0…100, деф. 50) подмешивает серый мир. Причина: на живой CAM1
  (рыбий глаз) малонасыщенные пиксели в RAW нейтральны (G/B 1.03, G/R 1.00), а средний цвет
  кадра G/B 1.22 (hue 60–90° — бежево-зелёные поверхности). Серый мир по всему кадру давал
  нейтральное среднее, но **синил** нейтральные поверхности (G/B 0.84). Замеры на одном кадре:
  mix 0 → all 1.198 / gray 1.022; mix 50 → 1.095 / 0.993; mix 100 → 1.009 / 0.974.
- **`CAM_HL_NEUTRAL`** (деф. 0, «Нейтрализовать света»): десатурация с весом по яркости
  (0 до 150, 1 на 225) через `cv2.LUT` + `cv2.blendLinear`. На CAM1 света (4% кадра,
  luma ~240) идут с G/B 1.25 → 1.13 при 50%, 1.03 при 100%, средние тона не меняются.
  **float-реализация стоила 17 мс/кадр, LUT+blendLinear — 2.2 мс** (результат байт-в-байт).
- **Замеры**: полный `apply` со всеми эффектами (шум+CCM+тон+HSV+света+резкость) — 20 мс/кадр
  на 640×480, авто-WB — 1.6 мс. Живой сервис с `CAM_WB=auto`, `CAM_WB_MIX=50`,
  `CAM_HL_NEUTRAL=30`: fps 11.5 — столько же, сколько без обработки (`apply` возвращает кадр
  сразу, пока настройки нейтральны).
- **«Зелёный оттенок» — это сцена, а не дефект камеры**: на CAM1 малонасыщенные пиксели в RAW
  нейтральны, а света (luma>180) остаются G/B 1.25 при ЛЮБОЙ цели AE (56/45/35/28) — значит
  это не клиппинг и не баланс сенсора. На CAM2 52% кадра — насыщенная зелень (hue 90–120°,
  G/B 1.4). Глобальными усилениями такой кадр не «лечится»: нужны `CAM_WB_MIX`
  (общий оттенок) и `CAM_HL_NEUTRAL` (зелень в светах) по вкусу.
- **`.env` этой платы**: `CAM_WB=auto`, `CAM_WB_MIX=50`, `CAM_HL_NEUTRAL=30` — убирает общий
  оттенок (G/B 1.20 → 1.07), не синя нейтральные поверхности (gray G/B 1.00) и ослабляя
  зелень в светах (1.25 → 1.16).
- **UI**: 22 контрола рисуются из `GET /settings` (`image_controls`), `show_if` скрывает
  ручные каналы (кроме `wb=manual`), матрицу (кроме `ccm=custom`) и силу авто-баланса (кроме
  `wb=auto`). Проверено CDP-скриптом (`/tmp/opencode/ui_cdp2.py`, вне репозитория): 22 поля,
  видимость по режимам, живое применение без `execv`, «Сбросить» (дефолты), «Отмена»
  (возврат к снимку на момент открытия), 0 JS-исключений; диалог 654 px при окне 761 px,
  тело прокручивается (`.sheet-body { overflow: auto }`).

### Превью под настройками: фон без размытия, участок 1:1 (2026-12-10)

- **Проблема**: модальное окно затемняло и размывало фон (`::backdrop` с
  `background: rgba(4,5,8,.7)` и `backdrop-filter: blur(5px)`) — во время подстройки
  подавления шума/резкости оценить картинку было нельзя.
- **Фон окна настроек больше НЕ трогается**: `::backdrop { background: transparent }`
  (ни размытия, ни затемнения). Окно прижато вправо (`margin: 12px 12px auto auto`),
  а `fitCanvas()` при открытом диалоге резервирует его ширину (+24 px), ужимает кадр в
  оставшуюся часть и сдвигает через `translateX(-reserve/2)` (флекс-центрирование):
  кадр виден целиком и резко. Резерв включается, только если остаётся ≥260 px
  (на телефоне окно почти на весь экран — там работает превью 1:1).
- **Превью 1:1 на вкладке «Изображение»**: canvas 320×240, `image-rendering: pixelated`,
  `imageSmoothingEnabled = false`; перетаскивание мышью/пальцем (pointer events, участок
  тянется за курсором), масштаб 1×/2×/4× (1× — пиксель кадра = пиксель экрана).
  Крутится только пока диалог открыт и активна вкладка «Изображение» (тик 130 мс),
  кадр берётся из `GET /frame` — без детекций/масок.
- **Раскладка вкладки — ОДИН СТОЛБЕЦ (2026-12-10, по замечанию пользователя)**:
  grid «превью слева / контролы справа» убран. `.zoom` — `position: sticky; top: 0`
  во всю ширину окна (отрицательные поля `calc(-1 * var(--sheet-pad))`), с фоном
  `--surface`, нижней границей и мягкой тенью; контролы (`#image-controls`) идут
  под ним единым столбцом. Пока список прокручивают до «Детализации», превью
  остаётся на верху окна. `--sheet-pad` объявлен на `.sheet-body` (18 px, 14 px на
  экране ≤560 px), верхний padding у `.sheet-body` убран (перенесён в `.pane`).
  Проверено CDP: после `scrollTop = scrollHeight` верх превью == верх `.sheet-body`
  (106 == 106), последнее поле видно, превью продолжает опрашивать кадры.
- **Размер превью адаптивный, но всегда 1:1** (`sizeZoomFrame`): холст превью
  ставится в пикселях кадра — ширина = ширина столбца (не больше 420 px), высота
  по аспекту кадра, но не выше 288 px (иначе настройки уезжают за нижний край).
  Раньше холст был жёстко 320×240 — при окне 663 px половина места пустовала.
  CSS-размер холста выставляется из JS равным его буферу, поэтому при 1× пиксель
  кадра = пиксель экрана (иначе `pixelated` дал бы «лестницу» при ресайзе).
- **Зум колесом мыши** (по просьбе пользователя): `wheel` на холсте превью,
  `preventDefault`, плавный множитель `1.0015^(-deltaY)` — 1×…8×, точка под
  курсором удерживается (`setZoomFactor(factor, {u, v})`), кнопки 1×/2×/4× остаются
  привязками (`aria-pressed` горит только на точном совпадении). Подсказка под
  превью показывает участок, масштаб и режим («как в трансляции» / «без обработки
  (оригинал)», последнее — цветом `--warn`).
- **«Оригинал»**: `GET /frame?raw=1` отдаёт кадр ПОСЛЕ баланса белого, но ДО
  цветокоррекции/шумоподавления/резкости (`video_loop`: копия делается только
  пока её просят: `raw_jpeg()` продлевает окно на 3 с, иначе копий нет). Заголовок
  `X-Frame-Raw: 1`; по нему в превью видно вклад каждого эффекта (в замере
  denoise=100+sharpen=1: средняя |diff| процесс vs оригинал = 12.8/255).
- **Проверено CDP** (`/tmp/opencode/ui_zoom.py`): `::backdrop` = прозрачный, без фильтра;
  окно справа (`right = vw-12`), кадр не перекрыт (gap > 0), превью непустое (std > 0),
  4× уменьшает участок, «оригинал» переключается и возвращает `X-Frame-Raw`, drag меняет
  участок, после закрытия кадр снова на весь экран, 0 JS-исключений.

### Живые настройки: почему UI «отрывался» от бэкенда и что сделано (2026-12-10)

- **Жалоба пользователя**: «после Ctrl+R несколько изменений видно, дальше интерфейс
  как будто отрывается от бэкенда и перестаёт на него влиять». Серверная часть при этом
  исправна: цепочка «изменить → Применить → открыть снова → изменить» доходит до сервера
  и меняет кадр (средняя яркость 132.5 → 195.8 → 214), `POST /settings` 200; 60 POST
  подряд с хоста — 0 ошибок, `.env` без дублей. Значит виновато состояние фронтенда,
  из которого он сам не выходит (Ctrl+R его сбрасывает).
- **НАСТОЯЩАЯ ПРИЧИНА (найдена 2026-12-10, `sendLive`)**: проверка «ничего не изменилось»
  (`if (imageApplied && sameJSON(...)) return;`) стояла ВНУТРИ задачи `liveInFlight`,
  но ДО `try/finally`. Ранний `return` уходил мимо `finally`, поэтому `liveInFlight`
  оставался выставленным навсегда: все последующие изменения только складывались в
  `liveNext` и на сервер не отправлялись. Ловится на обычном повторе значения — событие
  `change` после `input`, возврат ползунка к уже применённому, `resetImage()` при
  совпадающих дефолтах (то есть после «нескольких действий» — ровно как в жалобе).
  Воспроизведено в CDP: один завершившийся POST + `liveInFlight=True` + `liveNext`
  при 22 ключах и `posts=0` — интерфейс «живой», а сервер ничего не получает.
  **Фикс**: проверка вынесена ДО `liveInFlight = ...`; сам `finally` стал безусловным
  (`if (liveInFlight === task) liveInFlight = null`), поэтому признак «в полёте»
  снимается даже при падении тела задачи до первого `await`.
  Проверено CDP (`ui_stick.py`): 25 раундов «12 значений подряд + повтор значения
  событиями `change`» — все применяются, `inflight=False`, `next=0`, превью живое,
  0 JS-исключений, 0 неудачных POST.
- **Остальные укрепления** (`templates/index.html`), сделанные до находки причины:
  1. **Потолок на запрос**: `postJSON` с `AbortController` (8 с) — если бэкенд не ответил
     (перезапуск, зависший поток), очередь освобождается, а не ждёт вечно.
  2. **Сбой не откатывал «применено»**: при ошибке `imageApplied` оставался прежним,
     поэтому повтор того же значения молча считался «уже применённым». **Фикс**:
     `imageApplied = null` + авто-повтор текущего состояния через 1.5 с (не больше
     2 раз, чтобы не долбить лежащий сервис).
  3. **Сторож (каждые 4 с, пока меню открыто)**: если состояние ползунков отличается
     от подтверждённого сервером и ничего не летит — отправляет его само. Любое
     потерянное изменение доезжает без перезагрузки страницы.
  4. **`sameJSON` сравнивает числа с допуском 1e-6 и без учёта порядка ключей**:
     иначе `Number("2.2")` против полной точности сервера давал ложное «уже применено».
  5. **«Отмена» не обновляла `imageApplied`** — после отката повтор того же значения
     мог молча не примениться. Теперь откат фиксируется как применённое состояние.
  6. **Замёрший кадр при живом сервисе**: `poll` пропускал кадры по
     `X-Frame-Id <= lastFrameId`; если счётчик начинался заново (пайплайн/цикл
     перезапустился без `execv`, `/reload`), картинка замирала НАВСЕГДА до Ctrl+R.
     Теперь при `frameId < lastFrameId` счётчик сбрасывается.
  7. **Видно, что кадров нет**: `renderInfo` показывает «нет кадров» (`--warn`), когда
     `/objects` отдаёт `stale` — тогда понятно, что дело в камере/сервисе, а не в
     настройках.
- **Скилл `impeccable` (v4.13.1) установлен глобально, вне репозитория**
  (`~/.config/opencode/skills/impeccable` + команда `~/.config/opencode/commands/impeccable.md`,
  Apache-2.0, `pbakaus/impeccable`): OpenCode подхватывает его без правок проекта. По нему
  и переделана раскладка вкладки «Изображение» (layout assessment + craft floor:
  читаемость групп, sticky-превью, контраст `--muted` на `--surface` ≈ 7:1,
  подсказка под превью вместо лишних панелей). Правки UI в этом проекте — «Operate»-режим:
  точность и предсказуемость важнее внешнего эффекта.
- **Диагностические зацепки на будущее**: если жалоба повторится, смотреть в меню
  строку статуса (внизу окна: «применение…» / «применено» / «ошибка: …») и счётчик
  кадров слева внизу — они разделяют три разных отказа: сервер не принял (ошибка в
  статусе), сервер принял но кадры не идут («нет кадров»), сервер принял и кадры идут
  (тогда смотреть, какое именно поле не меняет картинку — это может быть поле, которое
  в данном сценарии физически ни на что не влияет, например `ae_target` при ручном
  усилении или `wb_*` при `CAM_WB=auto`).

### Маски сегментации «сплюснуты» на второй плате: старый постпроцесс в кеше (2026-12-14)

- **Наблюдение пользователя**: тот же сервис доступен ещё и на `192.168.162.169:5000`;
  там и здесь работает одна и та же `yolo26n-seg`, но на .169 bbox размещены правильно,
  а сегменты «сплюснутые и со сдвигом», причём не прижаты к краям bbox.
- **Сначала исключено подозрение на отрисовку**: страницы обоих сервисов побайтово
  идентичны (`md5` HTML совпадает, 58351 байт) — значит фронтенд один и тот же,
  полигоны рисуются одинаково, различаются ДАННЫЕ с сервера.
- **Замеры `/objects` (bbox vs bbox полигона)**: на .169 Δtop = **0.0** (полигон
  прижат к верхнему краю bbox), Δbottom = −23…−40 px, sx ≈ 0.96, **sy = 0.54…0.75**;
  локально (правильно) sy ≈ 0.97, Δtop = +2…+4, Δbottom = −6…−10. Систематическое
  сжатие только по вертикали при правильном bbox = reverse-letterbox, посчитанный
  в старом пространстве.
- **Причина**: шаблон `segment_postprocess.py` до 96ca193 (2026-10-22) делал
  `m = resize(masks_160[i], (orig_w, orig_h))` из letterbox-пространства 640×640
  (сжатие orig_h/input = 480/640 = **0.75**) и потом
  `mask_crop[by1:by2, bx1:bx2] = m[by1:by2, bx1:bx2]` — то есть маска сдвигалась
  вверх и дополнительно обрезалась рамкой bbox (отсюда Δtop = ровно 0 и «короткий»
  низ). Проверка формулой `bottom_old = 0.75*(y2 + pad_top=80)` на живых объектах
  .169: mouse 312.8 против 314, chair 357.0 против 356, mouse(2) 313.5 против 314,
  chair(2) 356.2 против 356 — расхождение ≤1.2 px (nearest-ресемплинг).
- **Почему это возможно**: кэш моделей (`cache/`, `model/`) монтируется с хоста и
  переживает обновление образа и кода; на .169 сгенерированный `postprocess.py`
  остался от сборки до фикса. Один и тот же образ + разные артефакты в кэше = разное
  поведение сервиса, при том что исходники идентичны.
- **Лечение**: `make pp-check` (`tools/check_postprocess.py` — текстовый скан
  `model/` и `cache/`, без numpy/запуска модели; код возврата 1 при устаревших),
  затем `./deploy.sh <модель>` (или `make bench-model M=<модель>`) для перегенерации.
- **Защита от повторения**: `Pipeline._load_postprocess` теперь читает исходник
  и при признаке старого генератора (`mask_crop[by1:by2`) пишет в лог
  `ВНИМАНИЕ: постпроцесс ... сгенерирован СТАРЫМ конвертером` с командой лечения.
  Проверено в контейнере: на старом файле предупреждение есть, на свежем — нет
  (ложных срабатываний на 111 кэшах нет: новый шаблон этой строки не содержит).
- **Урок диагностики**: при «одинаковой модели, разном поведении» сравнивать сначала
  `/objects` (bbox против bbox полигона) и md5 отдаваемой страницы — это за минуту
  отделяет клиентскую отрисовку от серверных данных. Отрисовка в браузере тут ни при чём.

### Опечатка в имени модели: подсказка вместо трёх 404 (2026-12-14)

- **Как проявилось**: `./deploy.sh ylol26n-seg` (опечатка: `ylol` вместо `yolo`) →
  конвертер трижды пытался скачать `ylol26n-seg.pt` из релизов ultralytics (404),
  затем падал с невнятным `.pt файл не найден для ylol26n-seg`, и `deploy.sh`
  печатал `{"status": "FAIL", ...}` без объяснения причины.
- **Фикс** (`convert/convert.py`): `_typo_hint(stem)` ищет ближайшие настоящие имена
  (`difflib`, cutoff 0.6) по реестру `benchmark.models.FULL` + `convert/weights/`
  (и по каталогам `cache/` — только как кандидаты на подсказку). Подсказка попадает
  и в лог `[PT] не удалось получить …`, и в текст ошибки JSON:
  `.pt файл не найден для ylol26n-seg — возможно, опечатка в имени модели
  'ylol26n-seg'; похожие: yolo26n-seg, yolo26x-seg, yolo26s-seg`.
- **Грабли**: `cache/` НЕЛЬЗЯ включать в проверку «имя существует» — неудачный прогон
  сам создаёт `cache/<опечатка>/` (mkdir до скачивания), и опечатка «легализуется»
  собственным мусорным каталогом (на этом первая версия подсказки и молчала).
  Поэтому «известные» имена = реестр + weights, а кеш — только источник кандидатов
  (сам `stem` из кандидатов исключается).
- После неудачного прогона на плате стоит убрать пустой `cache/<опечатка>/`.

### MIPI CSI: скрипт и документация актуализированы (2026-12-06)

- **`tools/csi_cameras.py` ПОЛНОСТЬЮ переписан под IMX415** (прежний был написан под
  OV13850/OV13855 и давал ложный негатив: `make csi-check` при двух живых камерах писал
  «нет сенсоров», exit 1). Что изменилось:
  - адрес сенсора `0x1a`; **`EBUSY` на i2c = адрес занят драйвером imx415 (сенсор жив)**,
    `ENXIO` = нет питания/контакта; OV-адреса 0x10/0x36 — только справочно;
  - драйвер ищется в `/sys/bus/i2c/drivers/*/{bus}-001a` (imx415 вкомпилирован в ядро,
    в `/sys/module` его нет);
  - камера определяется по **media-графу**: узел `stream_cif_mipi_id0` + сущность
    `...imx415 3-001a`/`7-001a` (media0 = CAM2 `/dev/video0`, media1 = CAM1 `/dev/video11`);
  - читается chip id `0x311A` (0xE0 до стриминга / 0xE7 после) через `I2C_RDWR`; без
    стриминга драйвер гасит сенсор — «chip id недоступен» это норма;
  - `enable` копирует `rk3588-imx415-cam{1,2}.dtbo` из `tools/dtbo` в `/boot` (если нет
    или содержимое отличается), держит канонический порядок `overlays=` (штатные → наши),
    бэкап env с уникальным именем; `--dry-run` для проверки;
  - `probe` показывает GPIO PDN/RST из debugfs (монтирует его при необходимости) и
    dmesg `imx415|rkcif|rkisp|csi2|dphy`; `--watch` опрашивает правильный адрес 0x1a.
- **`make csi-dtbo`** — сборка оверлеев на хосте (`dtc`, в образе сервиса его нет);
  `csi-enable` зависит от неё. Собранные `.dtbo` добавлены в `.gitignore`.
- **Проверка на живой плате (обе камеры работают)**: `make csi-status` → «работает 2 из 2
  камер»; `make csi-check` → OK, exit 0 (раньше — ложный FAIL); `make csi-probe` → CAM1/CAM2
  по `EBUSY`, chip id 0xE7 у стримящей CAM2, PDN gpio117=hi / gpio118=lo (CAM1 без стриминга,
  норма), dmesg `imx415 3-001a: s_stream: 1`. `make csi-enable` идемпотентен («уже в нужном
  порядке»). Сборка dtbo воспроизводится байт-в-байт (md5 == установленным).
- **Документация актуализирована**: `README.md` — режим `csi`, раздел «MIPI CSI-камеры»,
  поворот/отражение, трекинг, полные таблицы переменных и эндпоинтов, дерево файлов
  (убран несуществующий RTSP/WebRTC/GStreamer, добавлены `camera_control`/`model_control`/
  `env_file`/`tracker`/`reid`/`tools`); `tools/dtbo/README.md` — сборка/установка через
  `make csi-*`, таблица i2c/GPIO/media/узлов, грабли (полное выключение, не делать unbind);
  `PLAN.md` закрыт и удалён (2026-12-06): открытых задач нет, регрессия генерации
  постпроцесса покрывается фазами eval/3-way на всех 111 моделях (RKNN int8 работает,
  аномалия RK-opt снята, `cache/yolo11n/yolo11n.onnx` восстановлен — 9 выходов).

### Next Move

1. **Обе CSI-камеры живые (2026-12-08, после переворота шлейфа CAM1)**: CAM1 (`/dev/video11`,
   i2c-7, рыбий глаз) и CAM2 (`/dev/video0`, i2c-3) отдают поток, AE привязан к сенсору выбранного
   узла. Сервис по умолчанию смотрит на CAM1 (`CAM_CSI_DEV=/dev/video11` в `.env`), yolo26n-seg fp16
   даёт 11–12 fps. Выбор — выпадающий список в вебморде (пишет `.env`) или `CAM_CSI_DEV`; бюджет
   пересвета — `CAM_CSI_AE_CLIP`. Осталось: подтвердить бюджет на стабильной сцене второй камеры
   (в замерах сцена менялась — пороги 5–10% подобраны на шкафу с белым кабелем); проверить список
   на реальной USB-камере (ветка `usb:` пока не обкатана на железе); при правке угла/отражения
   для рыбьего глаза — меню **⚙** (пишет `CAM_ROTATE`/`CAM_FLIP`).
2. **Живые настройки изображения (2026-12-10)**: 22 контрола работают, UI проверен CDP, `.env`
   этой платы — `CAM_WB=auto CAM_WB_MIX=50 CAM_HL_NEUTRAL=30`. Осталось: подобрать значения
   под вкус на живой картинке (тёмная сцена сейчас — модель не видит объектов, это не регрессия:
   `count=0` и без обработки изображения); при желании — пресеты под конкретную сцену и
   `CAM_CSI_AE_TARGET` выше 56 для светлых помещений.
3. **Трекинг — long-валидация полезности ReID**: ID-спавны / пере-распознавание окклюзий на длинной
   записи, тюнинг порогов фузии; откат `TRACKER_REID=off`, если пользы нет. Для статического фона
   рассмотреть дефолт `TRACKER_CMC=off`.
Полные interleaved-прогоны и регрессия конвертерной генерации закрыты: прогоны
выполнены, а generated-постпроцесс проверяется фазами eval/3-way на всех 111 моделях.

### Relevant Files
- `setup_all.sh` (`make setup`) — подготовка чистой платы: Docker + группа docker, RKNN runtime,
  DT-оверлеи CSI, образы percept/converter; после `sudo reboot` → `./deploy.sh <модель>`;
  `convert/Dockerfile` ставит зависимости через `uv` (HTTP/2), а не `pip`
- `tools/setup_rknn.sh` — установка/проверка RKNN runtime на хосте (`make rknn-setup|rknn-check`):
  версия librknnrt, бэкап, rknn_server, systemd-юнит; `tools/setup_csi.sh` — обёртка над
  `tools/csi_cameras.py` (`make csi-setup|status|enable|check|probe`), работает на хосте без Docker;
  `tools/preflight.sh` — общие проверки `docker_ready`/`rknn_ready`/`ensure_mountpoints`
  (source из `deploy.sh`/`start.sh`)
- `tools/csi_cameras.py` — MIPI CSI IMX415: status/enable/check/probe (`make csi-*`);
  `tools/dtbo/` — исходники оверлеев + README (сборка `make csi-dtbo`)
- `tools/check_postprocess.py` — свежесть постпроцессов в `model/`/`cache/` (`make pp-check`):
  текстовый скан без numpy, находит файлы старого генератора (маски сегментации); та же
  проверка встроена в `Pipeline._load_postprocess` (предупреждение в лог)
- `camera_control.py` — список камер для вебморды (`/cameras`), разбор/валидация выбора,
  запись в `.env`, перезапуск через `os.execv`; `env_file.py` — чтение/правка `.env`
  (`apply_local_env` в `Config.__init__`, `update_env` на месте, без rename);
  `model_control.py` — каталог моделей (`model/` + `cache/`), выбор `MODEL_DIR`/`MODEL`/
  `MODEL_QUANT`; `app.py` — `GET/POST /settings` (камера+модель+ориентация за один перезапуск)
- `tracker.py` — свой трекер (Kalman XYAH, ByteTrack-стиль 2-pass, CMC, ReID-фузия визуальных
  эмбеддингов, сбросы по loops/смене модели, Фаза 4: coast/lost-треки + trail-хвосты);
  `reid.py` — ReidEngine (RKNN osnet_x1_0_market
  NHWC-дефолт) + докачка весов osnet ONNX
- `convert/reid_market.py` — self-contained конвертер рабочего ReID-маршрута
  (osnet_x1_0_market → RKNN int8 batch16 по рецепту swdee); `convert/reid_rknn.py` —
  старый конвертер osnet_x0.25/msmt (int8 квант сломан, остаётся для истории/env-knobs)
- `convert/templates/detect_postprocess.py` — multi-label + class-aware NMS + EVAL_PRECISE, оба формата (std + per-stride)
- `convert/templates/obb_postprocess.py` — fast_nms (batch_probiou), multi-label, оба формата
- `convert/templates/pose_postprocess.py` — kpts `(offset*2.0+grid-0.5)*stride`, sigmoid(cls/kpts), оба формата
- `convert/templates/segment_postprocess.py` — process_mask_160 (без sigmoid, `>0`≡`sigmoid>0.5`), clip всегда, оба формата (std=2 выхода, RK-opt=10 с proto в конце)
- `convert/templates/classify_postprocess.py` — PIL Resize(224)+CenterCrop(224)+ToTensor, top-1 raw score
- `benchmark/run_3way_eval.py` — interleaved-режим: один цикл по кадрам (ref nms / std std / rko rko), `compare_preds` с допусками, инкрементальные tp-агрегаты, diverged-список; результат в `cache/3way_results/<model>-<task>_interleaved.json`; флаги `--limit/--force/--save-diverged/--diverged-dir`
- `benchmark/export_std_onnx.py` — штатный экспорт std ONNX на нативном imgsz (без override) + перегенерация postprocess
- `percept/inference/__init__.py`: `/255.0` moved from `infer()` to default letterbox path only
- `benchmark/eval.py`: MIN_WH=1/MAX_DET=300/DEDUP_ENABLED=False в eval mode; `compute_inmemory_box_map`, `compute_inmemory_pose_map` (GT=orig_px*scale+pad), `compute_inmemory_obb_map` + `xyxyxyxy2xywhr_np`, `compute_inmemory_seg_map` (polygons2masks_overlap + декод + gt_cls[order]); EVAL_DUMP_PREDS→`benchmark/dump_preds.pkl`; ветка detect/pose/segment собирает preds_by_img/scales_pads; **per-image tp-функции `_box/_pose/_seg/_obb_tp_per_image` + `_ap_finalize(prefix=...)`, `_seg_finalize` — обёртка над `_ap_finalize` (2026-08-08)**; `load_yolo_as_coco` возвращает 4 значения (`images, ann_by_img, cat_ids, tmp.name`); **parallel NMS конвейер в detect-ветке (2026-08-10)**: `_detect_pre_nms` + `_detect_nms_finish` + `_big_core_count()`, NMS в ThreadPool по числу "больших" ядер, infer последовательно — полный fp16 eval yolo26n 5000 кадров за 42 мин (2.7x)
- `benchmark/prof_one_frame.py` — поэтапный профиль 1 кадра (letterbox/pre-NMS/NMS/finish) + сверка конвейерной пары == шаблонный postprocess (OK); `benchmark/prof_nms.py` — torchvision vs ultralytics NMS на 30000 кандидатов; `benchmark/prof_nms_parallel.py` — ThreadPool (4) vs ProcessPool (8) vs sequential; `benchmark/prof_batch_infer.py` — RKNN батч-8 vs bs1×8 на реальном NPU (1.38x); `benchmark/prof_seg_pipeline.py` — поэтапный профиль segment-ветки (infer/pp/coco-conv/seg_tp) + сверка конвейерной пары `_seg_pre_nms`+`_seg_nms_finish` == шаблонный postprocess (0/30 расхождений); `benchmark/probe_parallel.py` — исследование числа воркеров eval (см. Active): воркер-подпроцесс + cpu-load sampler, resume, охлаждение; результаты в `cache/probe_parallel*.json`, логи в `cache/probe_parallel_logs/`

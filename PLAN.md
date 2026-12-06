# PLAN.md — Корректность деплоя YOLO (ultralytics ↔ наша инфраструктура)

**Статус: ЗАКРЫТ (2026-12-06). Открытых задач нет.**

Текущее состояние проекта и хроника работ — `AGENTS.md` (Work State);
пользовательская документация — `README.md`. Здесь остаётся краткая справка
о том, что и как доказывалось; полная история — в git.

## Цель

Деплой (RKNN через `deploy.sh`, ONNX/CPU) должен использовать ровно те же
пред- и постобработки, что и валидация ultralytics. Критерий — совпадение трёх
колонок на одном и том же тензоре:

- **ref** — `non_max_suppression` из ultralytics (эталон `.val()`);
- **std** — наш штатный постпроцесс (`cache/<model>/postprocess.py`);
- **rko** — RK-opt постпроцесс (формат выхода RKNN-деплоя).

## Что доказано

- `ref == std == rko` для yolo11n (все 5 задач), yolo26n (все 6 задач),
  yolo12n (detect) и всей линейки real-time моделей (yolov3-tinyu, yolov5nu,
  yolov8n, yolov9t, yolov10n и остальные). Расхождения только в near-tie NMS
  (разница score ≤ 1e-6), метрики при этом не меняются.
- INT8: наш RK-opt путь теряет ~1%, нативный экспорт ultralytics — ~20%;
  миграция на нативный RKNN-экспорт не нужна.
- RKNN-деплой (fp16/int8/int8-calib) работает; sem на NPU подтверждён.

## Регрессия генерации постпроцесса

Отдельного автотеста «перегенерировать и сравнить» нет — и не требуется:
`benchmark/convert_bench.py` при каждой конвертации генерирует `postprocess.py`
из `convert/templates/`, а фазы `eval` и `run_3way_eval.py` гоняют именно эти
сгенерированные файлы и сравнивают их с ref. Так проверены все 111 моделей
(`benchmark/results/results.json`: eval заполнен у 111 из 111), а эквивалентность
std ↔ ref дополнительно доказана interleaved-прогонами.

Поток деплоя: `deploy.sh` → `convert.py` (RK-opt ONNX + RKNN) →
`_deploy_to_model` (генерация `postprocess.py` из шаблонов) → сервис.

## Артефакты

- `benchmark/results/results.json`, `summary.tsv`, `report/` — коммитятся
  (аддитивные результаты на фиксированном железе).
- `run_3way_eval.py <model> <task> --force` — перегон; результаты пишутся в
  `cache/3way_results/` (кеш, в git не входит).
- Версия ultralytics зафиксирована образом `percept-converter:latest` (8.4.105);
  после её обновления имеет смысл повторить `make bench`.

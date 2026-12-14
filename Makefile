.PHONY: setup bench bench-pilot bench-model report rknn-setup rknn-check reid-setup \
	csi-dtbo csi-setup csi-status csi-enable csi-check csi-probe pp-check

# Полная подготовка чистой платы одной командой (нужен root, скрипт сам
# вызовет sudo). После неё — перезагрузка, затем ./deploy.sh <модель>.
setup:
	./setup_all.sh

# RKNN runtime на хосте: librknnrt.so + rknn_server + systemd-юнит.
# Скрипт идемпотентен и сам вызывает sudo; --check не требует root.
rknn-setup:
	./tools/setup_rknn.sh

rknn-check:
	./tools/setup_rknn.sh --check

# ReID-модель трекера (osnet_x1_0_market, int8 NPU): скачивание чекпоинта
# и калибровочных картинок + конвертация в model/reid/. Без неё трекер
# работает без ReID (TRACKER_REID=on просто логирует предупреждение).
reid-setup:
	docker compose -f convert/docker-compose.yml run --rm \
		--entrypoint python3 convert /app/convert/reid_market.py
	# Контейнер root: возвращаем владельца, иначе model/reid не поправить.
	-docker compose -f convert/docker-compose.yml run --rm \
		--entrypoint chown convert -R "$(shell id -u):$(shell id -g)" /app/convert/model/reid

# MIPI CSI-камеры (Orange Pi 5 Pro): модули IMX415 на CAM1/CAM2.
# Скрипт работает на ХОСТЕ (stdlib Python + sudo): настройка камер не
# зависит от собранного образа percept-percept:latest и работает сразу
# после клонирования. Иначе получался замкнутый круг: образ нужен камере,
# а собрать его без Docker-группы нельзя.

# Сборка НАШИХ dtbo на хосте (в образе сервиса нет dtc). Оверлеи
# tools/dtbo/rk3588-imx415-cam{1,2}.dts переописывают узел OV на IMX415.
DTC ?= dtc
CSI_DTBO = tools/dtbo/rk3588-imx415-cam1.dtbo tools/dtbo/rk3588-imx415-cam2.dtbo

tools/dtbo/%.dtbo: tools/dtbo/%.dts
	$(DTC) -@ -I dts -O dtb -o $@ $<

csi-dtbo: $(CSI_DTBO)

# Установить dtbo + overlays= и показать состояние (одна команда).
csi-setup:
	./tools/setup_csi.sh enable

# Текущее состояние: плата, overlays=, csi2-dphy, media-граф, камеры.
csi-status:
	./tools/setup_csi.sh status

# Установить dtbo из tools/dtbo и прописать overlays= (с бэкапом env);
# применяются только после перезагрузки (при залипшем PDN — полное выключение).
csi-enable:
	./tools/setup_csi.sh enable

# Проверка после перезагрузки: драйвер imx415, media-граф, узел rkcif.
csi-check:
	./tools/setup_csi.sh check

# Отладка шлейфа: i2c 0x1a (EBUSY = живой), chip id, GPIO PDN/RST, dmesg.
# Живой детектор: make csi-probe CSI_PROBE_ARGS='--watch 2'
CSI_PROBE_ARGS ?=
csi-probe:
	./tools/setup_csi.sh probe $(CSI_PROBE_ARGS)


# Свежесть постпроцессов в model/ и cache/: кэш моделей переживает обновление
# образа, поэтому файл, сгенерированный старым конвертером, незаметно меняет
# поведение сервиса (так маски сегментации «сплющивались» на второй плате).
# Код возврата 1 — есть устаревшие, лечится ./deploy.sh <модель>.
pp-check:
	python3 tools/check_postprocess.py


# Полный прогон всех моделей из benchmark/results (convert+validate+bench+eval)
# + автогенерация отчёта в benchmark/results/report/ (make_report.py).
# Resume: готовые модели пропускаются (benchmark/results/results.json).
# Фон: tmux new-session -d -s bench 'make bench > /tmp/bench.log 2>&1'
bench:
	python3 benchmark/benchmark.py

# Только PILOT-модели (минимальные размеры)
bench-pilot:
	python3 benchmark/benchmark.py --pilot

# Одна модель: make bench-model M=yolo26n
bench-model:
	python3 benchmark/benchmark.py --model $(M)

# Пересобрать отчёт из готового журнала результатов без перегона моделей.
# Запускает make_report.py в convert-контейнере (на хосте нет matplotlib),
# результаты монтируются writable, как в run_report().
report:
	docker compose -f convert/docker-compose.yml run --rm \
		-v "$(CURDIR)/benchmark/results:/app/benchmark/results" \
		--entrypoint python convert \
		/app/benchmark/make_report.py --out /app/benchmark/results/report
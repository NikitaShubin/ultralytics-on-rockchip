.PHONY: bench bench-pilot bench-model report csi-dtbo csi-status csi-enable csi-check csi-probe

# MIPI CSI-камеры (Orange Pi 5 Pro): модули IMX415 на CAM1/CAM2.
# Запуск в privileged-контейнере: /boot пишется от root (sudo на хосте
# не нужен). /proc/device-tree — общий с ядром, /dev и /sys — с хоста,
# tools/ смонтирован read-only (готовые dtbo + скрипт диагностики).
CSI_DOCKER = docker run --rm --privileged \
	-v /boot:/boot -v /dev:/dev -v /sys/module:/sys/module:ro \
	-v "$(CURDIR)/tools:/tools:ro" \
	--entrypoint python3 percept-percept:latest /tools/csi_cameras.py

# Сборка НАШИХ dtbo на хосте (в образе сервиса нет dtc). Оверлеи
# tools/dtbo/rk3588-imx415-cam{1,2}.dts переописывают узел OV на IMX415.
DTC ?= dtc
CSI_DTBO = tools/dtbo/rk3588-imx415-cam1.dtbo tools/dtbo/rk3588-imx415-cam2.dtbo

tools/dtbo/%.dtbo: tools/dtbo/%.dts
	$(DTC) -@ -I dts -O dtb -o $@ $<

csi-dtbo: $(CSI_DTBO)

# Текущее состояние: плата, overlays=, csi2-dphy, media-граф, камеры.
csi-status:
	$(CSI_DOCKER) status

# Установить dtbo из tools/dtbo и прописать overlays= (с бэкапом env);
# применяются только после перезагрузки (при залипшем PDN — полное выключение).
csi-enable: csi-dtbo
	$(CSI_DOCKER) enable

# Проверка после перезагрузки: драйвер imx415, media-граф, узел rkcif.
csi-check:
	$(CSI_DOCKER) check

# Отладка шлейфа: i2c 0x1a (EBUSY = живой), chip id, GPIO PDN/RST, dmesg.
# Живой детектор: make csi-probe CSI_PROBE_ARGS='--watch 2'
CSI_PROBE_ARGS ?=
csi-probe:
	$(CSI_DOCKER) probe $(CSI_PROBE_ARGS)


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
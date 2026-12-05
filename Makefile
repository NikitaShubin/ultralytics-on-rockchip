.PHONY: bench bench-pilot bench-model report csi-status csi-enable csi-check csi-probe

# MIPI CSI-камеры (Orange Pi 5 Pro): штатные DT-оверлеи cam1/cam2.
# Запуск в privileged-контейнере: /boot пишется от root (sudo на хосте
# не нужен). /proc/device-tree — общий с ядром, /dev и /sys.module — с хоста.
CSI_DOCKER = docker run --rm --privileged \
	-v /boot:/boot -v /dev:/dev -v /sys/module:/sys/module:ro \
	-v "$(CURDIR)/tools:/tools:ro" \
	--entrypoint python3 percept-percept:latest /tools/csi_cameras.py

# Текущее состояние: board, overlays=, csi2-dphy, /dev/media*, /dev/video*
csi-status:
	$(CSI_DOCKER) status

# Включить штатные оверлеи камер (с бэкапом orangepiEnv.txt); нужен reboot.
csi-enable:
	$(CSI_DOCKER) enable

# Проверка после перезагрузки: поднялись ли сенсоры и V4L2-узлы.
csi-check:
	$(CSI_DOCKER) check

# Отладка шлейфа: скан шин камер, bind драйвера, dmesg, вердикт.
# Живой детектор (шевелить шлейф и смотреть): make csi-probe CSI_PROBE_ARGS='--watch 2'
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
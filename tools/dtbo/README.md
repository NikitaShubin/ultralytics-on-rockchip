# DT-оверлеи IMX415 для Orange Pi 5 Pro

Оба модуля на этой плате — **IMX415** (адрес `0x1a` на i2c), а штатный DTB
описывает только OV-сенсоры официальных модулей Orange Pi: узлы
`ov13850-*@10` / `ov13855-*@36`. Поэтому IMX415 поднимается двумя шагами:

1. Штатный оверлей `opi5pro-cam{1,2}` включает i2c-шину, MIPI-приёмник
   (`csi2-dphy0` для CAM1, `csi2-dcphy0` для CAM2), rkcif/rkisp-инстансы и
   узел `ov13850-*@10` с его graph-связями (media pipeline).
2. Наш оверлей `imx415-cam{1,2}` переписывает этот же узел на `sony,imx415`
   (`reg = <0x1a>`, свои GPIO) и глушит соседний `ov13855-*@36`, который
   делит с сенсором reset/pwdn и ломает пробу.

Итог в `/boot/orangepiEnv.txt`:

```
overlays=opi5pro-cam1 opi5pro-cam2 imx415-cam1 imx415-cam2
```

Порядок важен: наши оверлеи — последними (они правят уже включённые узлы).
`make csi-enable` сам держит этот порядок, копирует собранные dtbo в
`/boot/dtb/rockchip/overlay/` и делает бэкап env-файла.

## Сборка и установка (одной командой)

```sh
make csi-setup     # собрать dtbo + установить в /boot + overlays= (с бэкапом)
# перезагрузить плату; если камера не появилась — полное выключение/включение
make csi-check     # после загрузки: драйвер imx415 + media-граф + узел rkcif
```

Всю работу делает `./tools/setup_csi.sh` **на хосте** (Python stdlib + sudo):
сборка `.dtbo` через `dtc`, копирование в `/boot/dtb/rockchip/overlay/`,
правка `overlays=` в `/boot/orangepiEnv.txt`. Собранный Docker-образ для
настройки камер больше не нужен (раньше `csi-enable` запускался в
`percept-percept:latest`, которого на чистой системе ещё нет).

Проверить, что оверлеи применяются поверх базового DTB (необязательно):

```sh
fdtoverlay -i /boot/dtb/rockchip/rk3588s-orangepi-5-pro.dtb -o /tmp/merged.dtb \
  /boot/dtb/rockchip/overlay/rk3588-opi5pro-cam1.dtbo \
  /boot/dtb/rockchip/overlay/rk3588-opi5pro-cam2.dtbo \
  /boot/dtb/rockchip/overlay/rk3588-imx415-cam1.dtbo \
  /boot/dtb/rockchip/overlay/rk3588-imx415-cam2.dtbo
```

## Диагностика

Полный набор — `make csi-status`, `make csi-check`, `make csi-probe`
(живой детектор шлейфа: `make csi-probe CSI_PROBE_ARGS='--watch 2'`).

Состояния адреса `0x1a` на i2c различаются принципиально:

| Ответ | Что значит |
|---|---|
| `EBUSY` | адрес занят драйвером `imx415` — **сенсор жив** (норма) |
| `ACK` | сенсор отвечает, драйвер не привязан (можно `bind`) |
| `ENXIO` | никто не отвечает: нет питания/клока или контакта шлейфа |
| `NOBUS` | нет `/dev/i2c-N` (оверлей не применён) |

Без стриминга драйвер обесточивает сенсор, и чтение chip id (`0x311A`) даёт
`ENXIO` — это норма, а не поломка; `csi-check` смотрит на привязку драйвера и
наличие узла `stream_cif_mipi_id0` в media-графе.

## Адреса и GPIO (из базового DTB + схема V1.2)

| разъём | i2c | адрес | клок | reset | power/pwdn | приёмник | media | узел rkcif |
|---|---|---|---|---|---|---|---|---|
| CAM1 | i2c-7 (`fec90000`) | 0x1a | `CLK_MIPI_CAMARAOUT_M3` | GPIO3_C4 (116) | GPIO3_C6 (118) | `csi2-dphy0` | media1 | `/dev/video11` |
| CAM2 | i2c-3 (`feab0000`) | 0x1a | `CLK_MIPI_CAMARAOUT_M1` | GPIO3_A7 (103) | GPIO3_C5 (117) | `csi2-dcphy0` | media0 | `/dev/video0` |

Имена цепей на схеме не совпадают с шелкографией: наш CAM1 = цепи
`MIPI_CAM3_*`, CAM2 = `MIPI_CAM1_*`. PDN/RST идут напрямую от SoC до разъёма,
без резисторов и подтяжек — «0» на линии означает внешнюю нагрузку/КЗ или
залипший пад, а не промежуточную логику.

## Грабли

- **Шлейф переподключать только на выключенной плате.** Неверная ориентация
  проявляется так: PDN не выводится в 1, i2c `0x1a` молчит, драйвер пишет
  `Unexpected sensor id(000000), ret(-5)`.
- **Залипший PDN снимается полным выключением/включением**, а не тёплым
  `reboot` (проверено на обеих камерах).
- **Не делать `unbind` драйвера imx415**: `imx415_remove` в вендорном ядре
  падает (NULL pointer), после чего `bind` залипает в D-state до перезагрузки.
- Источник истины по разъёмам — вендорные DTS
  `rk3588s-orangepi-5-pro-camera{1,2}.dtsi` (ветка 6.1, orangepi-xunlong/linux-orangepi);
  они совпадают с текущими оверлеями.

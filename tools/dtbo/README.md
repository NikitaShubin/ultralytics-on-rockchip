# DT-оверлеи IMX415 для Orange Pi 5 Pro

Сенсор IMX415 в штатном DTB платы не описан: на CAM1/CAM2 висят только узлы
`ov13850-*@10` / `ov13855-*@36` (OV-сенсоры официальных модулей Orange Pi).
Поэтому IMX415-модуль поднимается двумя шагами:

1. Штатный оверлей `opi5pro-cam{1,2}` включает i2c-шину, MIPI-приёмник
   (`csi2-dphy0` для CAM1, `csi2-dcphy0` для CAM2), rkcif/rkisp-инстансы и узел
   `ov13850-*@10` со его graph-связями (media pipeline).
2. Наш оверлей `imx415-cam{1,2}` переписывает этот же узел на `sony,imx415`
   (адрес 0x1a, свои GPIO) и глушит соседний `ov13855-*@36`, который делит с
   сенсором reset/pwdn и ломает пробу.

Итог в `/boot/orangepiEnv.txt`:

```
overlays=opi5pro-cam1 opi5pro-cam2 imx415-cam1 imx415-cam2
```

Порядок важен: наши оверлеи — последними (они правят уже включённые узлы).

## Сборка и установка (dtc на хосте, копирование — из root-контейнера)

```sh
# сборка
dtc -@ -I dts -O dtb -o rk3588-imx415-cam2.dtbo tools/dtbo/rk3588-imx415-cam2.dts

# проверка, что оверлей применяется поверх базового DTB
fdtoverlay -i /boot/dtb/rockchip/rk3588s-orangepi-5-pro.dtb -o /tmp/merged.dtb \
  /boot/dtb/rockchip/overlay/rk3588-opi5pro-cam1.dtbo \
  /boot/dtb/rockchip/overlay/rk3588-opi5pro-cam2.dtbo \
  /boot/dtb/rockchip/overlay/rk3588-imx415-cam1.dtbo \
  rk3588-imx415-cam2.dtbo

# установка (нужен root, поэтому через контейнер)
docker run --rm -v /boot:/boot -v "$PWD":/w --entrypoint sh percept-percept:latest -c '
  cp /boot/orangepiEnv.txt /boot/orangepiEnv.txt.bak-$(date +%Y%m%d-%H%M%S)
  cp /w/rk3588-imx415-cam2.dtbo /boot/dtb/rockchip/overlay/
  sed -i "s/^overlays=.*/overlays=opi5pro-cam1 opi5pro-cam2 imx415-cam1 imx415-cam2/" /boot/orangepiEnv.txt
  sync'
```

После установки нужна перезагрузка. Какие сенсоры поднялись, видно в `dmesg`
(`imx415 7-001a: Detected imx415 id ...`) и через `make csi-check`.

## Адреса и GPIO (из базового DTB)

| разъём | i2c | адрес | клок | reset | power/pwdn | приёмник |
|---|---|---|---|---|---|---|
| CAM1 | i2c-7 (`fec90000`) | 0x1a | `CLK_MIPI_CAMARAOUT_M3` | GPIO3_C4 | GPIO3_C6 | `csi2-dphy0` |
| CAM2 | i2c-3 (`feab0000`) | 0x1a | `CLK_MIPI_CAMARAOUT_M1` | GPIO3_A7 | GPIO3_C5 | `csi2-dcphy0` |

Сенсор отвечает по I2C только когда драйвер подал питание и клок: до пробы шина
«молчит», и `i2cdetect`-скан пуст — это нормально и не означает мёртвый модуль.

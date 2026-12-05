#!/usr/bin/env python3
"""Настройка MIPI CSI-камер на Orange Pi (Rockchip RK3588) — «одной командой».

Запуск без параметров (нужен root, т.к. пишет /boot и перезагружает):
    sudo python3 tools/csi_cameras.py

Что делает режим auto:
  1) определяет плату и штатные DT-оверлеи её камерных разъёмов;
  2) включает отсутствующие оверлеи в /boot/orangepiEnv.txt (с бэкапом);
  3) если оверлеи применены «на горячую» быть не могут — перезагружает
     систему (--no-reboot отключает) и просит запустить скрипт ещё раз;
  4) после перезагрузки проверяет, какие сенсоры реально ответили на i2c,
     и какие V4L2-узлы (/dev/mediaN, /dev/videoN) поднялись.

Почему это нужно: камерный разъём (шлейф MIPI) описан в device-tree только
оверлеем. Базовый DTB держит `csi2-dphy*` в статусе disabled → драйверы
сенсоров (ov13850/ov13855) не грузятся, сенсоры без питания/клока молчат на
i2c, /dev/videoN не появляются. Оверлей включает физику (i2c-шина, линии
MIPI, rkcif/rkisp) — ядро само поднимает сенсор и создаёт V4L2-устройства.

Явные команды (для отладки):
    status  — состояние: board, overlays=, csi2-dphy, /dev-узлы, драйверы
    enable  — только добавить оверлеи в /boot/orangepiEnv.txt (с бэкапом)
    check   — проверка после ребута: i2c-сенсоры + V4L2-узлы

Запуск в контейнере без root на хосте — через make (см. Makefile):
    make csi-status / csi-enable / csi-check
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import sys
import time
from pathlib import Path

# Доска → штатные оверлеи камер (имена БЕЗ префикса rk3588-).
BOARD_OVERLAYS = {
    'rockchip,rk3588s-orangepi-5-pro': ('opi5pro-cam1', 'opi5pro-cam2'),
}

# i2c-адреса сенсоров, которые умеет штатный оверлей камер OPi 5 Pro.
SENSOR_ADDRS = {
    0x10: 'ov13850',
    0x36: 'ov13855',
}

# Разъём → i2c-шина (для плат из BOARD_OVERLAYS).
BOARD_CAM_BUSES = {
    'rockchip,rk3588s-orangepi-5-pro': {'CAM1': 7, 'CAM2': 3},
}

ENV_NAME = 'orangepiEnv.txt'

# ioctl I2C_SLAVE — выбрать адрес ведомого на шине.
I2C_SLAVE = 0x0703


# ------------------------------------------------------------------ общее
def board_compatible() -> str:
    """Первая строка /proc/device-tree/compatible (модель SoC/платы)."""
    try:
        raw = Path('/proc/device-tree/compatible').read_bytes()
    except OSError:
        return ''
    return raw.split(b'\0')[0].decode(errors='replace')


def board_model() -> str:
    """Человекочитаемая модель: /proc/device-tree/model."""
    try:
        raw = Path('/proc/device-tree/model').read_bytes()
    except OSError:
        return ''
    return raw.replace(b'\0', b'').decode(errors='replace')


def dt_status(path: Path) -> str:
    """status узла device-tree (okay/disabled/...)."""
    try:
        return path.read_text().rstrip('\0')
    except OSError:
        return '—'


def overlays_line(env: Path) -> tuple[list[str], int | None]:
    """Разобрать строку overlays= из orangepiEnv.txt → (список, номер)."""
    if not env.is_file():
        return [], None
    for num, line in enumerate(env.read_text().splitlines()):
        m = re.match(r'\s*overlays\s*=\s*(.*)$', line)
        if m:
            return m.group(1).split(), num
    return [], None


def overlay_prefix(env: Path) -> str:
    """overlay_prefix= (boot.cmd приклеивает его к именам оверлеев)."""
    if not env.is_file():
        return 'rk3588'
    for line in env.read_text().splitlines():
        m = re.match(r'\s*overlay_prefix\s*=\s*(\S+)', line)
        if m:
            return m.group(1)
    return 'rk3588'


def csi_dphy_states() -> dict[str, str]:
    """Статусы узлов csi2-dphy* в живом device-tree."""
    root = Path('/proc/device-tree')
    out = {}
    for p in sorted(root.glob('csi2-dphy*')):
        if '-hw' in p.name:
            continue
        out[p.name] = dt_status(p / 'status')
    return out


def csi_enabled() -> bool:
    """Применён ли оверлей камер к живому device-tree."""
    return any(v == 'okay' for v in csi_dphy_states().values())


def video_nodes() -> tuple[list[str], list[str]]:
    """V4L2-узлы: (videoN, mediaN) без codec-узлов dec/enc."""
    vids = sorted((p.name for p in Path('/dev').glob('video*')
                   if re.fullmatch(r'video\d+', p.name)),
                  key=lambda s: int(s[5:]))
    medias = sorted((p.name for p in Path('/dev').glob('media*')
                     if re.fullmatch(r'media\d+', p.name)),
                    key=lambda s: int(s[5:]))
    return vids, medias


def video_names() -> list[tuple[str, str]]:
    """Имена V4L2-устройств из sysfs: [(videoN, name)]."""
    out = []
    for v in video_nodes()[0]:
        try:
            name = (Path('/sys/class/video4linux') / v / 'name').read_text().strip()
        except OSError:
            name = '?'
        out.append((v, name))
    return out


def sensor_modules() -> list[str]:
    """Загруженные (встроенные) драйверы сенсоров из /sys/module."""
    return [n for n in SENSOR_ADDRS.values() if Path('/sys/module', n).exists()]


# --------------------------------------------------------------- i2c-проба
def i2c_probe(bus: int, addr: int) -> bool:
    """ACK адреса на i2c-шине (zero-length write = SMBus Quick)."""
    try:
        fd = os.open(f'/dev/i2c-{bus}', os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.ioctl(fd, I2C_SLAVE, addr)
        os.write(fd, b'')
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def detect_sensors() -> dict[str, list[str]]:
    """Опросить i2c-шины камер: {CAM1: ['ov13850@0x10', ...], ...}."""
    compat = board_compatible()
    found: dict[str, list[str]] = {}
    for cam, bus in BOARD_CAM_BUSES.get(compat, {}).items():
        sensors = []
        for addr, name in SENSOR_ADDRS.items():
            if i2c_probe(bus, addr):
                sensors.append(f'{name}@0x{addr:02x} (i2c-{bus})')
        found[cam] = sensors
    return found


# ----------------------------------------------------------------- команды
def cmd_status(root: Path) -> int:
    env = root / 'boot' / ENV_NAME
    compat = board_compatible()
    prefix = overlay_prefix(env)
    ovs, _ = overlays_line(env)
    states = csi_dphy_states()
    vids, medias = video_nodes()
    wanted = BOARD_OVERLAYS.get(compat, ())
    sensors = detect_sensors() if csi_enabled() else {}

    print(f'плата:      {board_model() or "?"}  ({compat or "?"})')
    print(f'env-файл:   {env}  (overlay_prefix={prefix})')
    print(f'overlays=:  {ovs or "НЕ ЗАДАНЫ (камеры в DT выключены)"}')
    if wanted:
        missing = [n for n in wanted if n not in ovs]
        print(f'ожидаются:  {list(wanted)}; отсутствуют: {missing or "нет"}')
        for name in wanted:
            dtbo = (root / 'boot' / 'dtb' / 'rockchip' / 'overlay'
                    / f'{prefix}-{name}.dtbo')
            print(f'  {dtbo.name}: {"есть" if dtbo.is_file() else "НЕТ ФАЙЛА"}')
    print('device-tree (csi2-dphy):', states or 'узлы не найдены')
    print(f'CSI в DT:    {"включён" if csi_enabled() else "ВЫКЛЮЧЕН — нужен enable + перезагрузка"}')
    print(f'/dev:        video={vids or "нет"} media={medias or "нет"}')
    print(f'драйверы:    {sensor_modules() or "сенсоры не загружены"}')
    if sensors:
        for cam, ss in sensors.items():
            print(f'{cam}:        {ss or "сенсор не отвечает"}')
    if any(n not in ('video-dec0', 'video-enc0') for n in vids):
        print('вердикт:     V4L2-узлы есть — можно захватывать кадры')
    elif csi_enabled():
        print('вердикт:     DT включён, но V4L2-узлов нет — проверь шлейф/модель '
              'сенсора (dmesg | grep -iE "ov1385|rkcif|rkisp|csi2")')
    else:
        print('вердикт:     камеры не активированы (запусти скрипт без параметров)')
    return 0


def cmd_enable(root: Path, overlays: tuple[str, ...] | None,
               dry_run: bool) -> int:
    env = root / 'boot' / ENV_NAME
    compat = board_compatible()
    wanted = overlays or BOARD_OVERLAYS.get(compat)
    if not wanted:
        print(f'для платы {compat or "?"} штатных оверлеев камер нет; '
              'укажите --overlay имя1 [имя2]', file=sys.stderr)
        return 2
    if not env.is_file():
        print(f'не найден {env}', file=sys.stderr)
        return 2
    prefix = overlay_prefix(env)
    for name in wanted:
        dtbo = (root / 'boot' / 'dtb' / 'rockchip' / 'overlay'
                / f'{prefix}-{name}.dtbo')
        if not dtbo.is_file():
            print(f'нет файла оверлея: {dtbo}', file=sys.stderr)
            return 2

    text = env.read_text()
    cur, num = overlays_line(env)
    add = [n for n in wanted if n not in set(cur)]
    if not add:
        print(f'уже включено: overlays={" ".join(cur)} — изменения не нужны')
        return 0

    new_line = 'overlays=' + ' '.join(cur + add)
    lines = text.splitlines()
    if num is None:
        entry = len(lines)
        for i, line in enumerate(lines):
            if re.match(r'\s*root', line):
                entry = i
                break
        lines.insert(entry, new_line)
    else:
        lines[num] = new_line

    print(f'добавить оверлеи: {" ".join(add)}\n  {new_line}')
    if dry_run:
        print('(dry-run: файл не изменён)')
        return 0

    stamp = time.strftime('%Y%m%d-%H%M%S')
    backup = env.with_name(env.name + f'.bak-csi-{stamp}')
    shutil.copy2(env, backup)
    env.write_text('\n'.join(lines) + '\n')
    print(f'бэкап: {backup}\nзаписано: {env}')
    return 0


def cmd_check(root: Path) -> int:
    """Проверка после перезагрузки: сенсоры на i2c + V4L2-узлы."""
    print(f'сенсоры на i2c: {detect_sensors()}')
    print(f'/dev/mediaN: {video_nodes()[1] or "нет"}')
    print(f'/dev/videoN: {video_names() or "нет"}')
    sensors = [s for ss in detect_sensors().values() for s in ss]
    if sensors and video_nodes()[0]:
        print('OK: CSI-камеры подняты')
        return 0
    print('НЕ OK: нет сенсоров и/или V4L2-узлов — смотри '
          'dmesg | grep -iE "ov1385|rkcif|rkisp|csi2" и make csi-status')
    return 1


def do_reboot() -> int:
    """Перезагрузка хоста (нужен root)."""
    print('перезагрузка для применения DT-оверлеев...')
    sys.stdout.flush()
    try:
        os.sync()
    except OSError:
        pass
    os.execv('/sbin/reboot', ['reboot'])
    return 1  # недостижимо


def cmd_auto(root: Path, reboot: bool, dry_run: bool) -> int:
    """Основной сценарий «без параметров»: настроить всё, что нужно."""
    if csi_enabled():
        # Оверлеи уже применены — только диагностика подключённых камер.
        res = cmd_check(root)
        return res
    # Оверлеи ещё не применены к живому DT.
    rc = cmd_enable(root, None, dry_run)
    if rc != 0 or dry_run:
        return rc
    if reboot:
        return do_reboot()
    print('DT-оверлеи включены в конфиг, но применятся только после '
          'перезагрузки. Перезагрузи сервер и запусти скрипт ещё раз '
          '(или перезапусти с --reboot).')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description='MIPI CSI-камеры: автонастройка одной командой')
    ap.add_argument('command', nargs='?', default='auto',
                    choices=('auto', 'status', 'enable', 'check'))
    ap.add_argument('--root', default='/',
                    help='корень ФС хоста (при запуске из контейнера: /host)')
    ap.add_argument('--overlay', nargs='+', metavar='NAME',
                    help='имена оверлеев без префикса (по умолчанию — по плате)')
    ap.add_argument('--no-reboot', action='store_true',
                    help='не перезагружать (только записать конфиг)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    root = Path(args.root)
    if args.command == 'status':
        return cmd_status(root)
    if args.command == 'enable':
        return cmd_enable(root, tuple(args.overlay) if args.overlay else None,
                          args.dry_run)
    if args.command == 'check':
        return cmd_check(root)
    return cmd_auto(root, reboot=not args.no_reboot, dry_run=args.dry_run)


if __name__ == '__main__':
    sys.exit(main())

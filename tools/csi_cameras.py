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
    probe   — отладка шлейфа: скан шин камер (полный диапазон, если штатные
              адреса молчат), попытка bind драйвера, хвост dmesg, вердикт

Запуск в контейнере без root на хосте — через make (см. Makefile):
    make csi-status / csi-enable / csi-check / csi-probe
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import subprocess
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
    """ACK адреса на i2c-шине (однобайтовая запись = SMBus Quick).

    ВАЖНО: нулевая запись (`os.write(fd, b'')`) НЕ годится — ядро для
    count==0 возвращает 0, не выполняя транзакцию, поэтому «проба» всегда
    давала False (проверено на i2c-9 HDMI DDC, который ACK'ает на любой
    адрес). Пишем один байт: для сенсора/кодека это безвредно.
    """
    try:
        fd = os.open(f'/dev/i2c-{bus}', os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.ioctl(fd, I2C_SLAVE, addr)
        os.write(fd, b'\x00')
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


def scan_bus(bus: int, lo: int = 0x08, hi: int = 0x77) -> list[int]:
    """Все адреса, отвечающие ACK на шине (полный скан диапазона)."""
    return [addr for addr in range(lo, hi + 1) if i2c_probe(bus, addr)]


def bind_sensor(bus: int, addr: int) -> str:
    """Привязать драйвер сенсора к адресу i2c (как ручной bind в sysfs)."""
    driver = SENSOR_ADDRS.get(addr)
    if driver is None:
        return f'адрес 0x{addr:02x} — не сенсор из штатного оверлея'
    node = Path(f'/sys/bus/i2c/drivers/{driver}/bind')
    if not node.is_file():
        return f'нет {node} — драйвер {driver} не загружен'
    name = f'{bus}-{addr:04x}'
    try:
        node.write_text(name)
    except OSError as exc:
        return f'bind {name} → {exc.strerror} (нет устройства / probe уже падал)'
    return f'bind {name} → OK'


def dmesg_lines(pattern: str, count: int = 12) -> list[str]:
    """Последние строки dmesg, подходящие под regex (для отладки probe)."""
    try:
        out = subprocess.run(('dmesg',), capture_output=True, text=True,
                             timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    rx = re.compile(pattern, re.I)
    return [ln.strip() for ln in out.stdout.splitlines() if rx.search(ln)][-count:]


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


def probe_buses(buses: dict[str, int],
                full: bool = True) -> tuple[dict[str, list[int]],
                                            dict[str, str]]:
    """Скан шин камер: (адреса по разъёмам, чем сканировали).

    Сначала быстрый опрос штатных адресов (0x10/0x36); если молчат и full —
    полный скан диапазона 0x08–0x77 (ловит сенсор с неожиданным адресом и
    показывает, что шина в принципе живая). В полном скане каждый NACK стоит
    десятки мс, поэтому живой детектор (--watch) ходит только быстрым путём.
    """
    hits: dict[str, list[int]] = {}
    source: dict[str, str] = {}
    for cam, bus in buses.items():
        found = [a for a in SENSOR_ADDRS if i2c_probe(bus, a)]
        source[cam] = 'штатные адреса'
        if not found and full:
            found = scan_bus(bus)
            source[cam] = 'полный скан 0x08–0x77'
        hits[cam] = found
    return hits, source


def cmd_probe(root: Path, watch: float = 0.0) -> int:
    """Отладка физики подключения: скан шин камер + bind + dmesg + вердикт.

    Нужен для цикла «пошевелил шлейф → проверил»: один запуск показывает,
    ответил ли сенсор, поднялся ли драйвер и что сказало ядро. С --watch
    скан повторяется, пока не появится ACK (живой детектор шлейфа).
    """
    compat = board_compatible()
    buses = BOARD_CAM_BUSES.get(compat, {})
    print(f'плата:  {board_model() or "?"} ({compat or "?"})')
    if not buses:
        print(f'для платы {compat or "?"} шины камер неизвестны', file=sys.stderr)
        return 2
    if not csi_enabled():
        print('ВНИМАНИЕ: DT-оверлеи камер не применены '
              '(make csi-enable, затем перезагрузка)')

    hits, source = probe_buses(buses, full=watch <= 0)
    if watch > 0 and not any(a in SENSOR_ADDRS for h in hits.values() for a in h):
        print(f'живой детектор: скан каждые {watch:g} с, Ctrl+C — выход')
        try:
            while True:
                hits, _ = probe_buses(buses, full=False)
                stamp = time.strftime('%H:%M:%S')
                cells = []
                for cam, bus in buses.items():
                    pretty = ', '.join(f'0x{a:02x}' for a in hits[cam]) or '—'
                    cells.append(f'{cam}(i2c-{bus}): {pretty}')
                print(f'[{stamp}] ' + '  |  '.join(cells))
                if any(a in SENSOR_ADDRS for h in hits.values() for a in h):
                    print('ACK! сенсор появился — поднимаю драйвер')
                    hits, source = probe_buses(buses)
                    break
                time.sleep(watch)
        except KeyboardInterrupt:
            print('\nостановлено')
            return 1

    for cam, bus in buses.items():
        pretty = ', '.join(
            f'0x{a:02x} ({SENSOR_ADDRS.get(a, "не сенсор")})' for a in hits[cam]
        ) or '— никто не ответил'
        print(f'{cam} (i2c-{bus}, {source[cam]}): {pretty}')

    sensor_hits = {cam: [a for a in h if a in SENSOR_ADDRS]
                   for cam, h in hits.items()}
    if not any(sensor_hits.values()):
        print('\nвердикт: сенсор НЕ отвечает ни на одной шине камер.')
        print('  Сенсор без питания/такта не ACK\'ает на i2c. По порядку:')
        print('   1) шлейф вставлен ДО УПОРА (защёлка закрыта);')
        print('   2) перевернуть шлейф в разъёме платы → повторить probe')
        print('      (если контакты разъёма только с одной стороны, сторона')
        print('       шлейфа критична — переворот это и проверяет);')
        print('   3) переставить модуль в другой разъём (CAM1 ↔ CAM2):')
        print('      так разделяются «плохой разъём/плата» и «плохой модуль»;')
        print('   4) прозвонить питание на контактах разъёма без шлейфа.')
        return 1

    for cam, addrs in sensor_hits.items():
        bus = buses[cam]
        for addr in addrs:
            print(f'\n{cam}: {bind_sensor(bus, addr)}')
    time.sleep(1.0)
    for line in dmesg_lines(r'ov1385|rkcif|rkisp|csi2|dphy', 12):
        print(f'  dmesg: {line}')

    vids, medias = video_nodes()
    print(f'\n/dev: media={medias or "нет"} video={len(vids)} шт')
    if any(n not in ('video-dec0', 'video-enc0') for n in vids):
        print('вердикт: сенсор поднялся — можно снимать media-граф и кадры')
        return 0
    print('вердикт: i2c ACK есть, но V4L2-узлов нет — читай dmesg выше '
          '(чаще всего: не тот драйвер/сенсор или ошибка power-on)')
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
    # Построчный вывод: в контейнере stdout — пайп (make/лог), иначе буфер
    # копится блоками и живой детектор (--watch) «молчит».
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, OSError):
        pass
    ap = argparse.ArgumentParser(
        description='MIPI CSI-камеры: автонастройка одной командой')
    ap.add_argument('command', nargs='?', default='auto',
                    choices=('auto', 'status', 'enable', 'check', 'probe'))
    ap.add_argument('--root', default='/',
                    help='корень ФС хоста (при запуске из контейнера: /host)')
    ap.add_argument('--overlay', nargs='+', metavar='NAME',
                    help='имена оверлеев без префикса (по умолчанию — по плате)')
    ap.add_argument('--no-reboot', action='store_true',
                    help='не перезагружать (только записать конфиг)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--watch', type=float, default=0.0, metavar='SEC',
                    help='probe: повторять скан каждые SEC секунд (живой '
                         'детектор подключения шлейфа)')
    args = ap.parse_args()
    root = Path(args.root)
    if args.command == 'status':
        return cmd_status(root)
    if args.command == 'enable':
        return cmd_enable(root, tuple(args.overlay) if args.overlay else None,
                          args.dry_run)
    if args.command == 'check':
        return cmd_check(root)
    if args.command == 'probe':
        return cmd_probe(root, watch=args.watch)
    return cmd_auto(root, reboot=not args.no_reboot, dry_run=args.dry_run)


if __name__ == '__main__':
    sys.exit(main())

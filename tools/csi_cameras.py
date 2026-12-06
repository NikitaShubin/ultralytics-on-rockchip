#!/usr/bin/env python3
"""MIPI CSI-камеры Orange Pi 5 Pro (RK3588S): модули IMX415 на CAM1/CAM2.

Фактическое железо: в обоих разъёмах стоят модули **IMX415** (адрес 0x1a на
i2c), а штатный DTB платы описывает OV13850/OV13855. Поэтому камера
поднимается ДВУМЯ оверлеями:

  opi5pro-cam1/2   штатные: включают i2c, D-PHY, rkcif/rkisp и узел
                   ov13850 (физика разъёма и media-граф);
  imx415-cam1/2    наши (tools/dtbo): переписывают узел на sony,imx415
                   (0x1a, свои GPIO) и глушат соседний ov13855, который
                   делит reset/pwdn и мешает пробе.

Оверлеи применяются только при загрузке. После установки — перезагрузка, а
если камера «залипла» (линия PDN не поднимается) — полное выключение и
включение платы (тёплый reboot это состояние НЕ снимает).

Команды (обёртки — make csi-status / csi-enable / csi-check / csi-probe):
  auto     всё, что нужно: доустановить dtbo/overlays (с бэкапом), затем
           диагностика (если конфиг уже применён) или просьба перезагрузиться;
  status   состояние: плата, overlays=, csi2-dphy, media/video-узлы, камеры;
  enable   установить dtbo из tools/dtbo и прописать overlays= (без ребута);
  check    проверка после загрузки: драйвер imx415, media-граф, CIF-узел;
  probe    отладка шлейфа: i2c-состояние 0x1a, chip id, GPIO PDN/RST, dmesg;
           --watch SEC — живой детектор подключения (шевелим шлейф и смотрим).

ВАЖНО про i2c: EBUSY на адресе 0x1a — это НЕ «сенсор не отвечает», а «адрес
занят драйвером imx415», т.е. признак живого сенсора. Реальное «нет сенсора» —
ENXIO. OV-адреса 0x10/0x36 проверяются только справочно (наши модули — IMX415).

НЕ ДЕЛАТЬ `unbind` драйвера imx415: imx415_remove в вендорном ядре падает
(NULL pointer), после чего bind залипает в D-state до перезагрузки.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ENV_NAME = 'orangepiEnv.txt'

# Адрес и идентификатор сенсора IMX415 (оба модуля платы).
IMX415_DRIVER = 'imx415'
IMX415_ADDR = 0x1a
IMX415_CHIP_ID_REG = 0x311A
# До старта потока драйвер отдаёт 0xE0, после применения mode-таблицы 0xE7.
IMX415_CHIP_IDS = (0xE0, 0xE7)
# Штатные (OV) сенсоры OPi 5 Pro — только справочно: наших модулей тут нет.
LEGACY_SENSORS = {0x10: 'ov13850', 0x36: 'ov13855'}

# Плата → разъёмы, оверлеи и GPIO (по схеме V1.2 и DTS вендора).
# PDN/RST идут напрямую от SoC до разъёма, без промежуточной логики.
BOARDS: dict[str, dict] = {
    'rockchip,rk3588s-orangepi-5-pro': {
        'model': 'Orange Pi 5 Pro',
        'base_overlays': ('opi5pro-cam1', 'opi5pro-cam2'),
        'sensor_overlays': ('imx415-cam1', 'imx415-cam2'),
        'cameras': {
            'CAM1': {
                'bus': 7, 'pdn_gpio': 118, 'rst_gpio': 116,
                'node_hint': '/dev/video11',
            },
            'CAM2': {
                'bus': 3, 'pdn_gpio': 117, 'rst_gpio': 103,
                'node_hint': '/dev/video0',
            },
        },
    },
}

# i2c-состояния адреса (различать «занят драйвером» и «никто не ответил»).
I2C_DRIVER = 'driver'   # EBUSY: адрес занят драйвером (сенсор жив)
I2C_ACK = 'ack'         # ACK: сенсор отвечает, драйвер не привязан
I2C_NONE = 'none'       # ENXIO: никто не отвечает (нет питания/контакта)
I2C_NOBUS = 'nobus'     # нет /dev/i2c-N

I2C_STATE_TEXT = {
    I2C_DRIVER: 'занят драйвером (сенсор жив)',
    I2C_ACK: 'ACK (драйвер не привязан)',
    I2C_NONE: 'нет ответа (ENXIO)',
    I2C_NOBUS: 'шины нет',
}

# ioctl I2C_SLAVE: выбрать адрес ведомого на шине.
I2C_SLAVE = 0x0703
I2C_RDWR = 0x0707
I2C_M_RD = 0x0001

# media-граф: struct media_entity_desc (нужные поля по смещениям).
MEDIA_IOC_ENUM_ENTITIES = 0xC1007C01
MEDIA_ENTITY_ID_FLAG_NEXT = 1 << 31

SCRIPT_DIR = Path(__file__).resolve().parent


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


def board_info() -> dict | None:
    """Описание платы из BOARDS (None — плата не поддерживается)."""
    return BOARDS.get(board_compatible())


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
    out = {}
    for p in sorted(Path('/proc/device-tree').glob('csi2-dphy*')):
        if '-hw' in p.name:
            continue
        out[p.name] = dt_status(p / 'status')
    return out


def csi_enabled() -> bool:
    """Применён ли оверлей камер к живому device-tree."""
    return any(v == 'okay' for v in csi_dphy_states().values())


def video_names() -> list[tuple[str, str]]:
    """Имена V4L2-устройств из sysfs: [(videoN, name)]."""
    out = []
    nodes = sorted((p.name for p in Path('/dev').glob('video*')
                    if re.fullmatch(r'video\d+', p.name)),
                   key=lambda s: int(s[5:]))
    for v in nodes:
        try:
            name = (Path('/sys/class/video4linux') / v / 'name').read_text().strip()
        except OSError:
            name = '?'
        out.append((v, name))
    return out


def media_nodes() -> list[str]:
    """Список /dev/mediaN (по возрастанию номера)."""
    return sorted((p.name for p in Path('/dev').glob('media*')
                   if re.fullmatch(r'media\d+', p.name)),
                  key=lambda s: int(s[5:]))


# --------------------------------------------------------------- i2c-проба
def i2c_state(bus: int, addr: int) -> str:
    """Состояние адреса на шине: driver (EBUSY) / ack / none / nobus.

    Пишем один байт (SMBus Quick): нулевая запись НЕ годится — ядро для
    count==0 возвращает 0, не выполняя транзакцию (была причина ложных
    «сенсор не отвечает»). Запись случается только когда драйвер ещё не
    владеет адресом, т.е. сенсор всё равно не инициализирован.
    """
    try:
        fd = os.open(f'/dev/i2c-{bus}', os.O_RDWR)
    except OSError:
        return I2C_NOBUS
    try:
        fcntl.ioctl(fd, I2C_SLAVE, addr)
    except OSError as exc:
        os.close(fd)
        return I2C_DRIVER if exc.errno == 16 else I2C_NONE  # EBUSY
    try:
        os.write(fd, b'\x00')
        return I2C_ACK
    except OSError:
        return I2C_NONE
    finally:
        os.close(fd)


class _I2CMsg(ctypes.Structure):
    _fields_ = [
        ('addr', ctypes.c_uint16),
        ('flags', ctypes.c_uint16),
        ('len', ctypes.c_uint16),
        ('buf', ctypes.c_void_p),
    ]


class _I2CRdwr(ctypes.Structure):
    _fields_ = [('msgs', ctypes.POINTER(_I2CMsg)), ('nmsgs', ctypes.c_uint32)]


def read_chip_id(bus: int, addr: int = IMX415_ADDR) -> int | None:
    """Прочитать chip id IMX415 через I2C_RDWR (в обход драйвера).

    I2C_SLAVE на занятом драйвером адресе даёт EBUSY, поэтому адрес ставится
    в каждом сообщении. Сенсор отвечает только когда включён: при простое
    (стриминга нет) драйвер его обесточивает и чтение даёт ENXIO — это норма,
    а не поломка.
    """
    try:
        fd = os.open(f'/dev/i2c-{bus}', os.O_RDWR)
    except OSError:
        return None
    try:
        wbuf = ctypes.create_string_buffer(struct.pack('>H', IMX415_CHIP_ID_REG), 2)
        rbuf = ctypes.create_string_buffer(1)
        msgs = (_I2CMsg * 2)()
        msgs[0].addr, msgs[0].flags, msgs[0].len = addr, 0, 2
        msgs[0].buf = ctypes.cast(wbuf, ctypes.c_void_p)
        msgs[1].addr, msgs[1].flags, msgs[1].len = addr, I2C_M_RD, 1
        msgs[1].buf = ctypes.cast(rbuf, ctypes.c_void_p)
        req = _I2CRdwr(ctypes.cast(msgs, ctypes.POINTER(_I2CMsg)), 2)
        fcntl.ioctl(fd, I2C_RDWR, bytes(req))
        return rbuf.raw[0]
    except OSError:
        return None
    finally:
        os.close(fd)


def bound_driver(bus: int, addr: int = IMX415_ADDR) -> str | None:
    """Имя драйвера, к которому привязано устройство {bus}-{addr:04x}."""
    name = f'{bus}-{addr:04x}'
    for path in Path('/sys/bus/i2c/drivers').glob(f'*/{name}'):
        return path.parent.name
    return None


def cif_nodes() -> list[dict]:
    """Узлы rkcif (stream_cif_mipi_id0) с сенсором и шиной из media-графа.

    media-граф — единственный надёжный источник связи «узел ↔ сенсор»: у
    обеих камер одинаковое имя stream_cif_mipi_id0, различаются они только
    media-устройством (media0 — CAM2, media1 — CAM1) и именем сущности
    сенсора (`m00_b_imx415 7-001a`).
    """
    out = []
    for dev, name in video_names():
        if not name.startswith('stream_cif_mipi_id0'):
            continue
        media, sensor, bus = media_info(f'/dev/{dev}')
        out.append({
            'dev': f'/dev/{dev}', 'name': name, 'media': media,
            'sensor': sensor, 'bus': bus,
        })
    return out


def media_info(dev: str) -> tuple[str, str, int | None]:
    """media-устройство, имя сущности сенсора и его i2c-шина для узла rkcif."""
    try:
        stat = Path(dev).stat()
    except OSError:
        return '', '', None
    major, minor = os.major(stat.st_rdev), os.minor(stat.st_rdev)
    for media in media_nodes():
        entities = media_entities(f'/dev/{media}')
        if not any(e['major'] == major and e['minor'] == minor for e in entities):
            continue
        sensor = next((e['name'] for e in entities if IMX415_DRIVER in e['name']), '')
        bus: int | None = None
        parts = sensor.split()
        if len(parts) > 1 and '-' in parts[1]:
            try:
                bus = int(parts[1].split('-')[0])
            except ValueError:
                bus = None
        return f'/dev/{media}', sensor, bus
    return '', '', None


def media_entities(media: str) -> list[dict]:
    """Сущности media-графа: имя, major/minor узла устройства."""
    try:
        fd = os.open(media, os.O_RDWR)
    except OSError:
        return []
    out: list[dict] = []
    ent_id = MEDIA_ENTITY_ID_FLAG_NEXT
    try:
        while True:
            buf = bytearray(256)
            struct.pack_into('I', buf, 0, ent_id)
            try:
                fcntl.ioctl(fd, MEDIA_IOC_ENUM_ENTITIES, buf)
            except OSError:
                break
            ent_id = struct.unpack_from('I', buf, 0)[0]
            out.append({
                'name': buf[4:36].split(b'\x00')[0].decode('utf-8', 'replace'),
                'major': struct.unpack_from('I', buf, 72)[0],
                'minor': struct.unpack_from('I', buf, 76)[0],
            })
            ent_id |= MEDIA_ENTITY_ID_FLAG_NEXT
    finally:
        os.close(fd)
    return out


def gpio_levels() -> dict[int, tuple[str, str, str]]:
    """Уровни GPIO из debugfs: {номер: (метка, направление, значение)}.

    debugfs внутри контейнера не смонтирован — пробуем смонтировать (образ
    запускается с --privileged). Нет прав/файла — просто пропускаем разбор.
    """
    path = Path('/sys/kernel/debug/gpio')
    if not path.is_file():
        subprocess.run(('mount', '-t', 'debugfs', 'debugfs',
                        '/sys/kernel/debug'),
                       capture_output=True, check=False)
    try:
        text = path.read_text()
    except OSError:
        return {}
    out: dict[int, tuple[str, str, str]] = {}
    for line in text.splitlines():
        m = re.match(r'\s*gpio-(\d+)\s+\(\s*\|([^)]*)\)\s+(\S+)\s+(hi|lo)', line)
        if m:
            out[int(m.group(1))] = (m.group(2).strip(), m.group(3), m.group(4))
    return out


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


# ------------------------------------------------------------- состояние
def camera_state(cam_name: str, cam: dict, cifs: list[dict]) -> dict:
    """Собрать состояние камеры: i2c, драйвер, chip id, CIF-узел."""
    bus = cam['bus']
    state = i2c_state(bus, IMX415_ADDR)
    driver = bound_driver(bus)
    chip = read_chip_id(bus) if state in (I2C_DRIVER, I2C_ACK) else None
    node = next((c for c in cifs if c['bus'] == bus), None)
    legacy = {f'0x{addr:02x}': i2c_state(bus, addr) for addr in LEGACY_SENSORS}
    return {
        'name': cam_name, 'bus': bus, 'i2c': state, 'driver': driver,
        'chip': chip, 'node': node, 'legacy': legacy,
        'ok': driver == IMX415_DRIVER and node is not None,
    }


def chip_text(st: dict) -> str:
    """Строка про chip id: значение, «спит» или «нет ответа»."""
    if st['chip'] is not None:
        value = f'0x{st["chip"]:02x}'
        if st['chip'] in IMX415_CHIP_IDS:
            return f'chip id {value}'
        return f'chip id {value} (не IMX415?)'
    if st['driver'] == IMX415_DRIVER:
        return 'chip id недоступен (сенсор спит без стриминга)'
    return 'chip id недоступен'


def camera_text(st: dict) -> str:
    """Одна строка состояния камеры."""
    node = st['node']
    node_text = (f'{node["dev"]} ({node["name"]}, {node["media"]})'
                 if node else 'CIF-узла нет')
    driver = st['driver'] or 'не привязан'
    return (f'{st["name"]} (i2c-{st["bus"]}): драйвер {driver}; '
            f'0x1a — {I2C_STATE_TEXT[st["i2c"]]}; {chip_text(st)}; {node_text}')


def dtbo_path(root: Path, prefix: str, name: str) -> Path:
    return root / 'boot' / 'dtb' / 'rockchip' / 'overlay' / f'{prefix}-{name}.dtbo'


def _same_file(a: Path, b: Path) -> bool:
    """Совпадает ли содержимое двух файлов (dtbo может отличаться mtime)."""
    try:
        return a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def install_dtbo(root: Path, prefix: str, names: tuple[str, ...],
                 dry_run: bool) -> tuple[bool, list[str]]:
    """Скопировать наши dtbo из tools/dtbo в /boot (если нет или отличаются).

    Возвращает (успех, строки отчёта). Сборка — на хосте (`make csi-dtbo`):
    в образе сервиса нет dtc, поэтому готовый .dtbo едет в контейнер через
    смонтированный read-only каталог tools/.
    """
    notes: list[str] = []
    ok = True
    for name in names:
        dst = dtbo_path(root, prefix, name)
        src = SCRIPT_DIR / 'dtbo' / f'{prefix}-{name}.dtbo'
        if dst.is_file() and (not src.is_file() or _same_file(dst, src)):
            notes.append(f'{dst.name}: есть')
            continue
        if not src.is_file():
            notes.append(f'{dst.name}: НЕТ (соберите: make csi-dtbo)')
            ok = False
            continue
        notes.append(f'{dst.name}: {"обновлён" if dst.is_file() else "установлен"} '
                     f'из {src}')
        if not dry_run:
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            except OSError as exc:
                notes[-1] = f'{dst.name}: ошибка копирования ({exc.strerror})'
                ok = False
    return ok, notes


# ----------------------------------------------------------------- команды
def cmd_status(root: Path) -> int:
    env = root / 'boot' / ENV_NAME
    prefix = overlay_prefix(env)
    ovs, _ = overlays_line(env)
    info = board_info()
    states = csi_dphy_states()
    cifs = cif_nodes()
    videos = video_names()
    cif_videos = [v for v, n in videos if n.startswith('stream_cif_mipi_id0')]

    print(f'плата:      {board_model() or "?"}  ({board_compatible() or "?"})')
    print(f'env-файл:   {env}  (overlay_prefix={prefix})')
    print(f'overlays=:  {ovs or "НЕ ЗАДАНЫ"}')
    if info:
        present = set(ovs)
        base = info['base_overlays']
        sensor = info['sensor_overlays']
        print(f'  штатные:  {", ".join(base)} — '
              f'{"есть" if all(n in present for n in base) else "НЕТ"}')
        print(f'  imx415:   {", ".join(sensor)} — '
              f'{"есть" if all(n in present for n in sensor) else "НЕТ"}')
        for name in base + sensor:
            dtbo = dtbo_path(root, prefix, name)
            note = 'есть' if dtbo.is_file() else 'НЕТ ФАЙЛА'
            src = SCRIPT_DIR / 'dtbo' / dtbo.name
            if dtbo.is_file() and src.is_file() and not _same_file(dtbo, src):
                note += ' (в tools/dtbo другой — make csi-enable)'
            print(f'  {dtbo.name}: {note}')
    print('device-tree (csi2-dphy):', states or 'узлы не найдены')
    print(f'CSI в DT:   {"включён" if csi_enabled() else "ВЫКЛЮЧЕН — нужны enable + перезагрузка"}')
    print(f'/dev:       media={media_nodes() or "нет"}')
    print(f'  rkcif:    {cif_videos or "нет (stream_cif_mipi_id0)"}')

    if info:
        print('камеры:')
        for cam_name, cam in info['cameras'].items():
            st = camera_state(cam_name, cam, cifs)
            print(f'  {camera_text(st)}')
            if st['legacy']:
                legacy = ', '.join(f'{addr} — {I2C_STATE_TEXT[state]}'
                                   for addr, state in st['legacy'].items())
                print(f'    OV-адреса (справочно): {legacy}')

    ok_count = sum(camera_state(name, cam, cifs)['ok']
                   for name, cam in (info or {}).get('cameras', {}).items())
    if ok_count and info:
        total = len(info['cameras'])
        print(f'вердикт:    работает {ok_count} из {total} камер '
              f'(узел rkcif + драйвер imx415)')
    elif csi_enabled():
        print('вердикт:    DT включён, но камеры не поднялись — make csi-probe')
    else:
        print('вердикт:    камеры не активированы — make csi-enable, затем перезагрузка')
    return 0


def cmd_enable(root: Path, dry_run: bool) -> int:
    info = board_info()
    if info is None:
        print(f'плата {board_compatible() or "?"} не поддерживается этим '
              'скриптом (ожидается Orange Pi 5 Pro)', file=sys.stderr)
        return 2
    env = root / 'boot' / ENV_NAME
    if not env.is_file():
        print(f'не найден {env}', file=sys.stderr)
        return 2
    prefix = overlay_prefix(env)
    base = info['base_overlays']
    sensor = info['sensor_overlays']

    for name in base:
        dtbo = dtbo_path(root, prefix, name)
        if not dtbo.is_file():
            print(f'нет штатного оверлея: {dtbo}', file=sys.stderr)
            return 2

    ok, notes = install_dtbo(root, prefix, sensor, dry_run)
    print('dtbo сенсора:')
    for note in notes:
        print(f'  {note}')
    if not ok:
        print('не хватает dtbo: соберите его на хосте (make csi-dtbo) и '
              'повторите enable', file=sys.stderr)
        return 2

    cur, num = overlays_line(env)
    wanted = list(base) + list(sensor)
    # Порядок важен: наши оверлеи правят узлы, которые создают штатные,
    # поэтому все «чужие» оверлеи остаются впереди, а камерные — в конце.
    keep = [n for n in dict.fromkeys(cur) if n not in set(wanted)]
    new = keep + wanted
    if new == cur:
        print(f'overlays= уже в нужном порядке: {" ".join(cur)}')
        print('изменения не нужны; после перезагрузки — make csi-check')
        return 0

    print(f'overlays=: {" ".join(cur) if cur else "(нет)"}')
    print(f'       →   {" ".join(new)}')
    if dry_run:
        print('(dry-run: файл не изменён)')
        return 0

    text = env.read_text()
    new_line = 'overlays=' + ' '.join(new)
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

    stamp = time.strftime('%Y%m%d-%H%M%S')
    backup = env.with_name(env.name + f'.bak-csi-{stamp}')
    seq = 2
    while backup.exists():
        backup = env.with_name(env.name + f'.bak-csi-{stamp}-{seq}')
        seq += 1
    shutil.copy2(env, backup)
    env.write_text('\n'.join(lines) + '\n')
    print(f'бэкап: {backup}\nзаписано: {env}')
    print('нужна перезагрузка; после неё — make csi-check')
    print('если камера не появилась: полное выключение/включение платы '
          '(тёплый reboot не снимает залипший PDN)')
    return 0


def cmd_check(root: Path) -> int:
    """Проверка после перезагрузки: драйвер + media-граф + узел rkcif."""
    info = board_info()
    if info is None:
        print(f'плата {board_compatible() or "?"} не поддерживается',
              file=sys.stderr)
        return 2
    env = root / 'boot' / ENV_NAME
    ovs, _ = overlays_line(env)
    prefix = overlay_prefix(env)
    missing = [n for n in info['base_overlays'] + info['sensor_overlays']
               if n not in ovs]
    if missing:
        print(f'ВНИМАНИЕ: в overlays= нет {", ".join(missing)} — '
              'make csi-enable + перезагрузка')
    if not csi_enabled():
        print('НЕ OK: DT-оверлеи камер не применены (csi2-dphy disabled). '
              'Выполните make csi-enable и перезагрузите плату.')
        return 1

    cifs = cif_nodes()
    print(f'rkcif-узлы: {[c["dev"] for c in cifs] or "нет"}')
    ok_count = 0
    for cam_name, cam in info['cameras'].items():
        st = camera_state(cam_name, cam, cifs)
        print(camera_text(st))
        if st['ok']:
            ok_count += 1
            continue
        if st['driver'] and st['driver'] != IMX415_DRIVER:
            print(f'  → привязан драйвер {st["driver"]}: оверлей imx415 '
                  'не применён (проверьте overlays= и dtbo)')
        elif st['driver'] is None:
            print('  → драйвер imx415 не привязан: сенсор не отвечает на i2c '
                  '(make csi-probe: шлейф/питание/ориентация)')
        if st['node'] is None:
            print('  → нет узла stream_cif в media-графе: сенсор не поднялся')

    total = len(info['cameras'])
    if ok_count:
        print(f'OK: работает {ok_count} из {total} камер')
        if ok_count < total:
            absent = [n for n, cam in info['cameras'].items()
                      if not camera_state(n, cam, cifs)['ok']]
            print(f'   не поднялись: {", ".join(absent)} — '
                  'проверьте шлейф (make csi-probe)')
        return 0
    print('НЕ OK: ни одна камера не поднялась. Смотрите make csi-probe '
          '(dmesg imx415/rkcif, i2c 0x1a, GPIO PDN/RST)')
    return 1


def _watch_tick(info: dict) -> dict[str, str]:
    """Быстрый опрос шин камер (только адрес 0x1a) для живого детектора."""
    return {name: i2c_state(cam['bus'], IMX415_ADDR)
            for name, cam in info['cameras'].items()}


def _watch_ok(info: dict) -> bool:
    return any(bound_driver(cam['bus']) == IMX415_DRIVER
               or i2c_state(cam['bus'], IMX415_ADDR) == I2C_ACK
               for cam in info['cameras'].values())


def cmd_probe(root: Path, watch: float = 0.0) -> int:
    """Отладка физики подключения: i2c, chip id, GPIO, dmesg, вердикт."""
    info = board_info()
    if info is None:
        print(f'плата {board_compatible() or "?"} не поддерживается',
              file=sys.stderr)
        return 2
    print(f'плата:  {board_model() or "?"} ({board_compatible() or "?"})')
    if not csi_enabled():
        print('ВНИМАНИЕ: DT-оверлеи камер не применены '
              '(make csi-enable, затем перезагрузка)')

    cifs = cif_nodes()
    states = {name: camera_state(name, cam, cifs)
              for name, cam in info['cameras'].items()}

    if watch > 0 and not any(st['ok'] for st in states.values()):
        print(f'живой детектор: опрос 0x1a каждые {watch:g} с, Ctrl+C — выход')
        try:
            while True:
                tick = _watch_tick(info)
                stamp = time.strftime('%H:%M:%S')
                cells = '  |  '.join(
                    f'{name}(i2c-{cam["bus"]}): {I2C_STATE_TEXT[state]}'
                    for (name, cam), state in
                    zip(info['cameras'].items(), tick.values()))
                print(f'[{stamp}] {cells}')
                if _watch_ok(info):
                    print('сенсор появился — читаю полное состояние')
                    break
                time.sleep(watch)
        except KeyboardInterrupt:
            print('\nостановлено')
            return 1
        cifs = cif_nodes()
        states = {name: camera_state(name, cam, cifs)
                  for name, cam in info['cameras'].items()}

    for st in states.values():
        print(camera_text(st))

    levels = gpio_levels()
    if levels:
        print('GPIO (PDN должен быть hi у работающего сенсора):')
        for name, cam in info['cameras'].items():
            parts = []
            for label, num in (('PDN', cam['pdn_gpio']), ('RST', cam['rst_gpio'])):
                if num in levels:
                    _, _, value = levels[num]
                    parts.append(f'{label} gpio{num}={value}')
            print(f'  {name}: ' + (', '.join(parts) or 'нет данных'))

    sensor_hits = {name: st['i2c'] for name, st in states.items()}
    for name, st in states.items():
        if st['driver'] is None and sensor_hits[name] == I2C_ACK:
            print(f'\n{name}: адрес 0x1a отвечает, но драйвер не привязан — '
                  'пробую bind')
            node = Path(f'/sys/bus/i2c/drivers/{IMX415_DRIVER}/bind')
            try:
                node.write_text(f'{st["bus"]}-{IMX415_ADDR:04x}')
                print(f'  bind {st["bus"]}-{IMX415_ADDR:04x} → OK')
            except OSError as exc:
                print(f'  bind не удался: {exc.strerror} '
                      '(посмотрите dmesg ниже)')

    time.sleep(0.5)
    for line in dmesg_lines(r'imx415|rkcif|rkisp|csi2|dphy', 12):
        print(f'  dmesg: {line}')

    ok_count = sum(camera_state(name, cam, cifs)['ok']
                   for name, cam in info['cameras'].items())
    print()
    if ok_count:
        print(f'вердикт: работает {ok_count} из {len(info["cameras"])} камер')
        return 0
    print('вердикт: камеры не поднялись. Порядок действий:')
    print('  1) шлейф вставлен ДО УПОРА, защёлка закрыта, перекосов нет;')
    print('  2) ВЫКЛЮЧИТЕ плату полностью и включите снова (тёплый reboot не')
    print('     снимает залипший PDN); после включения — make csi-probe;')
    print('  3) если не помогло — переверните шлейф на 180° (на выключенной');
    print('     плате!) и повторите: признак неверной ориентации — PDN не')
    print('     выводится в 1, i2c 0x1a молчит;');
    print('  4) переставьте модуль в другой разъём (CAM1 ↔ CAM2): так')
    print('     разделяются «плохой разъём/плата» и «плохой модуль».')
    return 1


def _in_container() -> bool:
    """Запущены ли мы в контейнере (PID 1 — не systemd/init)."""
    try:
        return Path('/proc/1/comm').read_text().strip() not in ('systemd', 'init')
    except OSError:
        return True


def do_reboot() -> int:
    """Перезагрузка хоста (только при запуске вне контейнера)."""
    if _in_container():
        print('перезагрузка не выполнена: скрипт запущен в контейнере. '
              'Перезагрузите плату вручную (лучше полное выключение/включение).')
        return 0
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
        return cmd_check(root)
    rc = cmd_enable(root, dry_run)
    if rc != 0 or dry_run:
        return rc
    if not reboot:
        print('конфиг записан; перезагрузите плату и запустите скрипт ещё раз')
        return 0
    return do_reboot()


def main() -> int:
    # Построчный вывод: в контейнере stdout — пайп (make/лог), иначе буфер
    # копится блоками и живой детектор (--watch) «молчит».
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, OSError):
        pass
    ap = argparse.ArgumentParser(
        description='MIPI CSI-камеры Orange Pi 5 Pro (IMX415 на CAM1/CAM2)')
    ap.add_argument('command', nargs='?', default='auto',
                    choices=('auto', 'status', 'enable', 'check', 'probe'))
    ap.add_argument('--root', default='/',
                    help='корень ФС хоста (при запуске из контейнера: /host)')
    ap.add_argument('--no-reboot', action='store_true',
                    help='не перезагружать (только записать конфиг)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--watch', type=float, default=0.0, metavar='SEC',
                    help='probe: повторять опрос каждые SEC секунд (живой '
                         'детектор подключения шлейфа)')
    args = ap.parse_args()
    root = Path(args.root)
    if args.command == 'status':
        return cmd_status(root)
    if args.command == 'enable':
        return cmd_enable(root, args.dry_run)
    if args.command == 'check':
        return cmd_check(root)
    if args.command == 'probe':
        return cmd_probe(root, watch=args.watch)
    return cmd_auto(root, reboot=not args.no_reboot, dry_run=args.dry_run)


if __name__ == '__main__':
    sys.exit(main())

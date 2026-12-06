"""Список камер и выбор источника для веб-интерфейса.

Обнаруживаются все доступные источники:
  * MIPI CSI (rkcif): узлы `stream_cif_mipi_id0` + сенсор из media-графа;
  * USB/V4L2: узлы `/dev/video*`, не принадлежащие rkcif/rkisp (по
    возможности — стабильный путь `/dev/v4l/by-id/...`);
  * Ethernet: GigE Vision камеры через pypylon (Basler и совместимые).

Выбор пишется в `.env` (см. `env_file.py`), после чего процесс
перезапускается через `os.execv`: контейнер не пересоздаётся, но все
ресурсы (камера, NPU, потоки) инициализируются заново, а `Config` заново
читает `.env`.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from camera_source import _media_entities, _v4l2_name
from env_file import env_file_path, update_env

if TYPE_CHECKING:
    from config import Config

log = logging.getLogger(__name__)

# Узлы MIPI CSI (rkcif/rkisp) — их обрабатывает CsiRawCamera, а не USBCamera.
CSI_PREFIXES = ('stream_cif', 'rkcif', 'rkisp')

# Шелкография разъёмов Orange Pi 5 Pro: i2c-шина сенсора -> CAM1/CAM2.
# CAM1 = MIPI_CAM3 (i2c-7), CAM2 = MIPI_CAM1 (i2c-3) — см. схему платы.
_CSI_BOARD_NAMES = {3: 'CAM2', 7: 'CAM1'}

_CHOICE_RE = re.compile(r'^(auto|csi|usb|gige|file)(?::(.+))?$')
# Значение попадает в .env: запрещаем переводы строк и управляющие символы.
_SAFE_VALUE_RE = re.compile(r'^[A-Za-z0-9._:/+\-]+$')

# Допустимые повороты кадра (CAM_ROTATE).
ROTATIONS: tuple[int, ...] = (0, 90, 180, 270)

# Допустимые отражения кадра (CAM_FLIP): h/v/hv, пусто — без отражения.
FLIPS: tuple[str, ...] = ('', 'h', 'v', 'hv')


def _video_nodes() -> list[str]:
    """Узлы /dev/videoN в числовом порядке (video2 раньше video10)."""
    def key(path: Path) -> int:
        try:
            return int(path.name[5:])
        except ValueError:
            return 0

    return [str(p) for p in sorted(Path('/dev').glob('video[0-9]*'), key=key)]


def _video_index(dev: str) -> int:
    """Индекс узла V4L2: 1 — metadata-узел UVC (кадров не отдаёт)."""
    try:
        real = os.path.realpath(dev)
        name = Path('/sys/class/video4linux') / Path(real).name / 'index'
        return int(name.read_text().strip())
    except (OSError, ValueError):
        return 0


def _sysfs_device(dev: str) -> str:
    """Путь устройства в sysfs (для отличения USB от прочих V4L2)."""
    try:
        real = os.path.realpath(dev)
        return os.path.realpath(
            f'/sys/class/video4linux/{Path(real).name}/device',
        )
    except OSError:
        return ''


def _by_id_map() -> dict[str, str]:
    """Реальный узел -> стабильный путь /dev/v4l/by-id/...-video-index0."""
    out: dict[str, str] = {}
    base = Path('/dev/v4l/by-id')
    try:
        links = sorted(base.iterdir())
    except OSError:
        return out
    for link in links:
        if not link.name.endswith('-video-index0') or not link.exists():
            continue
        out.setdefault(os.path.realpath(link), str(link))
    return out


def _csi_media_info(dev: str) -> tuple[str, str, int | None]:
    """media-устройство, имя сенсора и его i2c-шина для узла rkcif."""
    try:
        stat = Path(dev).stat()
    except OSError:
        return '', '', None
    major, minor = os.major(stat.st_rdev), os.minor(stat.st_rdev)
    for media in sorted(Path('/dev').glob('media[0-9]*')):
        entities = _media_entities(str(media))
        if not any(e['major'] == major and e['minor'] == minor for e in entities):
            continue
        sensor = next((e['name'] for e in entities if 'imx415' in e['name']), '')
        bus: int | None = None
        parts = sensor.split()
        if len(parts) > 1 and '-' in parts[1]:
            try:
                bus = int(parts[1].split('-')[0])
            except ValueError:
                bus = None
        return str(media), sensor, bus
    return '', '', None


def _csi_cameras() -> list[dict[str, Any]]:
    """MIPI CSI камеры: только основные узлы stream_cif_mipi_id0."""
    cameras: list[dict[str, Any]] = []
    for dev in _video_nodes():
        name = _v4l2_name(dev)
        if not name.startswith('stream_cif_mipi_id0'):
            continue
        media, sensor, bus = _csi_media_info(dev)
        model = 'IMX415' if 'imx415' in sensor else (sensor or 'CSI')
        label = f'CSI · {model}'
        if bus is not None:
            board_name = _CSI_BOARD_NAMES.get(bus)
            if board_name:
                label += f' · {board_name}'
            label += f' · i2c-{bus}'
        label += f' · {dev}'
        detail = ' · '.join(part for part in (name, media) if part)
        cameras.append({
            'id': f'csi:{dev}',
            'kind': 'csi',
            'label': label,
            'detail': detail,
            'available': True,
        })
    return cameras


def _usb_cameras() -> list[dict[str, Any]]:
    """USB/V4L2 камеры (не узлы MIPI CSI, без metadata-узлов)."""
    by_id = _by_id_map()
    cameras: list[dict[str, Any]] = []
    for dev in _video_nodes():
        name = _v4l2_name(dev)
        if not name or name.startswith(CSI_PREFIXES) or _video_index(dev) != 0:
            continue
        stable = by_id.get(os.path.realpath(dev), dev)
        is_usb = '/usb' in _sysfs_device(dev).lower()
        kind = 'usb' if is_usb else 'v4l2'
        prefix = 'USB' if is_usb else 'V4L2'
        cameras.append({
            'id': f'usb:{stable}',
            'kind': kind,
            'label': f'{prefix} · {name} · {stable}',
            'detail': dev,
            'available': True,
        })
    return cameras


def _gige_cameras() -> list[dict[str, Any]]:
    """GigE Vision камеры (Ethernet) через pypylon, если он доступен."""
    try:
        # pypylon — опциональная зависимость (прод-образ может быть без него).
        from pypylon import pylon  # noqa: PLC0415
    except Exception:  # noqa: BLE001 — pypylon не входит в прод-зависимости
        return []
    try:
        infos = pylon.TlFactory.GetInstance().EnumerateDevices()
    except Exception as exc:  # noqa: BLE001 — сеть/драйвер могут отсутствовать
        log.debug('GigE: перечисление не удалось: %s', exc)
        return []

    def get(info: object, name: str) -> str:
        try:
            return str(getattr(info, name)())
        except Exception:  # noqa: BLE001 — часть полей может отсутствовать
            return ''

    cameras: list[dict[str, Any]] = []
    for index, info in enumerate(infos):
        serial = get(info, 'GetSerialNumber')
        ip = get(info, 'GetIpAddress')
        friendly = get(info, 'GetFriendlyName')
        model = get(info, 'GetModelName')
        token = serial or ip or friendly or f'index{index}'
        label = 'GigE · ' + (model or friendly or 'Basler')
        if ip:
            label += f' · {ip}'
        detail = ' · '.join(
            part for part in (f'SN {serial}' if serial else '', friendly) if part
        )
        cameras.append({
            'id': f'gige:{token}',
            'kind': 'gige',
            'label': label,
            'detail': detail,
            'available': True,
        })
    return cameras


def current_choice(  # noqa: C901, PLR0911 — простые ветки по режиму камеры
    config: Config,
    cameras: list[dict[str, Any]],
) -> str:
    """Текущий выбор в формате id из списка (auto/csi:/dev/.../usb:/.../gige:...)."""
    mode = getattr(config.cam_mode, 'value', str(config.cam_mode))

    def first(kind: str) -> str:
        for camera in cameras:
            if camera['kind'] == kind:
                return str(camera['id'])
        return ''

    if mode == 'csi':
        if config.cam_csi_dev:
            return f'csi:{config.cam_csi_dev}'
        return first('csi') or 'auto'
    if mode == 'usb':
        if config.cam_usb_dev:
            return f'usb:{config.cam_usb_dev}'
        return first('usb') or first('v4l2') or 'auto'
    if mode == 'ip':
        if config.cam_gige_dev:
            return f'gige:{config.cam_gige_dev}'
        return first('gige') or 'auto'
    if mode == 'file':
        return 'file'
    return 'auto'


def _writable() -> bool:
    """Можно ли записать .env (для честной ошибки в UI)."""
    path = env_file_path()
    if path.is_dir():
        return False
    if path.exists():
        return os.access(path, os.W_OK)
    return os.access(path.parent, os.W_OK)


def list_cameras(config: Config, active_source: str = '') -> dict[str, Any]:
    """Список обнаруженных камер + текущий выбор (JSON для /cameras)."""
    cameras: list[dict[str, Any]] = [{
        'id': 'auto',
        'kind': 'auto',
        'label': 'Автоопределение (GigE → USB → CSI)',
        'detail': '',
        'available': True,
    }]
    cameras += _csi_cameras()
    cameras += _usb_cameras()
    cameras += _gige_cameras()

    current = current_choice(config, cameras)
    if current == 'file':
        cameras.append({
            'id': 'file',
            'kind': 'file',
            'label': f'Файл · {config.cam_source or "?"}',
            'detail': '',
            'available': True,
        })
    elif current not in {camera['id'] for camera in cameras}:
        # Выбранная камера отключилась (USB выдернули) — показываем её, но
        # переключиться на неё нельзя, пока она не появится снова.
        cameras.append({
            'id': current,
            'kind': current.split(':', 1)[0],
            'label': f'Текущий источник · {current}',
            'detail': 'не обнаружен',
            'available': False,
        })
    return {
        'cameras': cameras,
        'current': current,
        'active': active_source,
        'env_file': str(env_file_path()),
        'writable': _writable(),
    }


def parse_choice(choice: str) -> tuple[str, str] | None:
    """Разобрать id выбора: auto | csi:<dev> | usb:<dev> | gige:<serial>."""
    match = _CHOICE_RE.match(choice.strip())
    if match is None:
        return None
    kind, value = match.group(1), match.group(2) or ''
    if kind in ('auto', 'file'):
        return (kind, '') if not value else None
    if not value or _SAFE_VALUE_RE.match(value) is None:
        return None
    return kind, value


def validate_choice(kind: str, value: str) -> bool:
    """Проверить, что источник существует прямо сейчас."""
    if kind in ('auto', 'file'):
        return True
    if kind == 'csi':
        return Path(value).exists() and _v4l2_name(value).startswith('stream_cif')
    if kind == 'usb':
        return (Path(value).exists()
                and not _v4l2_name(value).startswith(CSI_PREFIXES))
    if kind == 'gige':
        # Сеть/GigE перечисление может быть недоступно в момент запроса;
        # значение пришло из списка /cameras, проверяем только формат.
        return bool(value)
    return False


def choice_to_env(kind: str, value: str) -> dict[str, str]:
    """Какие ключи .env соответствуют выбору."""
    if kind == 'auto':
        return {
            'CAM_MODE': 'auto',
            'CAM_CSI_DEV': '',
            'CAM_USB_DEV': '',
            'CAM_GIGE_DEV': '',
        }
    if kind == 'csi':
        return {
            'CAM_MODE': 'csi',
            'CAM_CSI_DEV': value,
            'CAM_USB_DEV': '',
            'CAM_GIGE_DEV': '',
        }
    if kind == 'usb':
        return {
            'CAM_MODE': 'usb',
            'CAM_USB_DEV': value,
            'CAM_CSI_DEV': '',
            'CAM_GIGE_DEV': '',
        }
    if kind == 'gige':
        return {
            'CAM_MODE': 'ip',
            'CAM_GIGE_DEV': value,
            'CAM_CSI_DEV': '',
            'CAM_USB_DEV': '',
        }
    if kind == 'file':
        # Путь файла остаётся в CAM_SOURCE; меняется только режим.
        return {'CAM_MODE': 'file'}
    msg = f'неизвестный тип источника: {kind}'
    raise ValueError(msg)


def apply_choice(kind: str, value: str) -> dict[str, str]:
    """Сохранить выбор в .env и в текущее окружение процесса."""
    updates = choice_to_env(kind, value)
    update_env(updates)
    os.environ.update(updates)
    return updates


def normalize_flip(raw: str) -> str:
    """Привести отражение к ''/h/v/hv (none/off/both — синонимы)."""
    value = str(raw or '').strip().lower()
    value = {'none': '', 'off': '', '0': '', 'both': 'hv', 'vh': 'hv'}.get(
        value,
        value,
    )
    if value not in FLIPS:
        msg = f'недопустимое отражение: {raw}'
        raise ValueError(msg)
    return value


def save_rotation(deg: int) -> dict[str, str]:
    """Сохранить поворот кадра (CAM_ROTATE) в .env и окружение процесса."""
    if deg not in ROTATIONS:
        msg = f'угол должен быть кратен 90°: {deg}'
        raise ValueError(msg)
    updates = {'CAM_ROTATE': str(deg)}
    update_env(updates)
    os.environ.update(updates)
    return updates


def schedule_restart(delay: float | None = None) -> None:
    """Перезапустить процесс через os.execv (контейнер не пересоздаётся).

    `execv` заменяет образ процесса: камера, NPU и потоки инициализируются
    заново, `Config` перечитывает .env. PID 1 остаётся жив, поэтому Docker
    не считает контейнер остановленным.
    """
    if delay is None:
        try:
            delay = float(os.environ.get('PERCEPT_RESTART_DELAY', '0.8'))
        except ValueError:
            delay = 0.8
    entry = os.environ.get('PERCEPT_ENTRY') or sys.argv[0] or '/app/main.py'
    entry = str(Path(entry).resolve())
    args = [sys.executable, entry, *sys.argv[1:]]

    def _restart() -> None:
        time.sleep(max(0.1, delay))
        log.info('перезапуск процесса для применения выбора камеры: %s', entry)
        try:
            logging.shutdown()
            # execv, а не subprocess: заменяем образ процесса, PID 1 жив.
            os.execv(sys.executable, args)  # noqa: S606
        except OSError:
            log.exception('execv не удался — выходим (Docker перезапустит)')
            os._exit(1)

    threading.Thread(target=_restart, daemon=True, name='camera-restart').start()

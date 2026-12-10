"""Чтение и правка локального `.env` (настройки платы, в git не попадает).

Веб-интерфейс меняет источник камеры: выбранные значения пишутся в `.env`,
который смонтирован с хоста в контейнер (`PERCEPT_ENV_FILE=/host/.env`).
Файл правится НА МЕСТЕ: это bind-mount, переименование поверх него запрещено
(EBUSY), поэтому атомарная замена через `os.replace` не подходит.

Формат — обычный dotenv: `KEY=VALUE`, строки-комментарии (`# ...`) и пустые
строки сохраняются как есть; меняются только значения указанных ключей.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# Ключи, которыми управляет веб-интерфейс: источник камеры, ориентация
# кадра и активная модель. Остальные настройки (.env) читает Docker Compose
# при создании контейнера.
LOCAL_ENV_KEYS: tuple[str, ...] = (
    'CAM_MODE',
    'CAM_SOURCE',
    'CAM_CSI_DEV',
    'CAM_USB_DEV',
    'CAM_GIGE_DEV',
    'CAM_ROTATE',
    'CAM_FLIP',
    'MODEL_DIR',
    'MODEL',
    'MODEL_QUANT',
)

# Прежнее имя — совместимость с внешними вызовами.
CAMERA_ENV_KEYS = LOCAL_ENV_KEYS


def _all_local_keys() -> tuple[str, ...]:
    """Ключи `.env`, которые перекрывают окружение контейнера.

    К выбору камеры/модели добавляются живые настройки изображения
    (`image_tuning.CONTROLS`): они тоже меняются из веб-интерфейса, пишутся
    в `.env` и должны переживать перезапуск процесса.
    """
    keys = list(LOCAL_ENV_KEYS)
    try:
        from image_tuning import ENV_KEYS as IMAGE_ENV_KEYS
    except Exception:  # pragma: no cover - image_tuning всегда рядом в сервисе
        IMAGE_ENV_KEYS = ()
    keys.extend(key for key in IMAGE_ENV_KEYS if key not in keys)
    return tuple(keys)


# KEY=value с сохранением отступов, пробелов вокруг '=' и перевода строки.
_LINE_RE = re.compile(r'^(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*)=(.*?)(\r?\n)?$')

# Заголовок блока, который дописывается в конец .env при первом сохранении
# настроек из веб-интерфейса (дальше ключи обновляются на месте).
WEB_HEADER = '# --- Настройки веб-интерфейса ---'
# Старый заголовок (до выбора модели) — не дублируем блок в уже созданных .env.
_LEGACY_HEADERS = ('# --- Выбор камеры (веб-интерфейс) ---',)

# Минимальная длина значения в кавычках ("x" / 'x') — для снятия кавычек.
_MIN_QUOTED = 2


def env_file_path() -> Path:
    """Путь к `.env`: PERCEPT_ENV_FILE (контейнер) или файл рядом с кодом."""
    custom = os.environ.get('PERCEPT_ENV_FILE', '')
    if custom:
        return Path(custom)
    return Path(__file__).resolve().parent / '.env'


def read_env(path: Path | None = None) -> dict[str, str]:
    """Прочитать активные пары KEY=VALUE (комментарии игнорируются)."""
    target = Path(path) if path is not None else env_file_path()
    try:
        text = target.read_text(encoding='utf-8')
    except OSError:
        return {}
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, _, value = line.partition('=')
        key = key.strip()
        value = value.strip()
        quoted = len(value) >= _MIN_QUOTED and value[0] in ('"', "'")
        if quoted and value[0] == value[-1]:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def apply_local_env(path: Path | None = None) -> dict[str, str]:
    """Перенести выбор из `.env` в окружение процесса.

    Выбор из веб-интерфейса (камера, ориентация, модель) — источник истины:
    окружение контейнера не меняется при `docker restart`/перезапуске
    процесса, а `.env` читается при каждом старте. Применяются только ключи,
    которыми управляет веб-интерфейс.
    """
    values = read_env(path)
    applied: dict[str, str] = {}
    for key in _all_local_keys():
        if key in values:
            os.environ[key] = values[key]
            applied[key] = values[key]
    return applied


# Прежнее имя — совместимость с внешними вызовами.
apply_camera_env = apply_local_env


def update_env(  # noqa: C901 — разбор и правка файла построчно
    updates: dict[str, str],
    path: Path | None = None,
) -> Path:
    """Записать значения ключей в `.env`, сохранив остальной файл.

    Существующие активные `KEY=...` обновляются на месте (порядок строк и
    комментарии не меняются), отсутствующие — добавляются в конец. Запись
    выполняется в уже открытый файл (bind-mount), без rename.
    """
    target = Path(path) if path is not None else env_file_path()
    if target.is_dir():
        msg = (
            f'{target} — каталог, а не файл: bind-mount создал каталог '
            '(файл .env отсутствовал на хосте до запуска контейнера)'
        )
        raise IsADirectoryError(msg)
    created = not target.exists()
    try:
        text = target.read_text(encoding='utf-8')
    except FileNotFoundError:
        text = ''

    found: set[str] = set()
    lines: list[str] = []
    for line in text.splitlines(keepends=True):
        match = _LINE_RE.match(line)
        if match is None or match.group(2) not in updates:
            lines.append(line)
            continue
        key = match.group(2)
        newline = match.group(5) or ''
        lines.append(
            f'{match.group(1)}{key}{match.group(3)}={updates[key]}{newline}',
        )
        found.add(key)

    missing = [key for key in updates if key not in found]
    if missing:
        if lines and not lines[-1].endswith(('\n', '\r')):
            lines.append('\n')
        if not any(h in text for h in (WEB_HEADER, *_LEGACY_HEADERS)):
            lines.append(f'\n{WEB_HEADER}\n')
        lines.extend(f'{key}={updates[key]}\n' for key in missing)

    with target.open('w', encoding='utf-8', newline='') as fh:
        fh.write(''.join(lines))

    if created:
        # Контейнер работает от root: отдаём новый файл владельцу каталога,
        # чтобы на хосте его можно было править без sudo.
        try:
            parent = target.parent.stat()
            os.chown(target, parent.st_uid, parent.st_gid)
        except OSError:
            pass
    return target

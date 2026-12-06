"""Каталог моделей и выбор активной модели для веб-интерфейса.

Активная модель задаётся тремя ключами `.env`:

  * ``MODEL_DIR``   — каталог с ``model.rknn`` (или ``<имя>_<точность>.rknn``)
    и ``postprocess.py``;
  * ``MODEL``       — имя модели (префикс файлов и постпроцесса);
  * ``MODEL_QUANT`` — точность: ``fp16`` / ``int8`` / ``int8-calib``
    (суффикс файла модели).

Готовые модели бенчмарка лежат в ``/app/cache/<модель>/`` и используются как
есть (каталог смонтирован только для чтения) — копировать ничего не нужно.
Выбор пишется в `.env`, после чего процесс перезапускается (см.
``camera_control.schedule_restart``), и ``Pipeline`` загружает новую модель.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from config import Config

log = logging.getLogger(__name__)

# Точности, которые умеет загружать ModelBackend (суффикс имени файла).
KNOWN_QUANTS: tuple[str, ...] = ('fp16', 'int8', 'int8-calib')

TASK_LABELS: dict[str, str] = {
    'detect': 'Детекция',
    'seg': 'Сегментация',
    'pose': 'Поза',
    'obb': 'OBB',
    'cls': 'Классификация',
    'sem': 'Семантика',
    'other': 'Прочее',
}
_TASK_SUFFIXES: tuple[tuple[str, str], ...] = (
    ('-seg', 'seg'),
    ('-pose', 'pose'),
    ('-obb', 'obb'),
    ('-cls', 'cls'),
    ('-sem', 'sem'),
)

# Имя модели попадает в имена файлов (model.rknn/postprocess.py) и в .env.
_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')


def _default_dir() -> Path:
    """Каталог модели «по умолчанию» (в нём лежит model.rknn)."""
    return Path(os.environ.get('DEFAULT_MODEL_DIR', '/app/model'))


def _cache_root() -> Path:
    """Корень кэша бенчмарка с готовыми RKNN-моделями."""
    return Path(os.environ.get('MODEL_CACHE_DIR', '/app/cache'))


def _read_text(path: Path) -> str:
    """Прочитать маленький служебный файл (имя/точность), пусто при ошибке."""
    try:
        return path.read_text(encoding='utf-8').strip()
    except OSError:
        return ''


def _task_of(name: str) -> str:
    """Задача модели по суффиксу имени (yolo26n-seg → seg)."""
    for suffix, task in _TASK_SUFFIXES:
        if name.endswith(suffix):
            return task
    return 'detect'


def _quant_of(path: Path, name: str) -> str:
    """Точность из имени файла <name>_<quant>.rknn (иначе пусто)."""
    stem = path.stem
    prefix = f'{name}_'
    if not stem.startswith(prefix):
        return ''
    quant = stem[len(prefix):]
    return quant if quant in KNOWN_QUANTS else ''


def _quants(dir_path: Path, model_name: str, dir_name: str) -> list[str]:
    """Доступные точности модели в каталоге (в порядке fp16 → int8 → calib)."""
    quants: list[str] = []
    for path in sorted(dir_path.glob('*.rknn')):
        quant = _quant_of(path, model_name) or _quant_of(path, dir_name)
        if quant and quant not in quants:
            quants.append(quant)
    if not quants:
        # Готовый набор вида run_seg: model.rknn — симлинк на <модель>_fp16.rknn.
        model_rknn = dir_path / 'model.rknn'
        if model_rknn.exists():
            quant = _quant_of(Path(os.path.realpath(model_rknn)), model_name)
            quants.append(quant)
    quants.sort(
        key=lambda q: KNOWN_QUANTS.index(q)
        if q in KNOWN_QUANTS
        else len(KNOWN_QUANTS),
    )
    return quants


def _scan_cache() -> list[dict[str, Any]]:
    """Модели из /app/cache: есть postprocess.py и хотя бы один .rknn."""
    root = _cache_root()
    if not root.is_dir():
        return []
    models: list[dict[str, Any]] = []
    for path in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_dir() or path.name.startswith('.'):
            continue
        model_name = _read_text(path / 'model_name.txt') or path.name
        if _NAME_RE.match(model_name) is None:
            continue
        postprocess = (
            (path / f'{model_name}_postprocess.py').is_file()
            or (path / 'postprocess.py').is_file()
        )
        if not postprocess:
            continue
        quants = _quants(path, model_name, path.name)
        if not quants:
            continue
        bundle = (path / 'model_name.txt').is_file()
        task = _task_of(model_name)
        models.append({
            'id': f'cache:{path.name}',
            'kind': 'bundle' if bundle else 'cache',
            'name': model_name,
            'dir': str(path),
            'task': task,
            'task_label': TASK_LABELS[task],
            'quants': quants,
            'label': (
                f'{model_name} · набор {path.name}' if bundle else model_name
            ),
        })
    return models


def _default_model() -> dict[str, Any]:
    """Модель «по умолчанию» из /app/model (то, что было до выбора)."""
    path = _default_dir()
    model_name = _read_text(path / 'model_name.txt') or 'model'
    quant = _read_text(path / 'quantize.txt')
    if quant not in KNOWN_QUANTS:
        quant = ''
    task = _task_of(model_name)
    has_model = (path / 'model.rknn').is_file() or any(path.glob('*.rknn'))
    return {
        'id': 'default',
        'kind': 'default',
        'name': model_name,
        'dir': str(path),
        'task': task,
        'task_label': TASK_LABELS[task],
        'quants': [quant],
        'label': f'{model_name} · по умолчанию',
        'available': bool(has_model),
    }


def list_models(config: Config) -> dict[str, Any]:
    """Список доступных моделей + текущий выбор (JSON для /settings)."""
    models = [_default_model(), *_scan_cache()]
    current_dir = os.path.realpath(config.model_dir)
    current: dict[str, Any] | None = None
    for model in models:
        if os.path.realpath(model['dir']) != current_dir:
            continue
        quant = config.model_quant or config.quantize
        if quant and quant not in model['quants']:
            # Точность задана снаружи (env) — показываем её в списке.
            model['quants'].append(quant)
        if not quant:
            quant = model['quants'][0]
        current = {
            'id': model['id'],
            'name': config.model or model['name'],
            'dir': model['dir'],
            'quant': quant,
            'label': model['label'],
        }
        break

    if current is None:
        # Модель задана снаружи (MODEL_DIR в окружении) и в каталог не входит:
        # показываем её как «текущую», переключиться на неё повторно нельзя.
        current = {
            'id': 'current',
            'name': config.model or Path(config.model_dir).name,
            'dir': config.model_dir,
            'quant': config.model_quant or config.quantize,
            'label': f'{config.model or config.model_dir} · текущая',
        }
        models.append({
            'id': 'current',
            'kind': 'current',
            'name': current['name'],
            'dir': current['dir'],
            'task': _task_of(current['name']),
            'task_label': TASK_LABELS[_task_of(current['name'])],
            'quants': [current['quant']],
            'label': current['label'],
            'available': True,
        })

    return {
        'models': models,
        'current': current,
        'cache_dir': str(_cache_root()),
        'default_dir': str(_default_dir()),
    }


def model_env(model_id: str, quant: str = '') -> dict[str, str]:
    """Ключи `.env` для выбранной модели (пустой dict — оставить как есть)."""
    models = [_default_model(), *_scan_cache()]
    model = next((m for m in models if m['id'] == model_id), None)
    if model is None:
        msg = f'неизвестная модель: {model_id}'
        raise ValueError(msg)
    if model['kind'] == 'current':
        return {}
    if model['kind'] == 'default':
        # По умолчанию Pipeline сам читает model_name.txt/quantize.txt.
        return {'MODEL_DIR': model['dir'], 'MODEL': '', 'MODEL_QUANT': ''}

    quant = (quant or '').strip()
    if not quant:
        quant = model['quants'][0]
    if quant not in model['quants']:
        msg = f'для модели {model["name"]} нет точности {quant}'
        raise ValueError(msg)
    if _NAME_RE.match(model['name']) is None:
        msg = f'недопустимое имя модели: {model["name"]}'
        raise ValueError(msg)
    return {
        'MODEL_DIR': model['dir'],
        'MODEL': model['name'],
        'MODEL_QUANT': quant,
    }

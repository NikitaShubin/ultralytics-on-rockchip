"""Живая подстройка изображения камеры (мини-ISP).

Модуль общий для всех источников: сырые MIPI CSI кадры (IMX415) получают здесь
баланс белого, а поверх любого источника (USB/GigE/CSI/файл) — цветокоррекцию,
тон, насыщенность, резкость и подавление шума. Настройки читаются из `.env`,
меняются из веб-интерфейса и применяются к каждому кадру без перезапуска
процесса (`ImageTuner.apply`).

Порядок обработки кадра:
    дебайер -> баланс белого -> [шумоподавление] -> CCM ->
    тон (чёрный уровень, EV, гамма, контраст, яркость) ->
    насыщенность/оттенок -> нейтрализация светов -> резкость

Баланс белого для CSI делается в потоке камеры (до статистики AE), для
остальных источников — в `VideoLoop` перед `apply`.
"""

from __future__ import annotations

import math
import os
import re
import threading
from dataclasses import dataclass, fields

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Описание настроек: единый источник для чтения env, валидации и веб-меню.
# kind: select — выпадающий список, range — ползунок, text — строка.
# show_if: показывать элемент только при указанных значениях другого ключа.
# ---------------------------------------------------------------------------

GROUPS: tuple[tuple[str, str, str], ...] = (
    ('balance', 'Баланс белого', 'Убирает цветной оттенок: авто по серому миру, '
     'пресеты по температуре или ручные усиления каналов.'),
    ('exposure', 'Экспозиция', 'Цель и режим авто-экспозиции сенсора (MIPI CSI), '
     'заморозка и цифровая экспокоррекция.'),
    ('color', 'Цвет и тон', 'Матрица цвета, насыщенность, оттенок, гамма, '
     'контраст, яркость и чёрный уровень.'),
    ('detail', 'Детализация', 'Подавление шума и повышение резкости.'),
)

WB_OPTIONS: tuple[tuple[str, str], ...] = (
    ('auto', 'Авто (нейтральные тона)'),
    ('off', 'Выключен'),
    ('2800', '2800 K — лампа накаливания'),
    ('4000', '4000 K — тёплый белый'),
    ('5500', '5500 K — дневной свет'),
    ('6500', '6500 K — облачно'),
    ('7500', '7500 K — тень'),
    ('manual', 'Ручной (усиления каналов)'),
)

CCM_OPTIONS: tuple[tuple[str, str], ...] = (
    ('none', 'Выключена'),
    ('natural', 'Естественная'),
    ('vivid', 'Насыщенная'),
    ('warm', 'Тёплая'),
    ('cool', 'Холодная'),
    ('custom', 'Своя матрица 3×3'),
)

METER_OPTIONS: tuple[tuple[str, str], ...] = (
    ('average', 'По всему кадру'),
    ('center', 'Центр (взвешенно)'),
    ('spot', 'Точечный (центр 20%)'),
)

LOCK_OPTIONS: tuple[tuple[str, str], ...] = (
    ('off', 'Авто'),
    ('on', 'Зафиксировать'),
)

# Матрицы цветокоррекции (строки — выходные R,G,B; сумма строки 1.0
# сохраняет нейтрально-серый без сдвига).
CCM_PRESETS: dict[str, tuple[float, ...]] = {
    'natural': (1.05, -0.03, -0.02, -0.03, 1.06, -0.03, -0.02, -0.04, 1.06),
    'vivid': (1.20, -0.10, -0.10, -0.10, 1.20, -0.10, -0.10, -0.12, 1.22),
    'warm': (1.10, -0.05, -0.05, -0.02, 1.02, 0.00, 0.00, -0.05, 1.05),
    'cool': (1.00, -0.03, 0.03, -0.02, 1.02, 0.00, 0.02, -0.05, 1.03),
}

CONTROLS: tuple[dict, ...] = (
    {
        'key': 'wb', 'env': 'CAM_WB', 'kind': 'select', 'group': 'balance',
        'label': 'Баланс белого', 'default': 'auto', 'options': WB_OPTIONS,
        'hint': 'Авто опирается на малонасыщенные (нейтральные) пиксели кадра.',
    },
    {
        'key': 'wb_r', 'env': 'CAM_WB_R', 'kind': 'range', 'group': 'balance',
        'label': 'Красный канал', 'default': 1.0, 'min': 0.2, 'max': 4.0,
        'step': 0.01, 'unit': '×', 'show_if': {'key': 'wb', 'in': ('manual',)},
    },
    {
        'key': 'wb_g', 'env': 'CAM_WB_G', 'kind': 'range', 'group': 'balance',
        'label': 'Зелёный канал', 'default': 1.0, 'min': 0.2, 'max': 4.0,
        'step': 0.01, 'unit': '×', 'show_if': {'key': 'wb', 'in': ('manual',)},
    },
    {
        'key': 'wb_b', 'env': 'CAM_WB_B', 'kind': 'range', 'group': 'balance',
        'label': 'Синий канал', 'default': 1.0, 'min': 0.2, 'max': 4.0,
        'step': 0.01, 'unit': '×', 'show_if': {'key': 'wb', 'in': ('manual',)},
    },
    {
        'key': 'wb_tint', 'env': 'CAM_WB_TINT', 'kind': 'range',
        'group': 'balance', 'label': 'Зелёный ↔ пурпурный', 'default': 0.0,
        'min': -100, 'max': 100, 'step': 1,
        'hint': 'Влево — зеленее, вправо — меньше зелени (пурпурнее). '
                'Работает во всех режимах WB.',
    },
    {
        'key': 'wb_mix', 'env': 'CAM_WB_MIX', 'kind': 'range',
        'group': 'balance', 'label': 'Сила авто-баланса', 'default': 50.0,
        'min': 0, 'max': 100, 'step': 1, 'unit': '%',
        'hint': '0 — нейтральные поверхности, 100 — средний цвет кадра. '
                'Больше — сильнее убирает оттенок, но цветные объекты серее.',
        'show_if': {'key': 'wb', 'in': ('auto',)},
    },
    {
        'key': 'ccm', 'env': 'CAM_CCM', 'kind': 'select', 'group': 'color',
        'label': 'Матрица цвета', 'default': 'none', 'options': CCM_OPTIONS,
        'hint': 'Коррекция спектра сенсора; «насыщенная» повышает цветность.',
    },
    {
        'key': 'ccm_matrix', 'env': 'CAM_CCM_MATRIX', 'kind': 'text',
        'group': 'color', 'label': 'Своя матрица', 'default': '',
        'placeholder': '1.05,-0.03,-0.02, -0.03,1.06,-0.03, -0.02,-0.04,1.06',
        'hint': '9 чисел через запятую (строки RGB).',
        'show_if': {'key': 'ccm', 'in': ('custom',)},
    },
    {
        'key': 'exposure_ev', 'env': 'CAM_EXPOSURE_EV', 'kind': 'range',
        'group': 'exposure', 'label': 'Экспокоррекция', 'default': 0.0,
        'min': -3.0, 'max': 3.0, 'step': 0.1, 'unit': 'EV',
        'hint': 'Цифровая: сдвигает яркость после камеры (больше EV — больше шума).',
    },
    {
        'key': 'ae_target', 'env': 'CAM_CSI_AE_TARGET', 'kind': 'range',
        'group': 'exposure', 'label': 'Цель авто-экспозиции', 'default': 56.0,
        'min': 20, 'max': 220, 'step': 1,
        'hint': 'Средняя яркость кадра 0…255 для сенсора MIPI CSI.',
    },
    {
        'key': 'ae_clip', 'env': 'CAM_CSI_AE_CLIP', 'kind': 'range',
        'group': 'exposure', 'label': 'Бюджет пересвета', 'default': 0.0,
        'min': 0, 'max': 30, 'step': 0.5, 'unit': '%',
        'hint': '0 — не ограничивать; иначе AE бережёт света.',
    },
    {
        'key': 'ae_meter', 'env': 'CAM_CSI_AE_METER', 'kind': 'select',
        'group': 'exposure', 'label': 'Режим замера AE', 'default': 'average',
        'options': METER_OPTIONS,
    },
    {
        'key': 'ae_lock', 'env': 'CAM_CSI_AE_LOCK', 'kind': 'select',
        'group': 'exposure', 'label': 'Заморозка экспозиции', 'default': 'off',
        'options': LOCK_OPTIONS,
    },
    {
        'key': 'hl_neutral', 'env': 'CAM_HL_NEUTRAL', 'kind': 'range',
        'group': 'color', 'label': 'Нейтрализовать света', 'default': 0.0,
        'min': 0, 'max': 100, 'step': 1, 'unit': '%',
        'hint': 'Гасит цветной оттенок ярких участков (чаще всего зелень '
                'в светах). Средние тона не трогает.',
    },
    {
        'key': 'saturation', 'env': 'CAM_SATURATION', 'kind': 'range',
        'group': 'color', 'label': 'Насыщенность', 'default': 1.0,
        'min': 0.0, 'max': 2.0, 'step': 0.01, 'unit': '×',
    },
    {
        'key': 'hue', 'env': 'CAM_HUE', 'kind': 'range', 'group': 'color',
        'label': 'Оттенок (hue)', 'default': 0.0, 'min': -180, 'max': 180,
        'step': 1, 'unit': '°',
    },
    {
        'key': 'gamma', 'env': 'CAM_GAMMA', 'kind': 'range', 'group': 'color',
        'label': 'Гамма', 'default': 1.0, 'min': 0.4, 'max': 2.5, 'step': 0.01,
        'hint': '>1 светлее в тенях, <1 контрастнее.',
    },
    {
        'key': 'contrast', 'env': 'CAM_CONTRAST', 'kind': 'range',
        'group': 'color', 'label': 'Контраст', 'default': 1.0, 'min': 0.5,
        'max': 2.0, 'step': 0.01, 'unit': '×',
    },
    {
        'key': 'brightness', 'env': 'CAM_BRIGHTNESS', 'kind': 'range',
        'group': 'color', 'label': 'Яркость', 'default': 0.0, 'min': -100,
        'max': 100, 'step': 1,
    },
    {
        'key': 'black', 'env': 'CAM_BLACK_LEVEL', 'kind': 'range',
        'group': 'color', 'label': 'Чёрный уровень', 'default': 0.0,
        'min': 0, 'max': 64, 'step': 1,
        'hint': 'Срезает шумовой пьедестал в тенях.',
    },
    {
        'key': 'denoise', 'env': 'CAM_DENOISE', 'kind': 'range',
        'group': 'detail', 'label': 'Подавление шума', 'default': 0.0,
        'min': 0, 'max': 100, 'step': 1, 'unit': '%',
        'hint': 'Билатеральный фильтр: чище в темноте, дороже по CPU.',
    },
    {
        'key': 'sharpen', 'env': 'CAM_SHARPEN', 'kind': 'range',
        'group': 'detail', 'label': 'Резкость', 'default': 0.0, 'min': 0,
        'max': 2.0, 'step': 0.01,
    },
)

CONTROL_BY_KEY: dict[str, dict] = {c['key']: c for c in CONTROLS}
ENV_KEYS: tuple[str, ...] = tuple(c['env'] for c in CONTROLS)

_CCM_NUMBERS = 9
_CCM_LIMIT = 2.0

# Вес «нейтрализации светов» по яркости: 0 до 150, линейно до 1 на 225.
_HL_RAMP = np.clip(
    np.rint(np.clip((np.arange(256, dtype=np.float32) - 150.0) / 75.0, 0.0, 1.0) * 255.0),
    0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Разбор и форматирование значений
# ---------------------------------------------------------------------------

def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def kelvin_gains(kelvin: float) -> tuple[float, float, float]:
    """Усиления R,G,B для нейтрализации света с температурой `kelvin` K.

    Цвет абсолютно чёрного тела (приближение Таннера Хелланда) — это цвет
    источника; чтобы белое стало белым, каналы делятся на него (G = 1).
    """
    t = _clamp(float(kelvin), 1000.0, 40000.0) / 100.0
    if t <= 66:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60.0) ** -0.1332047592
        g = 288.1221695283 * (t - 60.0) ** -0.0755148492
        b = 255.0
    r = _clamp(r, 1.0, 255.0)
    g = _clamp(g, 1.0, 255.0)
    b = _clamp(b, 1.0, 255.0)
    return (g / r, 1.0, g / b)


def parse_ccm_matrix(raw: str) -> tuple[float, ...] | None:
    """Разобрать 9 чисел матрицы 3×3; None — если строка некорректна."""
    parts = [p for p in re.split(r'[\s,;]+', (raw or '').strip()) if p]
    if len(parts) != _CCM_NUMBERS:
        return None
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        return None
    if not all(math.isfinite(v) and abs(v) <= _CCM_LIMIT for v in values):
        return None
    return values


def _format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f'{value:.4f}'.rstrip('0').rstrip('.')


def parse_value(control: dict, raw: object) -> object | None:
    """Привести значение из JSON/env к типу настройки (None — недопустимо)."""
    kind = control['kind']
    if kind == 'select':
        value = str(raw if raw is not None else '').strip().lower()
        allowed = {str(option[0]) for option in control['options']}
        return value if value in allowed else None
    if kind == 'range':
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        return _clamp(value, float(control['min']), float(control['max']))
    if kind == 'text':
        value = str(raw if raw is not None else '').strip()
        if not value:
            return ''
        return value if parse_ccm_matrix(value) is not None else None
    return None


# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ImageSettings:
    """Снимок настроек изображения (неизменяемый — удобно кешировать)."""

    wb: str = 'auto'
    wb_r: float = 1.0
    wb_g: float = 1.0
    wb_b: float = 1.0
    wb_tint: float = 0.0
    wb_mix: float = 50.0
    ccm: str = 'none'
    ccm_matrix: str = ''
    exposure_ev: float = 0.0
    ae_target: float = 56.0
    ae_clip: float = 0.0
    ae_meter: str = 'average'
    ae_lock: str = 'off'
    hl_neutral: float = 0.0
    saturation: float = 1.0
    hue: float = 0.0
    gamma: float = 1.0
    contrast: float = 1.0
    brightness: float = 0.0
    black: float = 0.0
    denoise: float = 0.0
    sharpen: float = 0.0

    @classmethod
    def from_values(cls, raw: dict[str, object]) -> ImageSettings:
        """Собрать настройки, нормализовав каждое значение описанием."""
        values: dict[str, object] = {}
        for control in CONTROLS:
            value = parse_value(control, raw.get(control['key'], control['default']))
            values[control['key']] = control['default'] if value is None else value
        return cls(**values)

    @classmethod
    def from_env(cls) -> ImageSettings:
        raw = {c['key']: os.environ.get(c['env'], c['default']) for c in CONTROLS}
        return cls.from_values(raw)

    def values(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def to_env(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for control in CONTROLS:
            value = getattr(self, control['key'])
            if control['kind'] == 'range':
                text = _format_number(float(value))
            else:
                text = str(value)
            result[control['env']] = text
        return result

    def ccm_values(self) -> tuple[float, ...] | None:
        """Фактическая матрица CCM (None — коррекция выключена)."""
        if self.ccm == 'none':
            return None
        if self.ccm == 'custom':
            return parse_ccm_matrix(self.ccm_matrix)
        return CCM_PRESETS.get(self.ccm)

    def is_neutral(self) -> bool:
        """Всё выключено/по умолчанию — кадр можно не трогать."""
        return (
            self.ccm_values() is None
            and self.exposure_ev == 0.0
            and self.hl_neutral == 0.0
            and self.saturation == 1.0
            and self.hue == 0.0
            and self.gamma == 1.0
            and self.contrast == 1.0
            and self.brightness == 0.0
            and self.black == 0.0
            and self.denoise == 0.0
            and self.sharpen == 0.0
        )


def controls_document() -> dict:
    """Описание меню для веб-интерфейса (группы + элементы)."""
    return {
        'groups': [{'id': gid, 'label': label, 'hint': hint}
                   for gid, label, hint in GROUPS],
        'items': [
            {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}
            for c in CONTROLS
        ],
    }


def apply_updates(
    settings: ImageSettings,
    payload: dict[str, object],
) -> tuple[ImageSettings | None, dict[str, str], str | None]:
    """Применить изменения из веб-интерфейса.

    Возвращает (новые настройки, env-обновления, текст ошибки). Ошибка — без
    частичного применения: меню показывает её и оставляет прежние значения.
    """
    values = settings.values()
    updates: dict[str, str] = {}
    for key, raw in payload.items():
        control = CONTROL_BY_KEY.get(str(key))
        if control is None:
            return None, {}, f'неизвестный параметр: {key}'
        value = parse_value(control, raw)
        if value is None:
            return None, {}, f'недопустимое значение {control["label"]}: {raw}'
        values[control['key']] = value
        updates[control['env']] = (
            _format_number(float(value)) if control['kind'] == 'range' else str(value)
        )
    return ImageSettings(**values), updates, None


# ---------------------------------------------------------------------------
# Обработка кадра
# ---------------------------------------------------------------------------

class ImageTuner:
    """Потокобезопасные настройки + обработка кадра.

    Один экземпляр живёт в `VideoLoop` и передаётся камере: поток CSI берёт
    отсюда усиления баланса белого и параметры AE, а цикл сервиса — цвет/тон.
    """

    def __init__(self, settings: ImageSettings | None = None) -> None:
        # Начальные настройки — из `.env` (его читает Config до создания
        # VideoLoop); явный аргумент нужен тестам.
        self._settings = settings if settings is not None else ImageSettings.from_env()
        self._lock = threading.Lock()
        self._auto_gains = (1.0, 1.0, 1.0)  # (R,G,B), G=1
        self._auto_frame = 0
        self._tone_key: tuple | None = None
        self._tone_cache: np.ndarray | None = None
        self._ccm_key: tuple | None = None
        self._ccm_mat: np.ndarray | None = None
        self._static_wb: tuple[float, float, float] | None = None
        self._static_key: tuple | None = None

    # --- настройки ---

    @property
    def settings(self) -> ImageSettings:
        return self._settings

    def update(self, payload: dict[str, object]) -> tuple[ImageSettings, dict[str, str]]:
        """Применить изменения вживую; ValueError — при неверном значении."""
        new, env, error = apply_updates(self._settings, payload)
        if new is None:
            raise ValueError(error or 'неверные настройки')
        self.set_settings(new)
        return new, env

    def set_settings(self, settings: ImageSettings) -> None:
        """Заменить настройки целиком (без разбора и без записи в `.env`)."""
        with self._lock:
            self._settings = settings
            self._static_wb = None

    def reset(self) -> tuple[ImageSettings, dict[str, str]]:
        return self.update(ImageSettings().values())

    def ae_state(self) -> tuple[float, float, str, bool]:
        """(цель, бюджет пересвета %, режим замера, заморозка)."""
        s = self._settings
        return s.ae_target, s.ae_clip, s.ae_meter, s.ae_lock == 'on'

    def wb_info(self) -> tuple[float, float, float]:
        """Текущие усиления баланса белого (R,G,B) для индикатора в меню."""
        s = self._settings
        if s.wb == 'auto':
            gains = self._auto_gains
        elif s.wb in ('off',):
            gains = (1.0, 1.0, 1.0)
        else:
            gains = self._static_gains()
        return self._tinted(gains)

    # --- баланс белого ---

    def _static_gains(self) -> tuple[float, float, float]:
        s = self._settings
        key = (s.wb, s.wb_r, s.wb_g, s.wb_b)
        if self._static_key != key or self._static_wb is None:
            if s.wb == 'manual':
                gains = (s.wb_r, s.wb_g, s.wb_b)
            elif s.wb.isdigit():
                gains = kelvin_gains(float(s.wb))
            else:
                gains = (1.0, 1.0, 1.0)
            self._static_wb = tuple(
                _clamp(v, 0.15, 6.0) for v in gains
            )  # type: ignore[assignment]
            self._static_key = key
        return self._static_wb

    def _tinted(self, gains: tuple[float, float, float]) -> tuple[float, float, float]:
        tint = self._settings.wb_tint / 100.0
        if not tint:
            return gains
        r, g, b = gains
        return (r * (1.0 + 0.25 * tint), g * (1.0 - 0.5 * tint), b * (1.0 + 0.25 * tint))

    def _estimate_auto(self, bgr: np.ndarray) -> tuple[float, float, float]:
        """Серый мир по НЕЙТРАЛЬНЫМ пикселям (shades of gray).

        Средние по всему кадру дают сильный сдвиг, если в кадре много цветного
        (зелёная стена, дерево, трава): тогда нейтральные поверхности уходят
        в синеву. Поэтому опорой служат малонасыщенные пиксели средних тонов.
        Ползунок «Сила авто-баланса» (`wb_mix`) смешивает эту оценку с серым
        миром: 0 — только нейтральные поверхности, 100 — средний цвет кадра.
        """
        small = bgr[::3, ::3]
        b = small[..., 0].astype(np.float32)
        g = small[..., 1].astype(np.float32)
        r = small[..., 2].astype(np.float32)
        luma = 0.114 * b + 0.587 * g + 0.299 * r
        valid = (luma > 24.0) & (luma < 245.0)
        count = int(valid.sum())
        if count < 64:
            return self._auto_gains
        high = np.maximum(np.maximum(b, g), r)
        low = np.minimum(np.minimum(b, g), r)
        sat = (high - low) / np.maximum(high, 1.0) * 255.0
        gray = valid & (sat < 40.0)
        # Мало «серых» — сцена почти вся цветная: доверяем серому миру.
        mask = gray if int(gray.sum()) >= max(200, int(0.02 * count)) else valid
        mb = float(b[mask].mean())
        mg = float(g[mask].mean())
        mr = float(r[mask].mean())
        wb = float(b[valid].mean())
        wg = float(g[valid].mean())
        wr = float(r[valid].mean())
        if min(mb, mr, mg, wb, wr, wg) < 2.0:
            return self._auto_gains
        mix = _clamp(self._settings.wb_mix, 0.0, 100.0) / 100.0
        target_r = mg / mr
        target_b = mg / mb
        gains = (
            _clamp(target_r * (1.0 - mix) + (wg / wr) * mix, 0.4, 2.5),
            1.0,
            _clamp(target_b * (1.0 - mix) + (wg / wb) * mix, 0.4, 2.5),
        )
        # Плавно (EMA): баланс не «дышит» и не дёргается на шумных кадрах.
        prev = self._auto_gains
        return tuple(0.8 * p + 0.2 * gain for p, gain in zip(prev, gains))  # type: ignore[return-value]

    def white_balance(self, bgr: np.ndarray) -> np.ndarray:
        """Баланс белого: авто/выкл/пресет по K/ручные усиления."""
        s = self._settings
        if s.wb == 'off':
            return bgr
        if s.wb == 'auto':
            self._auto_frame += 1
            if self._auto_frame % 2 == 1:
                new = self._estimate_auto(bgr)
                if new != self._auto_gains:
                    with self._lock:
                        self._auto_gains = new
            gains = self._auto_gains
        else:
            gains = self._static_gains()
        r, g, b = self._tinted(tuple(gains))  # type: ignore[arg-type]
        if abs(r - 1.0) < 0.004 and abs(g - 1.0) < 0.004 and abs(b - 1.0) < 0.004:
            return bgr
        lut = np.empty((256, 1, 3), np.uint8)
        ramp = np.arange(256, dtype=np.float32)
        for idx, gain in enumerate((b, g, r)):  # каналы OpenCV: B,G,R
            lut[:, 0, idx] = np.clip(np.rint(ramp * gain), 0, 255).astype(np.uint8)
        return cv2.LUT(bgr, lut)

    # --- цвет и тон ---

    def _tone_table(self, s: ImageSettings) -> np.ndarray:
        key = (s.black, s.exposure_ev, s.gamma, s.contrast, s.brightness)
        if self._tone_key == key and self._tone_cache is not None:
            return self._tone_cache
        x = np.arange(256, dtype=np.float32) / 255.0
        if s.black > 0:
            level = min(s.black, 64.0) / 255.0
            x = np.clip((x - level) / (1.0 - level), 0.0, 1.0)
        if s.exposure_ev:
            x = x * (2.0 ** s.exposure_ev)
        if s.gamma != 1.0:
            x = np.power(np.clip(x, 0.0, 1.0), 1.0 / max(s.gamma, 0.05))
        x = (x - 0.5) * s.contrast + 0.5 + s.brightness / 255.0
        ramp = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)
        lut = np.repeat(ramp.reshape(256, 1, 1), 3, axis=2)
        self._tone_key = key
        self._tone_cache = lut
        return lut

    def _ccm_matrix(self, s: ImageSettings) -> np.ndarray | None:
        matrix = s.ccm_values()
        if matrix is None:
            return None
        key = tuple(round(v, 6) for v in matrix)
        if self._ccm_key != key or self._ccm_mat is None:
            self._ccm_mat = np.array(matrix, dtype=np.float32).reshape(3, 3)
            self._ccm_key = key
        return self._ccm_mat

    def _neutralize_highlights(self, bgr: np.ndarray, amount: float) -> np.ndarray:
        """Погасить цветной оттенок ярких участков (обычно зелень в светах).

        Работает как десатурация с весом по яркости: средние тона не трогаются
        совсем, а света плавно приближаются к серому. Для сенсора с широкой
        диафрагмой это убирает «зелёные» блики на белых поверхностях.
        """
        strength = min(max(amount, 0.0), 100.0) / 100.0
        luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        alpha = cv2.LUT(luma, _HL_RAMP)
        if strength < 1.0:
            alpha = cv2.convertScaleAbs(alpha, alpha=strength)
        gray = cv2.cvtColor(luma, cv2.COLOR_GRAY2BGR)
        w2 = alpha.astype(np.float32) / 255.0
        return cv2.blendLinear(bgr, gray, 1.0 - w2, w2)

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        """Цветокоррекция и тон кадра (без баланса белого — он отдельно)."""
        s = self._settings
        if s.is_neutral():
            return bgr
        if s.denoise > 0:
            weight = min(s.denoise, 100.0) / 100.0
            smooth = cv2.bilateralFilter(bgr, 5, 12.0 + 0.6 * s.denoise, 5)
            bgr = cv2.addWeighted(bgr, 1.0 - weight, smooth, weight, 0)
        matrix = self._ccm_matrix(s)
        if matrix is not None:
            bgr = cv2.transform(bgr, matrix)
        if (s.exposure_ev or s.gamma != 1.0 or s.contrast != 1.0
                or s.brightness or s.black):
            bgr = cv2.LUT(bgr, self._tone_table(s))
        if s.saturation != 1.0 or s.hue:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            if s.hue:
                hue = hsv[..., 0].astype(np.int16) + int(round(s.hue / 2.0))
                hsv[..., 0] = np.mod(hue, 180).astype(np.uint8)
            if s.saturation != 1.0:
                sat = hsv[..., 1].astype(np.float32) * s.saturation
                hsv[..., 1] = np.clip(sat, 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        # Нейтрализация светов — после насыщенности/оттенка: иначе подъём
        # насыщенности вернул бы цветной оттенок в яркие участки.
        if s.hl_neutral > 0:
            bgr = self._neutralize_highlights(bgr, s.hl_neutral)
        if s.sharpen > 0:
            blur = cv2.GaussianBlur(bgr, (0, 0), 1.2)
            bgr = cv2.addWeighted(bgr, 1.0 + s.sharpen, blur, -s.sharpen, 0)
        return bgr

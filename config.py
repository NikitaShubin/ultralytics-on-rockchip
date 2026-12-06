"""Конфигурация: CLI аргументы + переменные окружения."""

from __future__ import annotations

import argparse
import os
import re
import sys
from enum import IntEnum
from pathlib import Path

from env_file import apply_local_env

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from enum import Enum

    class StrEnum(str, Enum):
        pass


class Backend(StrEnum):
    NPU = 'npu'
    CPU = 'cpu'


class WebMode(IntEnum):
    OFF = 0
    WS_ONLY = 1
    WS_AND_UI = 2


class CameraMode(StrEnum):
    AUTO = 'auto'
    USB = 'usb'
    CSI = 'csi'
    FILE = 'file'
    IP = 'ip'


# Допустимые повороты кадра (CAM_ROTATE): кратные 90°.
CAM_ROTATE_VALUES: tuple[int, ...] = (0, 90, 180, 270)

# Допустимые отражения кадра (CAM_FLIP): h — по горизонтали, v — по
# вертикали, hv — оба; пусто — без отражения.
CAM_FLIP_VALUES: tuple[str, ...] = ('', 'h', 'v', 'hv')


def _normalize_rotate(raw: str) -> int:
    """Привести CAM_ROTATE к 0/90/180/270 (мусор и прочее → 0)."""
    try:
        value = int(raw) % 360
    except (TypeError, ValueError):
        return 0
    return value if value in CAM_ROTATE_VALUES else 0


def _normalize_flip(raw: str) -> str:
    """Привести CAM_FLIP к ''/h/v/hv (none/off/both — синонимы)."""
    value = (raw or '').strip().lower()
    if value in ('none', 'off', '0'):
        return ''
    if value in ('both', 'vh'):
        return 'hv'
    return value if value in CAM_FLIP_VALUES else ''


class MaskFormat(StrEnum):
    NONE = 'none'
    CONTOUR = 'contour'
    BASE64 = 'base64'


class Config:
    """Все параметры конфигурации приложения."""

    def __init__(self) -> None:
        # Выбор из веб-интерфейса (камера, ориентация, модель) хранится в
        # .env и важнее окружения контейнера: `docker restart`/перезапуск
        # процесса не меняет env, а .env перечитывается при каждом старте.
        apply_local_env()
        self.model: str = os.environ.get('MODEL', '')
        self.backend: Backend = Backend(os.environ.get('BACKEND', 'npu'))
        self.web_mode: WebMode = WebMode(int(os.environ.get('WEB_MODE', '0')))
        self.cam_mode: CameraMode = CameraMode(os.environ.get('CAM_MODE', 'auto'))
        self.test_mode: bool = os.environ.get('TEST_MODE', '0') == '1'
        self.cam_width: int = int(os.environ.get('CAM_W', '0'))
        self.cam_height: int = int(os.environ.get('CAM_H', '0'))
        # Разрешение захвата по умолчанию:
        #   'model'  — рабочее разрешение модели (input_size: 640 у detect, 1024 у sem/obb)
        #   'source' — максимальное разрешение, которое отдаёт камера
        # Явные CAM_W/CAM_H имеют приоритет над обоими режимами.
        self.cam_resolution: str = os.environ.get('CAM_RESOLUTION', 'model')
        self.cam_source: str = os.environ.get('CAM_SOURCE', '')
        self.cam_fps: int = int(os.environ.get('CAM_FPS', '30'))
        # MIPI CSI (IMX415 через rkcif): CAM_CSI_GAIN — фиксированное усиление
        # сенсора (0..240, шаг 0.3 дБ), -1 = авто-экспозиция; CAM_CSI_VTS —
        # длина кадра в строках (2250..9000): больше = длиннее выдержка и ниже fps.
        self.cam_csi_gain: int = int(os.environ.get('CAM_CSI_GAIN', '-1'))
        # CAM_CSI_VTS: длина кадра в строках (0 — значение режима: 2250 для 4K,
        # 1963 для 720p); больше = длиннее выдержка и ниже fps.
        self.cam_csi_vts: int = int(os.environ.get('CAM_CSI_VTS', '0'))
        # CAM_CSI_SIZE: режим сенсора — '4k' (3840x2160, 15 fps) или
        # '720p' (1284x720, до 90 fps; впятеро дешевле в распаковке).
        self.cam_csi_size: str = os.environ.get('CAM_CSI_SIZE', '4k')
        # CAM_CSI_AE_TARGET: цель авто-экспозиции — средняя яркость 8-битного
        # кадра (0..255). 56 ≈ 18% серого для обычной сцены; для сцены из
        # белых стен нужно больше (иначе белое уходит в серое).
        self.cam_csi_ae_target: float = float(os.environ.get('CAM_CSI_AE_TARGET', '56'))
        # CAM_CSI_AE_CLIP: допустимая доля пересвеченных пикселей в % (0 = не
        # ограничивать). При превышении AE укорачивает экспозицию.
        self.cam_csi_ae_clip: float = float(os.environ.get('CAM_CSI_AE_CLIP', '0'))
        # CAM_CSI_DEV: узел rkcif при двух камерах (например /dev/video11 для
        # CAM1); пусто = первый найденный stream_cif.
        self.cam_csi_dev: str = os.environ.get('CAM_CSI_DEV', '')
        # CAM_USB_DEV: конкретная USB/V4L2 камера (узел /dev/videoN или
        # стабильный путь /dev/v4l/by-id/...); пусто = первый найденный.
        self.cam_usb_dev: str = os.environ.get('CAM_USB_DEV', '')
        # CAM_GIGE_DEV: GigE Vision камера (Ethernet) — серийный номер, IP
        # или имя устройства из pypylon; пусто = первая найденная.
        self.cam_gige_dev: str = os.environ.get('CAM_GIGE_DEV', '')
        # CAM_ROTATE: поворот кадра перед инференсом, кратный 90° (0/90/180/270).
        # Нужен, когда камера закреплена вертикально или вверх ногами: НС
        # обучалась на нормальной ориентации и на перевёрнутом кадре косячит.
        self.cam_rotate: int = _normalize_rotate(os.environ.get('CAM_ROTATE', '0'))
        # CAM_FLIP: отражение кадра перед инференсом — h (по горизонтали),
        # v (по вертикали), hv (оба); пусто — без отражения. Применяется до
        # поворота: так «зеркало» остаётся зеркалом при любой ориентации.
        self.cam_flip: str = _normalize_flip(os.environ.get('CAM_FLIP', ''))
        # Трекинг (по умолчанию выключен — деплой работает без него):
        # TRACKER=on|off; TRACKER_CMC — компенсация движения камеры sof|off;
        # TRACKER_REID — нейро-ReID (osnet, RKNN/ONNX), Фаза 2: off now.
        self.tracker: str = os.environ.get('TRACKER', 'off')
        self.tracker_cmc: str = os.environ.get('TRACKER_CMC', 'sof')
        self.tracker_reid: str = os.environ.get('TRACKER_REID', 'off')
        # TRACKER_CONF — нижний порог детекции при трекере (ByteTrack-стиль:
        # слабые детекции не спавнят треки, но живят существующие; ложняки
        # отсеиваются трекером). Дефолт 0.1 — как дефолт-трекер ultralytics
        # (второй проход 0.1–0.5). Работает при < DETECT_DEFAULT_CONF (0.25);
        # unmatched-детекции ниже TRACK_HIGH (0.5) скрыты из API (их видит
        # только трекер).
        self.tracker_conf: float = float(os.environ.get('TRACKER_CONF', '0.1'))
        # TRACKER_MAX_AGE — сколько кадров трек «уходит в прогноз» (Kalman
        # продолжает экстраполировать) без ассоциации. 30 кадров ~ 1.2–3 с.
        self.tracker_max_age: int = int(os.environ.get('TRACKER_MAX_AGE', '30'))
        # TRACKER_COAST — отдавать lost-треки в API (пунктирный bbox по
        # предсказанию Kalman) — визуализация объекта, временно скрытого
        # окклюзией. При TRACKER_COAST=off lost-треки живут, но не видны.
        self.tracker_coast: bool = os.environ.get('TRACKER_COAST', 'off') == 'on'
        # TRACKER_TRAILS — хвосты траекторий (deque центров bbox, до 24
        # кадров) в объектах API → рисуются на фронте. По умолчанию on:
        # визуализация траекторий видна в вебморде сразу; отключается
        # env-ом TRACKER_TRAILS=off.
        self.tracker_trails: bool = (os.environ.get('TRACKER_TRAILS', 'on')
                                     == 'on')
        self.model_dir: str = os.environ.get('MODEL_DIR', '/app/model')
        # MODEL_QUANT: точность модели, выбранной в веб-интерфейсе —
        # fp16/int8/int8-calib (суффикс файла <имя>_<точность>.rknn).
        # Пусто — как раньше: model.rknn или quantize.txt из MODEL_DIR.
        raw_quant = os.environ.get('MODEL_QUANT', '').strip()
        self.model_quant: str = (
            raw_quant if re.fullmatch(r'[A-Za-z0-9_-]+', raw_quant) else ''
        )
        self.rknn_suffix: str = f'_{self.model_quant}' if self.model_quant else ''
        self.host: str = os.environ.get('HOST', '0.0.0.0')
        self.port: int = int(os.environ.get('PORT', '5000'))
        self.jpeg_quality: int = int(os.environ.get('JPEG_QUALITY', '85'))
        self.log_level: str = os.environ.get('LOG_LEVEL', 'INFO')
        self.mask_format: MaskFormat = MaskFormat(os.environ.get('MASK_FORMAT', 'contour'))
        if not self.model:
            name_file = Path(self.model_dir) / 'model_name.txt'
            if name_file.is_file():
                self.model = name_file.read_text().strip()
            if not self.model:
                self.model = 'yolo11n'
        self.quantize: str = ''
        q_file = Path(self.model_dir) / 'quantize.txt'
        if q_file.is_file():
            self.quantize = q_file.read_text().strip()

    @classmethod
    def from_cli(cls) -> Config:
        """Создание конфигурации из CLI аргументов."""
        cfg = cls()
        parser = argparse.ArgumentParser(description='Перцепт — сервер обнаружения объектов')
        parser.add_argument('--model', default=cfg.model)
        parser.add_argument(
            '--backend',
            choices=['npu', 'cpu'],
            default=cfg.backend.value,
        )
        parser.add_argument(
            '--web-mode',
            type=int,
            choices=[0, 1, 2],
            default=cfg.web_mode.value,
        )
        parser.add_argument(
            '--cam-mode',
            choices=['auto', 'usb', 'csi', 'file', 'ip'],
            default=cfg.cam_mode.value,
        )
        parser.add_argument('--cam-width', type=int, default=cfg.cam_width)
        parser.add_argument('--cam-height', type=int, default=cfg.cam_height)
        parser.add_argument(
            '--cam-resolution',
            choices=['model', 'source'],
            default=cfg.cam_resolution,
            help='разрешение захвата: model — рабочее разрешение модели, '
                 'source — максимальное разрешение камеры',
        )
        parser.add_argument('--cam-source', default=cfg.cam_source)
        parser.add_argument('--cam-fps', type=int, default=cfg.cam_fps)
        parser.add_argument(
            '--cam-csi-dev',
            default=cfg.cam_csi_dev,
            help='узел rkcif для MIPI CSI (пусто = первый stream_cif)',
        )
        parser.add_argument(
            '--cam-usb-dev',
            default=cfg.cam_usb_dev,
            help='USB/V4L2 камера: /dev/videoN или /dev/v4l/by-id/...',
        )
        parser.add_argument(
            '--cam-gige-dev',
            default=cfg.cam_gige_dev,
            help='GigE (Ethernet) камера: серийный номер, IP или имя',
        )
        parser.add_argument(
            '--cam-rotate',
            type=int,
            choices=CAM_ROTATE_VALUES,
            default=cfg.cam_rotate,
            help='поворот кадра перед инференсом: 0/90/180/270',
        )
        parser.add_argument(
            '--cam-flip',
            choices=['none', 'h', 'v', 'hv'],
            default=cfg.cam_flip or 'none',
            help='отражение кадра перед инференсом: none/h/v/hv',
        )
        parser.add_argument(
            '--tracker',
            choices=['off', 'on'],
            default=cfg.tracker,
            help='трекинг объектов (по умолчанию off — поведения не меняем)',
        )
        parser.add_argument(
            '--tracker-cmc',
            choices=['sof', 'off'],
            default=cfg.tracker_cmc,
            help='компенсация движения камеры при трекинге (LK-поток)',
        )
        parser.add_argument('--model-dir', default=cfg.model_dir)
        parser.add_argument('--host', default=cfg.host)
        parser.add_argument('--port', type=int, default=cfg.port)
        parser.add_argument('--jpeg-quality', type=int, default=cfg.jpeg_quality)
        parser.add_argument('--log-level', default=cfg.log_level)
        parser.add_argument(
            '--mask-format',
            choices=['none', 'contour', 'base64'],
            default=cfg.mask_format.value,
        )
        parser.add_argument('--test-mode', action='store_true', default=cfg.test_mode)
        args = parser.parse_args()
        cfg.model = args.model
        cfg.backend = Backend(args.backend)
        cfg.web_mode = WebMode(args.web_mode)
        cfg.cam_mode = CameraMode(args.cam_mode)
        cfg.cam_width = args.cam_width
        cfg.cam_height = args.cam_height
        cfg.cam_resolution = args.cam_resolution
        cfg.cam_source = args.cam_source
        cfg.cam_fps = args.cam_fps
        cfg.cam_csi_dev = args.cam_csi_dev
        cfg.cam_usb_dev = args.cam_usb_dev
        cfg.cam_gige_dev = args.cam_gige_dev
        cfg.cam_rotate = args.cam_rotate
        cfg.cam_flip = _normalize_flip(args.cam_flip)
        cfg.tracker = args.tracker
        cfg.tracker_cmc = args.tracker_cmc
        cfg.model_dir = args.model_dir
        cfg.host = args.host
        cfg.port = args.port
        cfg.jpeg_quality = args.jpeg_quality
        cfg.log_level = args.log_level
        cfg.mask_format = MaskFormat(args.mask_format)
        cfg.test_mode = args.test_mode
        return cfg

"""Абстракция источника изображения: USB, MIPI CSI, файл и авто-определение."""

from __future__ import annotations

import ctypes
import fcntl
import logging
import math
import mmap
import os
import select
import struct
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

_NO_CAM_CACHE: dict[int, bytes] = {}

# Типичные разрешения USB-камер (от больших к меньшим) — перебираются при
# выборе формата захвата. Реальный набор определяется возможностями камеры.
CAMERA_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (3840, 2160), (1920, 1080), (1600, 1200), (1280, 720), (1024, 768),
    (960, 720), (800, 600), (720, 480), (640, 480), (320, 240), (176, 144),
    (160, 120),
)

# Форматы пикселей в порядке проверки. MJPG — предпочтительный: меньше
# USB-трафика, работает у камер в «урезанном» режиме после сбоя USB.
_CANDIDATE_FOURCC: tuple[tuple[str, int], ...] = (
    ('MJPG', cv2.VideoWriter_fourcc(*'MJPG')),
    ('YUYV', cv2.VideoWriter_fourcc(*'YUYV')),
)


def _device_inode(dev: str) -> int | None:
    """inode узла устройства; меняется при USB-переподключении камеры."""
    try:
        return os.stat(dev).st_ino
    except OSError:
        return None


def _make_no_cam_placeholder(w: int = 640, h: int = 480) -> bytes:
    """Создать заглушку при отсутствии камеры."""
    key = (w << 16) | h
    if key not in _NO_CAM_CACHE:
        img = np.full((h, w, 3), (114, 114, 114), dtype=np.uint8)
        cv2.putText(
            img,
            'Камера не подключена',
            (130, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (50, 50, 50),
            2,
        )
        _ret, buf = cv2.imencode('.jpg', img)
        _NO_CAM_CACHE[key] = buf.tobytes() if _ret else b''
    return _NO_CAM_CACHE[key]


class CameraSource(ABC):
    """Абстрактный базовый класс источника изображения."""

    @abstractmethod
    def open(self) -> bool: ...

    @abstractmethod
    def read(self) -> np.ndarray | None: ...

    @abstractmethod
    def close(self) -> None: ...

    @property
    @abstractmethod
    def name(self) -> str: ...


class USBCamera(CameraSource):
    """USB камера через OpenCV VideoCapture с фоновым захватом.

    Кадры читаются в фоновом потоке. Основной поток получает последний
    готовый кадр мгновенно. USB glitch от NPU inference (DMA ~50ms)
    обрабатывается в фоне и не блокирует pipeline.

    Разрешение захвата:
      - явное (width/height) — используется как есть;
      - 'model'  — рабочее разрешение модели (target_size = input_size);
      - 'source' — максимальное разрешение, которое отдаёт камера.
    Фактический формат проверяется после открытия: камера может вернуть
    другой размер (например, при сбое USB — 176x144 вместо запрошенного).
    """

    def __init__(
        self,
        width: int = 0,
        height: int = 0,
        resolution_mode: str = 'model',
        target_size: int = 0,
        dev: str = '',
    ) -> None:
        self.width = width
        self.height = height
        self.resolution_mode = resolution_mode
        self.target_size = target_size
        # Явно выбранная камера (CAM_USB_DEV): /dev/videoN или стабильный
        # путь /dev/v4l/by-id/...; пусто = первая найденная.
        self.dev = dev
        self._format: tuple[int, int] | None = None
        self._fourcc: str = ''
        self._desired: tuple[int, int] | None = None
        self._fmt_attempts = 0
        self._cap: cv2.VideoCapture | None = None
        self._device: str = ''
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._frame: np.ndarray | None = None
        self._frame_id: int = 0
        self._first_frame = threading.Event()
        self._dev_inode: int | None = None
        self._last_reopen: float = 0.0
        self._read_errors = 0
        self._watchdog: threading.Thread | None = None

    def open(self) -> bool:
        """Поиск и открытие доступной USB камеры."""
        if self.dev:
            real = os.path.realpath(self.dev)
            name = _v4l2_name(self.dev)
            if not Path(real).exists():
                log.warning('USB: узел %s не найден', self.dev)
                return False
            # Узлы rkcif/rkisp — это MIPI CSI (сырой Bayer), не USB-камера:
            # их обрабатывает CsiRawCamera, иначе в кадр попадёт «сырьё».
            if name.startswith(('stream_cif', 'rkcif', 'rkisp')):
                log.warning('USB: %s — узел MIPI CSI, выберите его как CSI', self.dev)
                return False
            if _video_index(self.dev) != 0:
                log.warning('USB: %s — metadata-узел UVC, кадров не отдаёт', self.dev)
                return False
            if self._try_device(self.dev):
                self._device = self.dev
                self._start_thread()
                log.info('подключено к %s (фоновый захват) формат=%sx%s',
                         self.dev, self._format[0] if self._format else '?',
                         self._format[1] if self._format else '?')
                return True
            return False
        for dev in sorted(Path('/dev').glob('video[0-9]*')):
            dev_str = str(dev)
            name = _v4l2_name(dev_str)
            # Узлы rkcif/rkisp — это MIPI CSI (сырой Bayer), не USB-камера:
            # их обрабатывает CsiRawCamera, иначе в кадр попадёт «сырьё».
            if name.startswith(('stream_cif', 'rkcif', 'rkisp')):
                continue
            if _video_index(dev_str) != 0:
                continue
            if self._try_device(dev_str):
                self._device = dev_str
                self._start_thread()
                log.info('подключено к %s (фоновый захват) формат=%sx%s',
                         dev_str, self._format[0] if self._format else '?',
                         self._format[1] if self._format else '?')
                return True
        return False

    def _candidates(self) -> list[tuple[int, int]]:
        """Список разрешений-кандидатов в порядке убывания приоритета."""
        if self.width > 0 and self.height > 0:
            return [(self.width, self.height)]
        if self.resolution_mode == 'source':
            return list(CAMERA_RESOLUTIONS)
        target = self.target_size or 640
        exact = [r for r in CAMERA_RESOLUTIONS if max(r) == target]
        # Если рабочего разрешения нет — берём ближайшее БОЛЬШЕЕ (кадр потом
        # приведётся к input_size моделью, качество не теряется).
        bigger = [r for r in CAMERA_RESOLUTIONS if max(r) > target]
        smaller = [r for r in CAMERA_RESOLUTIONS if max(r) < target]
        return exact + list(reversed(bigger)) + smaller

    def _desired_format(self) -> tuple[int, int] | None:
        """Желаемый формат захвата — для контроля watchdog.

        В режиме 'source' формат не контролируем (камера отдаёт свой максимум),
        поэтому None. В режиме 'model' — рабочее разрешение модели.
        """
        if self.resolution_mode == 'source':
            return None
        cands = self._candidates()
        return cands[0] if cands else None

    def _select_format(self, cap: cv2.VideoCapture) -> tuple[int, int, str] | None:
        """Подобрать поддерживаемый камерой формат (fourcc + размер).

        MJPG проверяется первым: он есть у большинства веб-камер, требует
        втрое меньше USB-трафика и работает даже когда камера не смогла
        переключиться на YUYV (после сбоя USB остаётся минимальный формат).
        """
        for name, fourcc in _CANDIDATE_FOURCC:
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
            for w, h in self._candidates():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if aw == w and ah == h:
                    return aw, ah, name
        return None

    def _current_format(self, cap: cv2.VideoCapture) -> tuple[int, int, str]:
        """Фактический формат камеры (используется, если ничего не применилось)."""
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        name = ''.join(chr((code >> 8 * i) & 0xFF) for i in range(4)).strip('\x00 ')
        return w, h, name

    def _try_device(self, dev: str) -> bool:
        """Попытка открыть устройство и считать кадр."""
        try:
            cap = cv2.VideoCapture(dev)
            fmt = self._select_format(cap)
            if fmt is None:
                # Ни один желаемый формат не применился (камера в урезанном
                # режиме) — принимаем фактический, но предупреждаем.
                fmt = self._current_format(cap)
                log.warning('%s: желаемый формат недоступен, берём фактический %sx%s (%s)',
                            dev, fmt[0], fmt[1], fmt[2] or '?')
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, _ = cap.read()
            if ret:
                self._cap = cap
                self._format = (fmt[0], fmt[1])
                self._fourcc = fmt[2]
                self._desired = self._desired_format()
                self._dev_inode = _device_inode(dev)
                return True
            cap.release()
        except OSError as e:
            log.debug('не удалось открыть %s: %s', dev, e)
        return False

    def _reopen_if_replugged(self) -> None:
        """Переоткрыть камеру, если она отвалилась (USB-переподключение меняет inode).

        После переподключения старый файловый дескриптор даёт ENODEV, и кадры
        застывают, пока контейнер не перезапустить.
        """
        if not self._device:
            return
        now = time.monotonic()
        if now - self._last_reopen < 2.0:
            return
        self._last_reopen = now
        inode = _device_inode(self._device)
        if inode is None or inode == self._dev_inode:
            return  # устройство не переподключалось — нечего переоткрывать
        log.warning(
            'камера %s переподключена (inode %s → %s), переоткрываем',
            self._device, self._dev_inode, inode,
        )
        cap = cv2.VideoCapture(self._device)
        if not cap.isOpened():
            cap.release()
            return
        fmt = self._select_format(cap)
        if fmt is None:
            fmt = self._current_format(cap)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cap
            self._format = (fmt[0], fmt[1])
            self._fourcc = fmt[2]
        self._dev_inode = inode
        self._read_errors = 0
        log.info('камера %s переоткрыта, формат %sx%s (%s)',
                 self._device, fmt[0], fmt[1], fmt[2] or '?')

    def _start_thread(self) -> None:
        """Запуск фонового потока захвата и сторожа."""
        self._running = True
        self._first_frame.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name='cam-capture')
        self._thread.start()
        self._watchdog = threading.Thread(target=self._watchdog_loop, daemon=True, name='cam-watchdog')
        self._watchdog.start()

    def _watchdog_loop(self) -> None:
        """Сторож: если кадры перестали идти — переоткрыть камеру.

        После ребута или USB-переподключения V4L2 может вернуть ENODEV: буферы
        не выделяются, и read() залипает навсегда (кадр застывает, хотя камера
        давно готова). Обнаруживаем это по счётчику кадров и переоткрываем.
        """
        last_seen = -1
        stuck_since = time.monotonic()
        while self._running:
            time.sleep(1.0)
            with self._lock:
                frame_id = self._frame_id
                cap = self._cap
                fmt = self._format
            now = time.monotonic()
            if cap is None:
                # Камера была отключена: если устройство вернулось — открыть заново
                if self._device and Path(self._device).exists() and now - self._last_reopen > 5.0:
                    self._last_reopen = now
                    log.info('камера %s вернулась, открываем заново', self._device)
                    self._reopen_camera()
                continue
            if fmt is not None and now - self._last_reopen > 60.0:
                cur = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                       int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                desired = self._desired
                if (desired and cur != desired
                        and cur[0] * cur[1] < desired[0] * desired[1]):
                    self._last_reopen = now
                    self._fmt_attempts += 1
                    if self._fmt_attempts <= 5:
                        log.warning('камера отдаёт %sx%s вместо %sx%s — переоткрываем',
                                    cur[0], cur[1], desired[0], desired[1])
                        self._reopen_camera()
                        continue
                    if self._fmt_attempts == 6:
                        log.warning('формат %sx%s недоступен для камеры, оставляем как есть',
                                    cur[0], cur[1])
            if frame_id != last_seen:
                last_seen = frame_id
                stuck_since = now
                continue
            if now - stuck_since < 5.0:
                continue
            if now - self._last_reopen < 10.0:
                continue
            stuck_since = now
            self._last_reopen = now
            log.warning('захват камеры завис (кадры не обновляются 5 с) — переоткрываем %s',
                        self._device)
            self._reopen_camera()

    def _reopen_camera(self) -> None:
        """Переоткрыть устройство камеры и перезапустить поток захвата."""
        dev = self._device
        if not dev:
            return
        with self._lock:
            old = self._cap
            self._cap = None
        if old is not None:
            try:
                old.release()
            except Exception:  # noqa: BLE001 — ошибка закрытия не должна ронять поток
                pass
        try:
            cap = cv2.VideoCapture(dev)
        except Exception:  # noqa: BLE001
            return
        if not cap.isOpened():
            cap.release()
            return
        fmt = self._select_format(cap)
        if fmt is None:
            fmt = self._current_format(cap)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        with self._lock:
            self._cap = cap
            self._format = (fmt[0], fmt[1])
            self._fourcc = fmt[2]
        self._dev_inode = _device_inode(dev)
        self._read_errors = 0
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name='cam-capture')
        self._thread.start()
        log.info('камера %s переоткрыта, формат %sx%s (%s)', dev, fmt[0], fmt[1], fmt[2] or '?')

    def _capture_loop(self) -> None:
        """Фоновый поток: непрерывно читает кадры с камеры."""
        while self._running:
            cap = self._cap
            if cap is None:
                time.sleep(0.1)
                continue
            ret, frame = cap.read()
            if ret:
                self._read_errors = 0
                with self._lock:
                    if self._cap is not cap:
                        return  # устройство переоткрыто — этот поток больше не нужен
                    self._frame = frame
                    self._frame_id += 1
                self._first_frame.set()
                continue
            # Чтение не удалось: камера могла отвалиться (USB-переподключение)
            self._read_errors += 1
            if self._read_errors in (10, 100):
                log.warning('кадры не читаются (%s), ошибок: %d',
                            self._device, self._read_errors)
            self._reopen_if_replugged()
            if self._device and not Path(self._device).exists():
                # Устройство исчезло (USB-отвал): отдаём пустой кадр, чтобы
                # веб показал заглушку «Камера не подключена», и ждём возврата.
                with self._lock:
                    if self._cap is not None:
                        self._cap.release()
                    self._cap = None
                    self._frame = None
                log.warning('камера %s отключена, ждём её возврата', self._device)
                time.sleep(1.0)
                continue
            time.sleep(0.05)
            if self._cap is not None:
                ret, frame = self._cap.read()
                if ret:
                    with self._lock:
                        self._frame = frame
                        self._frame_id += 1
                    self._first_frame.set()

    def read(self) -> np.ndarray | None:
        """Вернуть последний захваченный кадр (неблокирующе).

        При первом вызове блокирует до получения первого кадра.
        """
        if not self._running:
            return None
        self._first_frame.wait(timeout=2.0)
        with self._lock:
            return self._frame

    def close(self) -> None:
        """Остановить фоновый поток и закрыть камеру."""
        self._running = False
        if self._watchdog is not None:
            self._watchdog.join(timeout=1.0)
            self._watchdog = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()
        self._device = ''

    @property
    def name(self) -> str:
        if not self._device or not Path(self._device).exists():
            return 'usb:disconnected'
        return f'usb:{self._device}'


# --- MIPI CSI (rkcif + IMX415): сырой Bayer и свой мини-ISP -----------------
#
# Штатный ISP (rkisp) без 3A-сервера rkaiq отдаёт чёрный кадр: rkaiq в образе
# нет, IQ-файла imx415 тоже. Поэтому берём сырой поток с CIF (узел
# stream_cif_mipi_id0, 12-bit Bayer с шагом 5888 байт) и делаем распаковку,
# дебайер, баланс белого и авто-экспозицию/усиление сами. У вендорного
# драйвера imx415 нет V4L2-контролов экспозиции, поэтому пишем регистры
# сенсора по i2c (0x3050 SHR0, 0x3024 VTS, 0x3090 усиление, шаг 0.3 дБ).

_V4L2_CAPTURE_MPLANE = 9
_V4L2_MEMORY_MMAP = 1
_VIDIOC_G_FMT = 0xC0D05604
_VIDIOC_S_FMT = 0xC0D05605
_VIDIOC_REQBUFS = 0xC0145608
_VIDIOC_QUERYBUF = 0xC0585609
_VIDIOC_QBUF = 0xC058560F
_VIDIOC_DQBUF = 0xC0585611
_VIDIOC_STREAMON = 0x40045612
_VIDIOC_STREAMOFF = 0x40045613
# Формат сенсора (struct v4l2_subdev_format, 88 байт): which=ACTIVE, pad, затем
# mbus-формат (width, height, code, ...). TRY (which=0) не применяется.
_VIDIOC_SUBDEV_S_FMT = 0xC0585605
# Перечисление сущностей media-графа (struct media_entity_desc, 256 байт):
# имя — в 4..36, число падов — 52, major/minor узла — 72/76.
_MEDIA_IOC_ENUM_ENTITIES = 0xC1007C01
_MEDIA_ENTITY_ID_FLAG_NEXT = 1 << 31

# Порядок Байера -> код OpenCV. У IMX415 на этой плате csi2 отдаёт GB/RG.
_CSI_BAYER_CODES = {
    'RG12': cv2.COLOR_BayerRG2BGR,
    'BG12': cv2.COLOR_BayerBG2BGR,
    'GB12': cv2.COLOR_BayerGB2BGR,
    'GR12': cv2.COLOR_BayerGR2BGR,
}

_IMX415_ADDR = 0x1A
_IMX415_CHIP_ID_REG = 0x311A
# До старта потока драйвер видит 0xE0, после применения mode-таблицы — 0xE7.
_IMX415_CHIP_IDS = (0xE0, 0xE7)
_IMX_REG_VTS = 0x3024   # 24-bit LE: длина кадра в строках
_IMX_REG_SHR0 = 0x3050  # 24-bit LE: начало выдержки; выдержка = VTS - SHR0
_IMX_REG_GAIN = 0x3090  # 16-bit LE: аналоговое усиление, 0.3 дБ на шаг
# Пределы выдержки в строках: SHR0 не может быть меньше 8 (выдержка не длиннее
# VTS-8), при выдержке меньше ~16 строк сенсор перестаёт отдавать кадр.
_CSI_EXP_GAP = 8
_CSI_EXP_MIN = 16
# Уровень, с которого пиксель считается пересвеченным (без деталей).
_CSI_CLIP_LEVEL = 250
_CSI_GAIN_MAX = 240     # 0xF0: ~72 дБ
_CSI_VTS_MIN = 2250
_CSI_VTS_MAX = 9000
# Средняя яркость кадра в 8-битной шкале (12-bit 900 >> 4 ≈ 56).
_CSI_AE_TARGET = 56.0
# rkcif теряет каждый третий кадр при двух буферах (приложение держит один,
# пока сенсор пишет в другой). Четыре буфера дают полные 15 fps режима.
_CSI_NBUF = 4
# Режимы сенсора IMX415 при двух MIPI-полосах (в драйвере supported_modes_2lane):
# нативный 4K — 15 fps, 1284x720 — до 90 fps. Третий элемент — VTS режима:
# меньшее значение драйвер не принимает, большее снижает fps (но удлиняет
# выдержку — этим пользуется авто-экспозиция в темноте).
_CSI_MODES = {'4k': (3864, 2192, 2250), '720p': (1284, 720, 1963)}
# mbus-код режима: 12-bit Bayer GBRG (драйвер объявляет его для обоих режимов).
_CSI_MBUS_SGBRG12 = 0x3010


class _Timeval(ctypes.Structure):
    _fields_ = [('tv_sec', ctypes.c_long), ('tv_usec', ctypes.c_long)]


class _Timecode(ctypes.Structure):
    _fields_ = [
        ('type', ctypes.c_uint32),
        ('flags', ctypes.c_uint32),
        ('frames', ctypes.c_uint8),
        ('seconds', ctypes.c_uint8),
        ('minutes', ctypes.c_uint8),
        ('hours', ctypes.c_uint8),
        ('userbits', ctypes.c_uint8 * 4),
    ]


class _V4L2Plane(ctypes.Structure):
    _fields_ = [
        ('bytesused', ctypes.c_uint32),
        ('length', ctypes.c_uint32),
        ('m', ctypes.c_uint64),
        ('data_offset', ctypes.c_uint32),
        ('reserved', ctypes.c_uint32 * 11),
    ]


class _V4L2Buffer(ctypes.Structure):
    _fields_ = [
        ('index', ctypes.c_uint32),
        ('type', ctypes.c_uint32),
        ('bytesused', ctypes.c_uint32),
        ('flags', ctypes.c_uint32),
        ('field', ctypes.c_uint32),
        ('timestamp', _Timeval),
        ('timecode', _Timecode),
        ('sequence', ctypes.c_uint32),
        ('memory', ctypes.c_uint32),
        ('m', ctypes.c_uint64),
        ('length', ctypes.c_uint32),
        ('reserved2', ctypes.c_uint32),
        ('request', ctypes.c_uint32),
        ('reserved', ctypes.c_uint32),
    ]


class _V4L2ReqBufs(ctypes.Structure):
    _fields_ = [
        ('count', ctypes.c_uint32),
        ('type', ctypes.c_uint32),
        ('memory', ctypes.c_uint32),
        ('capabilities', ctypes.c_uint32),
        ('flags', ctypes.c_uint8),
        ('reserved', ctypes.c_uint8 * 3),
    ]


class _I2CMsg(ctypes.Structure):
    _fields_ = [
        ('addr', ctypes.c_uint16),
        ('flags', ctypes.c_uint16),
        ('len', ctypes.c_uint16),
        ('buf', ctypes.c_void_p),
    ]


class _I2CRdwr(ctypes.Structure):
    _fields_ = [('msgs', ctypes.POINTER(_I2CMsg)), ('nmsgs', ctypes.c_uint32)]


def _v4l2_name(dev: str) -> str:
    """Имя узла V4L2 из sysfs (пустое, если недоступно).

    Путь может быть симлинком `/dev/v4l/by-id/...`: в sysfs смотрим реальное
    имя `videoN`, иначе имя файла-симлинка там не найдётся.
    """
    try:
        real = os.path.realpath(dev)
        return (Path('/sys/class/video4linux') / Path(real).name / 'name').read_text().strip()
    except OSError:
        return ''


def _video_index(dev: str) -> int:
    """Индекс узла V4L2: 1 — metadata-узел UVC (кадров не отдаёт)."""
    try:
        real = os.path.realpath(dev)
        return int((Path('/sys/class/video4linux') / Path(real).name
                    / 'index').read_text().strip())
    except (OSError, ValueError):
        return 0


class _CsiI2C:
    """Доступ к регистрам сенсора по i2c в обход драйвера (I2C_RDWR)."""

    _I2C_RDWR = 0x0707
    _I2C_M_RD = 0x0001

    def __init__(self, path: str, addr: int = _IMX415_ADDR) -> None:
        self.path = path
        self.addr = addr
        self.fd = os.open(path, os.O_RDWR)

    def _xfer(self, ops: list[tuple[bool, bytes]]) -> list[bytes]:
        msgs = (_I2CMsg * len(ops))()
        keep = []
        for i, (is_write, data) in enumerate(ops):
            buf = ctypes.create_string_buffer(bytes(data), len(data))
            keep.append(buf)
            msgs[i].addr = self.addr
            msgs[i].flags = 0 if is_write else self._I2C_M_RD
            msgs[i].len = len(data)
            msgs[i].buf = ctypes.cast(buf, ctypes.c_void_p)
        rdwr = _I2CRdwr(ctypes.cast(msgs, ctypes.POINTER(_I2CMsg)), len(ops))
        fcntl.ioctl(self.fd, self._I2C_RDWR, bytes(rdwr))
        return [b.raw for b in keep]

    def read(self, reg: int, size: int = 1) -> bytes:
        return self._xfer([(True, struct.pack('>H', reg)), (False, bytes(size))])[1]

    def write(self, reg: int, data: bytes) -> None:
        self._xfer([(True, struct.pack('>H', reg) + bytes(data))])

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


def _find_imx415_i2c() -> _CsiI2C | None:
    """Найти i2c-шину, на которой отвечает IMX415 (chip id 0xE0)."""
    for bus in range(12):
        path = f'/dev/i2c-{bus}'
        if not Path(path).exists():
            continue
        try:
            i2c = _CsiI2C(path)
        except OSError:
            continue
        try:
            if i2c.read(_IMX415_CHIP_ID_REG, 1)[0] in _IMX415_CHIP_IDS:
                log.info('CSI: сенсор IMX415 найден на %s', path)
                return i2c
        except OSError:
            pass
        i2c.close()
    return None


def _imx415_i2c_for_node(dev: str) -> _CsiI2C | None:
    """i2c-шина сенсора ИМЕННО этого узла rkcif (по media-графу).

    При двух камерах поиск «первой отвечающей шины» может привязать AE к
    чужому сенсору: имя сущности media (`m01_b_imx415 3-001a`) содержит номер
    шины, поэтому берём её из графа выбранного узла.
    """
    try:
        st = os.stat(dev)
    except OSError:
        return None
    major, minor = os.major(st.st_rdev), os.minor(st.st_rdev)
    for media in sorted(Path('/dev').glob('media[0-9]*')):
        ents = _media_entities(str(media))
        if not any(e['major'] == major and e['minor'] == minor for e in ents):
            continue
        for e in ents:
            name = e['name']
            if 'imx415' not in name or ' ' not in name:
                continue
            try:
                bus = int(name.split()[1].split('-')[0])
            except (IndexError, ValueError):
                continue
            path = f'/dev/i2c-{bus}'
            try:
                i2c = _CsiI2C(path)
            except OSError:
                return None
            try:
                if i2c.read(_IMX415_CHIP_ID_REG, 1)[0] in _IMX415_CHIP_IDS:
                    log.info('CSI: сенсор IMX415 на %s (из media-графа %s)',
                             path, media)
                    return i2c
            except OSError:
                pass
            i2c.close()
            return None
    return None


def _media_entities(media: str) -> list[dict]:
    """Сущности media-графа: имя, число падов и узел устройства (major/minor)."""
    try:
        fd = os.open(media, os.O_RDWR)
    except OSError:
        return []
    out: list[dict] = []
    ent_id = _MEDIA_ENTITY_ID_FLAG_NEXT
    try:
        while True:
            buf = bytearray(256)
            struct.pack_into('I', buf, 0, ent_id)
            try:
                fcntl.ioctl(fd, _MEDIA_IOC_ENUM_ENTITIES, buf)
            except OSError:
                break
            ent_id = struct.unpack_from('I', buf, 0)[0]
            out.append({
                'id': ent_id,
                'name': buf[4:36].split(b'\x00')[0].decode('utf-8', 'replace'),
                'pads': struct.unpack_from('H', buf, 52)[0],
                'major': struct.unpack_from('I', buf, 72)[0],
                'minor': struct.unpack_from('I', buf, 76)[0],
            })
            ent_id |= _MEDIA_ENTITY_ID_FLAG_NEXT
    finally:
        os.close(fd)
    return out


def _csi_sensor_subdev(video: str) -> str | None:
    """Subdev сенсора, подключённого к данному узлу rkcif.

    Узлов stream_cif несколько (CAM1 и CAM2 — разные media-устройства), у обоих
    сенсоров одинаковое имя, поэтому сенсор ищется в том media-графе, где есть
    сущность именно нашего video-узла (сравнение по major/minor).
    """
    try:
        minor = os.minor(os.stat(video).st_rdev)
    except OSError:
        return None
    for media in sorted(Path('/dev').glob('media[0-9]*')):
        ents = _media_entities(str(media))
        if not any(e['major'] == 81 and e['minor'] == minor for e in ents):
            continue
        sensor = next((e for e in ents if 'imx415' in e['name']), None)
        if sensor is None:
            continue
        for sd in Path('/dev').glob('v4l-subdev*'):
            try:
                st = os.stat(sd)
            except OSError:
                continue
            if (os.major(st.st_rdev) == sensor['major']
                    and os.minor(st.st_rdev) == sensor['minor']):
                return str(sd)
    return None


def _subdev_set_fmt(dev: str, width: int, height: int) -> None:
    """Поставить сенсору mbus-формат (ACTIVE) — выбор режима в драйвере."""
    fd = os.open(dev, os.O_RDWR)
    try:
        buf = bytearray(88)
        struct.pack_into('II', buf, 0, 1, 0)  # which=ACTIVE, pad=0
        struct.pack_into('III', buf, 8, width, height, _CSI_MBUS_SGBRG12)
        struct.pack_into('I', buf, 20, 1)  # field=NONE
        struct.pack_into('I', buf, 24, 8)  # colorspace=RAW
        fcntl.ioctl(fd, _VIDIOC_SUBDEV_S_FMT, buf)
    finally:
        os.close(fd)


def _video_set_fmt(fd: int, width: int, height: int) -> None:
    """Поставить размер кадра узлу rkcif (S_FMT, тип capture-mplane).

    Поле fourcc обязательно (с обнулённым pixelformat драйвер отвечает
    EINVAL). Обычно узел уже отдаёт 12-битный Bayer и его достаточно
    сохранить, но узел CAM2 по умолчанию открывается как 'GB10' (10 бит,
    несовместим с распаковкой) — тогда явно ставим первый поддерживаемый
    12-битный Bayer.
    """
    buf = bytearray(208)
    struct.pack_into('I', buf, 0, _V4L2_CAPTURE_MPLANE)
    fcntl.ioctl(fd, _VIDIOC_G_FMT, buf)
    fourcc = buf[16:20].decode('ascii', 'replace').strip('\x00 ')
    struct.pack_into('II', buf, 8, width, height)
    if fourcc in _CSI_BAYER_CODES:
        fcntl.ioctl(fd, _VIDIOC_S_FMT, buf)
        return
    last: OSError | None = None
    for cand in ('RG12', 'GB12', 'BG12', 'BA12'):
        struct.pack_into('II', buf, 8, width, height)
        buf[16:20] = cand.encode('ascii')
        try:
            fcntl.ioctl(fd, _VIDIOC_S_FMT, buf)
            return
        except OSError as e:
            last = e
    raise last or OSError('ни один 12-битный формат не подошёл')


class _CsiRawDevice:
    """Минимальный V4L2-захват сырых кадров с узла rkcif (stream_cif)."""

    def __init__(
        self,
        path: str,
        nbuf: int = _CSI_NBUF,
        width: int = 0,
        height: int = 0,
    ) -> None:
        self.path = path
        self.fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        # S_FMT делается на том же fd, что и буферы: если закрыть узел между
        # S_FMT и открытием потока, rkcif возвращает формат по режиму сенсора.
        if width and height:
            _video_set_fmt(self.fd, width, height)
        fmt = bytearray(208)
        struct.pack_into('I', fmt, 0, _V4L2_CAPTURE_MPLANE)
        fcntl.ioctl(self.fd, _VIDIOC_G_FMT, fmt)
        self.width, self.height = struct.unpack_from('II', fmt, 8)
        self.fourcc = fmt[16:20].decode('ascii', 'replace').strip('\x00 ')
        self.size, self.bpl = struct.unpack_from('II', fmt, 28)
        # 12-bit Bayer упакован по 4 пикселя в 6 байт: полезная часть строки —
        # 1.5 байта на пиксель ширины (4K: 5760 при stride 5888, 720p: 1926 при
        # 2048). Хвост строки — выравнивание, его надо срезать, иначе кадр
        # «съезжает» по строкам.
        payload = (self.width * 3) // 2
        if payload <= 0 or payload % 6 or payload > self.bpl:
            payload = self.bpl - 128  # запасной вариант для нестандартных ширин
        if payload <= 0 or payload % 6:
            payload = self.bpl
        self.payload = payload
        self.res_width = payload * 2 // 3
        self.res_height = self.size // self.bpl if self.bpl else self.height
        req = _V4L2ReqBufs(count=nbuf, type=_V4L2_CAPTURE_MPLANE,
                          memory=_V4L2_MEMORY_MMAP)
        fcntl.ioctl(self.fd, _VIDIOC_REQBUFS, req)
        self.maps: list[mmap.mmap] = []
        for i in range(req.count):
            buf, planes = self._mkbuf(i)
            fcntl.ioctl(self.fd, _VIDIOC_QUERYBUF, buf)
            self.maps.append(
                mmap.mmap(self.fd, planes[0].length, mmap.MAP_SHARED,
                          mmap.PROT_READ | mmap.PROT_WRITE,
                          offset=planes[0].m & 0xFFFFFFFF)
            )
            self._qbuf(i)
        fcntl.ioctl(self.fd, _VIDIOC_STREAMON,
                    ctypes.c_int(_V4L2_CAPTURE_MPLANE))

    def _mkbuf(self, index: int) -> tuple[_V4L2Buffer, ctypes.Array]:
        buf = _V4L2Buffer(index=index, type=_V4L2_CAPTURE_MPLANE,
                          memory=_V4L2_MEMORY_MMAP, length=1)
        planes = (_V4L2Plane * 1)()
        buf.m = ctypes.cast(planes, ctypes.c_void_p).value
        return buf, planes

    def _qbuf(self, index: int) -> None:
        buf, _ = self._mkbuf(index)
        fcntl.ioctl(self.fd, _VIDIOC_QBUF, buf)

    def read(self, timeout: float = 1.0) -> bytes | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ready, _, _ = select.select([self.fd], [], [], 0.2)
            if not ready:
                continue
            buf, planes = self._mkbuf(0)
            try:
                fcntl.ioctl(self.fd, _VIDIOC_DQBUF, buf)
            except BlockingIOError:
                continue
            data = bytes(self.maps[buf.index][:planes[0].bytesused])
            self._qbuf(buf.index)
            return data
        return None

    def close(self) -> None:
        try:
            fcntl.ioctl(self.fd, _VIDIOC_STREAMOFF,
                        ctypes.c_int(_V4L2_CAPTURE_MPLANE))
        except OSError:
            pass
        for m in self.maps:
            m.close()
        try:
            os.close(self.fd)
        except OSError:
            pass


class CsiRawCamera(CameraSource):
    """MIPI CSI камера (IMX415): сырой Bayer -> BGR со своим AE.

    Узлы rkcif отдают немасштабируемый поток в нативном разрешении сенсора
    (3840x2160), поэтому кадр уменьшается программно. Авто-экспозиция правит
    регистры сенсора тремя ступенями: усиление (0.3 дБ на шаг), затем выдержку
    (SHR0; выдержка = VTS - SHR0) и только потом длину кадра (VTS, снижает fps).
    В ярком свете порядок обратный: усиление до нуля, потом выдержка.
    """

    def __init__(
        self,
        width: int = 0,
        height: int = 0,
        gain: int = -1,
        vts: int = 0,
        size: str = '4k',
        ae_target: float = 0.0,
        ae_clip: float = 0.0,
        dev: str = '',
        tuner=None,
    ) -> None:
        self.width = width or 640
        self.height = height or 480
        self.fixed_gain = gain if gain >= 0 else None
        # Общий тюнер изображения: живой баланс белого и параметры AE из
        # веб-меню (CAM_WB, CAM_CSI_AE_TARGET/LOCK/METER). None — старый режим.
        self._tuner = tuner
        # Явный узел rkcif (CAM_CSI_DEV): нужно, когда в системе две камеры —
        # автопоиск всегда берёт первый stream_cif.
        self.dev = dev
        # Режим сенсора: '4k' (3840x2160, 15 fps) или '720p' (1284x720, до 90 fps).
        self.size = size if size in _CSI_MODES else '4k'
        self._vts_req = vts
        # Цель AE по средней яркости 8-битного кадра (0 = дефолт): сцена из
        # белых стен требует большего значения, чем «18% серого».
        self._ae_target = ae_target if ae_target > 0 else _CSI_AE_TARGET
        # Допустимая доля пересвеченных пикселей (%, 0 = без ограничения):
        # при превышении AE укорачивает экспозицию, даже если средняя яркость
        # ещё не достигла цели. Так белое не «выжигается» пятнами.
        self._ae_clip = max(0.0, min(100.0, ae_clip))
        self._vts_min = _CSI_MODES[self.size][2]
        self._vts_max = _CSI_VTS_MAX
        self._vts = self._vts_min
        self._gain = 0
        # Текущая выдержка в строках (0 = ещё не читали из SHR0).
        self._exposure = 0
        self._raw: _CsiRawDevice | None = None
        self._i2c: _CsiI2C | None = None
        self._bayer_code = 0
        self._device = ''
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._ae_count = 0
        self._ae_hold = 0
        self._errors = 0
        self._frame_id = 0
        self._last_read_id = 0

    # --- открытие/закрытие ---

    def open(self) -> bool:
        """Найти активный узел rkcif и запустить разбор сырого потока."""
        nodes = sorted(Path('/dev').glob('video[0-9]*'),
                       key=lambda p: int(p.name[5:] or 0))
        if self.dev:
            nodes = [Path(self.dev)] if Path(self.dev).exists() else []
            if not nodes:
                log.warning('CSI: узел %s не найден', self.dev)
        for dev in nodes:
            if 'stream_cif' not in _v4l2_name(str(dev)):
                continue
            # Режим сенсора выставляется до открытия буферов узла: 720p даёт
            # ~90 fps и вшестеро более дешёвую распаковку, 4K — 15 fps.
            want_w, want_h = _CSI_MODES[self.size][:2]
            subdev = _csi_sensor_subdev(str(dev))
            if subdev is None:
                log.warning('CSI %s: сенсор не найден, режим %s не применить',
                            dev, self.size)
            else:
                try:
                    _subdev_set_fmt(subdev, want_w, want_h)
                except OSError as e:
                    log.warning('CSI %s: режим %s не переключился (%s)',
                                dev, self.size, e)
            try:
                raw = _CsiRawDevice(str(dev), width=want_w, height=want_h)
            except OSError as e:
                log.debug('CSI %s: не открылся (%s)', dev, e)
                continue
            # Режим 4K драйвер отдаёт как 3840x2160 (кроп из 3864x2192) —
            # поэтому сверяем с допуском, а не на точное равенство.
            if abs(raw.res_width - want_w) > 32:
                log.warning('CSI: режим %s не применился (узел отдал %sx%s)',
                            self.size, raw.res_width, raw.res_height)
            code = _CSI_BAYER_CODES.get(raw.fourcc)
            if code is None or raw.res_width < 64:
                log.info('CSI %s: формат %s не подходит', dev, raw.fourcc)
                raw.close()
                continue
            self._raw = raw
            self._bayer_code = code
            self._device = str(dev)
            # Минимальный VTS — из таблицы режима: 2250 для 4K (15 fps),
            # 1963 для 720p (90 fps). Он же — значение по умолчанию.
            self._vts_min = 2250 if raw.res_width >= 3000 else 1963
            self._vts = min(max(self._vts_req or self._vts_min,
                                self._vts_min), self._vts_max)
            log.info('CSI: %s %sx%s %s stride=%s -> %sx%s', dev, raw.res_width,
                     raw.res_height, raw.fourcc, raw.bpl, self.width, self.height)
            self._i2c = (_imx415_i2c_for_node(str(dev))
                         or _find_imx415_i2c())
            if self._i2c is not None:
                # Драйвер imx415 объявляет MEDIA_BUS_FMT_SGBRG10_1X10 (GBRG),
                # хотя rkcif отдаёт fourcc RG12 — доверяем сенсору.
                self._bayer_code = cv2.COLOR_BayerGB2BGR
                log.info('CSI: порядок Байера GBRG (по mbus-коду драйвера), '
                         'регистры сенсора доступны')
                if self.fixed_gain is not None:
                    self._set_gain(self.fixed_gain)
                else:
                    self._set_vts(self._vts)
                    # Драйвер ставит SHR0=8, т.е. максимальную выдержку кадра;
                    # дальше выдержкой управляет AE (регистр SHR0).
                    self._read_exposure()
            else:
                log.warning('CSI: регистры сенсора недоступны — экспозиция по умолчанию')
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return True
        return False

    def close(self) -> None:
        """Остановить поток и закрыть устройства."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._raw is not None:
            self._raw.close()
            self._raw = None
        if self._i2c is not None:
            self._i2c.close()
            self._i2c = None
        self._device = ''

    # --- регистры сенсора ---

    def _set_gain(self, gain: int) -> None:
        gain = max(0, min(_CSI_GAIN_MAX, int(gain)))
        if self._i2c is None:
            return
        try:
            self._i2c.write(_IMX_REG_GAIN, gain.to_bytes(2, 'little'))
            self._gain = gain
        except OSError as e:
            log.debug('CSI: запись усиления не удалась: %s', e)

    def _set_vts(self, vts: int) -> None:
        vts = max(self._vts_min, min(self._vts_max, int(vts)))
        if self._i2c is None:
            return
        # Если выдержка была на пределе кадра (SHR0=8), после смены VTS она
        # снова должна стать максимальной — иначе укорочение кадра «съест»
        # экспозицию, а светлее от этого не станет.
        at_max = bool(self._exposure) and self._exposure >= self._vts - _CSI_EXP_GAP
        try:
            self._i2c.write(_IMX_REG_VTS, vts.to_bytes(3, 'little'))
            self._vts = vts
            if self._exposure:
                self._set_exposure(vts - _CSI_EXP_GAP if at_max else self._exposure)
        except OSError as e:
            log.debug('CSI: запись VTS не удалась: %s', e)

    def _set_exposure(self, lines: int) -> None:
        """Выдержка в строках: SHR0 = VTS - выдержка (больше строк — светлее)."""
        if self._i2c is None:
            return
        lines = int(max(_CSI_EXP_MIN, min(self._vts - _CSI_EXP_GAP, lines)))
        try:
            self._i2c.write(_IMX_REG_SHR0, (self._vts - lines).to_bytes(3, 'little'))
            self._exposure = lines
        except OSError as e:
            log.debug('CSI: запись выдержки не удалась: %s', e)

    def _read_exposure(self) -> None:
        """Прочитать текущую выдержку из SHR0 (после старта драйвера — максимум)."""
        if self._i2c is None:
            return
        try:
            shr = int.from_bytes(self._i2c.read(_IMX_REG_SHR0, 3), 'little')
        except OSError as e:
            log.debug('CSI: чтение выдержки не удалось: %s', e)
            return
        if 0 < shr < self._vts:
            self._exposure = self._vts - shr

    # --- обработка кадра ---

    def _decode(self, data: bytes) -> np.ndarray | None:
        """12-bit packed Bayer -> uint8 (высота x ширина).

        Строка кадра занимает bpl байт: полезные payload байт (4 пикселя на
        6 байт) и нулевое выравнивание в хвосте. Распаковка сразу в 8-битную
        шкалу (старшие 8 бит из 12): для моделей 640 это не отличается от
        прежних 16 бит, но вдвое дешевле по памяти и копированиям.

        Четыре пикселя на 6 байт (три слова LE w0,w1,w2):
          p0 = w0 & 0xFFF;  p1 = (w0 >> 12) | ((w1 & 0xFF) << 4)
          p2 = (w1 >> 8)   | ((w2 & 0xF) << 8); p3 = (w2 >> 4) & 0xFFF
        В 8-битной шкале (>> 4) формулы сводятся к сдвигам и маскам.
        """
        raw = self._raw
        if raw is None:
            return None
        stride = raw.bpl or raw.payload
        need = stride * raw.res_height
        if len(data) < need:
            return None
        buf = np.frombuffer(data, np.uint8, count=need).reshape(
            raw.res_height, stride)[:, :raw.payload]
        words = buf.view('<u2').reshape(raw.res_height, -1, 3)
        img = np.empty((raw.res_height, raw.res_width), np.uint8)
        img[:, 0::4] = words[..., 0] >> 4
        img[:, 1::4] = words[..., 1] & 0x00FF
        img[:, 2::4] = (words[..., 1] >> 12) | ((words[..., 2] & 0x000F) << 4)
        img[:, 3::4] = words[..., 2] >> 8
        return img

    @staticmethod
    def _gain_steps(ratio: float) -> int:
        """Шагов усиления (0.3 дБ) на заданное отношение яркости."""
        steps = int(round(66.7 * math.log10(ratio)))
        return steps or (1 if ratio > 1 else -1)

    def _ae_level(self, img: np.ndarray, meter: str = 'average') -> tuple[float, float]:
        """Средняя яркость и доля пересвеченных пикселей видимого кадра.

        Считается по BGR-кадру (после дебайера и баланса белого), а не по
        сырому Байеру: важно то, что видит пользователь. Выборка 1/16 кадра
        (640x480 -> 160x120 = 19k точек) — доли миллисекунды.

        Режим замера (`CAM_CSI_AE_METER`): average — весь кадр, center —
        без краёв (центральные 70%), spot — центр 20% (объект в центре).
        """
        h, w = img.shape[:2]
        if meter == 'spot':
            h0, h1 = int(h * 0.40), int(h * 0.60)
            w0, w1 = int(w * 0.40), int(w * 0.60)
        elif meter == 'center':
            h0, h1 = int(h * 0.15), int(h * 0.85)
            w0, w1 = int(w * 0.15), int(w * 0.85)
        else:
            h0, h1, w0, w1 = 0, h, 0, w
        sample = img[h0:h1:4, w0:w1:4]
        return float(sample.mean()), float((sample >= _CSI_CLIP_LEVEL).mean())

    def _maybe_ae(self, img: np.ndarray) -> None:
        """Подстроить экспозицию: выдержку/усиление/длину кадра.

        Цель — `_ae_target` по средней яркости кадра. Если задан `_ae_clip`
        (бюджет пересвеченных пикселей, %), то ярче бюджета AE не светлеет, а
        при его превышении укорачивает экспозицию: детали в светах важнее
        общего уровня. Бюджет 0 — ограничение выключено.

        Цель, бюджет, режим замера и заморозка берутся из тюнера, если он
        подключён: их меняют из веб-меню, и они применяются без перезапуска.
        """
        if self._i2c is None or self.fixed_gain is not None:
            return
        target, clip_budget, meter, locked = (
            self._ae_target, self._ae_clip, 'average', False)
        if self._tuner is not None:
            target, clip_budget, meter, locked = self._tuner.ae_state()
        if locked:
            return
        self._ae_count += 1
        if self._ae_hold:
            # Пауза после записи регистров: кадр с новым значением появляется
            # через 1–2 кадра, без паузы AE «перелетает» и раскачивается.
            self._ae_hold -= 1
            return
        if self._ae_count % 3:
            return
        mean, clip = self._ae_level(img, meter)
        if not self._exposure:
            # Выдержка ещё не известна (чтение SHR0 не удалось) — считаем её
            # максимальной, иначе первый же шаг «вниз» уронил бы её до минимума.
            self._read_exposure()
            if not self._exposure:
                self._exposure = self._vts - _CSI_EXP_GAP
        ratio = target / max(mean, 1.0)
        clip_max = clip_budget / 100.0
        if clip_max > 0 and clip > clip_max:
            # Пересвет выше бюджета: укорачиваем экспозицию пропорционально
            # перебору (но не более 15% за тик), даже если среднее ниже цели.
            ratio = max(0.85, min(0.95, clip_max / max(clip, 1e-6)))
        elif 0.97 <= ratio <= 1.03:
            # Мёртвая зона ±3%: с широким допуском (±18%) AE застывал в
            # случайной точке и итоговая яркость была недетерминированной.
            return
        elif ratio > 1 and clip_max > 0 and clip >= clip_max * 0.8:
            # Светлее хочется, но бюджет пересвета почти исчерпан — стоим.
            return
        # Демпфер: коррекция неполная (степень 0.7), поэтому подход к цели
        # монотонный — перелёта и пилы нет даже при задержке регистра.
        # Шаг ограничен 1.5x, чтобы режим не скакал между крайностями.
        step = min(1.5, max(1 / 1.5, ratio ** 0.7))
        if ratio > 1 and clip_max > 0 and clip > clip_max * 0.5:
            # У самой границы пересвета — только мелкие шаги (<=12%), иначе
            # один скачок 1.5x перелетает бюджет и AE начинает раскачиваться.
            step = min(step, 1.12)
        exp_max = self._vts - _CSI_EXP_GAP
        if ratio > 1:
            # Темно: сначала выдержка до предела кадра (это бесплатно по fps —
            # кадр всё равно длится VTS строк), затем усиление, затем длина кадра.
            if self._exposure < exp_max:
                self._set_exposure(self._exposure * step)
            elif self._gain < _CSI_GAIN_MAX:
                self._set_gain(min(_CSI_GAIN_MAX,
                                   self._gain + self._gain_steps(step)))
            elif self._vts < self._vts_max:
                self._set_vts(self._vts * step)
            else:
                return
        else:
            # Ярко: усиление вниз, затем выдержка (SHR0 растёт), затем кадр.
            if self._gain > 0:
                self._set_gain(max(0, self._gain + self._gain_steps(step)))
            elif self._exposure > _CSI_EXP_MIN:
                self._set_exposure(self._exposure * step)
            elif self._vts > self._vts_min:
                self._set_vts(self._vts * step)
            else:
                return
        self._ae_hold = 2

    def _to_bgr(self, img: np.ndarray) -> np.ndarray:
        """Дебайер, баланс белого и приведение к рабочему размеру.

        Если целевой размер не больше половины кадра, дебайер делается сразу
        в половинном разрешении: четыре цветовые плоскости сэмплируются
        напрямую, без полноразмерного BGR и дорогого INTER_AREA с 4K.
        Для GBRG: B — (чёт, нечет), R — (нечет, чёт), G — оба «зелёных».
        """
        raw = self._raw
        half = (raw is not None
                and self._bayer_code == cv2.COLOR_BayerGB2BGR
                and self.width <= raw.res_width // 2
                and self.height <= raw.res_height // 2)
        if half:
            b = img[0::2, 1::2]
            r = img[1::2, 0::2]
            g = (img[0::2, 0::2] >> 1) + (img[1::2, 1::2] >> 1)
            bgr = cv2.merge([b, g, r])
        else:
            bgr = cv2.cvtColor(img, self._bayer_code)
        if bgr.shape[1] != self.width or bgr.shape[0] != self.height:
            bgr = cv2.resize(bgr, (self.width, self.height),
                             interpolation=cv2.INTER_AREA)
        if self._tuner is not None:
            # Баланс белого — общий тюнер (живые настройки из веб-меню):
            # считается до статистики AE, чтобы экспозиция мерила то, что
            # видит пользователь.
            return self._tuner.white_balance(bgr)
        b, g, r = cv2.split(bgr)
        mb, mg, mr = float(b.mean()), float(g.mean()), float(r.mean())
        if mb > 1.0 and mg > 1.0 and mr > 1.0:
            # Мягкий серый мир: коэффициенты ограничены, иначе в тёмной сцене
            # усиление шума по каналам даёт цветную «крупу».
            ab = min(2.0, max(0.5, mg / mb))
            ar = min(2.0, max(0.5, mg / mr))
            b = cv2.convertScaleAbs(b, alpha=ab)
            r = cv2.convertScaleAbs(r, alpha=ar)
            bgr = cv2.merge([b, g, r])
        return bgr

    def _loop(self) -> None:
        while self._running:
            raw = self._raw
            if raw is None:
                break
            try:
                data = raw.read(0.5)
            except OSError as e:
                self._errors += 1
                if self._errors % 50 == 1:
                    log.warning('CSI: ошибка захвата: %s', e)
                time.sleep(0.05)
                continue
            if not data:
                continue
            img = self._decode(data)
            if img is None:
                continue
            try:
                frame = self._to_bgr(img)
                self._maybe_ae(frame)
            except cv2.error as e:  # pragma: no cover - защита от битого кадра
                log.warning('CSI: обработка кадра не удалась: %s', e)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    # --- API источника ---

    def read(self) -> np.ndarray | None:
        """Последний обработанный кадр (BGR); ждёт НОВЫЙ кадр до 2 с.

        Ожидание нового кадра задаёт темп цикла сервиса (камера отдаёт
        ~7-12 fps) и не даёт CameraManager переоткрывать источник, пока
        первый кадр ещё не готов.
        """
        deadline = time.monotonic() + 2.0
        with self._lock:
            last = self._last_read_id
        while time.monotonic() < deadline:
            with self._lock:
                frame = self._frame
                fid = self._frame_id
            if frame is not None and fid != last:
                self._last_read_id = fid
                return frame
            time.sleep(0.01)
        return None

    @property
    def name(self) -> str:
        if not self._device or not Path(self._device).exists():
            return 'csi:disconnected'
        return f'csi:{self._device}'


class FileSource(CameraSource):
    """Источник изображения из видеофайла."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.loops = 0  # число зацикливаний (для сброса трекера на склейке)
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        """Открыть видеофайл."""
        self.loops = 0
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            return False
        log.info('открыт файл %s', self.path)
        return True

    def read(self) -> np.ndarray | None:
        """Считать кадр (с зацикливанием)."""
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        if not ret:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.loops += 1
            ret, frame = self._cap.read()
        return frame if ret else None

    def close(self) -> None:
        """Закрыть файл."""
        cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()

    @property
    def name(self) -> str:
        return f'file:{self.path}'


class GigECamera(CameraSource):
    """Basler GigE Vision камера через pypylon."""

    def __init__(self, dev: str = '') -> None:
        # Явный выбор (CAM_GIGE_DEV): серийный номер, IP, friendly name или
        # модель; пусто = первая найденная камера.
        self.dev = dev
        self._camera = None
        self._converter = None
        self._device = ''

    def _matches(self, info: object) -> bool:
        """Совпадает ли устройство с выбранным значением CAM_GIGE_DEV."""
        if not self.dev:
            return False
        for getter in ('GetSerialNumber', 'GetIpAddress', 'GetFriendlyName',
                       'GetModelName', 'GetUserDefinedName'):
            try:
                value = str(getattr(info, getter)())
            except Exception:  # noqa: BLE001 — часть полей может отсутствовать
                continue
            if value and value == self.dev:
                return True
        return False

    def _set_auto(self, feature: str, value: str) -> None:
        """Безопасная установка параметра pylon, если камера поддерживает."""
        try:
            getattr(self._camera, feature).SetValue(value)
            log.debug('gige: %s = %s', feature, value)
        except Exception:
            log.debug('gige: %s недоступен, пропущено', feature)

    def _configure_auto(self) -> None:
        """Включение авто-экспозиции, авто-усиления и авто-баланса белого."""
        if self._camera is None:
            return
        self._set_auto('ExposureAuto', 'Continuous')
        self._set_auto('GainAuto', 'Continuous')
        self._set_auto('BalanceWhiteAuto', 'Continuous')
        self._set_auto('AutoExposureTimeAbsLowerLimit', 24.0)
        self._set_auto('AutoTargetValue', 100)
        log.info('gige: авто-экспозиция/усиление/ББ включены (limit=24µs, target=100)')

    def open(self) -> bool:
        """Найти и открыть GigE камеру."""
        from pypylon import pylon
        try:
            tl = pylon.TlFactory.GetInstance()
            devices = tl.EnumerateDevices()
            if not devices:
                log.warning('GigE устройства не найдены')
                return False
            if self.dev:
                info = next((d for d in devices if self._matches(d)), None)
                if info is None:
                    log.warning('GigE: устройство %s не найдено', self.dev)
                    return False
            else:
                info = devices[0]
            self._device = f'{info.GetFriendlyName()} ({info.GetIpAddress()})'
            log.info('найдена GigE камера: %s', self._device)
            dev = tl.CreateDevice(info)
            self._camera = pylon.InstantCamera(dev)
            self._camera.Open()
            self._configure_auto()
            self._camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            self._converter = pylon.ImageFormatConverter()
            self._converter.OutputPixelFormat = pylon.PixelType_BGR8packed
            log.info('подключено к GigE камере: %s', self._device)
            return True
        except Exception as e:
            log.error('не удалось открыть GigE камеру: %s', e)
            self.close()
            return False

    def read(self) -> np.ndarray | None:
        """Считать кадр с GigE камеры."""
        if self._camera is None or not self._camera.IsGrabbing():
            return None
        try:
            result = self._camera.RetrieveResult(3000)
            if result is None:
                return None
            if result.IsValid():
                image = self._converter.Convert(result)
                frame = image.GetArray()
                result.Release()
                return frame
            result.Release()
        except Exception as e:
            log.error('ошибка чтения GigE: %s', e)
            self.close()
        return None

    def close(self) -> None:
        """Закрыть GigE камеру."""
        if self._camera is not None:
            try:
                if self._camera.IsGrabbing():
                    self._camera.StopGrabbing()
                self._camera.Close()
            except Exception:
                pass
            self._camera = None
        self._converter = None
        self._device = ''

    @property
    def name(self) -> str:
        return f'gige:{self._device}' if self._device else 'gige:disconnected'


class CameraManager:
    """Менеджер камер: авто-определение и переподключение."""

    def __init__(
        self,
        cam_mode: str = 'auto',
        width: int = 0,
        height: int = 0,
        file_path: str = '',
        resolution_mode: str = 'model',
        target_size: int = 0,
        csi_gain: int = -1,
        csi_vts: int = 0,
        csi_size: str = '4k',
        csi_ae_target: float = 0.0,
        csi_ae_clip: float = 0.0,
        csi_dev: str = '',
        usb_dev: str = '',
        gige_dev: str = '',
        tuner=None,
    ) -> None:
        self.cam_mode = cam_mode
        self.width = width
        self.height = height
        self.file_path = file_path
        self.resolution_mode = resolution_mode
        self.target_size = target_size
        self.csi_gain = csi_gain
        self.csi_vts = csi_vts
        self.csi_size = csi_size
        self.csi_ae_target = csi_ae_target
        self.csi_ae_clip = csi_ae_clip
        self.csi_dev = csi_dev
        self.usb_dev = usb_dev
        self.gige_dev = gige_dev
        self.tuner = tuner
        self._source: CameraSource | None = None
        self._fallback_count = 0
        self._max_fallback = 2
        self._skip_gige = False

    def open(self) -> bool:
        """Открыть источник изображения по выбранному режиму."""
        if self.cam_mode == 'file' and self.file_path:
            self._source = FileSource(self.file_path)
            if self._source.open():
                return True

        if self.cam_mode in ('auto', 'ip') and not self._skip_gige:
            # Явный выбор GigE-камеры действует только в режиме ip: в auto
            # источник ищется по приоритету (GigE → USB → CSI).
            source = GigECamera(self.gige_dev if self.cam_mode == 'ip' else '')
            if source.open():
                self._source = source
                self._skip_gige = False
                return True
            if self.cam_mode == 'ip':
                return False
            self._skip_gige = True

        if self.cam_mode in ('auto', 'usb'):
            source = USBCamera(
                self.width,
                self.height,
                resolution_mode=self.resolution_mode,
                target_size=self.target_size,
                dev=self.usb_dev if self.cam_mode == 'usb' else '',
            )
            if source.open():
                self._source = source
                self._skip_gige = False
                return True

        if self.cam_mode in ('auto', 'csi'):
            source = CsiRawCamera(
                self.width or 640,
                self.height or 480,
                gain=self.csi_gain,
                vts=self.csi_vts,
                size=self.csi_size,
                ae_target=self.csi_ae_target,
                ae_clip=self.csi_ae_clip,
                dev=self.csi_dev,
                tuner=self.tuner,
            )
            if source.open():
                self._source = source
                self._skip_gige = False
                return True

        if self.file_path:
            self._source = FileSource(self.file_path)
            self._skip_gige = False
            return self._source.open()

        return False

    @property
    def provides_wb(self) -> bool:
        """Баланс белого уже применён источником (MIPI CSI — в потоке камеры)."""
        return isinstance(self._source, CsiRawCamera)

    def read(self) -> np.ndarray | None:
        """Считать кадр с повторным подключением при ошибках."""
        if self._source is None:
            self._fallback_count += 1
            if self._fallback_count >= self._max_fallback:
                self._reconnect()
            return None
        frame = self._source.read()
        if frame is not None:
            self._fallback_count = 0
            return frame
        self._fallback_count += 1
        if self._fallback_count >= self._max_fallback:
            self._reconnect()
        return None

    def _reconnect(self) -> None:
        """Переподключение к источнику изображения."""
        self.close()
        time.sleep(0.2)
        self.open()

    def close(self) -> None:
        """Закрыть источник изображения."""
        if self._source is not None:
            self._source.close()
            self._source = None

    @property
    def name(self) -> str:
        return self._source.name if self._source else 'disconnected'

    @property
    def loops(self) -> int:
        """Счётчик зацикливаний источника (только FileSource, иначе 0)."""
        return getattr(self._source, 'loops', 0) if self._source else 0

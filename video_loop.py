"""Async цикл захвата + детекции с уведомлением потребителей."""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

import cv2
import numpy as np

from camera_source import CameraManager
from detector_frame import DetectorFrame
from image_tuning import ImageTuner
from tracker import Tracker

# Порог детекции "из коробки" (CONF_THRESH постпроцесса из конвертера).
DETECT_DEFAULT_CONF = 0.25

# Повороты кадра (CAM_ROTATE) -> операция OpenCV.
_ROTATE_OPS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

if TYPE_CHECKING:
    from config import Config
    from pipeline import Pipeline

log = logging.getLogger(__name__)


@dataclass
class VideoLoop:
    """Async цикл: захват → детекция → уведомление всех потребителей."""

    pipeline: Pipeline
    config: Config
    consumers: list[Callable[[DetectorFrame], None]] = field(default_factory=list)
    _cam: CameraManager | None = None
    _running: bool = False
    _frame_id: int = 0
    _fps_counter: list[float] = field(default_factory=list)
    _fps: float = 0.0
    _err_ts: float = 0.0
    _err_count: int = 0
    _trk_err_ts: float = 0.0
    _trk_err_count: int = 0
    _tracker: Tracker | None = None
    _track_sig: tuple | None = None
    # Ориентация кадра перед инференсом: CAM_ROTATE (0/90/180/270) и
    # CAM_FLIP (''/h/v/hv). Камеру могли закрепить вертикально/вверх ногами
    # или она смотрит в зеркало — НС на таком кадре косячит.
    _rotation: int = 0
    _flip: str = ''
    # ByteTrack-понижение порога детекции (TRACKER_CONF): постпроцесс
    # отдаёт детекции от _tracking_conf; unmatched ниже TRACK_HIGH скрыты.
    _tracking_conf: float = 0.0
    # Живые настройки изображения (баланс белого, цвет/тон, детализация, AE):
    # общий тюнер для камеры и цикла сервиса, меняется из веб-меню без
    # перезапуска процесса.
    _tuner: ImageTuner | None = None
    # Кадр «как есть» (до цветокоррекции/шума/резкости) — для сравнения в меню:
    # держим копию только пока её запрашивает веб-интерфейс.
    _raw_frame: np.ndarray | None = None
    _raw_until: float = 0.0

    def register_consumer(self, cb: Callable[[DetectorFrame], None]) -> None:
        """Регистрация callback для получения каждого обработанного кадра."""
        self.consumers.append(cb)

    async def run(self) -> None:
        """Главный цикл: открыть камеру, захватить, обработать, уведомить."""
        self._rotation = self.config.cam_rotate
        self._flip = self.config.cam_flip
        self._tuner = self.tuner
        s = self._tuner.settings
        if not s.is_neutral() or s.wb != 'auto':
            log.info('изображение: WB=%s, CCM=%s, насыщенность=%.2f, '
                     'гамма=%.2f, контраст=%.2f, резкость=%.2f, шум=%.0f%%',
                     s.wb, s.ccm, s.saturation, s.gamma, s.contrast,
                     s.sharpen, s.denoise)
        if self._rotation or self._flip:
            log.info(
                'ориентация кадра: поворот %d°, отражение %s (до инференса)',
                self._rotation,
                self._flip or 'нет',
            )
        self._cam = CameraManager(
            cam_mode=self.config.cam_mode.value,
            width=self.config.cam_width,
            height=self.config.cam_height,
            file_path=self.config.cam_source,
            resolution_mode=self.config.cam_resolution,
            target_size=self.pipeline.input_size,
            csi_gain=self.config.cam_csi_gain,
            csi_vts=self.config.cam_csi_vts,
            csi_size=self.config.cam_csi_size,
            csi_ae_target=self.config.cam_csi_ae_target,
            csi_ae_clip=self.config.cam_csi_ae_clip,
            csi_dev=self.config.cam_csi_dev,
            usb_dev=self.config.cam_usb_dev,
            gige_dev=self.config.cam_gige_dev,
            tuner=self._tuner,
        )
        # Трекер создаётся только при TRACKER != off: дефолт-деплой не меняется.
        self._tracker = None
        if self.config.tracker == 'on':
            self._tracker = Tracker(
                cmc=self.config.tracker_cmc,
                max_age=self.config.tracker_max_age,
                trails=self.config.tracker_trails,
                coast=self.config.tracker_coast,
            )
            self._lower_conf()
        self._track_sig = None
        if self._tracker is not None:
            log.info('трекер включён (CMC=%s)', self.config.tracker_cmc)
            if self.config.tracker_reid == 'on':
                try:
                    from reid import ReidEngine
                    self._tracker.embedder = ReidEngine()
                    log.info('ReID: подключён (osnet, NPU-RKNN)')
                except Exception as exc:
                    log.warning('ReID не подключён (работаем без него): %s', exc)
                    log.warning('  модель ReID: make reid-setup; отключить: TRACKER_REID=off')
        self._running = True
        while self._running:
            if not self._cam.open():
                log.warning('источник изображения недоступен, повторная попытка...')
                await asyncio.sleep(1.0)
                continue
            await self._capture_loop()
        self._cleanup()

    async def _capture_loop(self) -> None:
        """Цикл захвата и обработки кадров."""
        if self._cam is None:
            return
        while self._running:
            frame = self._cam.read()
            if frame is None:
                await asyncio.sleep(0.1)
                continue
            capture_ts = time.monotonic()
            self._frame_id += 1
            # Живые настройки изображения: для CSI баланс белого уже сделан
            # в потоке камеры (до статистики AE), для остальных источников —
            # здесь. Цвет/тон/резкость применяются ко всем одинаково.
            keep_raw = False
            if self._tuner is not None:
                if self._cam is None or not self._cam.provides_wb:
                    frame = self._tuner.white_balance(frame)
                # Копия «как есть» (уже после баланса белого, но без цвета,
                # шума и резкости) — только пока её просит веб-интерфейс:
                # кнопка «оригинал» в превью настроек.
                keep_raw = time.monotonic() < self._raw_until
                raw_frame = frame.copy() if keep_raw else None
                frame = self._tuner.apply(frame)
            # Ориентация до инференса: детектор, постпроцесс, трекер и UI
            # работают уже в «правильной» ориентации (координаты совпадают).
            frame = self._orient_frame(frame)
            if keep_raw and raw_frame is not None:
                # Ориентация та же, что у основного кадра, иначе координаты
                # участка в превью не совпадут с картинкой.
                self._raw_frame = self._orient_frame(raw_frame)
            process_start = time.monotonic()
            try:
                self._ensure_conf()
                objects, _ = self.pipeline.detect(frame)
                if self.pipeline._semantic_mode and self.pipeline._visualize:
                    frame = self.pipeline._visualize(frame, objects)
            except Exception as exc:  # ошибка постпроцесса не должна убивать весь поток
                self._err_count += 1
                now = time.monotonic()
                if now - self._err_ts > 5.0:
                    log.error('ошибка обработки кадра #%d (всего за окно: %d): %s',
                              self._frame_id, self._err_count, exc, exc_info=True)
                    self._err_ts = now
                objects = []
            self._update_tracks(objects, frame)
            total_ms = (time.monotonic() - process_start) * 1000
            self._update_fps()

            _, jpeg = cv2.imencode(
                '.jpg',
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality],
            )
            det_frame = DetectorFrame(
                frame_id=self._frame_id,
                jpeg=jpeg.tobytes(),
                objects=objects,
                capture_ts=capture_ts,
                process_start_ts=process_start,
                total_ms=total_ms,
                source=self._cam.name,
                fps=self._fps,
            )
            for cb in self.consumers:
                cb(det_frame)
            await asyncio.sleep(0)

    def _orient_frame(self, frame: np.ndarray) -> np.ndarray:
        """Привести кадр к нормальной ориентации (CAM_FLIP + CAM_ROTATE).

        Сначала отражение (в системе координат камеры), затем поворот:
        так «зеркало» остаётся зеркалом при любой ориентации корпуса.
        """
        if self._flip in ('h', 'hv'):
            frame = cv2.flip(frame, 1)
        if self._flip in ('v', 'hv'):
            frame = cv2.flip(frame, 0)
        op = _ROTATE_OPS.get(self._rotation)
        return cv2.rotate(frame, op) if op is not None else frame

    def _update_tracks(self, objects: list, frame: 'cv2.MatLike | np.ndarray') -> None:
        """Ассоциация треков с текущими объектами (если TRACKER=on).

        Сброс трекера при: смене/переоткрытии источника, зацикливании
        видеофайла (склейка = скачок сцены), смене модели до reload'а.
        Ошибка трекера изолируется тем же образом, что и постпроцесс.
        """
        if self._tracker is None:
            return
        sig = (self._cam.name if self._cam else '',
               self._cam.loops if self._cam else 0,
               self.pipeline.model_name)
        if sig != self._track_sig:
            self._tracker.reset()
            self._track_sig = sig
        try:
            self._tracker.update(objects, frame)
        except Exception as exc:
            self._trk_err_count += 1
            now = time.monotonic()
            if now - self._trk_err_ts > 5.0:
                log.error('ошибка трекера кадра #%d (всего за окно: %d): %s',
                          self._frame_id, self._trk_err_count, exc, exc_info=True)
                self._trk_err_ts = now
        self._apply_conf(objects)

    def _lower_conf(self) -> None:
        """Понижение порога детекции под трекер (ByteTrack-стиль).

        Постпроцесс-шаблон держит CONF_THRESH на уровне модуля (0.25 из
        конвертера). При трекере это теряет «слабые» кандидаты, которые
        способны удержать существующий ID (окклюзия/движение): разрешаем
        отдачу с TRACKER_CONF (< 0.25) — спавнить треки они не могут
        (гейт TRACK_HIGH), посторонние ложняки трекер отфильтрует, а
        unmatched слабые скрываются из API (см. _apply_conf).
        """
        conf = self.config.tracker_conf
        if conf > 0 and conf < DETECT_DEFAULT_CONF:
            self._tracking_conf = conf
            log.info('TRACKER_CONF=%.2f: понижение порога детекции (ByteTrack)', conf)

    def _ensure_conf(self) -> None:
        """Idempotent-патч CONF_THRESH модуля постпроцесса текущего кадра.

        Модуль постпроцесса пересоздаётся при /reload модели (CONF_THRESH
        сбрасывается в 0.25) — восстанавливаем понижение до детекции.
        """
        if not self._tracking_conf:
            return
        mod = sys.modules.get('postprocess_mod')
        if mod is None:
            return
        cur = getattr(mod, 'CONF_THRESH', None)
        if cur is not None and cur > self._tracking_conf:
            mod.CONF_THRESH = self._tracking_conf

    def _apply_conf(self, objects: list) -> None:
        """Скрытие unmatched слабых детекций после ассоциации.

        При пониженном пороге детекция отдаёт в трекер больше кандидатов,
        но unmatched ниже TRACK_HIGH (0.5) — «шум»: спавнить треки они не
        могут и в кадре не видны; трекер их использует только для
        удержания ID. Lost-треки (TRACKER_COAST) имеют track_id — видны.
        """
        if self._tracking_conf and self._tracker is not None:
            objects[:] = [o for o in objects
                          if o.get('track_id') is not None]

    def _update_fps(self) -> None:
        """Обновление скользящего FPS (окно 2 секунды)."""
        now = time.monotonic()
        self._fps_counter.append(now)
        cutoff = now - 2.0
        self._fps_counter = [t for t in self._fps_counter if t > cutoff]
        self._fps = len(self._fps_counter) / 2.0 if len(self._fps_counter) > 1 else 0.0

    @property
    def source_name(self) -> str:
        """Имя активного источника изображения (для UI и диагностики)."""
        return self._cam.name if self._cam is not None else ''

    @property
    def rotation(self) -> int:
        """Текущий поворот кадра в градусах (0/90/180/270)."""
        return self._rotation

    @property
    def flip(self) -> str:
        """Текущее отражение кадра: ''/h/v/hv."""
        return self._flip

    @property
    def tuner(self) -> ImageTuner:
        """Тюнер изображения (живые настройки WB/цвета/AE).

        Создаётся лениво: HTTP-сервер стартует раньше цикла камеры и может
        запросить настройки до первого кадра.
        """
        if self._tuner is None:
            self._tuner = ImageTuner()
        return self._tuner

    def raw_jpeg(self) -> bytes | None:
        """JPEG кадра БЕЗ цветокоррекции, шума и резкости (для сравнения).

        Каждый вызов продлевает окно, в котором цикл захвата держит копию:
        лишних копий кадра нет, пока превью «оригинал» не открыто.
        """
        self._raw_until = time.monotonic() + 3.0
        raw = self._raw_frame
        if raw is None:
            return None
        ok, jpeg = cv2.imencode(
            '.jpg', raw, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
        return jpeg.tobytes() if ok else None

    def stop(self) -> None:
        """Сигнал на остановку цикла."""
        self._running = False

    def _cleanup(self) -> None:
        """Очистка ресурсов (закрытие камеры)."""
        if self._cam is not None:
            self._cam.close()

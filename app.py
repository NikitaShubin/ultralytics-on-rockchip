"""Flask HTTP сервер: /frame, /objects, /reload, /test эндпоинты."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from flask import Flask, Response, request

import camera_control
import model_control
from camera_source import _make_no_cam_placeholder
from detector_frame import objects_to_api
from env_file import update_env
from image_tuning import ImageSettings, apply_updates, controls_document

if TYPE_CHECKING:
    from config import Config
    from detector_frame import DetectorFrame
    from pipeline import Pipeline
    from video_loop import VideoLoop

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
TEMPLATES = HERE / 'templates'


def _read_template(name: str) -> str:
    path = TEMPLATES / name
    return path.read_text(encoding='utf-8') if path.exists() else ''


TEST_DIR = HERE / 'test'

# Время старта процесса: UI по его смене понимает, что перезапуск (выбор
# камеры через os.execv) завершился, и перезагружает страницу.
PROCESS_START = time.time()

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def _is_image(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


def _make_filename(stem: str, ext: str) -> str:
    """Генерация уникального имени файла в TEST_DIR."""
    name = f'{stem}{ext}'
    if not (TEST_DIR / name).exists():
        return name
    for i in range(1, 100):
        name = f'{stem}_{i}{ext}'
        if not (TEST_DIR / name).exists():
            return name
    return f'{stem}_{int(time.time())}{ext}'


def _serve_image(path: Path, mimetype: str | None = None, quality: int = 90) -> Response | tuple[str, int]:
    img = cv2.imread(str(path))
    if img is None:
        return 'image not found', 404
    if mimetype is None:
        ext = path.suffix.lower()
        mimetype = {
            '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.bmp': 'image/bmp',
            '.webp': 'image/webp',
        }.get(ext, 'image/jpeg')
    _ret, buf = cv2.imencode(
        '.jpg',
        img,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    return Response(
        buf.tobytes(),
        mimetype='image/jpeg',
        headers={'Cache-Control': 'no-cache'},
    )


def _register_test_routes(app: Flask, config: Config, pipeline: Pipeline) -> None:
    """Регистрация тестовых маршрутов (/test, /test/images, /process)."""

    @app.route('/test')
    def test_page() -> str:
        return _read_template('test.html') or 'Test page not available'

    @app.route('/test/images')
    def test_images() -> list[dict]:
        entries: list[dict] = []
        if TEST_DIR.is_dir():
            for p in sorted(TEST_DIR.iterdir()):
                if _is_image(p.name) and '_pred' not in p.name:
                    entries.append({
                        'name': p.name,
                        'url': f'/test/images/{p.name}',
                    })
        return entries

    @app.route('/test/images/<name>')
    def test_image(name: str) -> Response | tuple[str, int]:
        safe = Path(name).name
        path = TEST_DIR / safe
        if not path.is_file() or not _is_image(safe):
            return 'not found', 404
        return _serve_image(path)

    @app.route('/test/upload', methods=['POST'])
    def test_upload() -> tuple[str, int] | Response:
        file = request.files.get('image')
        if file is None:
            return 'No image provided', 400
        original_name = Path(file.filename or 'image.jpg').stem
        ext = Path(file.filename or 'image.jpg').suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            ext = '.jpg'
        safe_name = _make_filename(original_name, ext)
        dest = TEST_DIR / safe_name
        file.save(str(dest))
        log.info('saved test image: %s', safe_name)
        return Response(safe_name, mimetype='text/plain')

    @app.route('/test/images/<name>', methods=['DELETE'])
    def test_delete(name: str) -> tuple[str, int]:
        safe = Path(name).name
        path = TEST_DIR / safe
        if not path.is_file() or not _is_image(safe):
            return 'not found', 404
        path.unlink()
        log.info('deleted test image: %s', safe)
        return 'OK', 200

    @app.route('/process', methods=['POST'])
    def process_upload() -> Response | tuple[str, int]:
        file = request.files.get('image')
        if file is None:
            return 'No image provided', 400
        img = cv2.imdecode(
            np.frombuffer(file.read(), np.uint8),
            cv2.IMREAD_COLOR,
        )
        if img is None:
            return 'Invalid image', 400
        result = pipeline.process(img)
        _ret, buf = cv2.imencode(
            '.jpg',
            result,
            [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality],
        )
        if not _ret:
            return 'encode failed', 500
        return Response(
            buf.tobytes(),
            mimetype='image/jpeg',
            headers={'Cache-Control': 'no-cache, no-store, must-revalidate'},
        )


def create_app(
    config: Config,
    pipeline: Pipeline,
    loop: VideoLoop | None = None,
    ws_port: int = 5001,
) -> Flask:
    """Создание и настройка Flask приложения."""
    app = Flask(__name__)
    # Шаблоны смонтированы в контейнер (./templates), поэтому перечитываем их
    # при изменении файла: иначе правка UI не видна до перезапуска процесса
    # (Jinja кеширует скомпилированный шаблон при debug=False).
    app.config['TEMPLATES_AUTO_RELOAD'] = True
    _last_objects: list[dict] = []
    _last_jpeg: bytes | None = None
    _last_fps: float = 0.0
    _last_frame_id: int = -1
    _last_frame_time: float = 0.0

    mask_format = config.mask_format.value
    if loop is not None:

        def _on_frame(frame: DetectorFrame) -> None:
            nonlocal _last_objects, _last_jpeg, _last_fps, _last_frame_id, _last_frame_time
            _last_objects = objects_to_api(frame.objects, mask_format)
            _last_jpeg = frame.jpeg
            _last_fps = frame.fps
            _last_frame_id = frame.frame_id
            _last_frame_time = time.time()

        loop.register_consumer(_on_frame)

    @app.route('/')
    def index() -> tuple[str, int]:
        html = _read_template('index.html') or 'UI not available'
        html = html.replace('__WS_PORT__', str(ws_port))
        return html, 200

    @app.route('/frame')
    def frame() -> Response:
        nonlocal _last_jpeg, _last_frame_id, _last_frame_time
        # `?raw=1` — кадр до цветокоррекции/шума/резкости: меню настроек
        # показывает его рядом с обработанным, чтобы видеть вклад эффектов.
        if loop is not None and request.args.get('raw'):
            raw = loop.raw_jpeg()
            if raw is not None:
                return Response(raw, mimetype='image/jpeg', headers={
                    'Cache-Control': 'no-cache, no-store, must-revalidate',
                    'X-Frame-Id': str(_last_frame_id),
                    'X-Frame-Raw': '1',
                })
        if _last_jpeg is None:
            return Response(_make_no_cam_placeholder(), mimetype='image/jpeg')
        headers = {
            'Cache-Control': 'no-cache, no-store, must-revalidate',
            'X-Frame-Id': str(_last_frame_id),
        }
        if time.time() - _last_frame_time > 2.0:
            headers['X-Frame-Stale'] = '1'
        return Response(_last_jpeg, mimetype='image/jpeg', headers=headers)

    @app.route('/objects')
    def objects() -> dict:
        nonlocal _last_frame_time
        stale = time.time() - _last_frame_time > 2.0
        return {
            'objects': _last_objects,
            'count': len(_last_objects),
            'fps': _last_fps,
            'frame_id': _last_frame_id,
            'model': pipeline.model_name,
            'quantize': pipeline.quantize or 'fp16',
            'stale': stale,
            'started_at': PROCESS_START,
            'source': loop.source_name if loop is not None else '',
            'rotation': loop.rotation if loop is not None else config.cam_rotate,
            'flip': loop.flip if loop is not None else config.cam_flip,
        }

    @app.route('/settings')
    def settings() -> dict:
        """Всё для меню настроек: камеры, модели, ориентация и изображение."""
        active_source = loop.source_name if loop is not None else ''
        cameras = camera_control.list_cameras(config, active_source=active_source)
        models = model_control.list_models(config)
        tuner = loop.tuner if loop is not None else None
        image = (tuner.settings if tuner is not None
                 else ImageSettings.from_env())
        wb_gains = tuner.wb_info() if tuner is not None else (1.0, 1.0, 1.0)
        return {
            'cameras': cameras['cameras'],
            'camera': cameras['current'],
            'active': active_source,
            'writable': cameras.get('writable', True),
            'models': models['models'],
            'model': models['current'],
            'rotation': loop.rotation if loop is not None else config.cam_rotate,
            'flip': loop.flip if loop is not None else config.cam_flip,
            'image': image.values(),
            'image_controls': controls_document(),
            'wb_gains': {'r': wb_gains[0], 'g': wb_gains[1], 'b': wb_gains[2]},
            'started_at': PROCESS_START,
        }

    @app.route('/settings', methods=['POST'])
    def save_settings() -> dict | tuple[dict, int]:
        """Применить меню настроек: изображение — вживую, остальное — restart."""
        payload = request.get_json(silent=True) or request.form
        updates: dict[str, str] = {}
        needs_restart = False
        image_applied = False
        applied_image = None
        tuner = loop.tuner if loop is not None else None

        # Изображение сначала проверяем целиком, но НЕ применяем: если ниже
        # окажется ошибка в камере/модели, ответ 400 не должен оставить
        # полуприменённое состояние.
        image_payload = payload.get('image')
        if isinstance(image_payload, dict) and image_payload:
            if tuner is None:
                return {'ok': False, 'error': 'тюнер изображения не запущен'}, 409
            applied_image, image_env, error = apply_updates(
                tuner.settings, image_payload)
            if applied_image is None:
                return {'ok': False, 'error': error or 'неверные настройки'}, 400
            updates.update(image_env)
            image_applied = True

        camera = payload.get('camera')
        if camera is not None and str(camera).strip():
            choice = str(camera).strip()
            parsed = camera_control.parse_choice(choice)
            if parsed is None:
                return {'ok': False, 'error': f'неизвестный источник: {choice}'}, 400
            if not camera_control.validate_choice(*parsed):
                return {'ok': False, 'error': f'источник недоступен: {choice}'}, 400
            updates.update(camera_control.choice_to_env(*parsed))
            needs_restart = True

        if 'rotation' in payload:
            try:
                deg = int(payload.get('rotation')) % 360
            except (TypeError, ValueError):
                return {'ok': False, 'error': 'угол должен быть целым числом'}, 400
            if deg not in camera_control.ROTATIONS:
                return {'ok': False, 'error': 'угол должен быть кратен 90°'}, 400
            updates['CAM_ROTATE'] = str(deg)
            needs_restart = True

        if 'flip' in payload:
            try:
                flip = camera_control.normalize_flip(payload.get('flip'))
            except ValueError as exc:
                return {'ok': False, 'error': str(exc)}, 400
            updates['CAM_FLIP'] = flip
            needs_restart = True

        model_id = payload.get('model')
        if model_id is not None and str(model_id).strip():
            try:
                updates.update(model_control.model_env(
                    str(model_id).strip(),
                    str(payload.get('quant') or ''),
                ))
            except ValueError as exc:
                return {'ok': False, 'error': str(exc)}, 400
            needs_restart = True

        if not updates:
            return {'ok': True, 'restart': False, 'env': {}}
        try:
            update_env(updates)
        except OSError as exc:
            log.exception('не удалось сохранить настройки')
            return {
                'ok': False,
                'error': f'не удалось записать {camera_control.env_file_path()}: {exc}',
            }, 500
        if image_applied and tuner is not None and applied_image is not None:
            tuner.set_settings(applied_image)
        os.environ.update(updates)
        log.info('настройки: %s', updates)
        result = {
            'ok': True,
            'restart': needs_restart,
            'env': updates,
            'image': applied_image.values() if applied_image is not None else None,
            'rotation': int(updates.get('CAM_ROTATE', config.cam_rotate)),
            'flip': updates.get('CAM_FLIP', config.cam_flip),
        }
        if not needs_restart:
            if image_applied and tuner is not None:
                gains = tuner.wb_info()
                result['wb_gains'] = {'r': gains[0], 'g': gains[1], 'b': gains[2]}
            return result
        camera_control.schedule_restart()
        return result

    @app.route('/cameras')
    def cameras() -> dict:
        """Все обнаруженные камеры + текущий выбор (для выпадающего списка)."""
        data = camera_control.list_cameras(
            config,
            active_source=loop.source_name if loop is not None else '',
        )
        data['rotation'] = loop.rotation if loop is not None else config.cam_rotate
        data['flip'] = loop.flip if loop is not None else config.cam_flip
        return data

    @app.route('/camera', methods=['POST'])
    def set_camera() -> dict | tuple[dict, int]:
        """Сохранить выбор камеры в .env и перезапустить процесс."""
        payload = request.get_json(silent=True) or request.form
        choice = str(payload.get('id') or payload.get('camera') or '').strip()
        parsed = camera_control.parse_choice(choice)
        if parsed is None:
            return {'ok': False, 'error': 'неизвестный источник'}, 400
        if not camera_control.validate_choice(*parsed):
            return {'ok': False, 'error': f'источник недоступен: {choice}'}, 400
        try:
            updates = camera_control.apply_choice(*parsed)
        except OSError as exc:
            log.exception('не удалось сохранить выбор камеры')
            return {
                'ok': False,
                'error': f'не удалось записать {camera_control.env_file_path()}: {exc}',
            }, 500
        log.info('выбор камеры: %s (записано в .env: %s)', choice, updates)
        camera_control.schedule_restart()
        return {'ok': True, 'restart': True, 'env': updates}

    @app.route('/rotation', methods=['POST'])
    def set_rotation() -> dict | tuple[dict, int]:
        """Сохранить поворот кадра в .env и перезапустить процесс."""
        payload = request.get_json(silent=True) or request.form
        raw = payload.get('deg', payload.get('rotation'))
        try:
            deg = int(raw) % 360
        except (TypeError, ValueError):
            return {'ok': False, 'error': 'угол должен быть целым числом'}, 400
        if deg not in camera_control.ROTATIONS:
            return {'ok': False, 'error': 'угол должен быть кратен 90°'}, 400
        try:
            updates = camera_control.save_rotation(deg)
        except OSError as exc:
            log.exception('не удалось сохранить поворот кадра')
            return {
                'ok': False,
                'error': f'не удалось записать {camera_control.env_file_path()}: {exc}',
            }, 500
        log.info('поворот кадра: %d° (записано в .env: %s)', deg, updates)
        camera_control.schedule_restart()
        return {
            'ok': True,
            'restart': True,
            'rotation': deg,
            'env': updates,
        }

    @app.route('/reload')
    def reload_pipeline() -> tuple[str, int]:
        try:
            from config import Backend
            model_name = request.args.get('model', '')
            backend_str = request.args.get('backend', '')
            backend = Backend(backend_str) if backend_str else None
            pipeline.reload(model_name=model_name, backend=backend.value if backend else None)
        except Exception as e:
            log.exception('reload failed')
            return f'FAIL: {e}', 500
        else:
            return 'OK', 200

    if config.test_mode:
        _register_test_routes(app, config, pipeline)

    return app

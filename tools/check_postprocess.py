#!/usr/bin/env python3
"""Поиск УСТАРЕВШИХ постпроцессов в кеше моделей и в `model/`.

Зачем: сгенерированный постпроцесс лежит рядом с моделью (`cache/<имя>/`
или `model/postprocess.py`) и переживает обновление образа/кода — кэш
монтируется с хоста. Если он сгенерирован старой версией конвертера,
поведение сервиса отличается от свежей сборки, хотя код и образ те же.
Именно так «одна и та же yolo26n-seg» рисовала маски по-разному на двух
платах: старый шаблон (до 96ca193, 2026-10-22) ужимал маску из letterbox
в кадр и обрезал её рамкой bbox → сегменты сплюснуты по вертикали, сдвинуты
вверх и «коротки» снизу, хотя bbox правильный.

Проверки (по тексту файла, без numpy и без запуска модели):
  * сегментация: старый признак `mask_crop[by1:by2` и отсутствие
    letterbox-aware вырезки `pad_top:pad_top + crop_h`;
  * отсутствие `{{...}}`-плейсхолдеров (недоделанная подстановка шаблона).

Запуск на хосте:  make pp-check   (или python3 tools/check_postprocess.py)
Код возврата: 0 — всё свежее, 1 — найден хотя бы один устаревший файл.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGETS = [ROOT / 'model', ROOT / 'cache']

OLD_SEG_MARKERS = ('mask_crop[by1:by2',)
NEW_SEG_MARKER = 'pad_top:pad_top + crop_h'


def find_postprocesses() -> list[Path]:
    """Все постпроцессы в model/ и cache/ (имена бывают разные)."""
    found: list[Path] = []
    for base in TARGETS:
        if not base.is_dir():
            continue
        found.extend(sorted(p for p in base.rglob('*postprocess*.py') if p.is_file()))
    return found


def check(path: Path) -> list[str]:
    """Список проблем файла (пусто — файл свежий)."""
    try:
        source = path.read_text(encoding='utf-8', errors='ignore')
    except OSError as exc:
        return [f'не читается: {exc}']

    problems: list[str] = []
    is_segment = 'masks_160' in source or 'segmentation' in source
    if is_segment:
        old = next((m for m in OLD_SEG_MARKERS if m in source), None)
        if old:
            problems.append(
                'старый конвертер: маска ужимается из letterbox в кадр и '
                'обрезается по bbox (сегменты сплюснуты/сдвинуты)')
        elif NEW_SEG_MARKER not in source:
            problems.append('нет letterbox-aware вырезки маски — версия неизвестна')

    if '{{' in source:
        problems.append('остались плейсхолдеры {{...}} — генерация не завершена')
    return problems


def main() -> int:
    files = find_postprocesses()
    if not files:
        print('постпроцессов не найдено (нет model/ и cache/)')
        return 0

    stale = 0
    for path in files:
        problems = check(path)
        try:
            rel = path.relative_to(ROOT)
        except ValueError:
            rel = path
        if problems:
            stale += 1
            print(f'УСТАРЕЛ  {rel}')
            for problem in problems:
                print(f'          {problem}')
        else:
            print(f'ок        {rel}')

    print()
    if stale:
        print(f'итог: устаревших {stale} из {len(files)} — перегенерировать: '
              './deploy.sh <модель> (или make bench-model M=<модель>)')
        return 1
    print(f'итог: все {len(files)} постпроцессов свежие')
    return 0


if __name__ == '__main__':
    sys.exit(main())

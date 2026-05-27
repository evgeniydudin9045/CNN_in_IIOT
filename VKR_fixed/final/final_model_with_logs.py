"""
DEPRECATED — оставлено для обратной совместимости.

Раньше это был основной скрипт обучения. Сейчас вся методологически
исправленная логика собрана в одном месте: ../pipeline.py
(time-based split, корректное окно, class_weight, per-class метрики,
EarlyStopping, фикс сидов, корректная агрегация SHAP, и т.д.).

Запуск:
    python pipeline.py --num-samples 10000 --epochs 15
"""

from __future__ import annotations

import os
import sys

# Поднимаемся в каталог проекта, чтобы импортировать pipeline.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from pipeline import main  # noqa: E402

if __name__ == '__main__':
    main()

"""
Генератор синтетических IIoT-данных.

В отличие от исходной версии, аномалии генерируются КАК ЭПИЗОДЫ —
непрерывные интервалы из десятков точек подряд, в течение которых
к одному и тому же набору сенсорных каналов добавляется характерное
смещение. Это:

  1) физически реалистичнее: реальные неисправности длятся не одну
     минуту, а минуты/часы;
  2) делает задачу классификации по скользящему окну РЕШАЕМОЙ —
     в окне 60 точек оказывается достаточно подряд идущих аномальных
     значений, чтобы модель могла выучить паттерн.

Используется единый источник истины для логики аномалий — этот модуль.
Все скрипты пайплайна импортируют generate_iiot_data() отсюда.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

FEATURE_COLS = ['temperature', 'pressure', 'vibration', 'current', 'voltage', 'rpm']
FAULT_TYPES = ['Overheat', 'Leak', 'ShortCircuit']
ALL_CLASSES = ['None'] + FAULT_TYPES

# Базовая статистика каналов (μ, σ) — используется и для документации
SENSOR_STATS = {
    'temperature': ('normal', 75.0, 10.0),
    'pressure':    ('normal', 5.0, 1.0),
    'vibration':   ('exponential', 5.0, None),
    'current':     ('normal', 50.0, 15.0),
    'voltage':     ('normal', 220.0, 5.0),
    'rpm':         ('normal', 1500.0, 300.0),
}


def _baseline(num_samples: int, rng: np.random.Generator) -> dict:
    return {
        'temperature': rng.normal(75.0, 10.0, num_samples),
        'pressure':    rng.normal(5.0, 1.0, num_samples),
        'vibration':   rng.exponential(5.0, num_samples),
        'current':     rng.normal(50.0, 15.0, num_samples),
        'voltage':     rng.normal(220.0, 5.0, num_samples),
        'rpm':         rng.normal(1500.0, 300.0, num_samples),
    }


def _apply_fault(data: dict, idx: int, fault_type: str, rng: np.random.Generator) -> None:
    """Накладывает физически осмысленное искажение каналов для одного шага.

    Логика согласована между всеми сценариями (нет расхождений между
    data_generator и основным пайплайном, как было в исходной версии).
    """
    if fault_type == 'Overheat':
        data['temperature'][idx] += rng.uniform(20.0, 40.0)
        data['vibration'][idx]   += rng.uniform(2.0, 5.0)
    elif fault_type == 'Leak':
        data['pressure'][idx]    -= rng.uniform(1.5, 3.0)
        data['vibration'][idx]   += rng.uniform(1.0, 3.0)
    elif fault_type == 'ShortCircuit':
        data['current'][idx]     += rng.uniform(25.0, 45.0)
        data['voltage'][idx]     -= rng.uniform(5.0, 12.0)
    else:
        raise ValueError(f"Unknown fault_type: {fault_type}")


def generate_iiot_data(
    num_samples: int = 10000,
    fault_fraction: float = 0.20,
    episode_min: int = 30,
    episode_max: int = 70,
    seed: int = 42,
    start_time: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Генерирует временной ряд из num_samples точек с эпизодами неисправностей.

    Parameters
    ----------
    num_samples : общее число шагов (по 1 минуте каждый).
    fault_fraction : целевая доля шагов, попавших в эпизоды отказа (0–1).
    episode_min, episode_max : диапазон длины одного эпизода.
    seed : зерно для воспроизводимости (NumPy + python random).
    start_time : временная метка начала; по умолчанию 2024-01-01 00:00.

    Returns
    -------
    pd.DataFrame с колонками: timestamp, <6 каналов>, status, fault.
    """
    rng = np.random.default_rng(seed)
    py_random = random.Random(seed)

    start_time = start_time or datetime(2024, 1, 1)
    timestamps = [start_time + timedelta(minutes=i) for i in range(num_samples)]

    data = _baseline(num_samples, rng)
    fault = ['None'] * num_samples
    status = np.zeros(num_samples, dtype=np.int32)

    target_fault_points = int(num_samples * fault_fraction)
    placed = 0
    safety = 0
    max_safety = max(target_fault_points * 5, 1000)

    while placed < target_fault_points and safety < max_safety:
        safety += 1
        ep_len = py_random.randint(episode_min, episode_max)
        if ep_len >= num_samples:
            break
        start = py_random.randint(0, num_samples - ep_len - 1)
        # Не накладываем эпизоды друг на друга.
        if any(fault[i] != 'None' for i in range(start, start + ep_len)):
            continue
        ftype = py_random.choice(FAULT_TYPES)
        for i in range(start, start + ep_len):
            fault[i] = ftype
            status[i] = 1
            _apply_fault(data, i, ftype, rng)
        placed += ep_len

    df = pd.DataFrame({
        'timestamp': timestamps,
        **data,
        'status': status,
        'fault': fault,
    })
    return df


def fault_episode_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Возвращает сводку по эпизодам неисправностей (для отладки / отчёта)."""
    rows = []
    n = len(df)
    i = 0
    while i < n:
        f = df['fault'].iloc[i]
        if f == 'None':
            i += 1
            continue
        j = i
        while j < n and df['fault'].iloc[j] == f:
            j += 1
        rows.append({'fault': f, 'start': i, 'end': j - 1, 'length': j - i})
        i = j
    return pd.DataFrame(rows)


if __name__ == '__main__':
    df = generate_iiot_data(num_samples=10000)
    print(df.head())
    print()
    print('Class counts (per-step):')
    print(df['fault'].value_counts())
    print()
    print('Episodes summary:')
    eps = fault_episode_summary(df)
    print(eps.groupby('fault')['length'].agg(['count', 'mean', 'min', 'max']))

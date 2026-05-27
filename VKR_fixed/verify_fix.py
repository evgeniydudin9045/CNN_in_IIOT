"""
Диагностический скрипт A/B: «как было» vs «как стало».

НЕ использует TensorFlow — только sklearn. Цель — численно подтвердить,
что методологические исправления изменяют не только архитектуру кода,
но и результат: исходная схема даёт ВЫРОЖДЕННЫЙ predict-majority
классификатор, а новая — настоящую многоклассовую классификацию.

A («исходная схема»):
  - аномалии генерируются ПО ОДНОЙ ТОЧКЕ, как в final_model_*.py;
  - status входит в признаки;
  - окна формируются по всему ряду, потом random train/test split;
  - метка окна = статус НАИБОЛЕЕ ПОЗДНЕЙ точки (как в исходнике);
  - метрики: accuracy + F1 weighted (по умолчанию исходной ВКР).

B («исправленная схема»):
  - аномалии — эпизодами через generate_iiot_data();
  - status удалён;
  - time-based split до окон;
  - метка окна = мода в последней половине окна;
  - метрики: accuracy + F1 weighted + F1 macro + classification_report
    + confusion matrix.

Модели — простые: LogisticRegression и sklearn MLPClassifier.
Это специально: если даже на простых классификаторах схема A
даёт degenerate prediction (почти всё → None), значит проблема
именно в постановке, а не в мощности модели.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

from data_generator import FEATURE_COLS, generate_iiot_data

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# СХЕМА A: «ИСХОДНАЯ» — точечные аномалии + status + random window split
# ---------------------------------------------------------------------------

def generate_pointwise_data(num_samples: int = 5000, fault_p: float = 0.03, seed: int = 42):
    """Воспроизводит логику исходной final_model_with_logs.py."""
    rng = np.random.default_rng(seed)
    py_random = random.Random(seed)
    timestamps = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(num_samples)]
    data = {
        'temperature': rng.normal(75, 10, num_samples),
        'pressure':    rng.normal(5, 1.0, num_samples),
        'vibration':   rng.exponential(5, num_samples),
        'current':     rng.normal(50, 15, num_samples),
        'voltage':     rng.normal(220, 5, num_samples),
        'rpm':         rng.normal(1500, 300, num_samples),
        'status':      rng.choice([0, 1], num_samples, p=[1 - fault_p, fault_p]),
    }
    faults = []
    for i in range(num_samples):
        if data['status'][i] == 0:
            faults.append('None')
        else:
            f = py_random.choice(['Overheat', 'Leak', 'ShortCircuit'])
            faults.append(f)
            if f == 'Overheat':
                data['temperature'][i] += rng.uniform(30, 50)
            elif f == 'Leak':
                data['pressure'][i] -= rng.uniform(2, 4)
            else:
                data['current'][i] += rng.uniform(30, 50)
    df = pd.DataFrame({'timestamp': timestamps, **data, 'fault': faults})
    return df


def make_seq_window_label_last(X, y, ts):
    """Метка = статус ПОСЛЕ окна (как в исходнике: y[i+ts])."""
    Xs, ys = [], []
    for i in range(len(X) - ts):
        Xs.append(X[i:i + ts])
        ys.append(y[i + ts])
    return np.array(Xs), np.array(ys)


def schema_A(num_samples: int):
    df = generate_pointwise_data(num_samples)
    feat_cols = FEATURE_COLS + ['status']    # status включён, как в исходнике
    X_full = StandardScaler().fit_transform(df[feat_cols])
    le = LabelEncoder().fit(df['fault'])
    y_full = le.transform(df['fault'])

    X_seq, y_seq = make_seq_window_label_last(X_full, y_full, ts=60)
    # RANDOM split с stratify — точно так же, как в исходнике.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_seq, y_seq, test_size=0.2, stratify=y_seq, random_state=42
    )
    return X_tr, X_te, y_tr, y_te, le.classes_, df


# ---------------------------------------------------------------------------
# СХЕМА B: «ИСПРАВЛЕННАЯ» — эпизоды + time-based split + мода окна
# ---------------------------------------------------------------------------

def time_based_split_indices(n, train_frac=0.8):
    cut = int(n * train_frac)
    return cut


def make_seq_window_label_mode(X, y, ts):
    """Метка = мода во второй половине окна (исправленная постановка)."""
    half = ts // 2
    Xs, ys = [], []
    for i in range(len(X) - ts + 1):
        Xs.append(X[i:i + ts])
        recent = y[i + half: i + ts]
        vals, counts = np.unique(recent, return_counts=True)
        ys.append(int(vals[np.argmax(counts)]))
    return np.array(Xs), np.array(ys, dtype=np.int64)


def schema_B(num_samples: int):
    df = generate_iiot_data(num_samples=num_samples)
    feat_cols = FEATURE_COLS                  # status удалён
    cut = time_based_split_indices(len(df), 0.8)

    scaler = StandardScaler().fit(df.iloc[:cut][feat_cols])
    X_tr_full = scaler.transform(df.iloc[:cut][feat_cols])
    X_te_full = scaler.transform(df.iloc[cut:][feat_cols])

    le = LabelEncoder().fit(df['fault'])
    y_tr_full = le.transform(df.iloc[:cut]['fault'])
    y_te_full = le.transform(df.iloc[cut:]['fault'])

    X_tr, y_tr = make_seq_window_label_mode(X_tr_full, y_tr_full, ts=60)
    X_te, y_te = make_seq_window_label_mode(X_te_full, y_te_full, ts=60)
    return X_tr, X_te, y_tr, y_te, le.classes_, df


# ---------------------------------------------------------------------------
# Обучение и оценка
# ---------------------------------------------------------------------------

def fit_and_eval(name, model, X_tr, y_tr, X_te, y_te, label_names, use_class_weight=False):
    # sklearn-классификаторы хотят 2D: расплющим окна.
    X_tr_flat = X_tr.reshape(len(X_tr), -1)
    X_te_flat = X_te.reshape(len(X_te), -1)

    fit_kwargs = {}
    if use_class_weight and hasattr(model, 'class_weight'):
        # для LogisticRegression
        pass  # выставляется через конструктор

    model.fit(X_tr_flat, y_tr)
    pred = model.predict(X_te_flat)
    acc = accuracy_score(y_te, pred)
    f1_w = f1_score(y_te, pred, average='weighted', zero_division=0)
    f1_m = f1_score(y_te, pred, average='macro', zero_division=0)
    rep = classification_report(
        y_te, pred,
        labels=list(range(len(label_names))),
        target_names=list(label_names),
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_te, pred, labels=list(range(len(label_names))))
    return {
        'name': name,
        'accuracy': acc,
        'f1_weighted': f1_w,
        'f1_macro': f1_m,
        'classification_report': rep,
        'confusion_matrix': cm,
    }


def print_schema_results(title: str, label_names, results, df):
    print('=' * 78)
    print(f' {title} ')
    print('=' * 78)
    n_total = len(df)
    print(f' n_total_points={n_total}')
    print(f' fault dist (per-step):  {df["fault"].value_counts().to_dict()}')
    print()

    for r in results:
        print(f' [{r["name"]}]  acc={r["accuracy"]:.4f}   '
              f'F1_weighted={r["f1_weighted"]:.4f}   F1_macro={r["f1_macro"]:.4f}')
        print('   classification_report (per-class):')
        rep = r['classification_report']
        for lbl in label_names:
            row = rep.get(lbl, {})
            print(f'     {lbl:<14} '
                  f'precision={row.get("precision", 0):.3f}  '
                  f'recall={row.get("recall", 0):.3f}    '
                  f'f1={row.get("f1-score", 0):.3f}    '
                  f'support={int(row.get("support", 0))}')
        print('   confusion matrix (rows=true, cols=pred):')
        cm = r['confusion_matrix']
        header = '            ' + ''.join(f'{n:>14}' for n in label_names)
        print('  ', header)
        for i, n in enumerate(label_names):
            row = cm[i]
            print(f'    {n:<10}' + ''.join(f'{v:>14}' for v in row))
        print()


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--num-samples', type=int, default=5000)
    p.add_argument('--out', type=str, default='results/verify_fix.json')
    return p.parse_args()


def plot_cm_grid(results_a, results_b, label_names_a, label_names_b, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    pairs = [
        (results_a[0], label_names_a, axes[0, 0], 'A · LogReg (orig schema)'),
        (results_a[1], label_names_a, axes[0, 1], 'A · MLP (orig schema)'),
        (results_b[0], label_names_b, axes[1, 0], 'B · LogReg (fixed schema)'),
        (results_b[1], label_names_b, axes[1, 1], 'B · MLP (fixed schema)'),
    ]
    for r, names, ax, title in pairs:
        cm = np.array(r['confusion_matrix'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=list(names), yticklabels=list(names))
        ax.set_xlabel('predicted')
        ax.set_ylabel('true')
        ax.set_title(f'{title}\nacc={r["accuracy"]:.3f}  '
                     f'F1w={r["f1_weighted"]:.3f}  F1m={r["f1_macro"]:.3f}')
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def serialize(d):
    """Преобразует numpy-объекты в JSON-сериализуемые."""
    if isinstance(d, dict):
        return {k: serialize(v) for k, v in d.items()}
    if isinstance(d, list):
        return [serialize(x) for x in d]
    if isinstance(d, np.ndarray):
        return d.tolist()
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.floating,)):
        return float(d)
    return d


def main():
    args = parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # ----- Схема A -----
    print(f'Генерация схемы A (исходная, точечные аномалии)... n={args.num_samples}')
    X_tr_a, X_te_a, y_tr_a, y_te_a, classes_a, df_a = schema_A(args.num_samples)
    print(f'  windows: train={X_tr_a.shape}, test={X_te_a.shape}')
    print(f'  test label distribution: {dict(zip(*np.unique(y_te_a, return_counts=True)))}')
    print()

    results_A = [
        fit_and_eval('LogReg-A',
                     LogisticRegression(max_iter=400, n_jobs=-1, random_state=SEED),
                     X_tr_a, y_tr_a, X_te_a, y_te_a, list(classes_a)),
        fit_and_eval('MLP-A',
                     MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=80,
                                   random_state=SEED, early_stopping=True),
                     X_tr_a, y_tr_a, X_te_a, y_te_a, list(classes_a)),
    ]

    print_schema_results('SCHEMA A — исходная (точечные аномалии, random split, status в X)',
                         list(classes_a), results_A, df_a)

    # ----- Схема B -----
    print(f'Генерация схемы B (исправленная, эпизоды + time-based split)...')
    X_tr_b, X_te_b, y_tr_b, y_te_b, classes_b, df_b = schema_B(args.num_samples)
    print(f'  windows: train={X_tr_b.shape}, test={X_te_b.shape}')
    print(f'  test label distribution: {dict(zip(*np.unique(y_te_b, return_counts=True)))}')
    print()

    results_B = [
        fit_and_eval('LogReg-B',
                     LogisticRegression(max_iter=400, n_jobs=-1,
                                        class_weight='balanced', random_state=SEED),
                     X_tr_b, y_tr_b, X_te_b, y_te_b, list(classes_b)),
        fit_and_eval('MLP-B',
                     MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=80,
                                   random_state=SEED, early_stopping=True),
                     X_tr_b, y_tr_b, X_te_b, y_te_b, list(classes_b)),
    ]

    print_schema_results('SCHEMA B — исправленная (эпизоды, time-based split, без status)',
                         list(classes_b), results_B, df_b)

    # ----- Сводный вывод -----
    print('=' * 78)
    print(' ИТОГ — F1-macro (главная метрика для несбалансированных классов)')
    print('=' * 78)
    for r in results_A:
        print(f'  A  {r["name"]:<10}  F1_macro={r["f1_macro"]:.4f}  '
              f'(acc={r["accuracy"]:.4f}, F1_weighted={r["f1_weighted"]:.4f})')
    for r in results_B:
        print(f'  B  {r["name"]:<10}  F1_macro={r["f1_macro"]:.4f}  '
              f'(acc={r["accuracy"]:.4f}, F1_weighted={r["f1_weighted"]:.4f})')
    print()

    cm_path = out.parent / 'verify_fix_cm.png'
    plot_cm_grid(results_A, results_B, classes_a, classes_b, cm_path)
    print(f'PNG с confusion matrix: {cm_path.resolve()}')

    payload = {
        'schema_A': {'classes': list(classes_a), 'results': results_A},
        'schema_B': {'classes': list(classes_b), 'results': results_B},
    }
    with open(out, 'w') as f:
        json.dump(serialize(payload), f, indent=2, ensure_ascii=False)
    print(f'JSON сохранён: {out.resolve()}')


if __name__ == '__main__':
    main()

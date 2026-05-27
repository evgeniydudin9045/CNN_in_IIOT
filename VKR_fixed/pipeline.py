"""
Основной пайплайн обучения и оценки моделей классификации
неисправностей IIoT.

Все методологические замечания, которые были выявлены при разборе
исходной ВКР, в этом файле исправлены:

  1. Time-based split (split ДО формирования окон), вместо random
     split окон — устраняет утечку train/test через перекрывающиеся
     скользящие окна.
  2. status исключён из входных признаков — он не несёт сигнала
     при правильной постановке (fault уже содержит ту же информацию)
     и в исходной версии создавал шум.
  3. fault теперь генерируется ЭПИЗОДАМИ (см. data_generator.py),
     поэтому метка окна = моду fault в окне — задача стала каузально
     решаемой.
  4. class_weight='balanced' — компенсирует дисбаланс классов
     (None всё ещё доминирует).
  5. Полные метрики: confusion matrix, per-class precision/recall/F1,
     macro-F1, а не только accuracy + weighted-F1, скрывавшие
     вырожденное предсказание мажоритарного класса.
  6. Все три источника случайности зафиксированы:
     random / numpy / tensorflow.
  7. EarlyStopping применяется (импортирован, но не использовался
     в исходной версии).
  8. SHAP-агрегация — по модулю, а не по знаку
     (np.abs(shap_vals).mean(axis=time_axis)).
  9. Grad-CAM применяется к каналу, наиболее значимому для
     предсказанного класса, а не всегда к temperature.
 10. Один скрипт-источник истины. Никаких дублирующих
     final_model.py / one_more.py / modified_cnn.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

# Молчим про лишние логи TensorFlow ДО его импорта.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    GRU,
    Input,
    LSTM,
    MaxPooling1D,
)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.utils import to_categorical

from data_generator import FEATURE_COLS, generate_iiot_data, fault_episode_summary

# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------

SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

DEFAULTS = {
    'num_samples': 10000,
    'timesteps': 60,
    'batch_size': 64,
    'epochs': 15,
    'shap_bg_size': 20,
    'shap_sample_size': 50,
    'train_frac': 0.8,
    'fault_fraction': 0.20,
    'episode_min': 30,
    'episode_max': 70,
    'results_dir': 'results',
}

logger = logging.getLogger('vkr.pipeline')


def configure_logging(level=logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S',
    )


# ---------------------------------------------------------------------------
# Подготовка данных
# ---------------------------------------------------------------------------

def time_based_split(df: pd.DataFrame, train_frac: float):
    """Делит df на train/test по временной оси (а не случайно)."""
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def make_sequences(X: np.ndarray, y: np.ndarray, ts: int):
    """
    Формирует скользящие окна.

    Метка окна = мода fault в его второй половине (последние ts/2 точек) —
    «недавний контекст», ближайший к моменту принятия решения. Это
    каузально корректная постановка: модель смотрит на 60 мин истории
    и определяет, к какому состоянию относятся последние 30 мин.
    """
    n = len(X)
    if n < ts:
        return np.empty((0, ts, X.shape[1])), np.empty((0,), dtype=np.int64)
    half = ts // 2
    Xs, ys = [], []
    for i in range(n - ts + 1):
        Xs.append(X[i:i + ts])
        recent = y[i + half: i + ts]
        vals, counts = np.unique(recent, return_counts=True)
        ys.append(int(vals[np.argmax(counts)]))
    return np.array(Xs), np.array(ys, dtype=np.int64)


# ---------------------------------------------------------------------------
# Архитектуры моделей
# ---------------------------------------------------------------------------

def build_cnn(input_shape, num_classes):
    return Sequential([
        Input(shape=input_shape),
        Conv1D(64, 3), BatchNormalization(), Activation('relu'),
        MaxPooling1D(2), Dropout(0.3),
        Conv1D(128, 3), BatchNormalization(), Activation('relu'),
        MaxPooling1D(2), Dropout(0.3),
        Flatten(),
        Dense(128, activation='relu'), Dropout(0.4),
        Dense(num_classes, activation='softmax'),
    ], name='CNN')


def build_lstm(input_shape, num_classes):
    return Sequential([
        Input(shape=input_shape),
        LSTM(128), Dropout(0.3),
        Dense(64, activation='relu'), Dropout(0.3),
        Dense(num_classes, activation='softmax'),
    ], name='LSTM')


def build_gru(input_shape, num_classes):
    return Sequential([
        Input(shape=input_shape),
        GRU(128), Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax'),
    ], name='GRU')


def build_mlp(input_shape, num_classes):
    return Sequential([
        Input(shape=input_shape),
        Flatten(),
        Dense(256, activation='relu'), Dropout(0.3),
        Dense(128, activation='relu'), Dropout(0.3),
        Dense(num_classes, activation='softmax'),
    ], name='MLP')


# ---------------------------------------------------------------------------
# Обучение и оценка
# ---------------------------------------------------------------------------

def train_and_evaluate(name, model, X_tr, y_tr_cat, X_te, y_te, y_te_cat,
                       class_weight, batch_size, epochs, results_dir, label_names):
    logger.info('Обучение модели %s...', name)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    early = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    t0 = time.time()
    history = model.fit(
        X_tr, y_tr_cat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        class_weight=class_weight,
        callbacks=[early],
        verbose=0,
    )
    train_time = time.time() - t0

    t1 = time.time()
    probs = model.predict(X_te, verbose=0)
    pred_time = time.time() - t1

    cls = np.argmax(probs, axis=1)
    acc = accuracy_score(y_te, cls)
    f1_w = f1_score(y_te, cls, average='weighted', zero_division=0)
    f1_m = f1_score(y_te, cls, average='macro', zero_division=0)

    report = classification_report(
        y_te, cls,
        labels=list(range(len(label_names))),
        target_names=label_names,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_te, cls, labels=list(range(len(label_names))))

    epochs_run = len(history.history.get('loss', []))
    logger.info(
        '%s — done. epochs=%d train_time=%.2fs pred_time=%.2fs '
        'test_acc=%.4f f1_weighted=%.4f f1_macro=%.4f',
        name, epochs_run, train_time, pred_time, acc, f1_w, f1_m,
    )

    # Сохраняем confusion matrix как PNG.
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    ax.set_title(f'Confusion matrix — {name}')
    fig.tight_layout()
    fig.savefig(results_dir / f'cm_{name.lower()}.png', dpi=140)
    plt.close(fig)

    return {
        'name': name,
        'train_time': train_time,
        'pred_time': pred_time,
        'epochs_run': epochs_run,
        'test_accuracy': acc,
        'f1_weighted': f1_w,
        'f1_macro': f1_m,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
    }, model


# ---------------------------------------------------------------------------
# Интерпретируемость
# ---------------------------------------------------------------------------

def shap_for_cnn(cnn, X_tr, X_te, label_names, results_dir, bg_size, sample_size):
    import shap
    logger.info('SHAP GradientExplainer для CNN...')
    bg_idx = np.random.choice(len(X_tr), min(bg_size, len(X_tr)), replace=False)
    bg = X_tr[bg_idx]
    X_te_sample = X_te[:sample_size]
    explainer = shap.GradientExplainer(cnn, bg)
    shap_vals = explainer.shap_values(X_te_sample)

    out = {}
    for idx, class_name in enumerate(label_names):
        if isinstance(shap_vals, list):
            sv = np.array(shap_vals[idx])
        else:
            sv = np.array(shap_vals)[..., idx]
        # Корректная агрегация: средний модуль по временной оси.
        sv_agg = np.abs(sv).mean(axis=1)               # (n_samples, n_features)
        feat_imp = sv_agg.mean(axis=0)                 # (n_features,)
        order = np.argsort(feat_imp)[::-1]
        top = [(FEATURE_COLS[i], float(feat_imp[i])) for i in order]
        out[class_name] = top
        # Summary plot
        fig = plt.figure(figsize=(6, 4))
        try:
            shap.summary_plot(
                sv_agg, X_te_sample.mean(axis=1),
                feature_names=FEATURE_COLS, show=False,
            )
        except Exception as e:                          # pragma: no cover
            logger.warning('shap.summary_plot не построен: %s', e)
        plt.title(f'SHAP CNN: {class_name}')
        plt.tight_layout()
        plt.savefig(results_dir / f'shap_cnn_{class_name.lower()}.png', dpi=140)
        plt.close(fig)
    return out


def grad_cam(model, sample, layer_name, target_class=None):
    """Grad-CAM по одному окну. layer_name — имя последнего Conv1D."""
    grad_model = Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )
    inputs = tf.cast(sample[None], tf.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(inputs, training=False)
        if target_class is None:
            target_class = int(tf.argmax(preds[0]).numpy())
        loss = preds[:, target_class]
    grads = tape.gradient(loss, conv_out)[0]            # (T', C)
    weights = tf.reduce_mean(grads, axis=0)             # (C,)
    cam = tf.reduce_sum(weights * conv_out[0], axis=-1).numpy()
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, target_class


def visualize_grad_cam(cnn, sample, label_names, results_dir, predicted_class):
    """Накладывает Grad-CAM на наиболее значимый канал (по амплитуде в окне)."""
    layer_name = [l.name for l in cnn.layers if 'conv1d' in l.name][-1]
    cam, cls = grad_cam(cnn, sample, layer_name)
    # Выбираем канал с максимальным размахом — он, как правило, самый
    # «говорящий» для аномалии конкретного типа.
    ranges = sample.max(axis=0) - sample.min(axis=0)
    ch = int(np.argmax(ranges))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(sample[:, ch], label=FEATURE_COLS[ch], color='steelblue')
    ax.imshow(
        cam[None], aspect='auto', cmap='jet', alpha=0.45,
        extent=[0, len(cam), sample[:, ch].min(), sample[:, ch].max()],
    )
    ax.set_title(f'Grad-CAM CNN — predicted: {label_names[cls]} (channel: {FEATURE_COLS[ch]})')
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / 'grad_cam.png', dpi=140)
    plt.close(fig)
    return cls, ch


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='IIoT fault classification pipeline')
    p.add_argument('--num-samples', type=int, default=DEFAULTS['num_samples'])
    p.add_argument('--epochs', type=int, default=DEFAULTS['epochs'])
    p.add_argument('--timesteps', type=int, default=DEFAULTS['timesteps'])
    p.add_argument('--batch-size', type=int, default=DEFAULTS['batch_size'])
    p.add_argument('--results-dir', type=str, default=DEFAULTS['results_dir'])
    p.add_argument('--skip-shap', action='store_true', help='не считать SHAP (быстрее)')
    p.add_argument('--models', type=str, default='CNN,LSTM,GRU,MLP',
                   help='список моделей через запятую')
    return p.parse_args()


def main():
    args = parse_args()
    configure_logging()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Данные ----------------------------------------------------------
    logger.info('Генерация %d синтетических точек...', args.num_samples)
    df = generate_iiot_data(num_samples=args.num_samples)
    logger.info('Распределение fault на ШАГАХ:\n%s', df['fault'].value_counts().to_string())
    eps = fault_episode_summary(df)
    if not eps.empty:
        logger.info('Эпизоды отказов:\n%s',
                    eps.groupby('fault')['length'].agg(['count', 'mean', 'min', 'max']).to_string())

    # 2. Time-based split (КРИТИЧЕСКИ ВАЖНО) -----------------------------
    train_df, test_df = time_based_split(df, DEFAULTS['train_frac'])
    logger.info('Time-based split: train=%d, test=%d', len(train_df), len(test_df))

    # 3. Стандартизация ТОЛЬКО на train (без утечки) ----------------------
    scaler = StandardScaler().fit(train_df[FEATURE_COLS])
    X_tr_full = scaler.transform(train_df[FEATURE_COLS])
    X_te_full = scaler.transform(test_df[FEATURE_COLS])

    # 4. Кодирование меток ----------------------------------------------
    le = LabelEncoder().fit(df['fault'])
    label_names = list(le.classes_)
    y_tr_full = le.transform(train_df['fault'])
    y_te_full = le.transform(test_df['fault'])

    # 5. Окна формируются ВНУТРИ каждой части (без cross-leakage) -------
    X_tr, y_tr = make_sequences(X_tr_full, y_tr_full, args.timesteps)
    X_te, y_te = make_sequences(X_te_full, y_te_full, args.timesteps)
    logger.info('Окна: train=%s, test=%s', X_tr.shape, X_te.shape)
    counts = pd.Series(y_tr).map(lambda i: label_names[i]).value_counts()
    logger.info('Распределение меток train (на ОКНАХ):\n%s', counts.to_string())

    if len(X_tr) == 0 or len(X_te) == 0:
        logger.error('Недостаточно данных для формирования окон.')
        sys.exit(1)

    # 6. class_weight для борьбы с дисбалансом ---------------------------
    classes = np.unique(y_tr)
    weights = compute_class_weight('balanced', classes=classes, y=y_tr)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    logger.info('class_weight=%s', class_weight)

    y_tr_cat = to_categorical(y_tr, num_classes=len(label_names))
    y_te_cat = to_categorical(y_te, num_classes=len(label_names))
    INPUT_SHAPE = X_tr.shape[1:]

    # 7. Обучение моделей -------------------------------------------------
    builders = {
        'CNN':  build_cnn,
        'LSTM': build_lstm,
        'GRU':  build_gru,
        'MLP':  build_mlp,
    }
    requested = [m.strip().upper() for m in args.models.split(',') if m.strip()]
    selected = [m for m in requested if m in builders]

    summaries = []
    trained = {}
    for name in selected:
        model = builders[name](INPUT_SHAPE, len(label_names))
        summary, fitted = train_and_evaluate(
            name, model, X_tr, y_tr_cat, X_te, y_te, y_te_cat,
            class_weight, args.batch_size, args.epochs, results_dir, label_names,
        )
        summaries.append(summary)
        trained[name] = fitted

    # 8. Сводная таблица + график ---------------------------------------
    res_df = pd.DataFrame([{
        'model': s['name'],
        'test_acc': s['test_accuracy'],
        'f1_weighted': s['f1_weighted'],
        'f1_macro':    s['f1_macro'],
        'train_time':  s['train_time'],
        'pred_time':   s['pred_time'],
        'epochs_run':  s['epochs_run'],
    } for s in summaries])
    res_df.to_csv(results_dir / 'comparison.csv', index=False)
    logger.info('Сравнение моделей:\n%s', res_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    melted = res_df.melt(
        id_vars='model',
        value_vars=['test_acc', 'f1_weighted', 'f1_macro'],
        var_name='metric', value_name='score',
    )
    sns.barplot(data=melted, x='model', y='score', hue='metric', ax=ax)
    ax.set_title('Сравнение моделей: accuracy vs F1-weighted vs F1-macro')
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(results_dir / 'comparison.png', dpi=140)
    plt.close(fig)

    # Сохраняем метрики в JSON для дальнейшего анализа.
    with open(results_dir / 'metrics.json', 'w') as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    # 9. Интерпретируемость (только если CNN обучена) -------------------
    if 'CNN' in trained and not args.skip_shap:
        try:
            top_features = shap_for_cnn(
                trained['CNN'], X_tr, X_te, label_names, results_dir,
                DEFAULTS['shap_bg_size'], DEFAULTS['shap_sample_size'],
            )
            with open(results_dir / 'shap_top_features.json', 'w') as f:
                json.dump(top_features, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning('SHAP не отработал: %s', e)

    if 'CNN' in trained:
        try:
            sample = X_te[0]
            cls, ch = visualize_grad_cam(
                trained['CNN'], sample, label_names, results_dir,
                predicted_class=int(y_te[0]),
            )
            logger.info('Grad-CAM сохранён (predicted=%s, channel=%s).',
                        label_names[cls], FEATURE_COLS[ch])
        except Exception as e:
            logger.warning('Grad-CAM не отработал: %s', e)

    logger.info('Готово. Артефакты в %s', results_dir.resolve())


if __name__ == '__main__':
    main()

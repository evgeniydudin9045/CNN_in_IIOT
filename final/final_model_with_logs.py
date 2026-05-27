import logging
import random
import sys
import time
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Lasso
from tensorflow.keras.layers import (
    Dense, Dropout, Flatten,
    Conv1D, MaxPooling1D, BatchNormalization,
    LSTM, GRU
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__file__)))
import db

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

NUM_SAMPLES = 10000
TIMESTEPS = 60
BATCH_SIZE = 64
EPOCHS = 10
SHAP_BG_SIZE = 20
SHAP_SAMPLE_SIZE = 50

def generate_iiot_data(num_samples):
    logger.info(f"Генерация {num_samples} синтетических записей IIoT данных...")
    np.random.seed(42)
    timestamps = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(num_samples)]
    data = {
        'timestamp': timestamps,
        'temperature': np.random.normal(75, 10, num_samples),
        'pressure': np.random.normal(5, 1.0, num_samples),
        'vibration': np.random.exponential(5, num_samples),
        'current': np.random.normal(50, 15, num_samples),
        'voltage': np.random.normal(220, 5, num_samples),
        'rpm': np.random.normal(1500, 300, num_samples),
        'status': np.random.choice([0, 1], num_samples, p=[0.97, 0.03])
    }
    faults = []
    for i in range(num_samples):
        if data['status'][i] == 0:
            faults.append('None')
        else:
            f = random.choice(['Overheat', 'Leak', 'ShortCircuit'])
            faults.append(f)
            if f == 'Overheat':
                data['temperature'][i] += np.random.uniform(30, 50)
            elif f == 'Leak':
                data['pressure'][i] -= np.random.uniform(2, 4)
            else:
                data['current'][i] += np.random.uniform(30, 50)
    df = pd.DataFrame(data)
    df['fault'] = faults
    logger.info("Генерация данных завершена.")
    return df

logger.info("Запуск полного конвейера анализа.")

try:
    conn = db.get_connection()
    db.create_table(conn)
    if db.is_empty(conn):
        logger.info("Таблица пуста — генерируем и записываем синтетические данные в PostgreSQL...")
        raw = generate_iiot_data(NUM_SAMPLES)
        inserted = db.seed_data(conn, raw)
        logger.info(f"Вставлено {inserted} строк в iiot_data.")
    logger.info(f"Загружаем данные из PostgreSQL (limit={NUM_SAMPLES})...")
    df = db.load_data(conn, limit=NUM_SAMPLES)
    conn.close()
    logger.info(f"Данные загружены из PostgreSQL: {df.shape[0]} строк.")
except Exception as e:
    logger.warning(f"PostgreSQL недоступен ({e}), используем генерацию данных в памяти.")
    df = generate_iiot_data(NUM_SAMPLES)

# Предобработка
X = df.drop(['timestamp', 'fault'], axis=1)
y = df['fault']
le = LabelEncoder()
y_enc = le.fit_transform(y)
logger.info(f"Кодирование меток: {list(le.classes_)}")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
logger.info("Масштабирование данных завершено.")

# Создание временных окон
logger.info(f"Формирование последовательностей длиной {TIMESTEPS}...")
def create_sequences(X, y, ts):
    Xs, ys = [], []
    for i in range(len(X) - ts):
        Xs.append(X[i:i + ts])
        ys.append(y[i + ts])
    return np.array(Xs), np.array(ys)

X_seq, y_seq = create_sequences(X_scaled, y_enc, TIMESTEPS)
logger.info(f"Создано {X_seq.shape[0]} последовательностей.")
X_tr, X_te, y_tr, y_te = train_test_split(
    X_seq, y_seq, test_size=0.2, stratify=y_seq, random_state=42
)
logger.info(f"Split: train={X_tr.shape}, test={X_te.shape}")

y_tr_cat = to_categorical(y_tr)
y_te_cat = to_categorical(y_te)
INPUT_SHAPE = X_tr.shape[1:]
NUM_CLASSES = y_tr_cat.shape[1]

# Функция обучения и оценки модели
results = {}
def eval_model(name, model):
    logger.info(f"Начало обучения модели {name}...")
    model.compile('adam', 'categorical_crossentropy', ['accuracy'])
    t0 = time.time()
    history = model.fit(
        X_tr, y_tr_cat,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        verbose=0
    )
    train_time = time.time() - t0
    logger.info(f"Окончание обучения {name}. Время: {train_time:.2f} сек.")
    logger.info(
        f"{name} - финальные метрики: "
        f"train_loss={history.history['loss'][-1]:.4f}, "
        f"train_acc={history.history['accuracy'][-1]:.4f}, "
        f"val_loss={history.history['val_loss'][-1]:.4f}, "
        f"val_acc={history.history['val_accuracy'][-1]:.4f}"
    )

    t1 = time.time()
    preds = model.predict(X_te)
    pred_time = time.time() - t1
    cls = np.argmax(preds, axis=1)
    acc = accuracy_score(y_te, cls)
    f1 = f1_score(y_te, cls, average='weighted')
    logger.info(f"{name} - тест: accuracy={acc:.4f}, f1_score={f1:.4f}, pred_time={pred_time:.2f} сек.")
    results[name] = {
        'accuracy': acc,
        'f1_score': f1,
        'train_time': train_time,
        'pred_time': pred_time,
        'model': model
    }
    return history

# Определение моделей
models = {
    'CNN': Sequential([
        Conv1D(64, 3, activation='relu', input_shape=INPUT_SHAPE),
        BatchNormalization(), MaxPooling1D(2), Dropout(0.3),
        Conv1D(128, 3, activation='relu'),
        BatchNormalization(), MaxPooling1D(2), Dropout(0.3),
        Flatten(), Dense(128, activation='relu'), Dropout(0.4),
        Dense(NUM_CLASSES, activation='softmax')
    ]),
    'LSTM': Sequential([
        LSTM(128, input_shape=INPUT_SHAPE), Dropout(0.3),
        Dense(64, activation='relu'), Dropout(0.3),
        Dense(NUM_CLASSES, activation='softmax')
    ]),
    'GRU': Sequential([
        GRU(128, input_shape=INPUT_SHAPE), Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(NUM_CLASSES, activation='softmax')
    ]),
    'MLP': Sequential([
        Flatten(input_shape=INPUT_SHAPE),
        Dense(256, activation='relu'), Dropout(0.3),
        Dense(128, activation='relu'), Dropout(0.3),
        Dense(NUM_CLASSES, activation='softmax')
    ])
}

# Обучаем все модели
for name, model in models.items():
    eval_model(name, model)

# Сравнение результатов
res_df = pd.DataFrame(results).T[['accuracy', 'f1_score', 'train_time', 'pred_time']]
logger.info("Итоговое сравнение моделей:\n" + res_df.to_string())

plt.figure(figsize=(8, 4))
sns.barplot(x=res_df.index, y='accuracy', data=res_df.reset_index().rename(columns={'index':'model'}))
plt.title('Accuracy Comparison')
plt.show(block=False)
plt.pause(0.001)

logger.info("Запуск SHAP анализа...")

# Фоновые образцы
bg = X_tr[np.random.choice(len(X_tr), SHAP_BG_SIZE, replace=False)]
X_te_sample = X_te[:SHAP_SAMPLE_SIZE]

cnn = results['CNN']['model']
explainer_c = shap.GradientExplainer(cnn, bg)
shap_vals_c = explainer_c.shap_values(X_te_sample)

for idx, class_name in enumerate(le.classes_):
    logger.info(f"SHAP summary для CNN, класс: {class_name}")
    shap_vals_class = np.array(shap_vals_c[idx])
    shap_vals_agg = shap_vals_class.mean(axis=1)
    shap_means = np.abs(shap_vals_agg).mean(axis=0)
    feat_imp = dict(zip(X.columns, shap_means))
    top5 = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:5]
    shap.summary_plot(shap_vals_agg, X_te_sample.mean(axis=1),
                      feature_names=X.columns, show=False)
    plt.title(f"SHAP CNN: {class_name}")
    plt.show(block=False)
    plt.pause(0.001)

mlp = results['MLP']['model']
bg_flat = bg.reshape((SHAP_BG_SIZE, -1))
X_te_flat = X_te_sample.reshape((SHAP_SAMPLE_SIZE, -1))
flatten_feature_names = [f"{feat}_t{i}" for i in range(TIMESTEPS) for feat in X.columns]

explainer_m = shap.KernelExplainer(mlp.predict, bg_flat, model_regressor=Lasso(alpha=1e-3))
shap_vals_m = explainer_m.shap_values(X_te_flat, nsamples=500)

if isinstance(shap_vals_m, list):
    for idx, class_name in enumerate(le.classes_):
        logger.info(f"SHAP summary для MLP, класс: {class_name}")
        shap_val = np.array(shap_vals_m[idx])
        shap_mean = np.abs(shap_val).mean(axis=0)
        feat_imp = dict(zip(flatten_feature_names, shap_mean))
        top5 = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:5]
        shap.summary_plot(shap_val, X_te_flat,
                          feature_names=flatten_feature_names, show=False)
        plt.title(f"SHAP MLP: {class_name}")
        plt.show(block=False)
        plt.pause(0.001)
else:
    logger.info("SHAP summary для MLP (регрессор возвращает матрицу)...")
    shap_mean = np.abs(shap_vals_m).mean(axis=0)
    feat_imp = dict(zip(flatten_feature_names, shap_mean))
    top5 = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:5]
    shap.summary_plot(shap_vals_m, X_te_flat,
                      feature_names=flatten_feature_names, show=False)
    plt.title("SHAP MLP (all classes)")
    plt.show(block=False)
    plt.pause(0.001)

logger.info("Запуск Grad-CAM для CNN...")
def grad_cam(model, sample, layer):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(layer).output, model.output]
    )
    with tf.GradientTape() as tape:
        inputs = tf.cast(sample[None], tf.float32)
        conv_out, preds = grad_model(inputs)
        loss = preds[:, tf.argmax(preds[0])]
    grads = tape.gradient(loss, conv_out)[0]
    weights = tf.reduce_mean(grads, axis=0)
    cam = tf.reduce_sum(weights * conv_out[0], axis=-1).numpy()
    cam = np.maximum(cam, 0)
    cam /= cam.max()
    return cam

layer_name = [l.name for l in cnn.layers if 'conv1d' in l.name][-1]
sample = X_te[0]
heatmap = grad_cam(cnn, sample, layer_name)
plt.figure(figsize=(10, 3))
plt.plot(sample[:, 0], label='temperature')
plt.imshow(heatmap[None], aspect='auto', cmap='jet', alpha=0.5,
           extent=[0, len(heatmap), sample[:, 0].min(), sample[:, 0].max()])
plt.legend()
plt.title('Grad-CAM CNN')
plt.show(block=False)

input("Нажмите Enter, чтобы завершить программу и закрыть все графики...")

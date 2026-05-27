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
from tensorflow.keras.layers import (
    Dense, Dropout, Flatten,
    Conv1D, MaxPooling1D, BatchNormalization,
    LSTM, GRU
)
from sklearn.linear_model import Lasso
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__file__)))
import db

plt.ioff()

NUM_SAMPLES = 10000

def generate_iiot_data(num_samples):
    np.random.seed(42)
    timestamps = [datetime(2024,1,1) + timedelta(minutes=i) for i in range(num_samples)]
    data = {
        'timestamp': timestamps,
        'temperature': np.random.normal(75, 10, num_samples),
        'pressure': np.random.normal(5, 1.0, num_samples),
        'vibration': np.random.exponential(5, num_samples),
        'current': np.random.normal(50, 15, num_samples),
        'voltage': np.random.normal(220, 5, num_samples),
        'rpm': np.random.normal(1500, 300, num_samples),
        'status': np.random.choice([0,1], num_samples, p=[0.97,0.03])
    }
    faults = []
    for i in range(num_samples):
        if data['status'][i] == 0:
            faults.append('None')
        else:
            f = random.choice(['Overheat','Leak','ShortCircuit'])
            faults.append(f)
            if f == 'Overheat':
                data['temperature'][i] += np.random.uniform(30,50)
            elif f == 'Leak':
                data['pressure'][i] -= np.random.uniform(2,4)
            else:
                data['current'][i] += np.random.uniform(30,50)
    df = pd.DataFrame(data)
    df['fault'] = faults
    return df

# --- Загрузка данных из PostgreSQL (с авто-seed при пустой таблице) ---
try:
    conn = db.get_connection()
    db.create_table(conn)
    if db.is_empty(conn):
        print("Таблица пуста — генерируем и записываем синтетические данные в PostgreSQL...")
        raw = generate_iiot_data(NUM_SAMPLES)
        db.seed_data(conn, raw)
    print(f"Загружаем данные из PostgreSQL (limit={NUM_SAMPLES})...")
    df = db.load_data(conn, limit=NUM_SAMPLES)
    conn.close()
    print(f"Данные загружены из PostgreSQL: {df.shape[0]} строк.")
except Exception as e:
    print(f"PostgreSQL недоступен ({e}), используем генерацию данных в памяти.")
    df = generate_iiot_data(NUM_SAMPLES)

X = df.drop(['timestamp','fault'], axis=1)
y = df['fault']
le = LabelEncoder()
y_enc = le.fit_transform(y)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

TIMESTEPS = 60
def create_sequences(X, y, ts):
    Xs, ys = [], []
    for i in range(len(X) - ts):
        Xs.append(X[i:i+ts]); ys.append(y[i+ts])
    return np.array(Xs), np.array(ys)

X_seq, y_seq = create_sequences(X_scaled, y_enc, TIMESTEPS)
X_tr, X_te, y_tr, y_te = train_test_split(
    X_seq, y_seq, test_size=0.2, stratify=y_seq, random_state=42
)
y_tr_cat = to_categorical(y_tr); y_te_cat = to_categorical(y_te)
INPUT_SHAPE = X_tr.shape[1:]; NUM_CLASSES = y_tr_cat.shape[1]

results = {}
def eval_model(name, model):
    print(f"\nТренируем {name}...")
    model.compile('adam', 'categorical_crossentropy', ['accuracy'])
    st = time.time()
    history = model.fit(
        X_tr, y_tr_cat, epochs=10, batch_size=64,
        validation_split=0.2, verbose=0
    )
    tt = time.time() - st
    sp = time.time()
    preds = model.predict(X_te)
    pt = time.time() - sp
    cls = np.argmax(preds, 1)
    results[name] = {
        'accuracy': accuracy_score(y_te, cls),
        'f1': f1_score(y_te, cls, average='weighted'),
        'train_time': tt,
        'pred_time': pt,
        'model': model
    }
    return history

models = {
    'CNN': Sequential([
        Conv1D(64,3,activation='relu',input_shape=INPUT_SHAPE), BatchNormalization(), MaxPooling1D(2), Dropout(0.3),
        Conv1D(128,3,activation='relu'), BatchNormalization(), MaxPooling1D(2), Dropout(0.3),
        Flatten(), Dense(128,'relu'), Dropout(0.4), Dense(NUM_CLASSES,'softmax')
    ]),
    'LSTM': Sequential([
        LSTM(128,input_shape=INPUT_SHAPE), Dropout(0.3),
        Dense(64,'relu'), Dropout(0.3), Dense(NUM_CLASSES,'softmax')
    ]),
    'GRU': Sequential([
        GRU(128,input_shape=INPUT_SHAPE), Dropout(0.3),
        Dense(64,'relu'), Dense(NUM_CLASSES,'softmax')
    ]),
    'MLP': Sequential([
        Flatten(input_shape=INPUT_SHAPE),
        Dense(256,'relu'), Dropout(0.3),
        Dense(128,'relu'), Dropout(0.3),
        Dense(NUM_CLASSES,'softmax')
    ])
}

for name, mdl in models.items():
    eval_model(name, mdl)

res_df = pd.DataFrame(results).T[['accuracy','f1','train_time','pred_time']]
print(res_df)

plt.figure(figsize=(8,4))
sns.barplot(x=res_df.index, y='accuracy', data=res_df.reset_index().rename(columns={'index':'model'}))
plt.title('Accuracy Comparison')
plt.ylabel('Accuracy')
plt.xlabel('Model')
plt.tight_layout()
plt.show()

print("SHAP-анализ для CNN...")
bg = X_tr[np.random.choice(len(X_tr), 20, replace=False)]
cnn = results['CNN']['model']
explainer_c = shap.GradientExplainer(cnn, bg)

X_te_sample = X_te[:50]
shap_vals_c = explainer_c.shap_values(X_te_sample)

for idx, class_name in enumerate(le.classes_):
    plt.figure()
    shap.summary_plot(
        np.abs(shap_vals_c[idx]).mean(axis=1).reshape(-1,1),
        X_te_sample.mean(axis=1).reshape(-1,1),
        feature_names=['aggregated_feature'],
        show=False
    )
    plt.title(f"SHAP Summary CNN: {class_name}")
    plt.tight_layout()
    plt.show()

print("SHAP-анализ для MLP...")
mlp = results['MLP']['model']
bg_flat = bg.reshape((20, -1))
X_te_flat = X_te_sample.reshape((50, -1))
explainer_m = shap.KernelExplainer(mlp.predict, bg_flat, model_regressor=Lasso(alpha=1e-3))
shap_vals_m = explainer_m.shap_values(X_te_flat, nsamples=500)

if isinstance(shap_vals_m, list):
    for idx, class_name in enumerate(le.classes_):
        plt.figure()
        shap.summary_plot(shap_vals_m[idx], features=X_te_flat, feature_names=[f"f{i}" for i in range(X_te_flat.shape[1])], show=False)
        plt.title(f"SHAP Summary MLP: {class_name}")
        plt.tight_layout()
        plt.show()
else:
    plt.figure()
    shap.summary_plot(shap_vals_m, features=X_te_flat, feature_names=[f"f{i}" for i in range(X_te_flat.shape[1])], show=False)
    plt.title("SHAP Summary MLP (all classes)")
    plt.tight_layout()
    plt.show()

print("Grad-CAM для CNN...")
def grad_cam(model, sample, layer):
    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer).output, model.output])
    with tf.GradientTape() as tape:
        inp = tf.cast(sample[None], tf.float32)
        conv_out, preds = grad_model(inp)
        loss = preds[:, tf.argmax(preds[0])]
    grads = tape.gradient(loss, conv_out)[0]
    weights = tf.reduce_mean(grads, axis=0)
    cam = tf.reduce_sum(weights * conv_out[0], axis=-1).numpy()
    cam = np.maximum(cam, 0); cam /= cam.max()
    return cam

layer_name = [l.name for l in cnn.layers if 'conv1d' in l.name][-1]
sample = X_te[0]
heatmap = grad_cam(cnn, sample, layer_name)

plt.figure(figsize=(10,3))
plt.plot(sample[:,0], label='temperature')
plt.imshow(heatmap[None], aspect='auto', cmap='jet', alpha=0.5,
           extent=[0, len(heatmap), sample[:,0].min(), sample[:,0].max()])
plt.legend(); plt.title('Grad-CAM CNN')
plt.tight_layout()
plt.show()

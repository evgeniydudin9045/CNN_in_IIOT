# Полный расширенный скрипт анализа больших IIoT данных с CNN, LSTM, GRU, MLP

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import random
from datetime import datetime, timedelta

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv1D, MaxPooling1D, BatchNormalization, LSTM, GRU, SimpleRNN
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# === Генерация синтетических IIoT данных ===
def generate_iiot_data(num_samples=100000):
    np.random.seed(42)
    timestamps = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(num_samples)]

    data = {
        'timestamp': timestamps,
        'temperature': np.random.normal(loc=75, scale=10, size=num_samples),
        'pressure': np.random.normal(loc=5, scale=1.0, size=num_samples),
        'vibration': np.random.exponential(scale=5, size=num_samples),
        'current': np.random.normal(loc=50, scale=15, size=num_samples),
        'voltage': np.random.normal(loc=220, scale=5, size=num_samples),
        'rpm': np.random.normal(loc=1500, scale=300, size=num_samples),
        'status': np.random.choice([0, 1], size=num_samples, p=[0.97, 0.03]),
    }

    faults = []
    for i in range(num_samples):
        if data['status'][i] == 0:
            faults.append('None')
        else:
            f = random.choice(['Overheat', 'Leak', 'ShortCircuit'])
            faults.append(f)
            # Искажение параметров для реалистичности
            if f == 'Overheat':
                data['temperature'][i] += np.random.uniform(30, 50)
            elif f == 'Leak':
                data['pressure'][i] -= np.random.uniform(2, 4)
            elif f == 'ShortCircuit':
                data['current'][i] += np.random.uniform(30, 50)

    df = pd.DataFrame(data)
    df['fault'] = faults
    return df

df = generate_iiot_data()

# === Предобработка ===
X = df.drop(['timestamp', 'fault'], axis=1)
y = df['fault']

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === Создание временных окон ===
TIMESTEPS = 60

def create_sequences(X, y, timesteps):
    X_seq, y_seq = [], []
    for i in range(len(X) - timesteps):
        X_seq.append(X[i:i+timesteps])
        y_seq.append(y[i+timesteps])
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sequences(X_scaled, y_encoded, TIMESTEPS)
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, stratify=y_seq, random_state=42)
y_train_cat = to_categorical(y_train)
y_test_cat = to_categorical(y_test)

INPUT_SHAPE = X_train.shape[1:]
NUM_CLASSES = y_train_cat.shape[1]

# === Модели ===
model_results = {}

def build_and_train_model(name, model):
    print(f"\n{name}...")
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    start_train = time.time()
    history = model.fit(X_train, y_train_cat, epochs=10, batch_size=64, validation_split=0.2, verbose=0)
    train_time = time.time() - start_train

    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred

    y_pred_cls = np.argmax(y_pred, axis=1)
    acc = accuracy_score(y_test, y_pred_cls)
    f1 = f1_score(y_test, y_pred_cls, average='weighted')

    model_results[name] = {
        'accuracy': acc,
        'f1_score': f1,
        'train_time': train_time,
        'pred_time': pred_time
    }

# CNN
cnn_model = Sequential([
    Conv1D(64, 3, activation='relu', input_shape=INPUT_SHAPE),
    MaxPooling1D(2),
    Dropout(0.3),
    Conv1D(128, 3, activation='relu'),
    MaxPooling1D(2),
    Dropout(0.3),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.4),
    Dense(NUM_CLASSES, activation='softmax')
])
build_and_train_model("CNN", cnn_model)

# LSTM
lstm_model = Sequential([
    LSTM(128, input_shape=INPUT_SHAPE, return_sequences=False),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(NUM_CLASSES, activation='softmax')
])
build_and_train_model("LSTM", lstm_model)

# GRU
gru_model = Sequential([
    GRU(128, input_shape=INPUT_SHAPE),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(NUM_CLASSES, activation='softmax')
])
build_and_train_model("GRU", gru_model)

# MLP (baseline)
mlp_model = Sequential([
    Flatten(input_shape=INPUT_SHAPE),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(NUM_CLASSES, activation='softmax')
])
build_and_train_model("MLP", mlp_model)

# === Таблица сравнения ===
results_df = pd.DataFrame(model_results).T
print("\nСравнение моделей:")
print(results_df)

# === Визуализация результатов ===
plt.figure(figsize=(10,6))
sns.barplot(data=results_df.reset_index(), x='index', y='accuracy')
plt.title("Сравнение точности моделей")
plt.ylabel("Accuracy")
plt.xlabel("Модель")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,6))
sns.barplot(data=results_df.reset_index(), x='index', y='train_time')
plt.title("Время обучения моделей")
plt.ylabel("Seconds")
plt.xlabel("Модель")
plt.grid(True)
plt.tight_layout()
plt.show()

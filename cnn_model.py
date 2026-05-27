import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import shap
import matplotlib.pyplot as plt
import logging

# Отключаем подробные логи
logging.getLogger().setLevel(logging.ERROR)

# Генерация синтетических IIoT данных
np.random.seed(42)
num_samples = 1000
timesteps = 10
num_features = 6
num_classes = 3

X = np.random.rand(num_samples, timesteps, num_features)
y = np.random.randint(0, num_classes, num_samples)

# Нормализация по признакам
X_reshaped = X.reshape(-1, num_features)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_reshaped).reshape(num_samples, timesteps, num_features)

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# One-hot кодирование
y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes)

# Построение модели CNN
model = Sequential([
    Conv1D(32, kernel_size=3, activation='relu', input_shape=(timesteps, num_features)),
    MaxPooling1D(pool_size=2),
    Dropout(0.2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train_cat, epochs=10, batch_size=32, validation_split=0.1, verbose=0)

# SHAP анализ
explainer = shap.GradientExplainer((model.input, model.output), X_test[:100])
shap_values = explainer.shap_values(X_test[:100])

# Названия признаков
feature_names = [f'Feature_{i}' for i in range(num_features)]
class_names = [f'Class_{i}' for i in range(num_classes)]

# Визуализация SHAP summary-графиков отдельно по классам
for class_idx, class_name in enumerate(class_names):
    shap_values_class = shap_values[class_idx]
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_class, X_test[:100], feature_names=feature_names, show=False)
    plt.title(f"SHAP Summary Plot — Класс: {class_name}")
    plt.tight_layout()
    plt.show()

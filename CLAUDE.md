# CLAUDE.md

Этот файл содержит инструкции для Claude Code (claude.ai/code) при работе с данным репозиторием.

## Описание проекта

Выпускная квалификационная работа (ВКР) по теме **обнаружения неисправностей в IIoT-системах** с использованием глубокого обучения. Основная задача: классификация временных рядов сенсорных данных по типам неисправностей (`None`, `Overheat`, `Leak`, `ShortCircuit`) с помощью моделей CNN, LSTM, GRU и MLP, с последующей интерпретацией предсказаний через SHAP и Grad-CAM.

## Запуск скриптов

Все скрипты автономны — запускаются напрямую через Python:

```bash
python final/final_model_with_logs.py   # основной пайплайн с полным логированием
python final/final_model.py             # тот же пайплайн без логирования
python final/one_more.py                # вариант с plt.ioff()
python modified_cnn.py                  # версия для большого датасета (100k записей)
python cnn_model.py                     # ранний прототип, случайные данные, только SHAP
python data_generator.py                # генерирует synthetic_iiot_data_with_datetime.csv
python data/data_illustrator.py         # генерирует графики гистограмм/скользящего окна и CSV-таблицы
```

Шаг сборки и тестовый фреймворк отсутствуют. Скрипты выводят графики matplotlib и результаты в stdout.

## Зависимости

```bash
pip install tensorflow scikit-learn shap matplotlib seaborn pandas numpy
```

## Архитектура

### Пайплайн данных (одинаков во всех скриптах)

1. **Генерация синтетических IIoT данных** — `generate_iiot_data()` создаёт 6 колонок сенсоров (`temperature`, `pressure`, `vibration`, `current`, `voltage`, `rpm`) + `status` + `fault`. Аномалии неисправностей вносятся непосредственно в значения сенсоров.
2. **Предобработка** — `LabelEncoder` для `fault`, `StandardScaler` для признаков.
3. **Скользящее окно** — `create_sequences(X, y, TIMESTEPS=60)` преобразует плоские строки в 3D-массивы `(n_samples, 60, 7)` для последовательных моделей.
4. **Разбиение train/test** — 80/20, стратифицированное по классу неисправности.

### Модели (определены inline, не в отдельных файлах)

| Модель | Архитектура |
|--------|-------------|
| CNN | 2× Conv1D + BatchNorm + MaxPool + Dropout → Dense |
| LSTM | Один LSTM(128) → Dense |
| GRU | Один GRU(128) → Dense |
| MLP | Flatten → 2× Dense (baseline) |

Все компилируются с `adam` + `categorical_crossentropy`. Метрики: accuracy, weighted F1, время обучения, время инференса.

### Интерпретируемость

- **SHAP GradientExplainer** — для CNN; SHAP-значения агрегируются по временной оси перед построением `summary_plot`.
- **SHAP KernelExplainer** — для MLP; вход разворачивается в `(n_samples, timesteps × features)`, имена признаков вида `temperature_t0`.
- **Grad-CAM** — реализован inline в `grad_cam()`: строит подмодель с выходом последнего слоя Conv1D, вычисляет градиенты через `tf.GradientTape`, накладывает тепловую карту на канал temperature.

### Структура файлов

```
final/
  final_model_with_logs.py   # основной — полное логирование, SHAP + Grad-CAM
  final_model.py             # то же без логирования
  one_more.py                # вариант с plt.ioff()
modified_cnn.py              # запуск на 100k записей
cnn_model.py                 # ранний прототип
data_generator.py            # генератор CSV
data/
  data_illustrator.py        # графики гистограмм + схема скользящего окна
  *.csv, *.png               # сгенерированные артефакты
*.h5                         # сохранённые Keras-модели (best_model.h5, best_lstm_model.h5)
synthetic_iiot_data*.csv     # сгенерированные датасеты
```

## Основные константы

| Константа | Значение | Файл |
|-----------|----------|------|
| `NUM_SAMPLES` | 1 000–100 000 | зависит от скрипта |
| `TIMESTEPS` | 60 | все скрипты с последовательностями |
| `BATCH_SIZE` | 64 | все |
| `EPOCHS` | 10 | все |
| `SHAP_BG_SIZE` | 20 | финальные скрипты |
| `SHAP_SAMPLE_SIZE` | 50 | финальные скрипты |

## Примечания

- `np.random.seed(42)` устанавливается в начале каждого скрипта — результаты воспроизводимы.
- В части скриптов используется `plt.show(block=False)` + `plt.pause(0.001)` для отображения нескольких графиков без блокировки; в `one_more.py` вместо этого применяется `plt.ioff()`.
- `final_model_with_logs.py` — наиболее готовая к использованию версия: структурированное логирование всех шагов обучения и топ-5 признаков по SHAP.
- Вызов KernelExplainer медленный (`nsamples=500`); можно уменьшить для ускорения.

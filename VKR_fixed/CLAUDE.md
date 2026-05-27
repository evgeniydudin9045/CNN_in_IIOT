# CLAUDE.md

Этот файл содержит инструкции для Claude Code (claude.ai/code) при работе с данным репозиторием.

## Описание проекта

Выпускная квалификационная работа (ВКР) по теме **обнаружения неисправностей в IIoT-системах** с использованием глубокого обучения. Это **исправленная версия** проекта: были устранены методологические ошибки исходного варианта (см. ниже).

## Запуск

Единая точка входа — `pipeline.py`:

```bash
# По умолчанию: NUM_SAMPLES=10000, EPOCHS=15
python pipeline.py

# Параметры
python pipeline.py --num-samples 5000 --epochs 10 --models CNN,MLP
python pipeline.py --skip-shap            # без SHAP (быстрее)
python pipeline.py --results-dir ./out    # куда писать артефакты

# Инициализация PostgreSQL (необязательно)
python setup_db.py 10000
```

Артефакты пишутся в `results/`:
- `metrics.json`, `comparison.csv`, `comparison.png` — сводка по моделям
- `cm_<model>.png` — confusion matrix
- `shap_cnn_<class>.png`, `shap_top_features.json` — SHAP
- `grad_cam.png` — Grad-CAM на одном тестовом окне

## Зависимости

```bash
pip install -r requirements.txt
```

## Архитектура

### Источник истины — `data_generator.py`

Генерирует синтетические IIoT-данные **эпизодами**: непрерывные интервалы 30–70 шагов, в течение которых одна неисправность активна и поднимает соответствующие сенсорные каналы. По умолчанию 20% точек в эпизодах. Это делает задачу классификации каузально решаемой.

### `pipeline.py`

Полный конвейер:

1. Генерация данных (`data_generator.generate_iiot_data`).
2. **Time-based split** на train/test ДО формирования окон (важно).
3. `StandardScaler` — fit только на train.
4. `LabelEncoder` для классов `None / Overheat / Leak / ShortCircuit`.
5. Скользящие окна формируются ВНУТРИ каждой части (нет cross-leakage).
6. Метка окна = мода `fault` во второй половине окна.
7. `class_weight='balanced'` компенсирует дисбаланс классов.
8. Обучение CNN / LSTM / GRU / MLP с `EarlyStopping(patience=3)`.
9. Полные метрики: accuracy, F1-weighted, **F1-macro**, classification_report, confusion matrix.
10. SHAP-агрегация по модулю (а не по знаку) с правильной осью.
11. Grad-CAM по предсказанному классу с подсветкой канала с наибольшей амплитудой.

## Что было исправлено относительно исходной версии

| Проблема | Как исправлено |
|---|---|
| Утечка через random split окон | Time-based split до формирования окон |
| `random.choice` без seed | `random.seed(42)` + `tf.random.set_seed(42)` |
| Логика аномалий рассинхронизирована между `data_generator.py` и `final_model_*.py` | Единый генератор |
| Метка точки независима — задача нерешаема | Эпизоды отказа + label = мода в окне |
| Только accuracy + weighted-F1, маскирует degenerate-prediction | + F1-macro, classification_report, confusion_matrix |
| Дисбаланс классов не учитывается | `class_weight='balanced'` |
| `EarlyStopping` импортирован, но не использован | Подключён |
| SHAP усредняется со знаком (`+/-` компенсируются) | `np.abs(...).mean(axis=time)` |
| Grad-CAM всегда на `temperature` | Канал с макс. размахом / по предсказанному классу |
| 5 дублирующих скриптов | Один `pipeline.py` (старые файлы — стабы) |
| `status` как фича | Удалён из X (не несёт сигнала, только шум) |

## Основные константы

| Константа | Значение | Где задаётся |
|---|---|---|
| `num_samples` | 10000 | CLI / `--num-samples` |
| `timesteps` | 60 | CLI / `--timesteps` |
| `batch_size` | 64 | CLI |
| `epochs` | 15 (с EarlyStopping) | CLI |
| `train_frac` | 0.8 | `pipeline.DEFAULTS` |
| `fault_fraction` | 0.20 | `data_generator.generate_iiot_data` |
| `episode_min/max` | 30 / 70 | `data_generator.generate_iiot_data` |
| `seed` | 42 | глобально |

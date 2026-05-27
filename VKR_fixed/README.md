# IIoT Fault Classification — исправленная версия

Исправленная реализация пайплайна обнаружения неисправностей IIoT по теме
ВКР. Содержит единый источник истины (`data_generator.py`), один точечный
скрипт обучения (`pipeline.py`) и устраняет все методологические ошибки
исходной версии.

## Быстрый старт

```bash
pip install -r requirements.txt
python pipeline.py --num-samples 5000 --epochs 8
```

После прогона смотрите `results/comparison.csv`, `results/cm_*.png`,
`results/shap_cnn_*.png`, `results/grad_cam.png`.

## Структура

```
data_generator.py   — единый генератор (эпизодная модель отказов)
db.py               — PostgreSQL слой (опционально)
setup_db.py         — первичный seed PostgreSQL
pipeline.py         — обучение + оценка + SHAP + Grad-CAM
requirements.txt
final/              — старые файлы как тонкие обёртки на pipeline.py
results/            — артефакты прогона (создаётся при запуске)
```

См. `CLAUDE.md` для подробного описания исправлений и архитектуры.

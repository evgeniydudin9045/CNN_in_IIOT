"""
Утилита первичной настройки PostgreSQL.

Использование:
    python setup_db.py [num_samples]

Создаёт таблицу iiot_data и заполняет её синтетическими данными.
Если таблица уже содержит данные — ничего не делает.

Переменные окружения:
    PGHOST      (default: localhost)
    PGPORT      (default: 5432)
    PGDATABASE  (default: vkr_iiot)
    PGUSER      (default: текущий пользователь ОС)
    PGPASSWORD  (default: пусто)
"""

import sys
from data_generator import generate_iiot_data_with_datetime
import db

NUM_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 10000

print(f"Подключение к PostgreSQL (БД: {__import__('os').getenv('PGDATABASE', 'vkr_iiot')})...")
conn = db.get_connection()
db.create_table(conn)

if not db.is_empty(conn):
    print("Таблица iiot_data уже содержит данные. Пропускаем seed.")
    conn.close()
    sys.exit(0)

print(f"Генерация {NUM_SAMPLES} синтетических IIoT-записей...")
df = generate_iiot_data_with_datetime(num_samples=NUM_SAMPLES)
# data_generator использует колонку 'datetime'; приводим к имени 'timestamp'
if 'datetime' in df.columns and 'timestamp' not in df.columns:
    df = df.rename(columns={'datetime': 'timestamp'})

print("Запись в PostgreSQL...")
n = db.seed_data(conn, df)
conn.close()
print(f"Готово. Вставлено {n} строк в таблицу iiot_data.")

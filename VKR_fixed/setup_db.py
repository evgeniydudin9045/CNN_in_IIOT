"""
Утилита первичной настройки PostgreSQL.

Использование:
    python setup_db.py [num_samples]

Создаёт таблицу iiot_data и заполняет её синтетическими данными,
сгенерированными ЕДИНОЙ функцией data_generator.generate_iiot_data
(та же логика аномалий, что и в основном пайплайне).

Если таблица уже содержит данные — ничего не делает.

Переменные окружения:
    PGHOST      (default: localhost)
    PGPORT      (default: 5432)
    PGDATABASE  (default: vkr_iiot)
    PGUSER      (default: текущий пользователь ОС)
    PGPASSWORD  (default: пусто)
"""

from __future__ import annotations

import os
import sys

import db
from data_generator import generate_iiot_data


def main() -> int:
    num_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 10000

    print(f"Подключение к PostgreSQL (БД: {os.getenv('PGDATABASE', 'vkr_iiot')})...")
    conn = db.get_connection()
    db.create_table(conn)

    if not db.is_empty(conn):
        print("Таблица iiot_data уже содержит данные. Пропускаем seed.")
        conn.close()
        return 0

    print(f"Генерация {num_samples} синтетических IIoT-записей...")
    df = generate_iiot_data(num_samples=num_samples)

    print("Запись в PostgreSQL...")
    n = db.seed_data(conn, df)
    conn.close()
    print(f"Готово. Вставлено {n} строк в таблицу iiot_data.")
    return 0


if __name__ == '__main__':
    sys.exit(main())

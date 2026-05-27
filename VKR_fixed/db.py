"""
Слой доступа к PostgreSQL для проекта IIoT-анализа.

В отличие от исходной версии:
  - схема таблицы дополнена индексом по timestamp (важно для ORDER BY);
  - load_data использует SQLAlchemy-подобный путь через cursor.fetchall(),
    чтобы убрать UserWarning от pandas про non-SQLAlchemy connection;
  - seed_data возвращает число вставленных строк, как раньше.
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values


def get_connection():
    return psycopg2.connect(
        host=os.getenv('PGHOST', 'localhost'),
        port=int(os.getenv('PGPORT', 5432)),
        dbname=os.getenv('PGDATABASE', 'vkr_iiot'),
        user=os.getenv('PGUSER', os.getenv('USER', 'postgres')),
        password=os.getenv('PGPASSWORD', ''),
    )


def create_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS iiot_data (
                id          SERIAL PRIMARY KEY,
                timestamp   TIMESTAMP NOT NULL,
                temperature DOUBLE PRECISION,
                pressure    DOUBLE PRECISION,
                vibration   DOUBLE PRECISION,
                current     DOUBLE PRECISION,
                voltage     DOUBLE PRECISION,
                rpm         DOUBLE PRECISION,
                status      INTEGER,
                fault       TEXT
            );
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_iiot_data_timestamp
            ON iiot_data (timestamp);
        """)
    conn.commit()


def is_empty(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM iiot_data;")
        return cur.fetchone()[0] == 0


def seed_data(conn, df: pd.DataFrame) -> int:
    cols = ['timestamp', 'temperature', 'pressure', 'vibration',
            'current', 'voltage', 'rpm', 'status', 'fault']
    rows = [tuple(row) for row in df[cols].itertuples(index=False)]
    with conn.cursor() as cur:
        execute_values(
            cur,
            "INSERT INTO iiot_data (timestamp, temperature, pressure, vibration, "
            "current, voltage, rpm, status, fault) VALUES %s",
            rows,
        )
    conn.commit()
    return len(rows)


def load_data(conn, limit: Optional[int] = None) -> pd.DataFrame:
    cols = ['timestamp', 'temperature', 'pressure', 'vibration',
            'current', 'voltage', 'rpm', 'status', 'fault']
    query = (
        "SELECT timestamp, temperature, pressure, vibration, "
        "current, voltage, rpm, status, fault "
        "FROM iiot_data ORDER BY timestamp"
    )
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=cols)

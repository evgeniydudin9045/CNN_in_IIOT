import os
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


def create_table(conn):
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS iiot_data (
                id          SERIAL PRIMARY KEY,
                timestamp   TIMESTAMP NOT NULL,
                temperature FLOAT,
                pressure    FLOAT,
                vibration   FLOAT,
                current     FLOAT,
                voltage     FLOAT,
                rpm         FLOAT,
                status      INTEGER,
                fault       TEXT
            );
        """)
    conn.commit()


def is_empty(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM iiot_data;")
        return cur.fetchone()[0] == 0


def seed_data(conn, df: pd.DataFrame):
    cols = ['timestamp', 'temperature', 'pressure', 'vibration',
            'current', 'voltage', 'rpm', 'status', 'fault']
    rows = [tuple(row) for row in df[cols].itertuples(index=False)]
    with conn.cursor() as cur:
        execute_values(
            cur,
            "INSERT INTO iiot_data (timestamp, temperature, pressure, vibration, "
            "current, voltage, rpm, status, fault) VALUES %s",
            rows
        )
    conn.commit()
    return len(rows)


def load_data(conn, limit=None) -> pd.DataFrame:
    query = (
        "SELECT timestamp, temperature, pressure, vibration, "
        "current, voltage, rpm, status, fault "
        "FROM iiot_data ORDER BY timestamp"
    )
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    return pd.read_sql_query(query, conn)

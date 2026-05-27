import pandas as pd
import numpy as np
import random

np.random.seed(42)

def generate_iiot_data_with_datetime(num_samples=20000, start_time='2025-01-01 00:00:00'):
    datetime_index = pd.date_range(start=start_time, periods=num_samples, freq='T')

    temperature = np.random.normal(loc=75, scale=5, size=num_samples)
    pressure = np.random.normal(loc=5, scale=0.5, size=num_samples)
    vibration = np.random.exponential(scale=2, size=num_samples)
    current = np.random.normal(loc=50, scale=10, size=num_samples)
    voltage = np.random.normal(loc=220, scale=2, size=num_samples)
    rpm = np.random.normal(loc=1500, scale=150, size=num_samples)

    status = np.random.choice([0, 1], size=num_samples, p=[0.95, 0.05])
    faults = []

    for i in range(num_samples):
        if status[i] == 0:
            faults.append('None')
        else:
            fault_type = random.choice(['Overheat', 'Leak', 'ShortCircuit'])
            faults.append(fault_type)
            if fault_type == 'Overheat':
                temperature[i] += np.random.uniform(15, 30)
                vibration[i] += np.random.uniform(2, 5)
            elif fault_type == 'Leak':
                pressure[i] -= np.random.uniform(1.0, 2.5)
                vibration[i] += np.random.uniform(1, 3)
            elif fault_type == 'ShortCircuit':
                current[i] += np.random.uniform(20, 50)
                voltage[i] -= np.random.uniform(5, 15)

    df = pd.DataFrame({
        'datetime': datetime_index,
        'temperature': temperature,
        'pressure': pressure,
        'vibration': vibration,
        'current': current,
        'voltage': voltage,
        'rpm': rpm,
        'status': status,
        'fault': faults
    })

    return df

df_synthetic = generate_iiot_data_with_datetime()

df_synthetic.to_csv("synthetic_iiot_data_with_datetime.csv", index=False)

# Опциональная запись в PostgreSQL (если доступна)
try:
    import db
    conn = db.get_connection()
    db.create_table(conn)
    if db.is_empty(conn):
        n = db.seed_data(conn, df_synthetic)
        print(f"Данные записаны в PostgreSQL: {n} строк.")
    else:
        print("PostgreSQL: таблица iiot_data уже содержит данные, пропускаем запись.")
    conn.close()
except Exception as e:
    print(f"PostgreSQL недоступен ({e}), данные сохранены только в CSV.")

df_synthetic.head()


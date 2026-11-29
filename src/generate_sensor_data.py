"""
Simulador de dataset de Mantenimiento Predictivo Industrial (estilo AI4I 2020).
Genera 10,000 registros de sensores de maquinaria CNC/industrial con modos de falla:
- TWF: Tool Wear Failure (Desgaste de herramienta)
- HDF: Heat Dissipation Failure (Falla por disipación térmica)
- PWF: Power Failure (Sobrecarga de potencia)
- OSF: Overstrain Failure (Sobreesfuerzo)
"""

import csv
import math
import random
from pathlib import Path

RANDOM_SEED = 42


def generate_sensor_dataset(n_samples: int = 10000, output_path: Path | None = None) -> Path:
    random.seed(RANDOM_SEED)

    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent / "data" / "sensor_telemetry.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    machine_types = ["L", "M", "H"]
    type_weights = [0.60, 0.30, 0.10]

    rows = []
    tool_wear = 0.0

    for idx in range(1, n_samples + 1):
        m_type = random.choices(machine_types, weights=type_weights, k=1)[0]

        air_temp = random.gauss(300.0, 2.0)  # Kelvin (~27°C)
        process_temp = air_temp + 10.0 + random.gauss(0.0, 1.0)
        rpm = max(1100.0, random.gauss(1538.0, 179.0))
        torque = max(3.8, random.gauss(40.0, 9.8))

        # Desgaste acumulativo de herramienta; se reinicia tras cambio/falla
        wear_inc = {"L": 2.0, "M": 3.0, "H": 5.0}[m_type]
        tool_wear += wear_inc * random.uniform(0.7, 1.3)
        if tool_wear > 240:
            tool_wear = random.uniform(0, 15)

        # Reglas físicas de falla
        temp_diff = process_temp - air_temp
        power_w = torque * (rpm * 2 * math.pi / 60.0)

        twf = 1 if (tool_wear > 200 and random.random() < 0.35) else 0
        hdf = 1 if (temp_diff < 8.6 and rpm < 1380) else 0
        pwf = 1 if (power_w < 3500 or power_w > 9000) else 0
        osf = 1 if (tool_wear * torque > 11000) else 0

        machine_failure = 1 if (twf or hdf or pwf or osf) else 0

        rows.append({
            "udi": idx,
            "machine_type": m_type,
            "air_temp_k": round(air_temp, 2),
            "process_temp_k": round(process_temp, 2),
            "rotational_speed_rpm": round(rpm, 1),
            "torque_nm": round(torque, 2),
            "tool_wear_min": round(tool_wear, 1),
            "machine_failure": machine_failure,
            "twf": twf,
            "hdf": hdf,
            "pwf": pwf,
            "osf": osf,
        })

    fieldnames = list(rows[0].keys())
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_path


if __name__ == "__main__":
    out = generate_sensor_dataset(n_samples=10000)
    print(f"Dataset de sensores generado en: {out}")

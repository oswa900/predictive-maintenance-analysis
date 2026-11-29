"""
Pipeline de Feature Engineering, Entrenamiento y Evaluación de Mantenimiento Predictivo.
Entrena un Random Forest Classifier para predecir fallas de maquinaria y genera
gráficas de diagnóstico en reports/figures/.
"""

import logging
import math
from pathlib import Path
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sensor_telemetry.csv"
FIG_DIR = BASE_DIR / "reports" / "figures"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
    df["power_w"] = df["torque_nm"] * (df["rotational_speed_rpm"] * 2 * math.pi / 60.0)
    df["wear_torque_product"] = df["tool_wear_min"] * df["torque_nm"]
    df = pd.get_dummies(df, columns=["machine_type"], drop_first=True)
    return df


def save_plots(
    df_raw: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    feature_names: list[str],
    importances: np.ndarray,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Distribución de modos de falla
    failure_counts = df_raw[["twf", "hdf", "pwf", "osf"]].sum().sort_values(ascending=False)
    plt.figure(figsize=(7, 4))
    sns.barplot(x=failure_counts.index.str.upper(), y=failure_counts.values, palette="Blues_d")
    plt.title("Distribución de Modos de Falla")
    plt.xlabel("Modo de Falla")
    plt.ylabel("Cantidad de Eventos")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "failure_modes_distribution.png", dpi=150)
    plt.close()

    # 2. Importancia de variables
    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
        "importance", ascending=True
    )
    plt.figure(figsize=(8, 5))
    plt.barh(imp_df["feature"], imp_df["importance"], color="#2563EB")
    plt.title("Importancia de Variables — Random Forest")
    plt.xlabel("Importancia Relativa")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close()

    # 3. Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Falla"],
        yticklabels=["Normal", "Falla"],
    )
    plt.title("Matriz de Confusión")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def main() -> None:
    df_raw = pd.read_csv(DATA_PATH)
    df = engineer_features(df_raw)

    drop_cols = ["udi", "machine_failure", "twf", "hdf", "pwf", "osf"]
    X = df.drop(columns=drop_cols)
    y = df["machine_failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("=== Reporte de Clasificación ===")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Falla"]))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

    save_plots(df_raw, y_test, y_pred, list(X.columns), model.feature_importances_)
    model_path = BASE_DIR / "models" / "rf_predictive_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Modelo guardado en: {model_path}")
    print(f"Gráficas guardadas en: {FIG_DIR}")


if __name__ == "__main__":
    main()

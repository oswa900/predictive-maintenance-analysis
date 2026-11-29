import unittest
import pandas as pd
from src.train_model import DATA_PATH, engineer_features


class TestPredictiveMaintenance(unittest.TestCase):
    def test_feature_engineering_columns(self):
        df_raw = pd.read_csv(DATA_PATH).head(50)
        df = engineer_features(df_raw)
        for col in ["temp_diff_k", "power_w", "wear_torque_product"]:
            self.assertIn(col, df.columns)
        self.assertTrue((df["power_w"] > 0).all())


if __name__ == "__main__":
    unittest.main()

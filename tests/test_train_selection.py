import unittest

from scripts.train import select_winning_model


class ModelSelectionTests(unittest.TestCase):
    def test_winner_is_selected_from_validation_metrics(self):
        validation_metrics = {
            "DecisionTree": {"roc_auc": 0.61, "precision": 0.90},
            "RandomForest": {"roc_auc": 0.70, "precision": 0.50},
            "XGBoost": {"roc_auc": 0.66, "precision": 0.60},
        }

        self.assertEqual(select_winning_model(validation_metrics), "RandomForest")

    def test_precision_breaks_validation_roc_auc_ties(self):
        validation_metrics = {
            "DecisionTree": {"roc_auc": 0.70, "precision": 0.60},
            "RandomForest": {"roc_auc": 0.70, "precision": 0.75},
        }

        self.assertEqual(select_winning_model(validation_metrics), "RandomForest")


if __name__ == "__main__":
    unittest.main()

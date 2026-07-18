from __future__ import annotations

from pathlib import Path

from src.config import MODEL_COMPARISON_FILE, MODEL_FILE
from src.data_loader import DatasetLoader
from src.evaluate_model import ModelEvaluator
from src.feature_engineering import FeatureEngineer
from src.logger import logger
from src.model_selection import ModelSelector
from src.utils import save_json, save_pickle


class ModelTrainer:
    def __init__(self) -> None:
        self.loader = DatasetLoader()
        self.engineer = FeatureEngineer()
        self.selector = ModelSelector()
        self.evaluator = ModelEvaluator()

    def train(self) -> None:
        df = self.loader.load_processed_data()
        if df.empty:
            logger.error("No dataset found to train.")
            return

        X, y = self.loader.split_features_target(df)
        x_train, x_valid, x_test, y_train, y_valid, y_test = self.loader.train_validation_test_split(X, y)

        x_train_transformed, y_train_encoded = self.engineer.fit_transform(x_train, y_train)
        x_valid_transformed = self.engineer.transform(x_valid)
        y_valid_encoded = self.engineer.encoder.transform(y_valid.astype(str))

        cross_results = self.selector.cross_validate(x_train_transformed, y_train_encoded)
        save_json({"model_comparison": cross_results}, MODEL_COMPARISON_FILE)
        logger.info("Saved cross-validation comparison to %s", MODEL_COMPARISON_FILE)

        best_model_name = max(cross_results, key=lambda x: x["f1_score"])["model"]
        best_model = self.selector.models[best_model_name]

        best_model.fit(x_train_transformed, y_train_encoded)

        save_pickle(best_model, MODEL_FILE)
        logger.info("Saved best model %s to %s", best_model_name, MODEL_FILE)

        self.evaluator.evaluate(
            best_model,
            x_valid_transformed,
            y_valid_encoded,
            self.engineer.encoder,
            self.engineer.feature_columns,
        )

        logger.info("Best model selected: %s", best_model_name)


def main() -> None:
    logger.info("Starting training pipeline.")
    trainer = ModelTrainer()
    trainer.train()
    logger.info("Training pipeline completed.")


if __name__ == "__main__":
    main()

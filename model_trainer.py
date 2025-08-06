"""
Model training module - Uses dataset exactly as prepared
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
from datetime import datetime
from config import OUTPUT_DIR

class ModelTrainer:
    def __init__(self):
        self.trained_models = {}
        self.model_configs = {
            # Regression models
            'linear_regression': LinearRegression(),
            'ridge_regression': Ridge(alpha=1.0),
            'lasso_regression': Lasso(alpha=0.1),
            'random_forest_reg': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'xgboost_reg': xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            ),
            'lightgbm_reg': lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            ),

            # Classification models
            'random_forest_cls': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'xgboost_cls': xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            ),
            'lightgbm_cls': lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        }

    def calculate_rmse(self, y_true, y_pred):
        try:
            return mean_squared_error(y_true, y_pred, squared=False)
        except TypeError:
            return np.sqrt(mean_squared_error(y_true, y_pred))

    def get_model_type(self, target_type):
        if 'direction' in target_type:
            return 'classification'
        else:
            return 'regression'

    def get_suitable_models(self, model_type):
        if model_type == 'regression':
            return {k: v for k, v in self.model_configs.items() if 'reg' in k or k in ['linear_regression', 'ridge_regression', 'lasso_regression']}
        else:
            return {k: v for k, v in self.model_configs.items() if 'cls' in k}

    def train_single_model(self, model_name, model, X_train, y_train, X_val, y_val, target_type, symbol,
                           dataset_features):
        print(f"  🔧 Training {model_name}...")

        try:
            print(f"    📊 Using dataset features: {dataset_features}")

            X_train_clean = X_train.replace([np.inf, -np.inf], np.nan).fillna(X_train.median())
            X_val_clean = X_val.replace([np.inf, -np.inf], np.nan).fillna(X_val.median())
            y_train_clean = y_train.fillna(y_train.median())
            y_val_clean = y_val.fillna(y_val.median())

            if any(sklearn_name in model_name.lower() for sklearn_name in
                   ['linear', 'ridge', 'lasso', 'random_forest']):
                print(f"    🔧 Converting to numpy for {model_name}")
                X_train_final = X_train_clean.values
                X_val_final = X_val_clean.values
            else:
                X_train_final = X_train_clean.copy()
                X_train_final.columns = [str(col) for col in X_train_final.columns]
                X_val_final = X_val_clean.copy()
                X_val_final.columns = [str(col) for col in X_val_final.columns]

            start_time = datetime.now()
            model.fit(X_train_final, y_train_clean)
            training_time = (datetime.now() - start_time).total_seconds()

            train_pred = model.predict(X_train_final)
            val_pred = model.predict(X_val_final)

            if hasattr(model, 'predict_proba'):
                train_score = accuracy_score(y_train_clean, train_pred)
                val_score = accuracy_score(y_val_clean, val_pred)

                metrics = {
                    'train_accuracy': train_score,
                    'val_accuracy': val_score,
                    'training_time': training_time
                }
                print(f"    ✅ Validation Accuracy: {val_score:.4f}")
            else:
                train_rmse = self.calculate_rmse(y_train_clean, train_pred)
                val_rmse = self.calculate_rmse(y_val_clean, val_pred)
                train_mae = mean_absolute_error(y_train_clean, train_pred)
                val_mae = mean_absolute_error(y_val_clean, val_pred)

                metrics = {
                    'train_rmse': train_rmse,
                    'val_rmse': val_rmse,
                    'train_mae': train_mae,
                    'val_mae': val_mae,
                    'training_time': training_time
                }
                print(f"    ✅ Validation RMSE: {val_rmse:.6f}")

            self.save_model_and_features(model, model_name, target_type, symbol,
                                         dataset_features)  # <-- FIXED: Use target_type

            return {
                'model': model,
                'metrics': metrics,
                'dataset_features': dataset_features,
                'model_name': model_name
            }

        except Exception as e:
            print(f"    ❌ Error training {model_name}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def save_model_and_features(self, model, model_name, target_type, symbol, features):
        target_type = target_type.lower()
        symbol_clean = symbol.replace('.NS', '').replace('.BO', '').lower()
        model_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_{target_type}_{model_name}_model.joblib")
        joblib.dump(model, model_path)
        features_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_{target_type}_{model_name}_features.joblib")
        joblib.dump(features, features_path)
        print(f"    💾 Saved: {model_path}")
        print(f"    💾 Saved: {features_path}")

    def train_all_models(self, dataset, target_type):
        print(f"\n🚀 TRAINING MODELS FOR: {target_type.upper()}")
        print("=" * 60)

        X_train = dataset['X_train']
        y_train = dataset['y_train']
        X_val = dataset['X_val']
        y_val = dataset['y_val']
        dataset_features = dataset['feature_names']

        print(f"📊 Training data shape: {X_train.shape}")
        print(f"📊 Dataset features: {dataset_features}")

        if list(X_train.columns) != dataset_features:
            print("❌ CRITICAL: Dataset feature mismatch!")
            print(f"X_train columns: {list(X_train.columns)}")
            print(f"Dataset features: {dataset_features}")
            raise ValueError("Feature mismatch in training data!")

        model_type = self.get_model_type(target_type)
        suitable_models = self.get_suitable_models(model_type)

        print(f"🎯 Model type: {model_type}")
        print(f"🔧 Training {len(suitable_models)} models...")

        results = {}

        for model_name, model in suitable_models.items():
            result = self.train_single_model(
                model_name, model, X_train, y_train, X_val, y_val,
                target_type, dataset['symbol'], dataset_features  # <-- FIXED: Use target_type
            )
            if result:
                results[model_name] = result

        print(f"\n✅ Successfully trained {len(results)}/{len(suitable_models)} models")
        self.trained_models[target_type] = results
        return results

    def create_results_summary(self, results, target_type):
        if not results:
            return None

        model_type = self.get_model_type(target_type)
        summary_data = []

        for model_name, result in results.items():
            metrics = result['metrics']

            if model_type == 'classification':
                summary_data.append({
                    'Model': model_name,
                    'Train_Accuracy': f"{metrics['train_accuracy']:.4f}",
                    'Val_Accuracy': f"{metrics['val_accuracy']:.4f}",
                    'Training_Time': f"{metrics['training_time']:.2f}s"
                })
            else:
                summary_data.append({
                    'Model': model_name,
                    'Train_RMSE': f"{metrics['train_rmse']:.6f}",
                    'Val_RMSE': f"{metrics['val_rmse']:.6f}",
                    'Training_Time': f"{metrics['training_time']:.2f}s"
                })

        summary_df = pd.DataFrame(summary_data)

        if model_type == 'classification':
            summary_df = summary_df.sort_values('Val_Accuracy', ascending=False)
        else:
            summary_df = summary_df.sort_values('Val_RMSE', ascending=True)

        print(f"\n📊 MODEL PERFORMANCE SUMMARY - {target_type.upper()}")
        print("=" * 80)
        print(summary_df.to_string(index=False))

        return summary_df

def train_models_for_all_tasks(datasets, symbol):
    trainer = ModelTrainer()
    all_results = {}
    all_summaries = {}

    print(f"\n🚀 TRAINING MODELS FOR ALL TASKS")
    print("=" * 80)

    for target_type, dataset in datasets.items():
        try:
            results = trainer.train_all_models(dataset, target_type)
            if results:
                all_results[target_type] = results
                summary = trainer.create_results_summary(results, target_type)
                all_summaries[target_type] = summary
        except Exception as e:
            print(f"❌ Error training models for {target_type}: {e}")
            continue

    return {
        'trainer': trainer,
        'results': all_results,
        'summaries': all_summaries,
        'saved_models': {}
    }

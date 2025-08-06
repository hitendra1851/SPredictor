"""
Model evaluation and testing module - Fixed version
"""
import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
from config import OUTPUT_DIR
import joblib

class ModelEvaluator:
    def __init__(self):
        self.evaluation_results = {}

    def calculate_rmse(self, y_true, y_pred):
        """Calculate RMSE - compatible with all scikit-learn versions"""
        try:
            # Try new version with squared parameter
            return mean_squared_error(y_true, y_pred, squared=False)
        except TypeError:
            # Fall back to manual calculation for older versions
            return np.sqrt(mean_squared_error(y_true, y_pred))

    def evaluate_regression_model(self, y_true, y_pred, model_name="Model"):
        """Evaluate regression model performance"""
        metrics = {
            'rmse': self.calculate_rmse(y_true, y_pred),
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred)
        }

        # Calculate MAPE, handling division by zero
        try:
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            if np.isfinite(mape):
                metrics['mape'] = mape
            else:
                metrics['mape'] = 0.0
        except:
            metrics['mape'] = 0.0

        return metrics

    def evaluate_classification_model(self, y_true, y_pred, model_name="Model"):
        """Evaluate classification model performance"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }

        return metrics

    def calculate_directional_accuracy(self, y_true, y_pred):
        """Calculate directional accuracy for returns prediction"""
        true_direction = (y_true > 0).astype(int)
        pred_direction = (y_pred > 0).astype(int)
        return accuracy_score(true_direction, pred_direction)

    def evaluate_model_on_test_set(self, model, dataset, target_type, model_name):
        print(f"🧪 Evaluating {model_name} on test set for {target_type}...")

        try:
            # FIX: normalize to lowercase when loading features
            symbol_clean = dataset['symbol'].replace('.NS', '').replace('.BO', '').lower()
            features_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_{target_type}_{model_name}_features.joblib")
            print(f"  🔍 Looking for features at: {features_path}")

            try:
                training_features = joblib.load(features_path)
                print(f"  📊 Loaded training features: {training_features}")
            except:
                print(f"  ❌ Could not load training features for {model_name}")
                return None

            X_test_full = dataset['X_test']
            y_test = dataset['y_test']

            available_features = [f for f in training_features if f in X_test_full.columns]
            missing_features = [f for f in training_features if f not in X_test_full.columns]

            if missing_features:
                print(f"  ❌ Missing features: {missing_features}")
                if len(available_features) == 0:
                    print(f"  ❌ No training features available!")
                    return None

            X_test = X_test_full[available_features].copy()
            X_test_clean = X_test.replace([np.inf, -np.inf], np.nan).fillna(X_test.median())
            y_test_clean = y_test.fillna(y_test.median())

            if any(sklearn_name in model_name.lower() for sklearn_name in
                   ['linear', 'ridge', 'lasso', 'random_forest']):
                print(f"    🔧 Converting to numpy for {model_name}")
                X_test_final = X_test_clean.values
            else:
                X_test_final = X_test_clean.copy()
                X_test_final.columns = [str(col) for col in X_test_final.columns]

            y_pred = model.predict(X_test_final)

            is_classification = 'direction' in target_type

            if is_classification:
                metrics = self.evaluate_classification_model(y_test_clean, y_pred, model_name)
                print(f"  📊 Test Accuracy: {metrics['accuracy']:.4f}")
            else:
                metrics = self.evaluate_regression_model(y_test_clean, y_pred, model_name)
                directional_acc = self.calculate_directional_accuracy(y_test_clean, y_pred)
                metrics['directional_accuracy'] = directional_acc
                print(f"  📊 Test RMSE: {metrics['rmse']:.6f}")
                print(f"  📊 Directional Accuracy: {directional_acc:.4f}")

            return {
                'metrics': metrics,
                'predictions': y_pred,
                'actual': y_test_clean,
                'test_dates': dataset['test_dates']
            }

        except Exception as e:
            print(f"  ❌ Error evaluating {model_name}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def create_prediction_vs_actual_plot(self, evaluation_result, target_type, model_name, symbol):
        """Create prediction vs actual plot"""
        if evaluation_result is None:
            print(f"⚠️ Skipping plot for {model_name} due to evaluation error")
            return

        y_test = evaluation_result['actual']
        y_pred = evaluation_result['predictions']
        test_dates = evaluation_result['test_dates']

        is_classification = 'direction' in target_type

        try:
            if is_classification:
                # For classification, show prediction accuracy over time
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))

                # Plot 1: Actual vs Predicted over time
                ax1.scatter(test_dates, y_test, alpha=0.7, label='Actual', color='blue', s=20)
                ax1.scatter(test_dates, y_pred, alpha=0.7, label='Predicted', color='red', s=20)
                ax1.set_ylabel('Direction (0=Down, 1=Up)')
                ax1.set_title(f'{model_name} - {target_type} - Classification Results')
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                # Plot 2: Confusion Matrix
                cm = confusion_matrix(y_test, y_pred)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                           xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
                ax2.set_title('Confusion Matrix')
                ax2.set_ylabel('Actual')
                ax2.set_xlabel('Predicted')

            else:
                # For regression, show actual vs predicted
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))

                # Plot 1: Time series of actual vs predicted
                ax1.plot(test_dates, y_test, label='Actual', linewidth=2, alpha=0.8)
                ax1.plot(test_dates, y_pred, label='Predicted', linewidth=2, alpha=0.8)
                ax1.set_ylabel('Returns')
                ax1.set_title(f'{model_name} - {target_type} - Prediction vs Actual')
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                # Plot 2: Scatter plot of predicted vs actual
                ax2.scatter(y_test, y_pred, alpha=0.6)

                # Perfect prediction line
                min_val = min(y_test.min(), y_pred.min())
                max_val = max(y_test.max(), y_pred.max())
                ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='Perfect Prediction')

                ax2.set_xlabel('Actual Returns')
                ax2.set_ylabel('Predicted Returns')
                ax2.set_title('Predicted vs Actual Scatter Plot')
                ax2.legend()
                ax2.grid(True, alpha=0.3)

            plt.tight_layout()

            # Save plot
            filename = f"{symbol.replace('.NS', '')}_{target_type}_{model_name}_evaluation.png"
            filepath = os.path.join(OUTPUT_DIR, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"💾 Evaluation plot saved: {filepath}")

            plt.show()

        except Exception as e:
            print(f"❌ Error creating plot for {model_name}: {e}")

    def create_model_comparison_plot(self, all_evaluation_results, target_type, symbol):
        """Create comparison plot for all models"""
        if not all_evaluation_results:
            print("⚠️ No evaluation results to compare")
            return

        is_classification = 'direction' in target_type

        if is_classification:
            metric_name = 'accuracy'
            metric_label = 'Accuracy'
        else:
            metric_name = 'rmse'
            metric_label = 'RMSE'

        # Extract metrics
        model_names = []
        metric_values = []

        for model_name, result in all_evaluation_results.items():
            if result and result['metrics']:
                model_names.append(model_name.replace('_', ' ').title())
                metric_values.append(result['metrics'][metric_name])

        if not metric_values:
            print("⚠️ No valid metrics to plot")
            return

        try:
            # Create bar plot
            plt.figure(figsize=(12, 6))
            bars = plt.bar(model_names, metric_values, color='skyblue', alpha=0.8)
            plt.xlabel('Models')
            plt.ylabel(metric_label)
            plt.title(f'Model Comparison - {target_type.replace("_", " ").title()} - Test {metric_label}')
            plt.xticks(rotation=45, ha='right')
            plt.grid(True, alpha=0.3, axis='y')

            # Add value labels on bars
            for bar, value in zip(bars, metric_values):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.4f}', ha='center', va='bottom')

            # Highlight best model
            if is_classification:
                best_idx = np.argmax(metric_values)
            else:
                best_idx = np.argmin(metric_values)

            bars[best_idx].set_color('gold')

            plt.tight_layout()

            # Save plot
            filename = f"{symbol.replace('.NS', '')}_{target_type}_model_comparison.png"
            filepath = os.path.join(OUTPUT_DIR, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"💾 Model comparison plot saved: {filepath}")

            plt.show()

        except Exception as e:
            print(f"❌ Error creating comparison plot: {e}")

    def create_comprehensive_evaluation_report(self, all_evaluation_results, target_type):
        """Create comprehensive evaluation report"""
        if not all_evaluation_results:
            print("⚠️ No evaluation results to report")
            return None

        is_classification = 'direction' in target_type
        report_data = []

        for model_name, result in all_evaluation_results.items():
            if result and result['metrics']:
                metrics = result['metrics']

                if is_classification:
                    report_data.append({
                        'Model': model_name,
                        'Accuracy': f"{metrics['accuracy']:.4f}",
                        'Precision': f"{metrics['precision']:.4f}",
                        'Recall': f"{metrics['recall']:.4f}",
                        'F1-Score': f"{metrics['f1']:.4f}"
                    })
                else:
                    report_data.append({
                        'Model': model_name,
                        'RMSE': f"{metrics['rmse']:.6f}",
                        'MAE': f"{metrics['mae']:.6f}",
                        'R²': f"{metrics['r2']:.4f}",
                        'MAPE': f"{metrics['mape']:.2f}%",
                        'Directional_Accuracy': f"{metrics['directional_accuracy']:.4f}"
                    })

        if not report_data:
            print("⚠️ No valid results to create report")
            return None

        report_df = pd.DataFrame(report_data)

        # Sort by performance
        if is_classification:
            report_df = report_df.sort_values('Accuracy', ascending=False)
        else:
            report_df = report_df.sort_values('RMSE', ascending=True)

        print(f"\n📊 COMPREHENSIVE TEST EVALUATION - {target_type.upper()}")
        print("=" * 100)
        print(report_df.to_string(index=False))

        return report_df

def evaluate_all_models(training_results, datasets, symbol):
    """Evaluate all trained models on test sets"""
    evaluator = ModelEvaluator()
    all_evaluation_results = {}

    print(f"\n🧪 EVALUATING ALL MODELS ON TEST SETS")
    print("=" * 80)

    results = training_results['results']

    for target_type, model_results in results.items():
        if target_type not in datasets:
            continue

        print(f"\n📊 EVALUATING MODELS FOR: {target_type.upper()}")
        print("-" * 60)

        task_evaluation_results = {}

        for model_name, model_data in model_results.items():
            model = model_data['model']
            dataset = datasets[target_type]

            # Evaluate model
            evaluation_result = evaluator.evaluate_model_on_test_set(
                model, dataset, target_type, model_name
            )

            if evaluation_result:
                task_evaluation_results[model_name] = evaluation_result

                # Create individual prediction plots
                evaluator.create_prediction_vs_actual_plot(
                    evaluation_result, target_type, model_name, symbol
                )

        # Only proceed if we have valid results
        if task_evaluation_results:
            # Store results
            all_evaluation_results[target_type] = task_evaluation_results

            # Create comparison plots
            evaluator.create_model_comparison_plot(
                task_evaluation_results, target_type, symbol
            )

            # Create comprehensive report
            evaluator.create_comprehensive_evaluation_report(
                task_evaluation_results, target_type
            )
        else:
            print(f"⚠️ No valid evaluation results for {target_type}")

    return all_evaluation_results
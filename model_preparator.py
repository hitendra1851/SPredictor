"""
Model data preparation module - Creates ONE dataset for ALL targets
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
import joblib
import os
from config import MODEL_PARAMS, TARGET_MAPPING, OUTPUT_DIR

class ModelPreparator:
    def __init__(self):
        self.scaler = None
        self.feature_selector = None
        self.selected_features = None
        self.target_columns = list(TARGET_MAPPING.values())
        self.params = MODEL_PARAMS

        # Create output directory if it doesn't exist
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def prepare_features_and_targets(self, df):
        """Separate features from targets and remove non-predictive columns"""
        print("🎯 Preparing features and targets...")

        # Columns to exclude from features
        exclude_columns = [
            'Next_Close', 'Next_Return', 'Next_Direction',
            'Next_Week_Close', 'Next_Week_Return', 'Next_Week_Direction',
            'Adj Close'
        ]

        # Get numeric feature columns
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        numeric_features = [col for col in feature_columns if df[col].dtype in ['int64', 'float64']]

        print(f"✅ Available {len(numeric_features)} numeric features")
        return numeric_features

    def create_time_series_splits(self, df):
        """Create time-aware train/validation/test splits"""
        print("📅 Creating time-series aware data splits...")

        total_samples = len(df)
        test_size = self.params['test_size']
        val_size = self.params['val_size']

        # Calculate split indices
        test_start = int(total_samples * (1 - test_size))
        val_start = int(total_samples * (1 - test_size - val_size))

        # Create splits
        train_data = df.iloc[:val_start].copy()
        val_data = df.iloc[val_start:test_start].copy()
        test_data = df.iloc[test_start:].copy()

        print(f"📊 Data Split Summary:")
        print(f"  🔹 Training:   {len(train_data):,} samples ({len(train_data)/total_samples:.1%})")
        print(f"  🔹 Validation: {len(val_data):,} samples ({len(val_data)/total_samples:.1%})")
        print(f"  🔹 Testing:    {len(test_data):,} samples ({len(test_data)/total_samples:.1%})")

        return train_data, val_data, test_data

    def select_best_features_once(self, X_train, y_train):
        """Select features ONCE using the first target variable"""
        max_features = self.params['max_features']
        method = self.params['feature_selection_method']

        print(f"🔍 Selecting best {max_features} features using {method} (ONCE for all targets)...")

        # Clean data for feature selection
        X_clean = X_train.replace([np.inf, -np.inf], np.nan)

        # Fill NaN with median for each column
        for col in X_clean.columns:
            if X_clean[col].isnull().any():
                median_val = X_clean[col].median()
                X_clean[col] = X_clean[col].fillna(median_val)

        y_clean = y_train.fillna(y_train.median())

        # Remove columns that are all NaN or constant
        X_clean = X_clean.loc[:, X_clean.var() > 0]

        # Adjust max_features if we have fewer features than requested
        actual_max_features = min(max_features, X_clean.shape[1])

        print(f"📊 Features after cleaning: {X_clean.shape[1]}")
        print(f"📊 Selecting {actual_max_features} best features")

        try:
            # Select method
            if method == 'mutual_info':
                selector = SelectKBest(score_func=mutual_info_regression, k=actual_max_features)
            else:
                selector = SelectKBest(score_func=f_regression, k=actual_max_features)

            # Fit selector
            X_selected = selector.fit_transform(X_clean, y_clean)
            selected_features = X_clean.columns[selector.get_support()].tolist()

            # Store for later use
            self.feature_selector = selector
            self.selected_features = selected_features

            print("✅ Selected features (will be used for ALL targets):")
            for i, feature in enumerate(selected_features):
                print(f"  {i+1:2d}. {feature}")

            return selected_features

        except Exception as e:
            print(f"❌ Error in feature selection: {e}")
            # Fallback: use top features by variance
            feature_vars = X_clean.var().sort_values(ascending=False)
            selected_features = feature_vars.head(actual_max_features).index.tolist()
            self.selected_features = selected_features
            print(f"⚠️ Using top {len(selected_features)} features by variance as fallback")
            return selected_features

    def scale_features(self, X_train, X_val, X_test):
        """Scale features using specified method"""
        method = self.params['scaling_method']
        print(f"⚖️ Scaling features using {method} scaling...")

        if method == 'robust':
            self.scaler = RobustScaler()
        else:
            self.scaler = StandardScaler()

        # Fit scaler on training data only
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_val_scaled = pd.DataFrame(
            self.scaler.transform(X_val),
            columns=X_val.columns,
            index=X_val.index
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )

        print("✅ Features scaled successfully")
        return X_train_scaled, X_val_scaled, X_test_scaled

def create_model_datasets(clean_data, symbol):
    """
    Create ONE consistent dataset for ALL target types
    """
    print(f"\n🚀 CREATING SINGLE DATASET FOR ALL TARGETS")
    print("=" * 80)

    # Create one preparator instance for all targets
    preparator = ModelPreparator()

    # Get all feature columns
    all_feature_columns = preparator.prepare_features_and_targets(clean_data)

    # Remove rows with missing ANY target variable
    target_columns = list(TARGET_MAPPING.values())
    df_clean = clean_data.dropna(subset=target_columns)
    print(f"📊 Samples with all valid targets: {len(df_clean):,}")

    # Create time-series splits ONCE
    train_data, val_data, test_data = preparator.create_time_series_splits(df_clean)

    # Extract features
    X_train_full = train_data[all_feature_columns].copy()
    X_val_full = val_data[all_feature_columns].copy()
    X_test_full = test_data[all_feature_columns].copy()

    # Feature selection ONCE using first target (Next_Return)
    y_train_for_selection = train_data['Next_Return'].copy()
    selected_features = preparator.select_best_features_once(X_train_full, y_train_for_selection)

    # Apply SAME selected features to all datasets
    X_train_selected = X_train_full[selected_features].copy()
    X_val_selected = X_val_full[selected_features].copy()
    X_test_selected = X_test_full[selected_features].copy()

    # Scale features ONCE
    X_train_scaled, X_val_scaled, X_test_scaled = preparator.scale_features(
        X_train_selected, X_val_selected, X_test_selected
    )

    # FINAL VERIFICATION
    print(f"\n🔍 FINAL VERIFICATION:")
    print(f"  Train features: {list(X_train_scaled.columns)}")
    print(f"  Val features: {list(X_val_scaled.columns)}")
    print(f"  Test features: {list(X_test_scaled.columns)}")

    if list(X_train_scaled.columns) == list(X_val_scaled.columns) == list(X_test_scaled.columns):
        print("  ✅ ALL DATASETS HAVE IDENTICAL FEATURES!")
    else:
        raise ValueError("Feature mismatch between train/val/test sets!")

    # Now create datasets for each target type using the SAME base data
    datasets = {}

    for target_key, target_col in TARGET_MAPPING.items():
        print(f"\n📊 Creating dataset for {target_key} (target: {target_col})")

        # Extract targets for this specific task
        y_train = train_data[target_col].copy()
        y_val = val_data[target_col].copy()
        y_test = test_data[target_col].copy()

        # Create dataset with SAME features but different targets
        datasets[target_key] = {
            'X_train': X_train_scaled.copy(),  # SAME features for all
            'X_val': X_val_scaled.copy(),      # SAME features for all
            'X_test': X_test_scaled.copy(),    # SAME features for all
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'feature_names': selected_features,  # SAME features for all
            'target_name': target_col,
            'train_dates': train_data.index,
            'val_dates': val_data.index,
            'test_dates': test_data.index,
            'scaler': preparator.scaler,
            'feature_selector': preparator.feature_selector,
            'symbol': symbol
        }

        print(f"  ✅ Dataset created - Features: {len(selected_features)}, Samples: {len(y_train)}")

    # Save the common preprocessors
    symbol_clean = symbol.replace('.NS', '').replace('.BO', '').lower()
    scaler_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_common_scaler.joblib")
    features_path = os.path.join(OUTPUT_DIR, f"{symbol_clean}_common_features.joblib")

    joblib.dump(preparator.scaler, scaler_path)
    joblib.dump(selected_features, features_path)

    print(f"\n💾 Saved common preprocessors:")
    print(f"  📊 Scaler: {scaler_path}")
    print(f"  🔍 Features: {features_path}")

    print(f"\n✅ CREATED {len(datasets)} DATASETS WITH IDENTICAL FEATURES")
    return datasets
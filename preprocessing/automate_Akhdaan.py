"""
Automated Preprocessing Script for Wine Quality Dataset
Converted from Eksperimen_Akhdaan.ipynb for Criterion 1 - Skilled/Advanced
Author: Muhammad Akhdaan
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_raw_data(raw_data_dir: str = "wine_quality_raw") -> pd.DataFrame:
    """
    Load and combine red and white wine quality datasets.
    
    Args:
        raw_data_dir: Directory containing raw CSV files
        
    Returns:
        Combined DataFrame with wine_type column
    """
    red_path = os.path.join(raw_data_dir, "winequality-red.csv")
    white_path = os.path.join(raw_data_dir, "winequality-white.csv")
    
    if not os.path.exists(red_path) or not os.path.exists(white_path):
        raise FileNotFoundError(f"Raw data files not found in {raw_data_dir}")
    
    df_red = pd.read_csv(red_path, sep=';')
    df_white = pd.read_csv(white_path, sep=';')
    
    df_red['wine_type'] = 'red'
    df_white['wine_type'] = 'white'
    
    df = pd.concat([df_red, df_white], ignore_index=True)
    print(f"Loaded {len(df)} samples (Red: {len(df_red)}, White: {len(df_white)})")
    return df


def explore_data(df: pd.DataFrame) -> dict:
    """
    Perform basic exploratory data analysis.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with EDA results
    """
    eda_results = {
        "shape": df.shape,
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "describe": df.describe().to_dict(),
        "quality_distribution": df['quality'].value_counts().sort_index().to_dict(),
        "wine_type_distribution": df['wine_type'].value_counts().to_dict()
    }
    
    print("=== EDA Summary ===")
    print(f"Shape: {eda_results['shape']}")
    print(f"Missing values: {sum(eda_results['missing_values'].values())}")
    print(f"Quality distribution: {eda_results['quality_distribution']}")
    print(f"Wine type distribution: {eda_results['wine_type_distribution']}")
    
    return eda_results


def preprocess_data(df: pd.DataFrame) -> tuple:
    """
    Preprocess the wine quality dataset for classification.
    
    Steps:
    1. Convert quality to categorical labels (Low: 0-4, Medium: 5-6, High: 7-9)
    2. Encode categorical features (wine_type, quality_label)
    3. Split features and target
    4. Train-test split with stratification
    5. Feature scaling with StandardScaler
    
    Args:
        df: Raw combined DataFrame
        
    Returns:
        Tuple of (X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names)
    """
    # Convert quality to categorical labels
    def quality_to_label(q):
        if q <= 4:
            return 'Low'
        elif q <= 6:
            return 'Medium'
        else:
            return 'High'
    
    df = df.copy()
    df['quality_label'] = df['quality'].apply(quality_to_label)
    
    print("\nQuality Distribution After Binning:")
    print(df['quality_label'].value_counts())
    
    # Encode categorical features
    df['wine_type_encoded'] = df['wine_type'].map({'red': 0, 'white': 1})
    df['quality_label_encoded'] = df['quality_label'].map({'Low': 0, 'Medium': 1, 'High': 2})
    
    # Features and target
    feature_cols = [c for c in df.columns if c not in ['quality', 'quality_label', 'quality_label_encoded', 'wine_type']]
    X = df[feature_cols]
    y = df['quality_label_encoded']
    
    print(f"\nFeatures: {feature_cols}")
    print(f"Feature count: {len(feature_cols)}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")
    print("Train class distribution:")
    print(y_train.value_counts().sort_index())
    print("Test class distribution:")
    print(y_test.value_counts().sort_index())
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, scaler, feature_cols


def save_preprocessed_data(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    scaler: StandardScaler,
    feature_names: list,
    output_dir: str = "preprocessing/wine_quality_preprocessing"
) -> dict:
    """
    Save preprocessed data and artifacts to disk.
    
    Args:
        X_train: Scaled training features
        X_test: Scaled test features
        y_train: Training labels
        y_test: Test labels
        scaler: Fitted StandardScaler
        feature_names: List of feature column names
        output_dir: Output directory path
        
    Returns:
        Dictionary with saved file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    saved_files = {}
    
    # Save numpy arrays
    train_path = os.path.join(output_dir, "X_train.npy")
    test_path = os.path.join(output_dir, "X_test.npy")
    y_train_path = os.path.join(output_dir, "y_train.npy")
    y_test_path = os.path.join(output_dir, "y_test.npy")
    
    np.save(train_path, X_train)
    np.save(test_path, X_test)
    np.save(y_train_path, y_train)
    np.save(y_test_path, y_test)
    
    saved_files['X_train'] = train_path
    saved_files['X_test'] = test_path
    saved_files['y_train'] = y_train_path
    saved_files['y_test'] = y_test_path
    
    # Save scaler
    scaler_path = os.path.join(output_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    saved_files['scaler'] = scaler_path
    
    # Save feature names
    feature_path = os.path.join(output_dir, "feature_names.txt")
    with open(feature_path, 'w') as f:
        f.write('\n'.join(feature_names))
    saved_files['feature_names'] = feature_path
    
    # Save metadata
    import json
    metadata = {
        "n_samples_train": int(X_train.shape[0]),
        "n_samples_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "feature_names": feature_names,
        "class_names": ["Low", "Medium", "High"],
        "class_distribution_train": {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
        "class_distribution_test": {str(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}
    }
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    saved_files['metadata'] = metadata_path
    
    print(f"\n=== Saved Files ===")
    for name, path in saved_files.items():
        print(f"  {name}: {path}")
    
    return saved_files


def run_preprocessing_pipeline(
    raw_data_dir: str = "wine_quality_raw",
    output_dir: str = "preprocessing/wine_quality_preprocessing"
) -> dict:
    """
    Run the complete preprocessing pipeline.
    
    Args:
        raw_data_dir: Directory containing raw CSV files
        output_dir: Directory to save preprocessed data
        
    Returns:
        Dictionary with pipeline results and saved file paths
    """
    print("=" * 50)
    print("WINE QUALITY PREPROCESSING PIPELINE")
    print("=" * 50)
    
    # Step 1: Load data
    print("\n[1/4] Loading raw data...")
    df = load_raw_data(raw_data_dir)
    
    # Step 2: EDA
    print("\n[2/4] Performing EDA...")
    eda_results = explore_data(df)
    
    # Step 3: Preprocess
    print("\n[3/4] Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(df)
    
    # Step 4: Save
    print("\n[4/4] Saving preprocessed data...")
    saved_files = save_preprocessed_data(
        X_train, X_test, y_train, y_test, scaler, feature_names, output_dir
    )
    
    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    
    return {
        "eda_results": eda_results,
        "saved_files": saved_files,
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
        "feature_names": feature_names
    }


if __name__ == "__main__":
    import sys
    
    # Allow custom paths via command line arguments
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else "../wine_quality_raw"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "wine_quality_preprocessing"
    
    results = run_preprocessing_pipeline(raw_dir, out_dir)
    
    # Exit with success code
    sys.exit(0)
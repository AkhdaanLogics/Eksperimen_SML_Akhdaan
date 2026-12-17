import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import fetch_openml  # fallback kalau URL UCI down

def preprocess_data(test_size=0.2, random_state=42):
    """
    Otomatisasi preprocessing Wine Quality dataset.
    Return: X_train_scaled, X_test_scaled, y_train, y_test
    """
    # 1. Load data (dari UCI URL, fallback ke OpenML)
    try:
        url_red = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
        url_white = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
        df_red = pd.read_csv(url_red, sep=';')
        df_white = pd.read_csv(url_white, sep=';')
    except:
        # Fallback: fetch_openml (wine quality ada di OpenML)
        from sklearn.datasets import fetch_openml
        wine = fetch_openml(name='wine-quality', version=1, as_frame=True)
        df = wine.frame
        # Split red/white tidak tersedia, skip wine_type
        df['wine_type'] = 'unknown'
    
    df_red['wine_type'] = 'red'
    df_white['wine_type'] = 'white'
    df = pd.concat([df_red, df_white], ignore_index=True)
    
    # 2. Handle missing values
    df = df.dropna()
    
    # 3. Encode wine_type
    le = LabelEncoder()
    df['wine_type_encoded'] = le.fit_transform(df['wine_type'])
    
    # 4. Target: quality >= 7 -> good (1), else 0
    df['quality_binary'] = (df['quality'] >= 7).astype(int)
    
    # 5. Features & target
    X = df.drop(['quality', 'wine_type', 'quality_binary'], axis=1)
    y = df['quality_binary']
    
    # 6. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 7. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 8. Save artifacts (optional, untuk inference)
    output_dir = os.path.join(os.path.dirname(__file__), 'namadataset_preprocessing')
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))
    joblib.dump(le, os.path.join(output_dir, 'label_encoder_wine_type.pkl'))
    joblib.dump(X.columns.tolist(), os.path.join(output_dir, 'feature_names.pkl'))
    
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = preprocess_data()
    print("Otomatisasi preprocessing berhasil dijalankan!")
    print(f"Ukuran data training: {X_train.shape}")
    print(f"Ukuran data testing: {X_test.shape}")
    print(f"Distribusi target train: {np.bincount(y_train)}")
    print(f"Distribusi target test: {np.bincount(y_test)}")
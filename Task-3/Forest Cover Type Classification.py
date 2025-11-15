
import os
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

import matplotlib.pyplot as plt
import seaborn as sns

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

# ----------------------------- Helper functions -----------------------------

def load_covertype(local_path='covtype.data.gz'):
    if not os.path.exists(local_path):
        raise FileNotFoundError(f"File {local_path} not found. Download covtype.data.gz from UCI repository.")

    columns = [
        'Elevation','Aspect','Slope',
        'Horizontal_Distance_To_Hydrology','Vertical_Distance_To_Hydrology',
        'Horizontal_Distance_To_Roadways','Hillshade_9am','Hillshade_Noon','Hillshade_3pm',
        'Horizontal_Distance_To_Fire_Points'
    ] + [f'Wilderness_Area{i}' for i in range(1,5)] + [f'Soil_Type{i}' for i in range(1,41)] + ['Cover_Type']

    df = pd.read_csv(local_path, header=None, names=columns, compression='gzip')
    X = df.drop('Cover_Type', axis=1)
    y = df['Cover_Type']
    return X, y


def summarize_data(X, y, n=5):
    print('\nData summary:')
    print('X shape:', X.shape)
    print('y shape:', y.shape)
    print('\nTarget distribution:')
    print(y.value_counts(normalize=True).sort_index())
    print('\nFirst rows:')
    display_df = pd.concat([X.head(n), y.head(n)], axis=1)
    print(display_df)

# ----------------------------- Preprocessing --------------------------------

def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    transformers = []
    if numeric_cols:
        transformers.append(('num', StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols))

    preprocessor = ColumnTransformer(transformers) if transformers else 'passthrough'
    return preprocessor

# ----------------------------- Evaluation ----------------------------------

def evaluate_model(model, X_val, y_val, labels=None, plot_cm=True, top_k_features=20, feature_names=None):
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    print('\nAccuracy:', acc)
    print('\nClassification report:')
    print(classification_report(y_val, preds))

    if plot_cm:
        cm = confusion_matrix(y_val, preds)
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.show()

    # Feature importance (model-based)
    if hasattr(model, 'feature_importances_') and feature_names is not None:
        fi = model.feature_importances_
        fi_series = pd.Series(fi, index=feature_names).sort_values(ascending=False)[:top_k_features]
        plt.figure(figsize=(8,6))
        fi_series.plot(kind='bar')
        plt.title('Top feature importances (model)')
        plt.tight_layout()
        plt.show()

    # Permutation importance (optional)
    try:
        print('\nComputing permutation importance (may take time)...')
        r = permutation_importance(model, X_val, y_val, n_repeats=5, random_state=42, n_jobs=-1)
        perm_series = pd.Series(r.importances_mean, index=feature_names).sort_values(ascending=False)[:top_k_features]
        plt.figure(figsize=(8,6))
        perm_series.plot(kind='bar')
        plt.title('Top feature importances (permutation)')
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print('Permutation importance skipped:', e)

# ----------------------------- Main pipeline --------------------------------

def main(fast_mode=True):
    X, y = load_covertype()
    summarize_data(X, y)

    if fast_mode:
        print('\nFast mode enabled: reducing dataset size and number of trees for quick testing')
        sample_size = 50000
        X = X.sample(sample_size, random_state=42)
        y = y.loc[X.index]
        n_estimators = 50
    else:
        n_estimators = 200

    # train/test split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

    preprocessor = build_preprocessor(X_train)

    # Pipeline for Random Forest
    rf_pipeline = Pipeline([('pre', preprocessor), ('rf', RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1))])
    print('\nFitting Random Forest pipeline...')
    rf_pipeline.fit(X_train, y_train)

    # Evaluate RF
    evaluate_model(rf_pipeline.named_steps['rf'],
                   rf_pipeline.named_steps['pre'].transform(X_val) if preprocessor != 'passthrough' else X_val,
                   y_val,
                   feature_names=(X.columns.tolist() if preprocessor != 'passthrough' else None))

    # Pipeline for XGBoost (if installed)
    if XGBClassifier is not None:
        xgb_pipeline = Pipeline([('pre', preprocessor), ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42, n_jobs=-1))])
        print('\nFitting XGBoost pipeline...')
        xgb_pipeline.fit(X_train, y_train)
        evaluate_model(xgb_pipeline.named_steps['xgb'],
                       xgb_pipeline.named_steps['pre'].transform(X_val) if preprocessor != 'passthrough' else X_val,
                       y_val,
                       feature_names=(X.columns.tolist() if preprocessor != 'passthrough' else None))

    print('\nFinal evaluation on test set using RF pipeline...')
    X_test_trans = rf_pipeline.named_steps['pre'].transform(X_test) if preprocessor != 'passthrough' else X_test
    evaluate_model(rf_pipeline.named_steps['rf'], X_test_trans, y_test, feature_names=(X.columns.tolist() if preprocessor != 'passthrough' else None))


if __name__ == '__main__':
    main(fast_mode=True)
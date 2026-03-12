import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Fraud Detection Pipeline
# Author: Hemanth Sai Gogineni
# Role: Data Scientist @ Mizuho Bank
# ============================================================


def load_transaction_data(filepath: str) -> pd.DataFrame:
    """
    Load and preprocess financial transaction data for fraud detection.
    Handles class imbalance, feature engineering, and data quality checks.
    """
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Fraud rate: {df['is_fraud'].mean():.2%}")
    print(f"Missing values: {df.isnull().sum().sum()}")

    # Fill missing values
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Feature engineering for fraud patterns
    if 'transaction_amount' in df.columns and 'avg_amount' in df.columns:
        df['amount_deviation'] = (df['transaction_amount'] - df['avg_amount']) / (df['avg_amount'] + 1)
    if 'transaction_time' in df.columns:
        df['is_night'] = ((df['transaction_time'] >= 22) | (df['transaction_time'] <= 6)).astype(int)
    if 'num_transactions_1h' in df.columns:
        df['high_velocity'] = (df['num_transactions_1h'] > 5).astype(int)

    return df


def handle_class_imbalance(X_train: np.ndarray, y_train: np.ndarray,
                            strategy: str = 'smote') -> tuple:
    """
    Handle severe class imbalance in fraud detection datasets.
    Supports SMOTE oversampling or class weight adjustment.
    """
    from collections import Counter
    print(f"Class distribution before: {Counter(y_train)}")

    if strategy == 'smote':
        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42, k_neighbors=5)
            X_res, y_res = smote.fit_resample(X_train, y_train)
            print(f"Class distribution after SMOTE: {Counter(y_res)}")
            return X_res, y_res
        except ImportError:
            print("imbalanced-learn not installed. Using class weights instead.")

    # Fallback: return original with class weights
    print("Using class weight adjustment strategy.")
    return X_train, y_train


def train_fraud_models(X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Train multiple fraud detection models and compare performance.
    Fraud detection prioritizes recall (catch all fraud) while minimizing false positives.
    """
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"Scale pos weight (class imbalance ratio): {scale_pos_weight:.1f}")

    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        ),
        'XGBoost': XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            scale_pos_weight=scale_pos_weight,
            eval_metric='aucpr',
            random_state=42,
            use_label_encoder=False
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            class_weight='balanced',
            random_state=42,
            verbose=-1
        )
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        auc_roc = roc_auc_score(y_test, y_proba)
        avg_precision = average_precision_score(y_test, y_proba)

        results[name] = {'AUC-ROC': auc_roc, 'Avg Precision': avg_precision}
        trained_models[name] = model

        print(f"  AUC-ROC: {auc_roc:.4f}")
        print(f"  Avg Precision (AP): {avg_precision:.4f}")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))

    return results, trained_models


def anomaly_detection_isolation_forest(X_train: np.ndarray, X_test: np.ndarray,
                                        contamination: float = 0.01) -> np.ndarray:
    """
    Unsupervised anomaly detection using Isolation Forest.
    Useful for detecting novel fraud patterns not in training data.
    """
    print("\nRunning Isolation Forest anomaly detection...")
    iso_forest = IsolationForest(
        contamination=contamination,
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    iso_forest.fit(X_train)
    anomaly_scores = iso_forest.decision_function(X_test)
    predictions = iso_forest.predict(X_test)  # -1 = anomaly, 1 = normal
    fraud_flags = (predictions == -1).astype(int)
    print(f"Isolation Forest flagged {fraud_flags.sum()} anomalies ({fraud_flags.mean():.2%})")
    return fraud_flags, anomaly_scores


def plot_precision_recall_curves(trained_models: dict, X_test: np.ndarray, y_test: np.ndarray):
    """
    Plot Precision-Recall curves for all models.
    More informative than ROC curve for imbalanced fraud datasets.
    """
    plt.figure(figsize=(10, 7))
    colors = ['blue', 'orange', 'green', 'red']

    for (name, model), color in zip(trained_models.items(), colors):
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        plt.plot(recall, precision, color=color, label=f'{name} (AP={ap:.3f})')

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves - Fraud Detection\n(Mizuho Bank)')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('precision_recall_curves.png')
    plt.show()


def plot_feature_importance(model, feature_names: list, top_n: int = 15):
    """
    Plot top feature importances for tree-based fraud detection model.
    """
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.nlargest(top_n).sort_values()

    plt.figure(figsize=(10, 6))
    importances.plot(kind='barh', color='steelblue')
    plt.title(f'Top {top_n} Feature Importances - Fraud Detection')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.show()


if __name__ == '__main__':
    # Simulate financial transaction dataset
    np.random.seed(42)
    n = 50000
    fraud_rate = 0.015  # 1.5% fraud rate (realistic)

    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    # Legitimate transactions
    legit = pd.DataFrame({
        'transaction_amount': np.random.lognormal(5, 1, n_legit),
        'avg_amount': np.random.lognormal(5, 0.5, n_legit),
        'transaction_time': np.random.randint(8, 22, n_legit),
        'num_transactions_1h': np.random.poisson(1, n_legit),
        'distance_from_home': np.random.exponential(20, n_legit),
        'credit_score': np.random.randint(600, 850, n_legit),
        'account_age_days': np.random.randint(180, 3650, n_legit),
        'is_fraud': 0
    })

    # Fraudulent transactions (different distribution)
    fraud = pd.DataFrame({
        'transaction_amount': np.random.lognormal(7, 1.5, n_fraud),  # higher amounts
        'avg_amount': np.random.lognormal(5, 0.5, n_fraud),
        'transaction_time': np.random.choice(list(range(0, 6)) + list(range(23, 24)), n_fraud),  # night
        'num_transactions_1h': np.random.poisson(6, n_fraud),  # high velocity
        'distance_from_home': np.random.exponential(200, n_fraud),  # far from home
        'credit_score': np.random.randint(300, 650, n_fraud),
        'account_age_days': np.random.randint(1, 90, n_fraud),  # new accounts
        'is_fraud': 1
    })

    df = pd.concat([legit, fraud]).sample(frac=1, random_state=42).reset_index(drop=True)
    df['amount_deviation'] = (df['transaction_amount'] - df['avg_amount']) / (df['avg_amount'] + 1)
    df['is_night'] = ((df['transaction_time'] >= 22) | (df['transaction_time'] <= 6)).astype(int)
    df['high_velocity'] = (df['num_transactions_1h'] > 5).astype(int)

    print(f"Dataset: {df.shape}, Fraud rate: {df['is_fraud'].mean():.2%}")

    feature_cols = ['transaction_amount', 'avg_amount', 'transaction_time',
                    'num_transactions_1h', 'distance_from_home', 'credit_score',
                    'account_age_days', 'amount_deviation', 'is_night', 'high_velocity']
    X = df[feature_cols].values
    y = df['is_fraud'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2,
                                                        random_state=42, stratify=y)

    # Handle imbalance with SMOTE
    X_train_res, y_train_res = handle_class_imbalance(X_train, y_train)

    # Train all models
    results, trained_models = train_fraud_models(X_train_res, y_train_res, X_test, y_test)

    # Anomaly detection
    fraud_flags, anomaly_scores = anomaly_detection_isolation_forest(X_train, X_test)

    # Plot PR curves
    plot_precision_recall_curves(trained_models, X_test, y_test)
    plot_feature_importance(trained_models['XGBoost'], feature_cols)

    print("\n===== Summary =====")
    for model_name, metrics in sorted(results.items(), key=lambda x: x[1]['AUC-ROC'], reverse=True):
        print(f"{model_name}: AUC-ROC={metrics['AUC-ROC']:.4f}, AP={metrics['Avg Precision']:.4f}")

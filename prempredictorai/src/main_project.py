import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, log_loss,
    mean_absolute_error, mean_squared_error, f1_score
)
from sklearn.dummy import DummyClassifier, DummyRegressor
import warnings

# Import data processing from data_split module
from data_split import load_and_prepare_data, SplitConfig

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


# -----------------------------
# Helper Functions
# -----------------------------
def ranked_probability_score(y_true, probs):
    """
    Compute Ranked Probability Score (RPS) for ordered multi-class outcomes.
    
    For 3-class ordered outcomes (Home=0, Draw=1, Away=2):
    - Cumulative predicted: P1 = P(Home), P2 = P(Home) + P(Draw)
    - Cumulative observed: O1 = 1 if Home else 0, O2 = 1 if Home or Draw else 0
    - RPS = mean over samples of ((P1-O1)^2 + (P2-O2)^2) / 2
    
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True integer-encoded labels (0=Home, 1=Draw, 2=Away)
    probs : array-like of shape (n_samples, 3)
        Predicted probabilities for each class [P(Home), P(Draw), P(Away)]
        
    Returns
    -------
    float
        Mean RPS over all samples (lower is better)
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    n_samples = len(y_true)
    
    rps_sum = 0.0
    for i in range(n_samples):
        # Cumulative predicted probabilities
        P1 = probs[i, 0]  # P(Home)
        P2 = probs[i, 0] + probs[i, 1]  # P(Home) + P(Draw)
        
        # Cumulative observed (one-hot based on true class)
        true_class = y_true[i]
        O1 = 1.0 if true_class == 0 else 0.0  # 1 if Home
        O2 = 1.0 if true_class <= 1 else 0.0  # 1 if Home or Draw
        
        # Per-sample RPS
        rps_i = ((P1 - O1) ** 2 + (P2 - O2) ** 2) / 2
        rps_sum += rps_i
    
    return rps_sum / n_samples


# -----------------------------
# Model Training
# -----------------------------
def train_classification(X_train, y_train):
    """
    Logistic Regression (One vs Rest).
    Using 'balanced' class weight to handle fewer Draws.
    """
    print("\nTraining Logistic Regression (One-vs-Rest)...")
    # multi_class='ovr' ensures One vs Rest strategy
    clf = LogisticRegression(multi_class='ovr', class_weight='balanced', solver='liblinear', random_state=42)
    clf.fit(X_train, y_train)
    return clf


def train_regression(X_train, y_train):
    """
    Poisson Regression for Scorelines.
    Fits separate models for home goals and away goals.
    
    Returns
    -------
    tuple
        (home_goals_model, away_goals_model)
    """
    print("Training Poisson Regressors for scorelines...")
    
    # Convert y_train to numpy array if it's a DataFrame
    y_train = np.asarray(y_train)
    
    # Fit model for home goals (first column)
    home_model = PoissonRegressor(alpha=1.0, max_iter=1000)
    home_model.fit(X_train, y_train[:, 0])
    
    # Fit model for away goals (second column)
    away_model = PoissonRegressor(alpha=1.0, max_iter=1000)
    away_model.fit(X_train, y_train[:, 1])
    
    return (home_model, away_model)


# -----------------------------
# Evaluation
# -----------------------------
def evaluate_classification(model, X, y, set_name="Test"):
    preds = model.predict(X)
    probs = model.predict_proba(X)
    
    print(f"\n--- {set_name} Classification Metrics ---")
    print(f"Accuracy: {accuracy_score(y, preds):.4f}")
    print(f"F1 Score (Macro): {f1_score(y, preds, average='macro'):.4f}")
    print(f"Log Loss: {log_loss(y, probs):.4f}")
    
    # Brier Score (Multi-class definition: sum of squared differences)
    # Create one-hot encoding with exactly 3 columns (0=Home, 1=Draw, 2=Away)
    # This ensures shapes always match even if some classes are missing in the split
    y_array = np.asarray(y)
    n_samples = len(y_array)
    y_ohe = np.zeros((n_samples, 3))
    for i, label in enumerate(y_array):
        y_ohe[i, label] = 1.0
        
    brier = np.mean(np.sum((probs - y_ohe)**2, axis=1))
    print(f"Brier Score: {brier:.4f}")
    
    # Ranked Probability Score
    rps = ranked_probability_score(y, probs)
    print(f"RPS: {rps:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y, preds, target_names=['Home', 'Draw', 'Away']))


def evaluate_regression(model, X, y_true, set_name="Test"):
    # Unpack the Poisson models
    home_model, away_model = model
    
    # Generate predictions from both models
    home_preds = home_model.predict(X)
    away_preds = away_model.predict(X)
    preds = np.column_stack([home_preds, away_preds])
    
    # Convert y_true to numpy array if needed
    y_true = np.asarray(y_true)
    
    # Calculate error metrics on continuous output
    mae = mean_absolute_error(y_true, preds)
    rmse = np.sqrt(mean_squared_error(y_true, preds))
    
    print(f"\n--- {set_name} Regression Metrics (Scorelines) ---")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    
    # Check exact score match (rounded)
    preds_rounded = np.round(preds)
    exact_matches = np.all(preds_rounded == y_true, axis=1).mean()
    print(f"Exact Scoreline Match Rate (Rounded): {exact_matches:.2%}")


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    # 1. Load and prepare data using the data_split module
    config = SplitConfig()
    
    result = load_and_prepare_data(config)
    (X_train, y_cls_train, y_reg_train,
     X_val, y_cls_val, y_reg_val,
     X_test, y_cls_test, y_reg_test,
     scaler, feature_names) = result
    
    # 2. Baselines (Rubric requirement)
    # Classifier Baseline: Most Frequent (usually Home Win)
    dummy_clf = DummyClassifier(strategy="most_frequent")
    dummy_clf.fit(X_train, y_cls_train)
    print("\n[Baseline] Classification (Most Frequent):")
    print(f"Accuracy: {dummy_clf.score(X_test, y_cls_test):.4f}")
    
    # Classifier Baseline: Probability-based (matches class prior distribution)
    dummy_clf_prob = DummyClassifier(strategy="prior")
    dummy_clf_prob.fit(X_train, y_cls_train)
    print("\n[Baseline] Classification (Probability/Prior):")
    evaluate_classification(dummy_clf_prob, X_test, y_cls_test, set_name="Test (Probability Baseline)")
    
    # Regressor Baseline: Mean
    dummy_reg = DummyRegressor(strategy="mean")
    dummy_reg.fit(X_train, y_reg_train)
    base_preds = dummy_reg.predict(X_test)
    print("\n[Baseline] Regression (Mean):")
    print(f"MAE: {mean_absolute_error(y_reg_test, base_preds):.4f}")

    # 3. Train Models
    cls_model = train_classification(X_train, y_cls_train)
    reg_model = train_regression(X_train, y_reg_train)
    
    # 4. Validate (on Validation Set) - Good for tuning
    evaluate_classification(cls_model, X_val, y_cls_val, set_name="Validation")
    evaluate_regression(reg_model, X_val, y_reg_val, set_name="Validation")
    
    # 5. Final Test (on Test Set) - For final report
    evaluate_classification(cls_model, X_test, y_cls_test, set_name="Test")
    evaluate_regression(reg_model, X_test, y_reg_test, set_name="Test")
    
    print("\nDone. Copy these results into your report.")

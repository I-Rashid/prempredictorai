# src/demo.py
"""
Demo script that shows model predictions alongside actual match results.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings

# Import from project modules
from data_split import load_matches, calculate_features, split_by_date, SplitConfig
from main_project import train_classification, train_regression

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


def prepare_demo_data(config: SplitConfig = None):
    """
    Load and prepare data while keeping original match info for display.
    
    Returns
    -------
    tuple
        (train_df, test_df, X_train, X_test, y_cls_train, y_cls_test, 
         y_reg_train, y_reg_test, scaler, feature_cols)
    """
    if config is None:
        config = SplitConfig()
    
    # Load and feature-engineer
    df = load_matches(config)
    df_featured, feature_cols = calculate_features(df)
    
    # Encode outcome
    outcome_map = {'H': 0, 'D': 1, 'A': 2}
    df_featured = df_featured.copy()
    df_featured['outcome_enc'] = df_featured['outcome'].map(outcome_map)
    
    # Split by date (keeping full dataframes)
    train_df, val_df, test_df = split_by_date(df_featured, config)
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols])
    X_test = scaler.transform(test_df[feature_cols])
    
    # Targets
    y_cls_train = train_df['outcome_enc']
    y_cls_test = test_df['outcome_enc']
    y_reg_train = train_df[['home_goals', 'away_goals']].values
    y_reg_test = test_df[['home_goals', 'away_goals']].values
    
    return (train_df, test_df, X_train, X_test, 
            y_cls_train, y_cls_test, y_reg_train, y_reg_test,
            scaler, feature_cols)


def outcome_to_text(code):
    """Convert outcome code to readable text."""
    mapping = {0: 'Home Win', 1: 'Draw', 2: 'Away Win'}
    return mapping.get(code, 'Unknown')


def outcome_letter(code):
    """Convert outcome code to letter."""
    mapping = {0: 'H', 1: 'D', 2: 'A'}
    return mapping.get(code, '?')


def print_header():
    """Print a nice header for the demo output."""
    print("\n" + "=" * 100)
    print("  PREMIER LEAGUE MATCH PREDICTION DEMO")
    print("  Comparing Model Predictions vs Actual Results")
    print("=" * 100)


def print_match_comparison(idx, row, pred_outcome, pred_home, pred_away, actual_outcome):
    """Print a single match comparison."""
    # Match info
    date = pd.to_datetime(row['datetime']).strftime('%Y-%m-%d')
    home_team = row['home_team']
    away_team = row['away_team']
    actual_home = int(row['home_goals'])
    actual_away = int(row['away_goals'])
    
    # Prediction info
    pred_home_rounded = round(pred_home)
    pred_away_rounded = round(pred_away)
    
    # Check if prediction was correct
    outcome_correct = "✓" if pred_outcome == actual_outcome else "✗"
    score_correct = "✓" if (pred_home_rounded == actual_home and pred_away_rounded == actual_away) else "✗"
    
    # Fixed column width for alignment
    COL_WIDTH = 45
    
    # Build formatted strings with fixed widths
    pred_outcome_str = f"Outcome: {outcome_to_text(pred_outcome)}"
    actual_outcome_str = f"Outcome: {outcome_to_text(actual_outcome)}"
    pred_score_str = f"Score: {pred_home_rounded} - {pred_away_rounded} (raw: {pred_home:.2f} - {pred_away:.2f})"
    actual_score_str = f"Score: {actual_home} - {actual_away}"
    
    print(f"\n{'─' * 100}")
    print(f"  Match #{idx + 1}  |  {date}")
    print(f"{'─' * 100}")
    print(f"  {home_team:^25} vs {away_team:^25}")
    print()
    print(f"  {'PREDICTED':<{COL_WIDTH}} | {'ACTUAL':<{COL_WIDTH}}")
    print(f"  {'-' * COL_WIDTH} | {'-' * COL_WIDTH}")
    print(f"  {pred_outcome_str:<{COL_WIDTH}} | {actual_outcome_str:<{COL_WIDTH}}")
    print(f"  {pred_score_str:<{COL_WIDTH}} | {actual_score_str:<{COL_WIDTH}}")
    print()
    print(f"  Outcome Prediction: {outcome_correct}     Score Prediction: {score_correct}")


def run_demo(num_matches=20, show_all=False):
    """
    Run the demo showing predictions vs actual results.
    
    Parameters
    ----------
    num_matches : int
        Number of matches to display (default 20)
    show_all : bool
        If True, show all test matches
    """
    print_header()
    print("\n[1] Loading and preparing data...")
    
    config = SplitConfig()
    result = prepare_demo_data(config)
    (train_df, test_df, X_train, X_test, 
     y_cls_train, y_cls_test, y_reg_train, y_reg_test,
     scaler, feature_cols) = result
    
    print(f"    Training samples: {len(train_df)}")
    print(f"    Test samples: {len(test_df)}")
    
    print("\n[2] Training models...")
    
    # Train classification model
    cls_model = train_classification(X_train, y_cls_train)
    
    # Train regression models
    reg_model = train_regression(X_train, y_reg_train)
    
    print("\n[3] Generating predictions on test set...")
    
    # Classification predictions
    cls_preds = cls_model.predict(X_test)
    cls_probs = cls_model.predict_proba(X_test)
    
    # Regression predictions
    home_model, away_model = reg_model
    home_preds = home_model.predict(X_test)
    away_preds = away_model.predict(X_test)
    
    # Calculate overall accuracy
    correct_outcomes = (cls_preds == y_cls_test.values).sum()
    outcome_accuracy = correct_outcomes / len(y_cls_test)
    
    rounded_home = np.round(home_preds)
    rounded_away = np.round(away_preds)
    exact_scores = ((rounded_home == y_reg_test[:, 0]) & (rounded_away == y_reg_test[:, 1])).sum()
    score_accuracy = exact_scores / len(y_reg_test)
    
    print(f"\n[4] Overall Performance:")
    print(f"    Outcome Accuracy: {outcome_accuracy:.2%} ({correct_outcomes}/{len(y_cls_test)})")
    print(f"    Exact Score Match: {score_accuracy:.2%} ({exact_scores}/{len(y_reg_test)})")
    
    # Display matches
    print("\n" + "=" * 100)
    print("  MATCH-BY-MATCH COMPARISON")
    print("=" * 100)
    
    display_count = len(test_df) if show_all else min(num_matches, len(test_df))
    
    for i in range(display_count):
        row = test_df.iloc[i]
        print_match_comparison(
            idx=i,
            row=row,
            pred_outcome=cls_preds[i],
            pred_home=home_preds[i],
            pred_away=away_preds[i],
            actual_outcome=y_cls_test.iloc[i]
        )
    
    # Summary statistics
    print("\n" + "=" * 100)
    print("  SUMMARY")
    print("=" * 100)
    
    # Breakdown by outcome type
    print("\n  Prediction Breakdown:")
    print("  " + "-" * 50)
    
    for outcome_code, outcome_name in [(0, 'Home Win'), (1, 'Draw'), (2, 'Away Win')]:
        actual_count = (y_cls_test.values == outcome_code).sum()
        pred_count = (cls_preds == outcome_code).sum()
        mask = y_cls_test.values == outcome_code
        if mask.sum() > 0:
            correct = (cls_preds[mask] == outcome_code).sum()
            acc = correct / mask.sum()
        else:
            correct = 0
            acc = 0
        print(f"  {outcome_name:12}: Actual={actual_count:3}, Predicted={pred_count:3}, Correct={correct:3} ({acc:.1%})")
    
    if not show_all and len(test_df) > num_matches:
        print(f"\n  (Showing {num_matches} of {len(test_df)} test matches. Run with show_all=True to see all)")
    
    print("\n" + "=" * 100)
    print("  Demo complete!")
    print("=" * 100 + "\n")
    
    return cls_model, reg_model


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Demo: Show model predictions vs actual results")
    parser.add_argument('-n', '--num-matches', type=int, default=20, 
                        help='Number of matches to display (default: 20)')
    parser.add_argument('-a', '--all', action='store_true',
                        help='Show all test matches')
    
    args = parser.parse_args()
    
    run_demo(num_matches=args.num_matches, show_all=args.all)


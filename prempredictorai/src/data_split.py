# src/data_split.py
"""
Data loading, feature engineering, splitting, and preprocessing utilities.
"""

from pathlib import Path
from dataclasses import dataclass

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# ---- Paths / Config ----

# Root of the project (assumes this file is in src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Rolling window size for recent form (e.g., last 5 games)
ROLLING_WINDOW = 5


@dataclass
class SplitConfig:
    """
    Central configuration for dataset paths and split dates.
    """
    # Path to your cleaned + sorted CSV
    csv_path: Path = DATA_DIR / "xg_data_sorted_by_datetime.csv"

    # Name of the combined datetime column in that CSV
    datetime_col: str = "datetime"

    # Date when validation period starts (inclusive)
    val_start: str = "2023-08-01"

    # Date when test period starts (inclusive)
    test_start: str = "2024-08-01"


# ---- Loading ----

def load_matches(config: SplitConfig | None = None) -> pd.DataFrame:
    """
    Load the cleaned, sorted match data.

    - Reads the CSV specified in SplitConfig.
    - Parses the datetime column to pandas datetime.
    - Sorts by that datetime column.

    Returns
    -------
    pd.DataFrame
        DataFrame of matches sorted by datetime ascending.
    """
    if config is None:
        config = SplitConfig()

    df = pd.read_csv(config.csv_path)

    # Ensure datetime column is parsed
    if df[config.datetime_col].dtype == "object":
        df[config.datetime_col] = pd.to_datetime(df[config.datetime_col])

    # Make sure rows are in chronological order
    df = df.sort_values(config.datetime_col).reset_index(drop=True)

    # Filter out future games that haven't been played yet (missing outcomes)
    if 'outcome' in df.columns:
        n_before = len(df)
        df = df.dropna(subset=['outcome']).reset_index(drop=True)
        n_dropped = n_before - len(df)
        if n_dropped > 0:
            print(f"Dropped {n_dropped} unplayed future matches (missing outcomes).")

    return df


# ---- Feature Engineering ----

def calculate_features(df: pd.DataFrame, rolling_window: int = ROLLING_WINDOW) -> tuple[pd.DataFrame, list[str]]:
    """
    Calculates comprehensive rolling features for home and away teams.
    
    Features computed:
    - Rolling goals scored/conceded (all games)
    - Rolling xG for/against (all games)
    - Rolling xG differential
    - xG over/underperformance (goals - xG)
    - Home-only and away-only form stats
    - Points per game (W=3, D=1, L=0)
    - Win rate last N games
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw match data with columns: datetime, home_team, away_team, 
        home_goals, away_goals, home_xg, away_xg
    rolling_window : int
        Number of recent games to use for rolling averages
    
    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        (DataFrame with features, list of feature column names)
    """
    # Ensure datetime
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # Feature columns we will compute
    feature_cols = [
        # Basic rolling stats (all games)
        'home_rolling_goals_scored', 'home_rolling_goals_conceded',
        'home_rolling_xg_for', 'home_rolling_xg_against',
        'away_rolling_goals_scored', 'away_rolling_goals_conceded',
        'away_rolling_xg_for', 'away_rolling_xg_against',
        # NEW: xG differential (attack strength - defense weakness)
        'home_rolling_xg_diff', 'away_rolling_xg_diff',
        # NEW: xG over/underperformance (clinical finishing indicator)
        'home_xg_overperformance', 'away_xg_overperformance',
        # NEW: Home-only form (how team performs at home)
        'home_team_home_goals', 'home_team_home_xg', 'home_team_home_conceded',
        # NEW: Away-only form (how team performs away)
        'away_team_away_goals', 'away_team_away_xg', 'away_team_away_conceded',
        # NEW: Points per game and win rate
        'home_ppg', 'home_win_rate',
        'away_ppg', 'away_win_rate',
    ]
    
    for col in feature_cols:
        df[col] = np.nan

    # Dictionary to track team history
    # Enhanced structure: date, gf, ga, xgf, xga, venue ('H'/'A'), points, is_win
    team_stats = {}

    print("Generating features... this may take a moment.")
    
    for idx, row in df.iterrows():
        home = row['home_team']
        away = row['away_team']
        match_date = row['datetime']
        
        # --- HOME TEAM FEATURES ---
        if home in team_stats:
            history = team_stats[home]
            recent = history.tail(rolling_window)
            
            if len(recent) > 0:
                # Basic rolling stats
                df.at[idx, 'home_rolling_goals_scored'] = recent['gf'].mean()
                df.at[idx, 'home_rolling_goals_conceded'] = recent['ga'].mean()
                df.at[idx, 'home_rolling_xg_for'] = recent['xgf'].mean()
                df.at[idx, 'home_rolling_xg_against'] = recent['xga'].mean()
                
                # xG differential
                df.at[idx, 'home_rolling_xg_diff'] = recent['xgf'].mean() - recent['xga'].mean()
                
                # xG over/underperformance (positive = clinical, negative = wasteful)
                df.at[idx, 'home_xg_overperformance'] = (recent['gf'] - recent['xgf']).mean()
                
                # Points per game and win rate
                df.at[idx, 'home_ppg'] = recent['points'].mean()
                df.at[idx, 'home_win_rate'] = recent['is_win'].mean()
                
                # Home-only form (filter to home games only)
                home_games = history[history['venue'] == 'H'].tail(rolling_window)
                if len(home_games) > 0:
                    df.at[idx, 'home_team_home_goals'] = home_games['gf'].mean()
                    df.at[idx, 'home_team_home_xg'] = home_games['xgf'].mean()
                    df.at[idx, 'home_team_home_conceded'] = home_games['ga'].mean()
                else:
                    # Default to overall stats if no home games yet
                    df.at[idx, 'home_team_home_goals'] = recent['gf'].mean()
                    df.at[idx, 'home_team_home_xg'] = recent['xgf'].mean()
                    df.at[idx, 'home_team_home_conceded'] = recent['ga'].mean()
                
        # --- AWAY TEAM FEATURES ---
        if away in team_stats:
            history = team_stats[away]
            recent = history.tail(rolling_window)
            
            if len(recent) > 0:
                # Basic rolling stats
                df.at[idx, 'away_rolling_goals_scored'] = recent['gf'].mean()
                df.at[idx, 'away_rolling_goals_conceded'] = recent['ga'].mean()
                df.at[idx, 'away_rolling_xg_for'] = recent['xgf'].mean()
                df.at[idx, 'away_rolling_xg_against'] = recent['xga'].mean()
                
                # xG differential
                df.at[idx, 'away_rolling_xg_diff'] = recent['xgf'].mean() - recent['xga'].mean()
                
                # xG over/underperformance
                df.at[idx, 'away_xg_overperformance'] = (recent['gf'] - recent['xgf']).mean()
                
                # Points per game and win rate
                df.at[idx, 'away_ppg'] = recent['points'].mean()
                df.at[idx, 'away_win_rate'] = recent['is_win'].mean()
                
                # Away-only form (filter to away games only)
                away_games = history[history['venue'] == 'A'].tail(rolling_window)
                if len(away_games) > 0:
                    df.at[idx, 'away_team_away_goals'] = away_games['gf'].mean()
                    df.at[idx, 'away_team_away_xg'] = away_games['xgf'].mean()
                    df.at[idx, 'away_team_away_conceded'] = away_games['ga'].mean()
                else:
                    # Default to overall stats if no away games yet
                    df.at[idx, 'away_team_away_goals'] = recent['gf'].mean()
                    df.at[idx, 'away_team_away_xg'] = recent['xgf'].mean()
                    df.at[idx, 'away_team_away_conceded'] = recent['ga'].mean()

        # --- UPDATE HISTORY ---
        # Determine match result for home team
        home_goals = row['home_goals']
        away_goals = row['away_goals']
        
        if home_goals > away_goals:
            home_points, away_points = 3, 0
            home_win, away_win = 1, 0
        elif home_goals < away_goals:
            home_points, away_points = 0, 3
            home_win, away_win = 0, 1
        else:
            home_points, away_points = 1, 1
            home_win, away_win = 0, 0
        
        # Update Home Team History
        new_home_stats = {
            'date': match_date,
            'gf': home_goals, 'ga': away_goals,
            'xgf': row['home_xg'], 'xga': row['away_xg'],
            'venue': 'H',
            'points': home_points,
            'is_win': home_win
        }
        if home not in team_stats:
            team_stats[home] = pd.DataFrame([new_home_stats])
        else:
            team_stats[home] = pd.concat([team_stats[home], pd.DataFrame([new_home_stats])], ignore_index=True)
            
        # Update Away Team History
        new_away_stats = {
            'date': match_date,
            'gf': away_goals, 'ga': home_goals,
            'xgf': row['away_xg'], 'xga': row['home_xg'],
            'venue': 'A',
            'points': away_points,
            'is_win': away_win
        }
        if away not in team_stats:
            team_stats[away] = pd.DataFrame([new_away_stats])
        else:
            team_stats[away] = pd.concat([team_stats[away], pd.DataFrame([new_away_stats])], ignore_index=True)

    # Drop rows where features are NaN (start of dataset / insufficient history)
    df_clean = df.dropna(subset=feature_cols).reset_index(drop=True)
    print(f"Features generated. Rows remaining: {len(df_clean)} (dropped {len(df) - len(df_clean)} due to insufficient history)")
    print(f"Total features: {len(feature_cols)}")
    
    return df_clean, feature_cols


# ---- Splitting ----

def split_by_date(df: pd.DataFrame, config: SplitConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split matches into train / validation / test based on date boundaries.
    No shuffling, so there is no look-ahead leakage.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a datetime column
    config : SplitConfig, optional
        Configuration with split dates

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (train_df, val_df, test_df)
    """
    if config is None:
        config = SplitConfig()

    dt_col = config.datetime_col

    val_start = pd.to_datetime(config.val_start)
    test_start = pd.to_datetime(config.test_start)

    # Train: strictly before validation period
    train_df = df[df[dt_col] < val_start].copy()

    # Validation: from val_start up to (but not including) test_start
    val_mask = (df[dt_col] >= val_start) & (df[dt_col] < test_start)
    val_df = df[val_mask].copy()

    # Test: everything from test_start onwards
    test_df = df[df[dt_col] >= test_start].copy()

    return train_df, val_df, test_df


# ---- Data Preparation ----

def prepare_data(
    df: pd.DataFrame,
    feature_cols: list[str],
    config: SplitConfig | None = None,
) -> tuple:
    """
    Splits data by date and scales features.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with features already calculated
    feature_cols : list[str]
        List of feature column names to use
    config : SplitConfig, optional
        Configuration with split dates
        
    Returns
    -------
    tuple
        (X_train, y_cls_train, y_reg_train,
         X_val, y_cls_val, y_reg_val,
         X_test, y_cls_test, y_reg_test,
         scaler)
    """
    if config is None:
        config = SplitConfig()
    
    # Encode Target Outcome: H=0, D=1, A=2 (for classification)
    outcome_map = {'H': 0, 'D': 1, 'A': 2}
    df = df.copy()
    df['outcome_enc'] = df['outcome'].map(outcome_map)
    
    # Split by Date
    train, val, test = split_by_date(df, config)
    
    print(f"\nData Splits:\nTrain: {len(train)}\nVal:   {len(val)}\nTest:  {len(test)}")
    
    # Scale features (Fit on Train ONLY to avoid leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_val = scaler.transform(val[feature_cols])
    X_test = scaler.transform(test[feature_cols])
    
    # Classification targets
    y_cls_train = train['outcome_enc']
    y_cls_val = val['outcome_enc']
    y_cls_test = test['outcome_enc']
    
    # Regression targets (Home Goals, Away Goals)
    y_reg_train = train[['home_goals', 'away_goals']]
    y_reg_val = val[['home_goals', 'away_goals']]
    y_reg_test = test[['home_goals', 'away_goals']]
    
    return (X_train, y_cls_train, y_reg_train,
            X_val, y_cls_val, y_reg_val,
            X_test, y_cls_test, y_reg_test,
            scaler)


# ---- Convenience Function ----

def load_and_prepare_data(config: SplitConfig | None = None) -> tuple:
    """
    Complete pipeline: load data, calculate features, split, and scale.
    
    Parameters
    ----------
    config : SplitConfig, optional
        Configuration for paths and split dates
        
    Returns
    -------
    tuple
        (X_train, y_cls_train, y_reg_train,
         X_val, y_cls_val, y_reg_val,
         X_test, y_cls_test, y_reg_test,
         scaler, feature_cols)
    """
    if config is None:
        config = SplitConfig()
    
    # Load raw data
    df = load_matches(config)
    
    # Calculate features
    df_featured, feature_cols = calculate_features(df)
    
    # Prepare and split
    result = prepare_data(df_featured, feature_cols, config)
    
    return (*result, feature_cols)


# ---- CLI ----

if __name__ == "__main__":
    # Quick test of the pipeline
    config = SplitConfig()
    print(f"Loading data from: {config.csv_path}")
    
    result = load_and_prepare_data(config)
    X_train, y_cls_train, y_reg_train, X_val, y_cls_val, y_reg_val, X_test, y_cls_test, y_reg_test, scaler, feature_cols = result
    
    print(f"\nFeature columns: {feature_cols}")
    print(f"\nX_train shape: {X_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"X_test shape: {X_test.shape}")
    print("\nData preparation complete!")

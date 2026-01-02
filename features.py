import pandas as pd
import numpy as np
from datetime import timedelta

def calculate_rolling_stats(df, window=10):
    """
    Calculates rolling statistics for each team using TRUE VERIFIABLE DATA columns.
    Expected input columns: home_net_rating, home_pace, home_true_shooting_percentage, etc.
    """
    # Sort by date
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    # We need to reshape the dataframe to have one row per team-game
    # We must preserve the Advanced Stats columns
    
    # Home View
    cols_h = ['date', 'season', 'id', 'home_team.id', 'home_team_score', 'visitor_team_score', 
              'home_pace', 'home_net_rating', 'home_true_shooting_percentage', 'home_assist_ratio']
    home_games = df[cols_h].copy()
    home_games.rename(columns={
        'home_team.id': 'team_id', 
        'home_team_score': 'points_for', 
        'visitor_team_score': 'points_against',
        'home_pace': 'pace',
        'home_net_rating': 'net_rating',
        'home_true_shooting_percentage': 'ts_pct',
        'home_assist_ratio': 'ast_ratio'
    }, inplace=True)
    home_games['is_home'] = 1
    
    # Visitor View
    cols_v = ['date', 'season', 'id', 'visitor_team.id', 'visitor_team_score', 'home_team_score',
              'visitor_pace', 'visitor_net_rating', 'visitor_true_shooting_percentage', 'visitor_assist_ratio']
    visitor_games = df[cols_v].copy()
    visitor_games.rename(columns={
        'visitor_team.id': 'team_id', 
        'visitor_team_score': 'points_for', 
        'home_team_score': 'points_against',
        'visitor_pace': 'pace',
        'visitor_net_rating': 'net_rating',
        'visitor_true_shooting_percentage': 'ts_pct',
        'visitor_assist_ratio': 'ast_ratio'
    }, inplace=True)
    visitor_games['is_home'] = 0
    
    team_games = pd.concat([home_games, visitor_games]).sort_values(['team_id', 'date'])
    
    # Calculate Features (Rolling Averages of True Stats)
    team_games['win'] = (team_games['points_for'] > team_games['points_against']).astype(int)
    
    # Rolling Stats
    rolling_cols = ['points_for', 'points_against', 'pace', 'net_rating', 'ts_pct', 'ast_ratio']
    for col in rolling_cols:
        team_games[f'rolling_{col}'] = team_games.groupby('team_id')[col].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        
    team_games['rolling_win_pct'] = team_games.groupby('team_id')['win'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    
    # Rest Days
    team_games['prev_game_date'] = team_games.groupby('team_id')['date'].shift(1)
    team_games['rest_days'] = (team_games['date'] - team_games['prev_game_date']).dt.days
    team_games['rest_days'] = team_games['rest_days'].fillna(3)
    team_games['is_b2b'] = (team_games['rest_days'] == 1).astype(int)
    
    team_games = team_games.fillna(0)
    
    # Merge back
    features_to_merge = [f'rolling_{col}' for col in rolling_cols] + ['rolling_win_pct', 'is_b2b']
    cols_final = ['id'] + features_to_merge
    
    home_features = team_games[team_games['is_home'] == 1][cols_final]
    rename_h = {c: f"home_{c}" for c in features_to_merge}
    home_features.rename(columns=rename_h, inplace=True)
    
    visitor_features = team_games[team_games['is_home'] == 0][cols_final]
    rename_v = {c: f"visitor_{c}" for c in features_to_merge}
    visitor_features.rename(columns=rename_v, inplace=True)
    
    df_enriched = df.merge(home_features, on='id', how='left')
    df_enriched = df_enriched.merge(visitor_features, on='id', how='left')
    
    return df_enriched

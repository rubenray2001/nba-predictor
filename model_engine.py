import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from features import calculate_rolling_stats
from data_manager import BalldontlieManager
import datetime
import os
import requests

class ModelEngine:
    def __init__(self):
        self.home_model = None
        self.visitor_model = None
        self.data_manager = BalldontlieManager() # Uses env/default key
        
    def refresh_data(self):
        print("Refreshing data from API...")
        self.data_manager.process_and_save_data()
        
    def train(self):
        print("Training models on TRUE DATA...")
        if not os.path.exists('nba_training_data_true.csv'):
            self.refresh_data()
            if not os.path.exists('nba_training_data_true.csv'):
                return

        df = pd.read_csv('nba_training_data_true.csv')
        df_processed = calculate_rolling_stats(df, window=3)
        
        features = [
            'home_rolling_points_for', 'home_rolling_points_against', 
            'home_rolling_pace', 'home_rolling_net_rating', 'home_rolling_ts_pct',
            'home_rolling_win_pct', 'home_is_b2b',
            'visitor_rolling_points_for', 'visitor_rolling_points_against', 
            'visitor_rolling_pace', 'visitor_rolling_net_rating', 'visitor_rolling_ts_pct',
            'visitor_rolling_win_pct', 'visitor_is_b2b'
        ]
        
        cols_check = features + ['home_team_score', 'visitor_team_score']
        df_clean = df_processed.dropna(subset=cols_check)
        
        if len(df_clean) < 10: return

        X = df_clean[features]
        y_home = df_clean['home_team_score']
        y_visitor = df_clean['visitor_team_score']
        
        X_train, X_test, yh_train, yh_test, yv_train, yv_test = train_test_split(X, y_home, y_visitor, test_size=0.1, random_state=42)
        
        reg1 = RandomForestRegressor(n_estimators=100, random_state=1)
        reg2 = GradientBoostingRegressor(n_estimators=100, random_state=1)
        reg3 = Ridge()
        
        ensemble = VotingRegressor(estimators=[('rf', reg1), ('gb', reg2), ('lr', reg3)])
        self.home_model = ensemble.fit(X_train, yh_train)
        
        ensemble_vis = VotingRegressor(estimators=[('rf', RandomForestRegressor(n_estimators=100)), ('gb', GradientBoostingRegressor(n_estimators=100)), ('lr', Ridge())])
        self.visitor_model = ensemble_vis.fit(X_train, yv_train)
        
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.home_model, 'models/home_model.pkl')
        joblib.dump(self.visitor_model, 'models/visitor_model.pkl')
        print("Models saved.")

    def load_models(self):
        if os.path.exists('models/home_model.pkl'):
            self.home_model = joblib.load('models/home_model.pkl')
            self.visitor_model = joblib.load('models/visitor_model.pkl')
        else:
            self.train()

    def predict_player_props(self, games_list):
        predictions = []
        if not os.path.exists('nba_training_data_true.csv'): return []
        
        df_hist = pd.read_csv('nba_training_data_true.csv')
        df_hist_processed = calculate_rolling_stats(df_hist, window=3)
        
        def get_team_def_rating(team_id):
            team_rows = df_hist_processed[(df_hist_processed['home_team.id'] == team_id) | (df_hist_processed['visitor_team.id'] == team_id)].sort_values('date')
            if team_rows.empty: return 110
            last_row = team_rows.iloc[-1]
            if last_row['home_team.id'] == team_id:
                return last_row['home_rolling_net_rating']
            else:
                return last_row['visitor_rolling_net_rating']

        for game in games_list:
            gid = game['id']
            # Use flattened IDs from prediction output
            home_id = game['home_id']
            vis_id = game['visitor_id']
            
            props = self.data_manager.fetch_player_props(gid)
            if not props: continue
            
            relevant_props = [p for p in props if p['prop_type'] in ['points', 'rebounds', 'assists']]
            
            for prop in relevant_props:
                pid = prop['player_id']
                ptype = prop['prop_type']
                line = float(prop['line_value'])
                vendor = prop['vendor']
                
                season_stats = self.data_manager.fetch_player_season_stats(pid)
                if not season_stats: continue
                
                avg = season_stats.get(ptype, 0)
                if not avg: continue
                
                player_team_id = season_stats['team_id']
                opp_id = vis_id if player_team_id == home_id else home_id
                opp_net_rtg = get_team_def_rating(opp_id)
                
                adj_factor = 1.0
                if opp_net_rtg < -5: adj_factor = 1.05
                elif opp_net_rtg > 5: adj_factor = 0.95
                
                proj = avg * adj_factor
                
                edge = (proj - line) / line
                pick = "N/A"
                if edge > 0.10: pick = f"OVER {line}"
                elif edge < -0.10: pick = f"UNDER {line}"
                
                if pick != "N/A":
                    predictions.append({
                        'player': f"{season_stats['player']['first_name']} {season_stats['player']['last_name']}",
                        'prop': ptype.title(),
                        'line': line,
                        'projection': f"{proj:.1f}",
                        'pick': pick,
                        'edge': f"{abs(edge)*100:.1f}%",
                        'vendor': vendor
                    })
                    
        return sorted(predictions, key=lambda x: float(x['edge'].strip('%')), reverse=True)

    def predict_todays_games(self):
        self.load_models()
        today_str = datetime.datetime.now().strftime("%Y-%m-%d")
        
        try:
            url = f"{self.data_manager.base_url}/games?dates[]={today_str}"
            resp = requests.get(url, headers=self.data_manager.headers)
            games_data = resp.json().get('data', [])
        except:
            return []
            
        if not games_data: return []
        
        odds_data = self.data_manager.fetch_todays_odds()
        odds_map = {o['game_id']: o for o in odds_data}
        
        if not os.path.exists('nba_training_data_true.csv'): return []
            
        df_hist = pd.read_csv('nba_training_data_true.csv')
        df_hist_processed = calculate_rolling_stats(df_hist, window=3)
        
        def get_team_stats(team_id):
            team_rows = df_hist_processed[(df_hist_processed['home_team.id'] == team_id) | (df_hist_processed['visitor_team.id'] == team_id)].sort_values('date')
            if team_rows.empty: return None
            
            raw_last_10 = team_rows.tail(10)
            stats_buffer = {
                'points_for': [], 'points_against': [], 'pace': [], 
                'net_rating': [], 'ts_pct': [], 'win': []
            }
            
            for _, row in raw_last_10.iterrows():
                is_home = (row['home_team.id'] == team_id)
                if is_home:
                    stats_buffer['points_for'].append(row['home_team_score'])
                    stats_buffer['points_against'].append(row['visitor_team_score'])
                    stats_buffer['pace'].append(row['home_pace'])
                    stats_buffer['net_rating'].append(row['home_net_rating'])
                    stats_buffer['ts_pct'].append(row['home_true_shooting_percentage'])
                    stats_buffer['win'].append(1 if row['home_team_score'] > row['visitor_team_score'] else 0)
                else:
                    stats_buffer['points_for'].append(row['visitor_team_score'])
                    stats_buffer['points_against'].append(row['home_team_score'])
                    stats_buffer['pace'].append(row['visitor_pace'])
                    stats_buffer['net_rating'].append(row['visitor_net_rating'])
                    stats_buffer['ts_pct'].append(row['visitor_true_shooting_percentage'])
                    stats_buffer['win'].append(1 if row['visitor_team_score'] > row['home_team_score'] else 0)
            
            window = 3
            def get_avg(metric):
                vals = stats_buffer[metric][-window:]
                return sum(vals)/len(vals) if vals else 0
            
            return {
                'rolling_points_for': get_avg('points_for'),
                'rolling_points_against': get_avg('points_against'),
                'rolling_pace': get_avg('pace'),
                'rolling_net_rating': get_avg('net_rating'),
                'rolling_ts_pct': get_avg('ts_pct'),
                'rolling_win_pct': get_avg('win'),
                'is_b2b': 0 
            }

        predictions = []
        for game in games_data:
            h_id, v_id = game['home_team']['id'], game['visitor_team']['id']
            h_stats = get_team_stats(h_id)
            v_stats = get_team_stats(v_id)
            
            if not h_stats or not v_stats: continue
            
            input_dict = {}
            for k, v in h_stats.items(): input_dict[f"home_{k}"] = v
            for k, v in v_stats.items(): input_dict[f"visitor_{k}"] = v
            
            X_in = pd.DataFrame([input_dict])
            
            pred_h = self.home_model.predict(X_in)[0]
            pred_v = self.visitor_model.predict(X_in)[0]
            
            gid = game['id']
            odd = odds_map.get(gid)
            
            bets = []
            spread_pick, total_pick, ml_pick = "N/A", "N/A", "N/A"
            spread_line, total_line, ml_line = "N/A", "N/A", "N/A"
            
            if odd and odd.get('spread_home_value'):
                spread = float(odd['spread_home_value'])
                spread_line = str(spread)
                margin_pred = pred_h - pred_v
                edge = margin_pred - (-spread)
                if abs(edge) > 4: spread_conf = "High"
                elif abs(edge) > 2: spread_conf = "Medium"
                else: spread_conf = "Low"
                
                if edge > 0:
                    spread_pick = f"{game['home_team']['abbreviation']} {spread}"
                    reason = f"AI Edge {edge:.1f} pts"
                else:
                    spread_pick = f"{game['visitor_team']['abbreviation']} +{-spread}"
                    reason = f"AI Edge {abs(edge):.1f} pts"
                
                bets.append({'type': 'Spread', 'pick': spread_pick, 'edge': abs(edge), 'conf': spread_conf, 'line': spread_line, 'reason': reason})

            if odd and odd.get('total_value'):
                total_val = float(odd['total_value'])
                total_line = str(total_val)
                pred_total = pred_h + pred_v
                diff = pred_total - total_val
                if abs(diff) > 6: total_conf = "High"
                elif abs(diff) > 3: total_conf = "Medium"
                else: total_conf = "Low"
                
                if diff > 0:
                    total_pick = f"OVER {total_val}"
                    total_reason = f"AI Pred {pred_total:.0f} (+{diff:.1f})"
                else:
                    total_pick = f"UNDER {total_val}"
                    total_reason = f"AI Pred {pred_total:.0f} ({diff:.1f})"
                bets.append({'type': 'Total', 'pick': total_pick, 'edge': abs(diff), 'conf': total_conf, 'line': total_line, 'reason': total_reason})

            if odd and odd.get('moneyline_home_odds'):
                ml_h = float(odd['moneyline_home_odds'])
                ml_v = float(odd['moneyline_away_odds'])
                ml_line = f"{ml_v}/{ml_h}"
                margin = pred_h - pred_v
                if margin > 3:
                    ml_pick = f"{game['home_team']['abbreviation']}"
                    bets.append({'type': 'Moneyline', 'pick': ml_pick, 'edge': margin, 'conf': 'High', 'line': ml_line, 'reason': f"Win Margin {margin:.1f}"})
                elif margin < -3:
                    ml_pick = f"{game['visitor_team']['abbreviation']}"
                    bets.append({'type': 'Moneyline', 'pick': ml_pick, 'edge': abs(margin), 'conf': 'High', 'line': ml_line, 'reason': f"Win Margin {abs(margin):.1f}"})

            predictions.append({
                'id': gid,
                'home_id': h_id,
                'visitor_id': v_id,
                'matchup': f"{game['visitor_team']['abbreviation']} @ {game['home_team']['abbreviation']}",
                'pred_score': f"{pred_v:.0f} - {pred_h:.0f}",
                'bets': bets,
                'spread_pick': spread_pick,
                'spread_line': spread_line,
                'total_pick': total_pick,
                'total_line': total_line,
                'ml_pick': ml_pick,
                'ml_line': ml_line
            })
            
        return predictions

if __name__ == "__main__":
    engine = ModelEngine()
    engine.train()

import requests
import pandas as pd
import time
import os
import datetime
import streamlit as st

class BalldontlieManager:
    def __init__(self, api_key=None):
        # Prioritize passed key, then st.secrets, then env var, then fallback (for testing)
        self.api_key = api_key
        if not self.api_key:
            try:
                self.api_key = st.secrets["BAL_API_KEY"]
            except:
                self.api_key = os.getenv("BAL_API_KEY", "9deeba1d-acec-4e0a-86f6-c762a66a1f2e")
                
        self.headers = {"Authorization": self.api_key}
        self.base_url = "https://api.balldontlie.io/v1"
        self.base_url_v2 = "https://api.balldontlie.io/v2"
        self.cache_file = "advanced_stats_cache.csv"

    def fetch_games_for_season(self, season):
        print(f"Fetching games for season {season}...")
        games = []
        cursor = 0
        while True:
            try:
                url = f"{self.base_url}/games?seasons[]={season}&per_page=100&cursor={cursor}"
                response = requests.get(url, headers=self.headers)
                if response.status_code != 200: break
                
                data = response.json()
                games.extend(data['data'])
                
                meta = data['meta']
                if 'next_cursor' in meta and meta['next_cursor']:
                    cursor = meta['next_cursor']
                else:
                    break
                time.sleep(0.1) 
            except:
                break
        return games

    def fetch_advanced_stats_incremental(self, seasons):
        print(f"Fetching advanced stats for {seasons}...")
        
        # Determine if we need to fetch
        # If cache exists and has data, we can either return it or try to fetch *new* data.
        # Since the API doesn't support "since_date" on stats easily, we default to full fetch
        # BUT we respect the cache if it seems complete for the purpose of this POC.
        
        if os.path.exists(self.cache_file):
            df_cache = pd.read_csv(self.cache_file)
            if len(df_cache) > 1000: # Heuristic: If we have data, use it to save time
                print("Using existing cache (Delete file to force full refresh).")
                return df_cache
        
        all_stats = []
        cursor = 0
        
        while True:
            try:
                url = f"{self.base_url}/stats/advanced?per_page=100&cursor={cursor}"
                for s in seasons:
                    url += f"&seasons[]={s}"
                
                response = requests.get(url, headers=self.headers)
                if response.status_code != 200: break
                
                data = response.json()
                rows = data['data']
                all_stats.extend(rows)
                
                meta = data['meta']
                
                if len(all_stats) % 2000 == 0:
                    print(f"Fetched {len(all_stats)} rows...")
                
                if 'next_cursor' in meta and meta['next_cursor']:
                    cursor = meta['next_cursor']
                else:
                    break
                time.sleep(0.1)
                    
            except Exception as e:
                print(f"Error: {e}")
                break
        
        df = pd.json_normalize(all_stats)
        df.to_csv(self.cache_file, index=False)
        return df

    def fetch_todays_odds(self):
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        try:
            url = f"{self.base_url_v2}/odds?dates[]={today}"
            response = requests.get(url, headers=self.headers)
            if response.status_code == 200:
                return response.json()['data']
        except:
            pass
        return []

    def fetch_player_props(self, game_id):
        try:
            url = f"{self.base_url_v2}/odds/player_props?game_id={game_id}"
            response = requests.get(url, headers=self.headers)
            if response.status_code == 200:
                return response.json()['data']
        except Exception as e:
            print(f"Error fetching props: {e}")
        return []

    def fetch_player_season_stats(self, player_id, season=2025):
        try:
            url = f"{self.base_url}/season_averages?season={season}&player_ids[]={player_id}"
            response = requests.get(url, headers=self.headers)
            if response.status_code == 200:
                data = response.json()['data']
                if data:
                    return data[0]
        except:
            pass
        return None

    def process_and_save_data(self):
        seasons = [2024, 2025]
        
        print("Fetching Games...")
        all_games = []
        for s in seasons:
            all_games.extend(self.fetch_games_for_season(s))
        
        print(f"Fetched {len(all_games)} games.")
        
        print("Fetching Advanced Stats...")
        df_stats = self.fetch_advanced_stats_incremental(seasons)
        
        if df_stats.empty: return

        print("Aggregating Player Stats to Team Level...")
        if 'game.id' in df_stats.columns:
            df_stats.rename(columns={'game.id': 'game_id', 'team.id': 'team_id'}, inplace=True)
        
        agg_cols = ['pace', 'offensive_rating', 'defensive_rating', 'net_rating', 'true_shooting_percentage', 'assist_ratio']
        for c in agg_cols:
            if c in df_stats.columns:
                df_stats[c] = pd.to_numeric(df_stats[c], errors='coerce')
            
        team_stats = df_stats.groupby(['game_id', 'team_id'])[agg_cols].mean().reset_index()
        
        df_games = pd.json_normalize(all_games)
        
        print("Merging...")
        df_merged = df_games.merge(team_stats, left_on=['id', 'home_team.id'], right_on=['game_id', 'team_id'], how='left')
        rename_h = {c: f"home_{c}" for c in agg_cols}
        df_merged.rename(columns=rename_h, inplace=True)
        df_merged.drop(columns=['game_id', 'team_id'], inplace=True, errors='ignore')
        
        df_merged = df_merged.merge(team_stats, left_on=['id', 'visitor_team.id'], right_on=['game_id', 'team_id'], how='left')
        rename_v = {c: f"visitor_{c}" for c in agg_cols}
        df_merged.rename(columns=rename_v, inplace=True)
        df_merged.drop(columns=['game_id', 'team_id'], inplace=True, errors='ignore')
        
        df_final = df_merged[df_merged['status'] == 'Final']
        df_final = df_final.dropna(subset=['home_net_rating'])
        
        df_final.to_csv('nba_training_data_true.csv', index=False)
        print(f"Saved {len(df_final)} rows of TRUE DATA.")

if __name__ == "__main__":
    manager = BalldontlieManager()
    manager.process_and_save_data()

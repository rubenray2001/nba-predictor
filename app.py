import streamlit as st
import pandas as pd
from model_engine import ModelEngine
import datetime
import os

st.set_page_config(page_title="NBA AI Predictor (True Data)", layout="wide")

@st.cache_resource
def get_engine():
    return ModelEngine()

engine = get_engine()

st.title("🏀 NBA AI Ensemble Predictor")
st.markdown("**Powered by Verifiable Advanced Stats (Net Rating, Pace, True Shooting)**")

if not os.path.exists("nba_training_data_true.csv"):
    st.error("Training data not found! Click 'Force Retrain Model' to fetch initial verified data.")

st.sidebar.header("Control Panel")
debug_mode = st.sidebar.checkbox("Debug Mode")

if st.sidebar.button("Force Retrain Model"):
    with st.spinner("Fetching games & Advanced Stats (Incremental)..."):
        try:
            engine.refresh_data()
            engine.train()
            st.cache_data.clear()
            st.success("Model Retrained with Latest True Data!")
            st.rerun()
        except Exception as e:
            st.error(f"Error refreshing data: {e}")

if st.sidebar.button("Refresh Predictions"):
    st.cache_data.clear()
    st.rerun()

@st.cache_data(ttl=3600)
def get_predictions():
    if os.path.exists("nba_training_data_true.csv"):
        return engine.predict_todays_games()
    return []

@st.cache_data(ttl=3600)
def get_props(games):
    return engine.predict_player_props(games)

preds = get_predictions()

if debug_mode:
    st.write(f"Raw Preds Count: {len(preds)}")
    if preds:
        st.write("First Prediction Object:", preds[0])

if not preds:
    st.warning("No games scheduled for today or model data missing.")
else:
    # Flatten preds for simple table
    simple_rows = []
    all_bets = []
    
    for p in preds:
        simple_rows.append({
            'Matchup': p['matchup'],
            'Pred Score': p['pred_score'],
            'Spread Pick': f"{p['spread_pick']} ({p['spread_line']})",
            'Total Pick': f"{p['total_pick']} ({p['total_line']})",
            'ML Pick': f"{p['ml_pick']}",
        })
        if p.get('bets'):
            for b in p['bets']:
                all_bets.append({
                    'matchup': p['matchup'],
                    'type': b['type'],
                    'pick': b['pick'],
                    'edge': b['edge'],
                    'conf': b['conf'],
                    'reason': b['reason']
                })
    
    df_simple = pd.DataFrame(simple_rows)
    
    # TABS
    tab1, tab2, tab3 = st.tabs(["🔥 Top Bets & Parlay", "🌟 Player Props", "📊 Full Schedule"])
    
    with tab1:
        st.header("Top AI Edges (Ranked)")
        if all_bets:
            # Sort all bets by edge strength
            sorted_bets = sorted(all_bets, key=lambda x: x['edge'], reverse=True)
            top_5 = sorted_bets[:5]
            
            for bet in top_5:
                color = "green" if "High" in bet['conf'] else "orange"
                st.markdown(f"#### {bet['matchup']}: :{color}[{bet['pick']}]")
                st.caption(f"Type: {bet['type']} | Confidence: {bet['conf']}")
                st.write(f"💡 *{bet['reason']}*")
                st.divider()

            st.header("💰 Recommended Parlay (Top 3 Distinct)")
            parlay_legs = []
            seen_games = set()
            for bet in sorted_bets:
                if bet['matchup'] not in seen_games:
                    parlay_legs.append(bet)
                    seen_games.add(bet['matchup'])
                if len(parlay_legs) >= 3:
                    break
            
            if len(parlay_legs) >= 2:
                cols = st.columns(len(parlay_legs))
                for idx, col in enumerate(cols):
                    leg = parlay_legs[idx]
                    col.metric(label=f"Leg {idx+1} ({leg['type']})", value=leg['pick'], delta=f"Edge {leg['edge']:.1f}")
                st.success("✅ Combined AI Edge: High")
            else:
                st.write("Not enough distinct high-edge games for a parlay.")
        else:
            st.info("No betting lines found to analyze.")

    with tab2:
        st.header("Player Props (Experimental)")
        with st.spinner("Fetching live player props..."):
            try:
                # Check if we have games to fetch props for
                if preds:
                    props = get_props(preds)
                    if props:
                        st.dataframe(pd.DataFrame(props), use_container_width=True, hide_index=True)
                    else:
                        st.info("No player props available currently (or API limit reached).")
                else:
                    st.info("No games to fetch props for.")
            except Exception as e:
                st.error(f"Error loading props: {e}")
                if debug_mode:
                    st.exception(e)

    with tab3:
        st.header("Full Schedule & Picks")
        try:
            st.dataframe(df_simple, use_container_width=True, hide_index=True)
        except Exception as e:
            st.error("Error displaying schedule.")
            if debug_mode: st.exception(e)

    with st.expander("View Verified Training Data Stats"):
        try:
            df_true = pd.read_csv('nba_training_data_true.csv')
            st.write(f"Model trained on {len(df_true)} verified games.")
            st.dataframe(df_true.head())
        except:
            st.write("Training data not found.")

import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import asyncio
import websockets
import json
import threading
import time
from scipy.stats import norm
from scipy.optimize import brentq

# --- Configuration ---
WS_URL = "wss://api.lyra.finance/ws"
RISK_FREE_RATE = 0.05
MAX_EXPIRY_DAYS = 180

# Global state to store live data
# { 'BTC-28MAR25-60000-C': {'bid': 1200, 'ask': 1250, 'strike': 60000, 'expiry_ts': 1743148800, 'type': 'call'} }
orderbook_data = {}
btc_spot = 65000.0

# --- Black-Scholes Math ---
def get_bs_price(S, K, T, r, sigma, option_type):
    if T <= 0 or sigma <= 0: return 0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def solve_iv(market_price, S, K, T, r, option_type):
    if market_price <= 0 or T <= 0: return np.nan
    try:
        sig = brentq(lambda x: get_bs_price(S, K, T, r, x, option_type) - market_price, 0.01, 5.0)
        return sig
    except:
        return np.nan

# --- WebSocket Worker ---
async def data_harvester():
    global btc_spot, orderbook_data
    async with websockets.connect(WS_URL) as ws:
        # 1. Get BTC Spot
        await ws.send(json.dumps({"method": "public/get_ticker", "params": {"instrument_name": "BTC-PERP"}}))
        
        # 2. Get All BTC Instruments
        await ws.send(json.dumps({"method": "public/get_instruments", "params": {"currency": "BTC", "instrument_type": "option"}}))
        
        while True:
            msg = json.loads(await ws.recv())
            res = msg.get("result", {})
            
            # Handle instrument list (initial setup)
            if isinstance(res, list) and len(res) > 0 and "strike" in res[0]:
                now = time.time()
                for inst in res:
                    expiry_days = (inst['expiry'] - now) / 86400
                    if 0 < expiry_days <= MAX_EXPIRY_DAYS:
                        orderbook_data[inst['instrument_name']] = {
                            'strike': float(inst['strike']),
                            'expiry_ts': inst['expiry'],
                            'type': inst['option_type'],
                            'bid': None, 'ask': None
                        }
                # Subscribe to all filtered tickers
                channels = [f"ticker.{name}.10" for name in orderbook_data.keys()]
                await ws.send(json.dumps({"method": "public/subscribe", "params": {"channels": channels}}))

            # Handle Ticker Updates
            if "channel" in msg and "ticker" in msg["channel"]:
                data = msg["data"]
                name = data["instrument_name"]
                if name in orderbook_data:
                    orderbook_data[name]['bid'] = float(data['best_bid_price']) if data['best_bid_price'] else None
                    orderbook_data[name]['ask'] = float(data['best_ask_price']) if data['best_ask_price'] else None
                if name == "BTC-PERP":
                    btc_spot = float(data['mark_price'])

def start_loop():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(data_harvester())

# Start background thread
threading.Thread(target=start_loop, daemon=True).start()

# --- Dash App ---
app = dash.Dash(__name__)
app.layout = html.Div([
    html.H2(f"BTC Live Volatility Surface (Refresh: 5s)", style={'textAlign': 'center', 'color': '#2c3e50'}),
    dcc.Graph(id='vol-graph', style={'height': '85vh'}),
    dcc.Interval(id='interval', interval=5000)
])

@app.callback(Output('vol-graph', 'figure'), Input('interval', 'n_intervals'))
def update_graph(n):
    records = []
    now = time.time()
    
    for name, d in orderbook_data.items():
        if d['bid'] and d['ask']: # Only BBO available
            mid = (d['bid'] + d['ask']) / 2
            T = (d['expiry_ts'] - now) / (365 * 24 * 3600)
            iv = solve_iv(mid, btc_spot, d['strike'], T, RISK_FREE_RATE, d['type'])
            if not np.isnan(iv):
                records.append({'Expiry': T, 'Strike': d['strike'], 'IV': iv})
    
    df = pd.DataFrame(records)
    if df.empty: return go.Figure()

    # Pivot for surface plotting
    df = df.sort_values(['Expiry', 'Strike'])
    fig = go.Figure(data=[go.Mesh3d(x=df['Expiry'], y=df['Strike'], z=df['IV'], intensity=df['IV'], colorscale='Viridis')])
    
    fig.update_layout(
        scene=dict(xaxis_title='Time to Expiry (Years)', yaxis_title='Strike Price (USD)', zaxis_title='Implied Volatility'),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    return fig

if __name__ == '__main__':
    app.run_server(debug=True, host='0.0.0.0', port=8050)

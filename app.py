import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from scipy.optimize import minimize
from plotly.subplots import make_subplots

st.set_page_config(page_title="QuantStock Pro", layout="wide")
st.title("📈 QuantStock Pro – Real-Time Stocks, Projections & Portfolios")
st.caption("**Educational tool only • Not financial advice • Markets involve risk • Data from Yahoo Finance**")

# Session state
if "portfolio" not in st.session_state:
    st.session_state.portfolio = pd.DataFrame(columns=["Ticker", "Shares"])

@st.cache_data(ttl=60)
def get_current_price(ticker):
    try:
        return yf.Ticker(ticker).fast_info["lastPrice"]
    except:
        try:
            return yf.download(ticker, period="1d", progress=False)["Adj Close"].iloc[-1]
        except:
            return None

@st.cache_data(ttl=300)
def get_history(ticker, period="2y"):
    return yf.Ticker(ticker).history(period=period)

@st.cache_data(ttl=300)
def get_info(ticker):
    return yf.Ticker(ticker).info

def calculate_indicators(df):
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss
    rsi = 100 - 100 / (1 + rs)
    ema12 = df["Close"].ewm(span=12).mean()
    ema26 = df["Close"].ewm(span=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9).mean()
    return rsi, macd, signal

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Single Stock Analyzer", "Portfolio Manager", "Projections & Monte Carlo", "Quant Dashboard"])

if st.sidebar.button("🔄 Refresh All Prices"):
    st.cache_data.clear()

# Single Stock Analyzer
if page == "Single Stock Analyzer":
    ticker = st.text_input("Ticker (e.g. AAPL, RY.TO, GOOGL)", "AAPL").upper().strip()
    if ticker:
        try:
            info = get_info(ticker)
            hist = get_history(ticker, "2y")
            price = get_current_price(ticker) or hist["Close"].iloc[-1]
            prev = hist["Close"].iloc[-2] if len(hist) > 1 else price
            chg_pct = (price - prev) / prev * 100
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(info.get("longName", ticker), f"${price:,.2f}", f"{chg_pct:+.2f}%")
            col2.metric("Market Cap", f"${info.get('marketCap', 0)/1e9:,.1f}B")
            col3.metric("P/E", f"{info.get('trailingPE', 'N/A')}")
            col4.metric("52w High/Low", f"${info.get('fiftyTwoWeekHigh',0):.2f} / ${info.get('fiftyTwoWeekLow',0):.2f}")
            
            rsi, macd, signal = calculate_indicators(hist)
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.05)
            fig.add_trace(go.Candlestick(x=hist.index, open=hist["Open"], high=hist["High"], low=hist["Low"], close=hist["Close"], name="Price"), row=1, col=1)
            fig.add_trace(go.Scatter(x=hist.index, y=rsi, name="RSI", line=dict(color="purple")), row=2, col=1)
            fig.add_hline(y=70, line_dash="dash", row=2, col=1, annotation_text="Overbought")
            fig.add_hline(y=30, line_dash="dash", row=2, col=1, annotation_text="Oversold")
            fig.add_trace(go.Scatter(x=hist.index, y=macd, name="MACD"), row=3, col=1)
            fig.add_trace(go.Scatter(x=hist.index, y=signal, name="Signal"), row=3, col=1)
            fig.update_layout(height=800, title=f"{ticker} – 2 Year Chart")
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("Analyst Projections")
            target = info.get("targetMeanPrice")
            if target:
                upside = (target - price) / price * 100
                st.success(f"Mean Target Price: **${target:,.2f}**  (+{upside:+.1f}% upside)")
            
            st.subheader("Key Quant Data")
            st.json({k: v for k, v in info.items() if k in ["beta", "trailingPE", "forwardPE", "priceToBook", "enterpriseValue", "profitMargins", "returnOnEquity"]})
        except Exception as e:
            st.error(f"Could not fetch {ticker}: {e}")

# Portfolio Manager
elif page == "Portfolio Manager":
    st.subheader("Build Your Portfolio")
    col1, col2 = st.columns([3, 1])
    with col1:
        new_ticker = st.text_input("Add Ticker", placeholder="AAPL")
    with col2:
        shares = st.number_input("Shares", min_value=0.01, value=10.0, step=1.0)
    
    if st.button("➕ Add to Portfolio") and new_ticker:
        new_row = pd.DataFrame({"Ticker": [new_ticker.upper()], "Shares": [shares]})
        st.session_state.portfolio = pd.concat([st.session_state.portfolio, new_row], ignore_index=True)
    
    if not st.session_state.portfolio.empty:
        prices = {t: get_current_price(t) for t in st.session_state.portfolio["Ticker"].unique()}
        port = st.session_state.portfolio.copy()
        port["Current Price"] = port["Ticker"].map(prices)
        port["Value"] = port["Shares"] * port["Current Price"]
        port["Weight %"] = 100 * port["Value"] / port["Value"].sum()
        
        st.dataframe(port.round(2), use_container_width=True)
        total = port["Value"].sum()
        st.metric("Total Portfolio Value", f"${total:,.2f}")
        
        fig_pie = px.pie(port, values="Value", names="Ticker", title="Allocation")
        st.plotly_chart(fig_pie)
        
        to_remove = st.multiselect("Remove tickers", port["Ticker"])
        if st.button("🗑️ Remove Selected") and to_remove:
            st.session_state.portfolio = port[~port["Ticker"].isin(to_remove)][["Ticker", "Shares"]]
        
        st.download_button("📥 Download Portfolio CSV", port.to_csv(index=False), "my_portfolio.csv")

# Projections & Monte Carlo
elif page == "Projections & Monte Carlo":
    st.subheader("Stock / Portfolio Projections")
    mode = st.radio("Project", ["Single Stock", "Full Portfolio"])
    
    if mode == "Single Stock":
        ticker = st.text_input("Ticker for projection", "AAPL")
        if ticker and st.button("Run Monte Carlo Simulation"):
            hist = get_history(ticker, "1y")
            returns = hist["Close"].pct_change().dropna()
            mu, sigma = returns.mean(), returns.std()
            days, sims = 252, 1000
            last_price = hist["Close"].iloc[-1]
            daily_returns = np.random.normal(mu, sigma, (days, sims))
            price_paths = last_price * np.cumprod(1 + daily_returns, axis=0)
            
            fig = go.Figure()
            for i in range(min(50, sims)):
                fig.add_trace(go.Scatter(y=price_paths[:, i], mode="lines", line=dict(width=0.5), showlegend=False))
            fig.add_trace(go.Scatter(y=price_paths.mean(axis=1), mode="lines", line=dict(color="red", width=3), name="Mean Path"))
            fig.update_layout(title=f"{ticker} – 1-Year Monte Carlo Price Paths", xaxis_title="Trading Days", yaxis_title="Price")
            st.plotly_chart(fig, use_container_width=True)
            
            st.write(f"**Expected price in 1 year:** ${price_paths[-1].mean():,.2f}  (5th–95th: ${np.percentile(price_paths[-1],5):,.2f} – ${np.percentile(price_paths[-1],95):,.2f})")
    
    else:
        if st.session_state.portfolio.empty:
            st.warning("Add stocks in Portfolio Manager first")
        else:
            if st.button("Run Portfolio Monte Carlo (1 year)"):
                tickers = st.session_state.portfolio["Ticker"].tolist()
                shares = st.session_state.portfolio["Shares"].values
                hist = yf.download(tickers, period="1y")["Adj Close"]
                weights = (shares * hist.iloc[-1]) / (shares * hist.iloc[-1]).sum()
                daily_rets = hist.pct_change().dropna()
                port_rets = daily_rets.dot(weights)
                mu, sigma = port_rets.mean(), port_rets.std()
                days, sims = 252, 2000
                sim_returns = np.random.normal(mu, sigma, (days, sims))
                cum_rets = np.cumprod(1 + sim_returns, axis=0)
                final_values = total * cum_rets[-1, :]
                fig_mc = px.histogram(final_values, nbins=80, title="Distribution of Possible Portfolio Values in 1 Year")
                st.plotly_chart(fig_mc)
                st.write(f"**Expected value:** ${final_values.mean():,.2f}")
                st.write(f"**5% VaR:** ${np.percentile(final_values, 5):,.2f}")

# Quant Dashboard
elif page == "Quant Dashboard":
    if st.session_state.portfolio.empty:
        st.info("Build a portfolio first")
    else:
        tickers = st.session_state.portfolio["Ticker"].tolist()
        hist = yf.download(tickers, period="2y")["Adj Close"]
        returns = hist.pct_change().dropna()
        weights = st.session_state.portfolio.set_index("Ticker")["Shares"] * hist.iloc[-1]
        weights = weights / weights.sum()
        port_returns = returns.dot(weights)
        ann_ret = port_returns.mean() * 252
        ann_vol = port_returns.std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Annualized Return", f"{ann_ret*100:.1f}%")
        col2.metric("Annualized Volatility", f"{ann_vol*100:.1f}%")
        col3.metric("Sharpe Ratio", f"{sharpe:.2f}")
        col4.metric("Beta vs S&P 500", f"{np.cov(port_returns, returns.get('^GSPC', returns.iloc[:,0]))[0,1] / np.var(returns.get('^GSPC', returns.iloc[:,0])):.2f}")
        st.subheader("Correlation Matrix")
        st.plotly_chart(px.imshow(returns.corr(), text_auto=True, aspect="auto", color_continuous_scale="RdBu"))
        if st.button("Show Efficient Frontier Suggestion"):
            n_port = 5000
            rets = np.zeros(n_port)
            vols = np.zeros(n_port)
            for i in range(n_port):
                w = np.random.random(len(tickers))
                w /= w.sum()
                p_ret = np.dot(w, returns.mean() * 252)
                p_vol = np.sqrt(np.dot(w.T, np.dot(returns.cov() * 252, w)))
                rets[i] = p_ret
                vols[i] = p_vol
            fig_ef = px.scatter(x=vols, y=rets, labels={"x": "Risk (Vol)", "y": "Return"}, title="Efficient Frontier (random portfolios)")
            st.plotly_chart(fig_ef)

st.sidebar.success("✅ App ready! Refresh anytime for latest prices.")
st.sidebar.info("Deploy free on Streamlit Cloud in 30 seconds.")

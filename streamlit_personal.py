import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from math import log, sqrt, exp, isfinite
from scipy.stats import norm
from typing import Tuple
from matplotlib.lines import Line2D

# Page configuration
st.set_page_config(
    page_title="Black-Scholes Option Pricer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Core Black-Scholes Functions
def d1_d2(S: float, K: float, r: float, q: float, sigma: float, T: float) -> Tuple[float, float]:
    """Calculate d1 and d2 parameters for Black-Scholes formula."""
    if not all(isfinite(x) for x in [S, K, r, q, sigma, T]):
        return float('inf'), float('inf')
    
    if S <= 0 or K <= 0:
        return float('-inf'), float('-inf')
    
    T_rounded = round(T, 12)
    sigma_rounded = round(sigma, 12)
    
    if T_rounded == 0.0:
        forward_S = S * exp(-q * T)
        forward_K = K * exp(-r * T)
        if forward_S > forward_K:
            return (float('inf'), float('inf'))
        elif forward_S < forward_K:
            return (float('-inf'), float('-inf'))
        else:
            return (float('inf'), float('inf'))
    
    if sigma_rounded == 0.0:
        forward_S = S * exp(-q * T)
        forward_K = K * exp(-r * T)
        if forward_S > forward_K:
            return (float('inf'), float('inf'))
        elif forward_S < forward_K:
            return (float('-inf'), float('-inf'))
        else:
            return (float('inf'), float('inf'))
    
    denom = sigma * sqrt(T)
    d1 = (log(S/K) + T * (r - q + (sigma**2) / 2)) / denom
    d2 = d1 - denom
    
    return d1, d2

#Calculating the actual option price
def bs_price(S: float, K: float, r: float, sigma: float, T: float, 
             q: float = 0.0, kind: str = "call") -> float:
    """Black-Scholes option pricing formula with dividend yield support."""
    if not isinstance(kind, str) or kind.lower() not in ["call", "put"]:
        raise ValueError(f"Invalid option type: {kind}. Must be 'call' or 'put'")
    
    if not all(isinstance(x, (int, float)) for x in [S, K, r, sigma, T, q]):
        raise ValueError("All parameters must be numeric")
    
    if not all(isfinite(x) for x in [S, K, r, sigma, T, q]):
        raise ValueError("All parameters must be finite numbers")
    
    if S < 0 or K < 0:
        raise ValueError("Stock price and strike price must be non-negative")
    
    if sigma < 0:
        raise ValueError("Volatility must be non-negative")
    
    if T < 0:
        raise ValueError("Time to expiration must be non-negative")
    
    if T <= 1e-12 or sigma <= 1e-12 or S <= 0.0 or K <= 0.0:
        forward_S = S * exp(-q * T)
        forward_K = K * exp(-r * T)
        if kind.lower() == "call":
            return max(0.0, forward_S - forward_K)
        else:
            return max(0.0, forward_K - forward_S)
    
    d1, d2 = d1_d2(S, K, r, q, sigma, T)
    disc_q = exp(-q * T)
    disc_r = exp(-r * T)
    
    if kind.lower() == "call":
        price = S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    else:
        price = K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
    
    return price

def bs_greeks(S: float, K: float, r: float, sigma: float, T: float, 
              q: float = 0.0, kind: str = "call") -> dict:
    """Calculate Black-Scholes Greeks."""
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        forward_S = S * exp(-q * T)
        forward_K = K * exp(-r * T)
        if kind == "call":
            delta = 1.0 if forward_S > forward_K else (0.0 if forward_S < forward_K else 0.5)
        else:
            delta = -(0.0 if forward_S > forward_K else (1.0 if forward_K < forward_S else 0.5))
        return {"delta": delta, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    
    d1, d2 = d1_d2(S, K, r, q, sigma, T)
    disc_q = exp(-q * T)
    disc_r = exp(-r * T)
    pdf_d1 = norm.pdf(d1)
    
    if kind == "call":
        delta = disc_q * norm.cdf(d1)
        theta = -(S * disc_q * pdf_d1 * sigma) / (2 * sqrt(T)) - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
    else:
        delta = disc_q * (norm.cdf(d1) - 1)
        theta = -(S * disc_q * pdf_d1 * sigma) / (2 * sqrt(T)) + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)
    
    gamma = disc_q * pdf_d1 / (S * sigma * sqrt(T))
    vega = S * disc_q * pdf_d1 * sqrt(T)
    
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}

#Creating the data for the P&L surfaces
def create_pnl_surface_data(K, r, q, T, current_S, vol_range, purchase_price, option_type="call", range_percent=0.2):
    """Create data for P&L surfaces using S vs σ axes, centered around current stock price"""
    stock_range = (current_S * (1 - range_percent), current_S * (1 + range_percent))
    stock_prices = np.linspace(stock_range[0], stock_range[1], 10)
    volatilities = np.linspace(vol_range[0], vol_range[1], 10)
    
    S_grid, sigma_grid = np.meshgrid(stock_prices, volatilities)
    call_pnl = np.zeros_like(S_grid)
    put_pnl = np.zeros_like(S_grid)
    
    for i in range(len(volatilities)):
        for j in range(len(stock_prices)):
            try:
                call_price = bs_price(stock_prices[j], K, r, volatilities[i], T, q, "call")
                put_price = bs_price(stock_prices[j], K, r, volatilities[i], T, q, "put")
                call_pnl[i, j] = call_price - purchase_price
                put_pnl[i, j] = put_price - purchase_price
            except Exception as e:
                call_pnl[i, j] = np.nan
                put_pnl[i, j] = np.nan
    
    return stock_prices, volatilities, S_grid, sigma_grid, call_pnl, put_pnl, current_S

#Plotting the P&L surfaces
def plot_pnl_surface_2d(K, r, q, T, current_S, vol_range, purchase_price, option_type="call", range_percent=0.2):
    """Create 2D heat map of option P&L with S vs σ axes, centered around current stock price"""
    stock_prices, volatilities, S_grid, sigma_grid, call_pnl, put_pnl, current_S = create_pnl_surface_data(
        K, r, q, T, current_S, vol_range, purchase_price, option_type, range_percent
    )
    
    stock_range = (stock_prices[0], stock_prices[-1])
    pnl = call_pnl if option_type.lower() == "call" else put_pnl
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create edge arrays for pcolormesh
    stock_edges = np.linspace(stock_range[0], stock_range[1], len(stock_prices) + 1)
    vol_edges = np.linspace(vol_range[0], vol_range[1], len(volatilities) + 1)
    S_edges, sigma_edges = np.meshgrid(stock_edges, vol_edges)
    
    im = ax.pcolormesh(S_edges, sigma_edges, pnl, cmap='RdYlGn', shading='flat')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(f'{option_type.title()} P&L ($)', rotation=270, labelpad=20)
    
    # Add text annotations to each cell
    for i in range(len(volatilities)):
        for j in range(len(stock_prices)):
            pnl_value = pnl[i, j]
            if not np.isnan(pnl_value):
                x_center = (stock_edges[j] + stock_edges[j + 1]) / 2
                y_center = (vol_edges[i] + vol_edges[i + 1]) / 2
                
                text_color = 'white' if pnl_value < 0 else 'black'
                ax.text(x_center, y_center, f'{pnl_value:.1f}', 
                       ha='center', va='center', color=text_color, fontweight='bold', fontsize=10)
    
    # Set axis limits
    ax.set_xlim(stock_range[0], stock_range[1])
    ax.set_ylim(vol_range[0], vol_range[1])
    
    # Customize plot
    ax.set_xlabel('Stock Price (S)', fontsize=12)
    ax.set_ylabel('Volatility (σ)', fontsize=12)
    ax.set_title(f'{option_type.title()} P&L', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add reference lines
    ax.axvline(x=K, color='purple', linestyle='--', alpha=0.9, linewidth=3)
    ax.axvline(x=current_S, color='blue', linestyle='-', alpha=0.8, linewidth=3)
    
    plt.tight_layout()
    return fig

# Main Streamlit App
def main():
    st.title("Black-Scholes Option Pricer")
    st.markdown("Interactive option pricing with P&L heat map visualizations")
    
    # Sidebar for parameters
    st.sidebar.header("Parameters")
    
    # Basic parameters
    S = st.sidebar.number_input("Stock Price (S)", min_value=0.01, value=100.0, step=1.0)
    K = st.sidebar.number_input("Strike Price (K)", min_value=0.01, value=105.0, step=1.0)
    r = st.sidebar.number_input("Risk-free Rate (r)", min_value=0.0, max_value=1.0, value=0.05, step=0.001, format="%.3f")
    q = st.sidebar.number_input("Dividend Yield (q)", min_value=0.0, max_value=1.0, value=0.02, step=0.001, format="%.3f")
    T = st.sidebar.number_input("Time to Expiration (T)", min_value=0.01, max_value=5.0, value=0.25, step=0.01, format="%.2f")
    sigma = st.sidebar.number_input("Volatility (σ)", min_value=0.01, max_value=2.0, value=0.20, step=0.01, format="%.2f")
    
    # Purchase prices
    st.sidebar.header("Premiums")
    purchase_price_call = st.sidebar.number_input("Call Purchase Premium", min_value=0.0, value=2.50, step=0.1)
    purchase_price_put = st.sidebar.number_input("Put Purchase Premium", min_value=0.0, value=6.50, step=0.1)
    
    # Heat map settings
    st.sidebar.header("Heat Map XY-Axis Settings")
    vol_min = st.sidebar.slider("Min Volatility (Y-axis start)", 0.01, 0.30, 0.05, 0.01, format="%.2f")
    vol_max = st.sidebar.slider("Max Volatility (Y-axis end)", 0.20, 1.0, 0.50, 0.01, format="%.2f")
    range_percent = st.sidebar.slider("Stock Price Range (%)", 0.05, 0.50, 0.20, 0.05, format="%.2f")
    
    vol_range = (vol_min, vol_max)
    
    # Calculate option prices and Greeks
    try:
        call_price = bs_price(S, K, r, sigma, T, q, "call")
        put_price = bs_price(S, K, r, sigma, T, q, "put")
        
        call_greeks = bs_greeks(S, K, r, sigma, T, q, "call")
        put_greeks = bs_greeks(S, K, r, sigma, T, q, "put")
        
        call_pnl = call_price - purchase_price_call
        put_pnl = put_price - purchase_price_put
        
        # Display current prices and P&L
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Call Option")
            st.metric("Current Price", f"${call_price:.2f}")
            st.metric("P&L", f"${call_pnl:.2f}", delta=f"{call_pnl:.2f}")
        
        with col2:
            st.subheader("Put Option")
            st.metric("Current Price", f"${put_price:.2f}")
            st.metric("P&L", f"${put_pnl:.2f}", delta=f"{put_pnl:.2f}")
        
        # Reference lines legend
        st.subheader("Reference Lines")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("""
            <div style="text-align: center; padding: 10px; background-color: #f0f2f6; border-radius: 5px;">
                <span style="color: purple; font-weight: bold;">--- Strike Price</span> &nbsp;&nbsp;&nbsp;
                <span style="color: blue; font-weight: bold;">━━ Current Stock Price</span>
            </div>
            """, unsafe_allow_html=True)
        
        # Generate heat maps
        st.subheader("P&L Heat Maps")
        
        # Call option heat map
        st.write("**Call Option P&L**")
        fig_call = plot_pnl_surface_2d(K, r, q, T, S, vol_range, purchase_price_call, "call", range_percent)
        st.pyplot(fig_call)
        
        # Put option heat map
        st.write("**Put Option P&L**")
        fig_put = plot_pnl_surface_2d(K, r, q, T, S, vol_range, purchase_price_put, "put", range_percent)
        st.pyplot(fig_put)
    
    except Exception as e:
        st.error(f"Error calculating option prices: {str(e)}")

if __name__ == "__main__":
    main()

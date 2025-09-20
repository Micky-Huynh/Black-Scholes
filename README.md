# Black-Scholes Option Pricer with Heatmap

So, this project is essentially a Black-Scholes option pricer using a heat map (an ugly one, lol) to visualize profits and losses (P&Ls). I've made an interactive heatmap utilizing Streamlit

---

## What is Black-Scholes?

If you don't know what Black-Scholes is, keep reading; if you do, skip to setup:

The Black-Scholes model is a classic framework for pricing European options (American options differ by allowing you to execute when you want vs. execution at a fixed time).

As per Google (Gemini via AI Overview):  
"The Black-Scholes model itself is a mathematical framework governed by the Black-Scholes equation, which is a type of partial differential equation."  

We won't need to be experts in mathematics to run this project on your own device.

The model (or framework) is used to describe the price of a derivative asset like an option. For more information, I recommend checking out my notes on Notion:  
https://www.notion.so/Black-Scholes-Option-Pricer-271ff5ae7430807d85a3dd5e39acc859, then search up a few other videos to fill in the gaps

---

## Setup

### Prerequisites
- Python 3.8 or higher  
- pip (Python package installer)  

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Micky-Huynh/Black-Scholes-Heat-Map.git
   cd Black-Scholes-Heat-Map
   ```
   I would recommend setting up a virtual environment, but it isn't necessary.

2. Install the dependencies if you don't already have them:
   ```bash
   pip install -r requirements.txt
   ```
   - streamlit>=1.28.0 - Web application framework  
   - numpy>=1.21.0 - Numerical computing  
   - scipy>=1.7.0 - Scientific computing  
   - matplotlib>=3.5.0 - Plotting library  
   - seaborn>=0.11.0 - Statistical visualization  
   - pandas>=1.3.0 - Data manipulation  

3. Run on either Jupyter Notebook or Streamlit:
   - Jupyter:
     ```bash
     jupyter notebook Black-Scholes-Heatmap.ipynb
     ```
   - Streamlit:
     ```bash
     streamlit run streamlit_personal.py
     ```

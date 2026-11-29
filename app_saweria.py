import re
import torch
import numpy as np
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(
    page_title="Saweria Filter IndoBERT",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f172a; }
[data-testid="stHeader"]           { background: #0f172a; }
[data-testid="stSidebar"]          { background: #1e293b; }

section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
html, body, [class*="css"]         { font-family: "Segoe UI", sans-serif; color: #e2e8f0; }
h1,h2,h3,h4,h5,h6,p,label,div,span{ color: #e2e8f0 !important; }

.main-title {
    font-size: 42px !important;
    font-weight: 800 !important;
    color: #22c55e !important;
    margin-bottom: 4px !important;
    margin-top: 0 !important;
}
.sub-text {
    font-size: 16px !important;
    color: #94a3b8 !important;
    margin-bottom: 28px !important;
}
.sidebar-title {
    font-size: 26px !important;
    font-weight: 800 !important;
    color: #22c55e !important;
    margin-bottom: 16px !important;
}

.stTextInput input, .stTextArea textarea {
    background-color: #1e293b !important;
    color: #f1f5f9 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border: 1px solid #22c55e !important;
    box-shadow: 0 0 0 2px rgba(34,197,94,0.2) !important;
}

.stButton > button {
    background: #22c55e !important;
    color: #052e16 !important;
    border-radius: 8px !important;
    border: none !important;
    padding: 0.6rem 1.4rem !important;
    font-weight: 800 !important;
    font-size: 15px !important;
}
.stButton > button:hover {
    background: #16a34a !important;
}

.badge-safe  { background:#14532d; color:#86efac !important; padding:3px 10px; border-radius:6px; font-size:12px; font-weight:700; }
.badge-block { background:#7f1d1d; color:#fca5a5 !important; padding:3px 10px; border-radius:6px; font-size:12px; font-weight:700; }

.saweria-preview {
    background: #f5a623;
    border-radius: 10px;
    padding: 18px 22px;
    border: 3px solid #e08c00;
    margin-top: 12px;
}
.saweria-header {
    font-size: 15px !important;
    font-weight: 700 !important;
    color: #1a1a1a !important;
    margin-bottom: 6px !important;
}
.saweria-msg {
    font-size: 16px !important;
    font-weight: 700 !important;
    line-height: 1.5 !important;
    word-break: break-word !

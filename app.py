"""
Hemoglobin Classification — Main Entry Point
Premium Streamlit app for hemoglobin classification with Grid Search optimization.
"""

import streamlit as st
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from database import init_db, get_run_counts
from utils import inject_custom_css, page_header, glass_card

# ─── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="HemoClassifier — AI Hemoglobin Classification",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize database
init_db()

# Seed default users (admin & medis)
from auth import seed_default_users, check_auth, show_sidebar_user_info, show_login_page
seed_default_users()

# ─── Login Gate ───────────────────────────────────────────────────
if not st.session_state.get("authenticated", False):
    inject_custom_css()
    show_login_page()
    st.stop()

# ─── Authenticated Content Below ─────────────────────────────────
inject_custom_css()

# ─── Sidebar Branding ────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <span style="font-size:3rem;">🩸</span>
        <h2 style="margin:0; background: linear-gradient(135deg, #00B4D8, #0077B6);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                   font-weight: 800;">HemoClassifier</h2>
        <p style="color:#64748b; font-size:0.85rem; margin-top:4px;">
            AI-Powered Blood Analysis
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

    # Show logged-in user info & logout button
    show_sidebar_user_info()

    st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

    # Quick stats
    counts = get_run_counts()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Training Runs", counts["training_runs"])
    with col2:
        st.metric("Grid Searches", counts["grid_search_runs"])

    st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
    st.caption("© 2026 HemoClassifier")

# ─── Hero Section ─────────────────────────────────────────────────
page_header(
    "🩸 HemoClassifier",
    "Sistem klasifikasi kadar hemoglobin berbasis AI dengan optimasi model tingkat lanjut"
)

# Hero description
user = st.session_state.get("current_user", {})
welcome_name = user.get("full_name", "Pengguna")
welcome_role = user.get("role", "")

st.markdown(f"""
<div class="glass-card" style="text-align:center; padding: 2.5rem;">
    <span style="font-size: 4rem;">🔬</span>
    <h2 style="color:#e2e8f0; margin: 1rem 0 0.5rem;">Selamat Datang, {welcome_name}!</h2>
    <p style="color:#94a3b8; font-size:1.05rem; max-width:700px; margin:0 auto 1.5rem;">
        Sistem klasifikasi kadar hemoglobin menjadi Normal, Anemia, dan Polisitemia
        menggunakan algoritma Random Forest yang dioptimasi dengan Grid Search Cross-Validation.
    </p>
    <div>
        <span class="feature-badge">🌲 Random Forest</span>
        <span class="feature-badge">🔧 Grid Search CV</span>
        <span class="feature-badge">📊 Visualisasi Interaktif</span>
        <span class="feature-badge">💾 Database SQLite</span>
        <span class="feature-badge">🩺 Prediksi Real-time</span>
        <span class="feature-badge">🔐 Keamanan Login</span>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("")

# ─── Feature Cards ────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="glass-card">
        <span style="font-size:2rem;">📊</span>
        <h3 style="color:#00B4D8; margin:0.5rem 0;">Data Explorer</h3>
        <p style="color:#94a3b8; font-size:0.9rem;">
            Unggah dataset klinis, jelajahi distribusi data, lihat korelasi antar fitur,
            dan pahami karakteristik sampel hemoglobin melalui visualisasi interaktif.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="glass-card">
        <span style="font-size:2rem;">🔧</span>
        <h3 style="color:#00B4D8; margin:0.5rem 0;">Grid Search</h3>
        <p style="color:#94a3b8; font-size:0.9rem;">
            Optimasi hyperparameter secara otomatis menggunakan metode Grid Search Cross-Validation 
            untuk mendapatkan kombinasi parameter model dengan performa tertinggi.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="glass-card">
        <span style="font-size:2rem;">🩺</span>
        <h3 style="color:#00B4D8; margin:0.5rem 0;">Predict</h3>
        <p style="color:#94a3b8; font-size:0.9rem;">
            Masukkan data hasil laboratorium pasien dan dapatkan hasil klasifikasi instan 
            beserta tingkat keyakinan (confidence score) dari model terbaik.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ─── Quick Start Guide ───────────────────────────────────────────
st.markdown("")
st.markdown("")

col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("""
    <div class="glass-card">
        <h3 style="color:#e2e8f0;">⚡ Panduan Cepat (Quick Start)</h3>
        <ol style="color:#94a3b8; line-height:2.2;">
            <li><strong style="color:#00B4D8;">📊 Explore Data</strong> — Unggah atau gunakan dataset bawaan</li>
            <li><strong style="color:#00B4D8;">🤖 Train Models</strong> — Latih model klasifikasi dengan pengaturan default</li>
            <li><strong style="color:#00B4D8;">🔧 Optimize</strong> — Jalankan Grid Search untuk mencari hyperparameter terbaik</li>
            <li><strong style="color:#00B4D8;">📈 Compare</strong> — Evaluasi dan bandingkan hasil di halaman dasbor</li>
            <li><strong style="color:#00B4D8;">🩺 Predict</strong> — Lakukan prediksi klasifikasi pada sampel pasien baru</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

with col_right:
    st.markdown("""
    <div class="glass-card">
        <h3 style="color:#e2e8f0;">🧬 Model yang Didukung</h3>
        <table style="width:100%; color:#94a3b8; border-collapse:collapse;">
            <tr>
                <td style="padding:8px;"><span class="feature-badge">RF</span></td>
                <td style="padding:8px;">Random Forest Classifier (Bobot Kelas Seimbang / Balanced)</td>
            </tr>
        </table>
        <div style="margin-top:1rem; padding-top:1rem; border-top:1px solid rgba(0,180,216,0.1);">
            <h4 style="color:#e2e8f0; margin-bottom:0.5rem;">🔐 Hak Akses</h4>
            <table style="width:100%; color:#94a3b8; border-collapse:collapse; font-size:0.85rem;">
                <tr>
                    <td style="padding:4px 8px;">👨‍💼 Admin</td>
                    <td style="padding:4px 8px;">Akses penuh (Training + Predict)</td>
                </tr>
                <tr>
                    <td style="padding:4px 8px;">👨‍⚕️ Tenaga Medis</td>
                    <td style="padding:4px 8px;">Predict & Hasil saja</td>
                </tr>
            </table>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────
st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#475569; font-size:0.85rem; padding:1rem 0;">
    <span class="pulse-dot"></span>
    Built with Streamlit • Scikit-Learn • SQLite • SHA-256 Auth
    &nbsp;|&nbsp; Gunakan menu di samping untuk navigasi antar halaman
</div>
""", unsafe_allow_html=True)

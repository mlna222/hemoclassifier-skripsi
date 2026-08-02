"""
Authentication module for HemoClassifier.
Handles user login, registration, and session management with SHA-256 password hashing.
"""

import hashlib
import os
import streamlit as st
from database import get_connection


def _hash_password(password, salt=None):
    """Hash a password with SHA-256 + salt."""
    if salt is None:
        salt = os.urandom(16).hex()
    hashed = hashlib.sha256((salt + password).encode("utf-8")).hexdigest()
    return hashed, salt


def seed_default_users():
    """Create default admin and tenaga medis accounts if they don't exist, and clean up deprecated roles."""
    conn = get_connection()
    # Clean up any deprecated accounts from previous sessions
    conn.execute("DELETE FROM users WHERE username = 'dokter_ahmad' OR role LIKE '%Dokter%'")
    
    defaults = [
        ("admin", "admin123", "Admin Sistem", "Administrator"),
        ("medis", "medis123", "Tenaga Medis", "Tenaga Medis"),
    ]
    for username, password, role, full_name in defaults:
        exists = conn.execute("SELECT COUNT(*) FROM users WHERE username = ?", (username,)).fetchone()[0]
        if exists == 0:
            hashed, salt = _hash_password(password)
            conn.execute(
                "INSERT INTO users (username, password_hash, salt, role, full_name) VALUES (?, ?, ?, ?, ?)",
                (username, hashed, salt, role, full_name),
            )
    conn.commit()
    conn.close()


init_auth_db = seed_default_users


def login_user(username, password):
    """Authenticate a user. Returns user dict on success, None on failure."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM users WHERE username = ?", (username,)
    ).fetchone()
    conn.close()

    if row is None:
        return None

    user = dict(row)
    hashed, _ = _hash_password(password, user["salt"])
    if hashed == user["password_hash"]:
        return user
    return None


authenticate_user = login_user


def check_auth():
    """
    Check if user is authenticated. If not, show login form and stop execution.
    Returns the current user dict if authenticated.
    """
    if not st.session_state.get("authenticated", False):
        show_login_page()
        st.stop()
    return st.session_state.get("current_user", {})


def check_admin():
    """
    Check if user is admin. If not, show access denied and stop execution.
    """
    user = check_auth()
    if user.get("role") != "Admin Sistem":
        st.error("🚫 **Akses Ditolak** — Halaman ini hanya dapat diakses oleh **Admin Sistem**.")
        st.info("Silakan hubungi Admin untuk mengakses fitur ini, atau gunakan menu **🩺 Predict** untuk pemeriksaan pasien.")
        st.stop()
    return user


def show_login_page():
    """Display the login page with glassmorphism styling."""
    st.markdown("""
    <style>
        [data-testid="stSidebar"] { display: none; }
        .login-container {
            max-width: 450px;
            margin: 2rem auto;
            padding: 2.5rem;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(0, 180, 216, 0.2);
            border-radius: 16px;
            backdrop-filter: blur(20px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        }
        .login-header {
            text-align: center;
            margin-bottom: 2rem;
        }
        .login-header h1 {
            background: linear-gradient(135deg, #00B4D8, #0077B6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2rem;
            margin: 0.5rem 0 0.3rem;
        }
        .login-header p {
            color: #94a3b8;
            font-size: 0.9rem;
        }
        .login-footer {
            text-align: center;
            color: #475569;
            font-size: 0.8rem;
            margin-top: 1.5rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(0, 180, 216, 0.1);
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="login-header">
        <span style="font-size:4rem;">🩸</span>
        <h1>HemoClassifier</h1>
        <p>Sistem Klasifikasi Hemoglobin Berbasis AI</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background: rgba(0,180,216,0.08); border-left: 4px solid #00B4D8; 
                padding: 1rem; border-radius: 4px; margin-bottom: 1.5rem;">
        <small style="color: #e2e8f0;">
            🔐 <strong>Keamanan Data Medis:</strong> Silakan login dengan akun tenaga medis 
            atau admin yang telah terdaftar untuk mengakses sistem.
        </small>
    </div>
    """, unsafe_allow_html=True)

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("👤 Username", placeholder="Masukkan username Anda")
        password = st.text_input("🔑 Password", type="password", placeholder="Masukkan password Anda")
        submitted = st.form_submit_button("🔓 Login ke Sistem", use_container_width=True, type="primary")

    if submitted:
        if not username or not password:
            st.error("⚠️ Username dan password wajib diisi.")
        else:
            user = login_user(username, password)
            if user:
                st.session_state["authenticated"] = True
                st.session_state["current_user"] = {
                    "id": user["id"],
                    "username": user["username"],
                    "role": user["role"],
                    "full_name": user["full_name"],
                }
                st.rerun()
            else:
                st.error("❌ Username atau password salah. Silakan coba lagi.")

    # Default credentials info
    with st.expander("ℹ️ Akun Default (Demo)"):
        st.markdown("""
        | Username | Password | Peran |
        |----------|----------|-------|
        | `admin` | `admin123` | Admin Sistem (Akses Penuh) |
        | `medis` | `medis123` | Tenaga Medis (Periksa Pasien) |
        """)

    st.markdown("""
    <div class="login-footer">
        🔒 Dilindungi oleh enkripsi SHA-256 &nbsp;|&nbsp; © 2026 HemoClassifier CDSS
    </div>
    """, unsafe_allow_html=True)


def show_sidebar_user_info():
    """Show current user info and logout button in sidebar."""
    user = st.session_state.get("current_user", {})
    if not user:
        return

    role_emoji = "👨‍💼" if user["role"] == "Admin Sistem" else "👨‍⚕️"
    role_color = "#F97316" if user["role"] == "Admin Sistem" else "#10B981"

    st.sidebar.markdown(f"""
    <div style="background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(0,180,216,0.15);
                border-radius: 12px; padding: 1rem; margin-bottom: 1rem;">
        <div style="display:flex; align-items:center; gap:0.7rem;">
            <span style="font-size:1.8rem;">{role_emoji}</span>
            <div>
                <strong style="color:#e2e8f0; font-size:0.95rem;">{user['full_name']}</strong><br>
                <span style="background:{role_color}20; color:{role_color}; padding:2px 8px; 
                       border-radius:10px; font-size:0.75rem; border:1px solid {role_color};">{user['role']}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.sidebar.button("🚪 Logout", use_container_width=True):
        for key in ["authenticated", "current_user", "best_model", "best_model_name",
                     "label_encoder", "feature_names", "dataset", "current_prediction"]:
            st.session_state.pop(key, None)
        st.rerun()

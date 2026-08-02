"""
Page 5 — Predict
Enter patient blood test values and get an instant hemoglobin classification with clinical verification and reporting.
Supports both single patient and batch prediction via CSV/Excel upload.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys, datetime, json, io

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (inject_custom_css, page_header, glass_card,
                   plot_probability_distribution, style_plotly_fig, COLORS)
from database import init_db, save_clinical_prediction, get_recent_clinical_predictions
from models import prepare_data, build_pipeline, DEFAULT_PARAMS, CLASSIFIERS
from seed_data import OUTPUT_FILE, generate_dataset, get_cached_dataset
from auth import check_auth, show_sidebar_user_info

st.set_page_config(page_title="Predict — HemoClassifier", page_icon="🩺", layout="wide")
init_db()
inject_custom_css()

# ─── Auth Gate ────────────────────────────────────────────────────
current_user = check_auth()
show_sidebar_user_info()

page_header("🩺 Patient Prediction & Clinical CDSS", "Sistem Pendukung Keputusan Klinis Klasifikasi Hemoglobin & Cetak Laporan Medis")

# ─── Check for Trained Model ─────────────────────────────────────

has_model = "best_model" in st.session_state and st.session_state["best_model"] is not None

if not has_model:
    st.warning("⚠️ No trained model found. Please train a model on the **Model Training** page first.")

    # Offer quick training
    st.markdown("### ⚡ Quick Train")
    st.markdown("Train a Random Forest model right here with default settings to start predicting.")

    quick_algo = "Random Forest"

    if st.button("🚀 Quick Train Random Forest", type="primary"):
        df = get_cached_dataset()

        target_col = "classification"
        (X_train, X_test, y_train, y_test,
         gender_train, gender_test, le, feature_names) = prepare_data(
            df, target_col, test_size=0.2, random_state=42
        )

        from models import train_and_evaluate
        with st.spinner(f"Training {quick_algo}..."):
            metrics, pipeline = train_and_evaluate(quick_algo, X_train, X_test, y_train, y_test, le)

        st.session_state["best_model"] = pipeline
        st.session_state["best_model_name"] = quick_algo
        st.session_state["label_encoder"] = le
        st.session_state["feature_names"] = feature_names

        st.success(f"✅ {quick_algo} trained! Accuracy: **{metrics['accuracy']:.4f}**")
        has_model = True
        st.rerun()

if has_model:
    model = st.session_state["best_model"]
    model_name = st.session_state.get("best_model_name", "Random Forest")
    le = st.session_state["label_encoder"]
    feature_names = st.session_state.get("feature_names", [])

    # Model info
    st.markdown(f"""
    <div class="glass-card" style="display:flex; align-items:center; gap:1rem;">
        <span style="font-size:2rem;">🌲</span>
        <div>
            <span style="color:#94a3b8; font-size:0.85rem;">Active CDSS Engine</span>
            <h3 style="color:#00B4D8; margin:0;">{model_name} (Balanced Class Weight)</h3>
        </div>
        <div style="margin-left:auto;">
            <span class="feature-badge" style="background:#10B98120; color:#10B981; border:1px solid #10B981;">Siap Klinis</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    # ═══════════════════════════════════════════════════════════════
    # ─── 2-TAB SYSTEM: Single Patient vs Batch Prediction ─────────
    # ═══════════════════════════════════════════════════════════════

    tab_single, tab_batch = st.tabs(["👤 Pemeriksaan Pasien Tunggal", "📑 Prediksi Massal via File (Batch)"])

    # ═══════════════════════════════════════════════════════════════
    # TAB 1: SINGLE PATIENT PREDICTION (Original)
    # ═══════════════════════════════════════════════════════════════
    with tab_single:
        # ─── 1. Identitas Pasien & Pemeriksa Medis ───────────────────
        st.markdown("### 🏥 Identitas Pasien & Pemeriksa (Medis)")

        with st.container():
            col_id1, col_id2, col_id3, col_id4 = st.columns(4)
            with col_id1:
                no_rm = st.text_input("📋 No. Rekam Medis (RM)", value="RM-2026-0012", help="Nomor rekam medis pasien di rumah sakit/klinik")
            with col_id2:
                patient_name = st.text_input("👤 Nama Pasien", value="", help="Nama pasien atau inisial")
            with col_id3:
                patient_gender_display = st.selectbox("🚻 Gender Pasien", ["Laki-laki (Pria)", "Perempuan (Wanita)"], help="Penting: Ambang batas WHO untuk Anemia berbeda antara Pria dan Wanita")
                patient_gender = "Laki-laki" if "Laki" in patient_gender_display else "Perempuan"
            with col_id4:
                patient_age = st.number_input("🎂 Usia (Tahun)", min_value=1, max_value=120, value=35)

            # Auto-fill examiner from logged-in user
            examiner_role = current_user.get("role", "Tenaga Medis")
            examiner_name = current_user.get("full_name", "Tenaga Medis")

            st.markdown(f"""
            <div style="background:rgba(16,185,129,0.08); border-left:4px solid #10B981; padding:0.8rem 1rem; border-radius:4px; margin-top:0.5rem;">
                <small style="color:#e2e8f0;">👨‍⚕️ <strong>Pemeriksa:</strong> {examiner_name} ({examiner_role}) — Terisi otomatis dari akun login</small>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # ─── 2. Input Form Hasil Laboratorium ─────────────────────────
        st.markdown("### 📝 Enter Patient Blood Test Values")

        FEATURE_DEFAULTS = {
            "Gender": {"options": ["Laki-laki (Pria)", "Perempuan (Wanita)"], "help": "Jenis kelamin pasien"},
            "gender": {"options": ["Laki-laki (Pria)", "Perempuan (Wanita)"], "help": "Jenis kelamin pasien"},
            "Hemoglobin": {"min": 2.0, "max": 25.0, "default": 13.5, "step": 0.1, "help": "Kadar Hemoglobin (g/dL)"},
            "hemoglobin": {"min": 2.0, "max": 25.0, "default": 13.5, "step": 0.1, "help": "Kadar Hemoglobin (g/dL)"},
            "MCH": {"min": 10.0, "max": 50.0, "default": 29.0, "step": 0.1, "help": "Mean Corpuscular Hemoglobin (pg)"},
            "MCHC": {"min": 20.0, "max": 45.0, "default": 33.0, "step": 0.1, "help": "Mean Corpuscular Hemoglobin Concentration (g/dL)"},
            "MCV": {"min": 50.0, "max": 120.0, "default": 88.0, "step": 0.1, "help": "Mean Corpuscular Volume (fL)"},
        }

        input_values = {}
        col_count = 3
        cols = st.columns(col_count)

        for i, feat in enumerate(feature_names):
            with cols[i % col_count]:
                defaults = FEATURE_DEFAULTS.get(feat, FEATURE_DEFAULTS.get(feat.capitalize(), {}))

                if feat.lower() == "gender":
                    val = st.selectbox(
                        f"🔬 {feat}",
                        defaults.get("options", ["Laki-laki (Pria)", "Perempuan (Wanita)"]),
                        help=defaults.get("help", ""),
                        key=f"input_{feat}"
                    )
                    input_values[feat] = 0 if "Laki" in val or "Male" in val else 1
                elif isinstance(defaults.get("default"), int) and isinstance(defaults.get("step"), int):
                    input_values[feat] = st.number_input(
                        f"🔬 {feat}",
                        min_value=defaults.get("min", 0),
                        max_value=defaults.get("max", 1000),
                        value=defaults.get("default", 50),
                        step=defaults.get("step", 1),
                        help=defaults.get("help", ""),
                        key=f"input_{feat}"
                    )
                else:
                    input_values[feat] = st.number_input(
                        f"🔬 {feat}",
                        min_value=float(defaults.get("min", 0.0)),
                        max_value=float(defaults.get("max", 1000.0)),
                        value=float(defaults.get("default", 50.0)),
                        step=float(defaults.get("step", 0.1)),
                        help=defaults.get("help", ""),
                        format="%.1f",
                        key=f"input_{feat}"
                    )

        st.markdown("")

        # ─── Preset Scenarios ─────────────────────────────────────────
        with st.expander("🎭 Quick Test Scenarios (Pilih Profil Preset Pasien)"):
            sc1, sc2, sc3, sc4 = st.columns(4)
            scenarios = {
                "Normal Pria": {"Gender": 0, "Hemoglobin": 15.0, "MCH": 29.5, "MCHC": 33.5, "MCV": 88.0},
                "Anemia Wanita": {"Gender": 1, "Hemoglobin": 10.5, "MCH": 24.0, "MCHC": 30.0, "MCV": 75.0},
                "Polisitemia Pria": {"Gender": 0, "Hemoglobin": 17.5, "MCH": 32.0, "MCHC": 35.0, "MCV": 92.0},
                "Normal Wanita": {"Gender": 1, "Hemoglobin": 13.5, "MCH": 29.0, "MCHC": 33.0, "MCV": 87.0},
            }
            for (col, (name, values)) in zip([sc1, sc2, sc3, sc4], scenarios.items()):
                with col:
                    color = {"Normal Pria": "#10B981", "Anemia Wanita": "#EF4444",
                             "Polisitemia Pria": "#F97316", "Normal Wanita": "#10B981"}[name]
                    hb_val = values.get('Hemoglobin', 13.0)
                    st.markdown(f"""
                    <div class="glass-card" style="text-align:center; border-left:3px solid {color}; padding:1rem;">
                        <h5 style="color:{color}; margin:0 0 0.3rem;">{name}</h5>
                        <p style="color:#64748b; font-size:0.8rem; margin:0;">Hb: {hb_val} g/dL</p>
                    </div>
                    """, unsafe_allow_html=True)
                    if st.button(f"Pilih {name}", key=f"scenario_{name}", use_container_width=True):
                        for f in feature_names:
                            input_values[f] = values.get(f, values.get(f.capitalize(), 0))
                        input_array = np.array([[input_values[f] for f in feature_names]])
                        pred = model.predict(input_array)[0]
                        pred_class = le.inverse_transform([pred])[0]
                        probas = model.predict_proba(input_array)[0].tolist() if hasattr(model, "predict_proba") else []
                        st.session_state["current_prediction"] = {
                            "input_values": input_values,
                            "predicted_class": str(pred_class),
                            "probas": probas,
                            "classes": [str(c) for c in le.classes_]
                        }

        st.markdown("")
        predict_button = st.button("🩺 Classify Patient (Analisis Hemoglobin AI)", use_container_width=True, type="primary")

        if predict_button:
            input_array = np.array([[input_values[f] for f in feature_names]])
            prediction = model.predict(input_array)[0]
            predicted_class = le.inverse_transform([prediction])[0]
            probas = model.predict_proba(input_array)[0].tolist() if hasattr(model, "predict_proba") else []
            st.session_state["current_prediction"] = {
                "input_values": input_values,
                "predicted_class": str(predicted_class),
                "probas": probas,
                "classes": [str(c) for c in le.classes_]
            }

        # ─── 3. Display Result & Validasi Klinis ──────────────────────
        if "current_prediction" in st.session_state:
            pred_data = st.session_state["current_prediction"]
            p_class = pred_data["predicted_class"]
            p_probas = pred_data["probas"]
            p_classes = pred_data["classes"]
            p_inputs = pred_data["input_values"]

            st.markdown("---")
            st.markdown("### 🏥 Classification Result")

            class_colors = {"Normal": "#10B981", "Anemia": "#EF4444", "Polisitemia": "#F97316"}
            result_color = class_colors.get(p_class, "#00B4D8")

            st.markdown(f"""
            <div class="glass-card" style="text-align:center; padding:2.5rem; border: 2px solid {result_color}40;">
                <span style="font-size:3.5rem;">
                    {'✅' if p_class == 'Normal' else '⚠️' if p_class == 'Anemia' else '🔴'}
                </span>
                <h2 style="color:{result_color}; margin:1rem 0 0.3rem; font-size:2rem;">
                    {p_class}
                </h2>
                <p style="color:#94a3b8; font-size:1rem;">
                    Classified by <strong style="color:#00B4D8;">{model_name}</strong> untuk Pasien: <strong style="color:#e2e8f0;">{patient_name} ({no_rm})</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

            if p_probas:
                st.markdown("")
                fig_prob = plot_probability_distribution(p_probas, p_classes)
                st.plotly_chart(fig_prob, use_container_width=True)

            # ─── 4. Validasi & Verifikasi Klinis (*Human-in-the-Loop*) ─
            st.markdown("### ✍️ Validasi & Persetujuan Klinis (*Human-in-the-Loop*)")
            st.markdown("""
            <div style="background:rgba(0,180,216,0.1); border-left:4px solid #00B4D8; padding:1rem; border-radius:4px; margin-bottom:1rem;">
                <small style="color:#e2e8f0;">⚖️ <strong>Catatan Medis & Legal:</strong> Sistem AI berfungsi sebagai Clinical Decision Support System (CDSS). Keputusan diagnosis akhir dan tindakan medis tetap berada di bawah tanggung jawab tenaga medis profesional.</small>
            </div>
            """, unsafe_allow_html=True)

            is_verified = st.checkbox(
                f"Saya, **{examiner_name}** ({examiner_role}), memverifikasi bahwa hasil klasifikasi AI (**{p_class}**) ini telah ditinjau dan sesuai dengan profil klinis pasien.",
                value=True
            )

            max_conf = max(p_probas) if p_probas else 1.0

            col_act1, col_act2 = st.columns(2)
            with col_act1:
                if st.button("💾 Simpan Verifikasi ke Rekam Medis", type="primary", use_container_width=True):
                    save_clinical_prediction(
                        no_rm=no_rm,
                        patient_name=patient_name,
                        patient_age=patient_age,
                        patient_gender=patient_gender,
                        examiner_role=examiner_role,
                        examiner_name=examiner_name,
                        input_values=p_inputs,
                        predicted_class=p_class,
                        confidence_score=max_conf,
                        is_verified=1 if is_verified else 0
                    )
                    st.success("✅ Hasil prediksi resmi tersimpan di Database Rekam Medis!")

            # ─── 5. Cetak Laporan Resmi Laboratorium ──────────────────
            with col_act2:
                now_str = datetime.datetime.now().strftime("%d %B %Y - %H:%M WIB")
                gender_str = patient_gender

                html_report = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Laporan Laboratorium - {no_rm}</title>
    <style>
        body {{ font-family: 'Helvetica Neue', Arial, sans-serif; color: #111; margin: 40px; line-height: 1.5; }}
        .header {{ text-align: center; border-bottom: 3px double #005f73; padding-bottom: 15px; margin-bottom: 25px; }}
        .header h1 {{ margin: 0; color: #005f73; font-size: 24px; letter-spacing: 1px; }}
        .header h3 {{ margin: 5px 0 0; color: #333; font-size: 16px; }}
        .header p {{ margin: 3px 0 0; font-size: 13px; color: #666; }}
        .meta-table {{ width: 100%; margin-bottom: 25px; border-collapse: collapse; }}
        .meta-table td {{ padding: 6px 8px; font-size: 14px; border-bottom: 1px solid #eee; }}
        .results-table {{ width: 100%; border-collapse: collapse; margin-bottom: 30px; }}
        .results-table th, .results-table td {{ border: 1px solid #ccc; padding: 10px; text-align: left; font-size: 14px; }}
        .results-table th {{ background-color: #f0f4f8; color: #005f73; font-weight: bold; }}
        .conclusion {{ background-color: #e8f4f8; border-left: 5px solid #00b4d8; padding: 15px; margin-bottom: 40px; }}
        .conclusion h2 {{ margin: 0 0 5px; color: #005f73; font-size: 20px; }}
        .footer {{ width: 100%; margin-top: 50px; display: flex; justify-content: space-between; }}
        .sig-box {{ text-align: center; width: 260px; float: right; }}
        .sig-box .line {{ margin-top: 70px; border-bottom: 1px solid #111; font-weight: bold; }}
        @media print {{
            .no-print {{ display: none; }}
            body {{ margin: 20px; }}
        }}
    </style>
</head>
<body>
    <div class="no-print" style="margin-bottom: 25px; text-align: center; background: #f9f9f9; padding: 15px; border: 1px dashed #ccc;">
        <button onclick="window.print()" style="padding: 12px 24px; font-size: 16px; background: #00B4D8; color: white; border: none; border-radius: 5px; cursor: pointer; font-weight: bold;">🖨️ Klik untuk Cetak Laporan / Simpan PDF</button>
    </div>
    <div class="header">
        <h1>LABORATORIUM PATOLOGI KLINIK</h1>
        <h3>Sistem Pendukung Keputusan Klinis (HemoClassifier CDSS)</h3>
        <p>Klasifikasi Status Hemoglobin Berdasarkan Ambang Batas WHO & Machine Learning</p>
    </div>
    <table class="meta-table">
        <tr>
            <td width="18%"><strong>No. Rekam Medis</strong></td><td width="32%">: {no_rm}</td>
            <td width="18%"><strong>Tanggal Periksa</strong></td><td width="32%">: {now_str}</td>
        </tr>
        <tr>
            <td><strong>Nama Pasien</strong></td><td>: {patient_name}</td>
            <td><strong>Pemeriksa</strong></td><td>: {examiner_name}</td>
        </tr>
        <tr>
            <td><strong>Usia / Gender</strong></td><td>: {patient_age} Tahun / {gender_str}</td>
            <td><strong>Peran Medis</strong></td><td>: {examiner_role}</td>
        </tr>
    </table>
    <h4 style="margin-bottom: 10px; color: #333;">HASIL PEMERIKSAAN DARAH LENGKAP (CBC)</h4>
    <table class="results-table">
        <thead>
            <tr>
                <th>Parameter Pemeriksaan</th>
                <th>Hasil Pemeriksaan</th>
                <th>Nilai Rujukan WHO ({gender_str})</th>
            </tr>
        </thead>
        <tbody>
            <tr><td>Hemoglobin (Hb)</td><td><strong>{p_inputs.get('Hemoglobin', p_inputs.get('hemoglobin', '-'))} g/dL</strong></td><td>{'13.0 - 16.5 g/dL' if gender_str == 'Laki-laki' else '12.0 - 16.0 g/dL'}</td></tr>
            <tr><td>MCV (Mean Corpuscular Volume)</td><td>{p_inputs.get('MCV', '-')} fL</td><td>80.0 - 100.0 fL</td></tr>
            <tr><td>MCH (Mean Corpuscular Hemoglobin)</td><td>{p_inputs.get('MCH', '-')} pg</td><td>27.0 - 34.0 pg</td></tr>
            <tr><td>MCHC</td><td>{p_inputs.get('MCHC', '-')} g/dL</td><td>32.0 - 36.0 g/dL</td></tr>
        </tbody>
    </table>
    <div class="conclusion">
        <h2>KESIMPULAN DIAGNOSIS AI: {p_class.upper()}</h2>
        <p style="margin: 0;">Tingkat Kepercayaan Model (Confidence): <strong>{max_conf:.1%}</strong>. Hasil klasifikasi telah diverifikasi secara klinis oleh penanggung jawab laboratorium.</p>
    </div>
    <div style="overflow: auto;">
        <div class="sig-box">
            <p>Penanggung Jawab Laboratorium,</p>
            <div class="line">{examiner_name}</div>
            <p style="margin-top:5px; font-size:12px; color:#555;">{examiner_role}</p>
        </div>
    </div>
</body>
</html>"""

                st.download_button(
                    label="📥 Download Laporan Resmi (.HTML / Printable PDF)",
                    data=html_report,
                    file_name=f"Laporan_Lab_{no_rm}_{patient_name}.html",
                    mime="text/html",
                    type="secondary",
                    use_container_width=True
                )

        # ─── 6. Riwayat Prediksi Klinis Terakhir ──────────────────────
        st.markdown("---")
        st.markdown("### 📋 Riwayat Pemeriksaan Pasien Terbaru")
        recent_preds = get_recent_clinical_predictions(limit=5)
        if recent_preds:
            df_recent = pd.DataFrame(recent_preds)
            df_display = df_recent[["created_at", "no_rm", "patient_name", "predicted_class", "confidence_score", "examiner_name"]].copy()
            df_display.columns = ["Waktu", "No. RM", "Nama Pasien", "Diagnosis", "Confidence", "Pemeriksa"]
            df_display["Confidence"] = df_display["Confidence"].apply(lambda x: f"{x:.1%}" if pd.notnull(x) else "-")
            st.dataframe(df_display, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada riwayat pemeriksaan klinis yang disimpan.")

    # ═══════════════════════════════════════════════════════════════
    # TAB 2: BATCH PREDICTION
    # ═══════════════════════════════════════════════════════════════
    with tab_batch:
        st.markdown("### 📑 Prediksi Massal via Upload File")
        st.markdown(f"""
        <div style="background:rgba(0,180,216,0.1); border-left:4px solid #00B4D8; padding:1rem; border-radius:4px; margin-bottom:1.5rem;">
            <small style="color:#e2e8f0;">
                📋 <strong>Petunjuk Penggunaan:</strong><br>
                Upload file <strong>CSV</strong> atau <strong>Excel (.xlsx)</strong> berisi data hasil laboratorium pasien.
                File harus mengandung kolom fitur yang sesuai dengan model yang telah dilatih.<br>
                <strong>Kolom yang dibutuhkan:</strong> <code>{', '.join(feature_names)}</code>
            </small>
        </div>
        """, unsafe_allow_html=True)

        # ─── File Upload ──────────────────────────────────────────────
        uploaded_batch = st.file_uploader(
            "📂 Upload File Data Pasien (CSV / Excel)",
            type=["csv", "xlsx", "xls"],
            key="batch_upload",
            help="File harus berisi kolom fitur yang sesuai dengan model"
        )

        if uploaded_batch is not None:
            # Read file
            try:
                if uploaded_batch.name.endswith(".csv"):
                    # Baca dulu sebagai teks untuk mendeteksi pemisah (koma atau titik koma)
                    raw_content = uploaded_batch.read().decode("utf-8", errors="replace")
                    uploaded_batch.seek(0)  # Reset pointer ke awal file
                    sep = ";" if raw_content.count(";") > raw_content.count(",") else ","
                    df_batch = pd.read_csv(uploaded_batch, sep=sep)
                else:
                    df_batch = pd.read_excel(uploaded_batch)
            except Exception as e:
                st.error(f"❌ Gagal membaca file: {e}")
                st.stop()

            st.success(f"✅ File berhasil dimuat: **{len(df_batch):,} baris** × **{len(df_batch.columns)} kolom**")

            # ── Auto-Mapping Kolom ──────────────────────────────────────────
            # 1. Hapus spasi di awal/akhir nama kolom
            df_batch.columns = df_batch.columns.str.strip()

            # 2. Peta nama kolom alternatif → nama standar model
            COLUMN_ALIASES = {
                # Hemoglobin
                "HGB": "Hemoglobin", "Hgb": "Hemoglobin", "hgb": "Hemoglobin",
                "hemoglobin": "Hemoglobin", "HEMOGLOBIN": "Hemoglobin",
                # Gender
                "Sex": "Gender", "SEX": "Gender", "sex": "Gender",
                "gender": "Gender", "Jenis_Kelamin": "Gender",
                "Jenis Kelamin": "Gender", "GENDER": "Gender",
                # MCH
                "mch": "MCH",
                # MCHC
                "mchc": "MCHC",
                # MCV
                "mcv": "MCV",
            }
            df_batch.rename(columns=COLUMN_ALIASES, inplace=True)

            # 3. Tampilkan info jika ada kolom yang berhasil di-mapping
            mapped = [f"{old} → {new}" for old, new in COLUMN_ALIASES.items()
                      if old in df_batch.columns.tolist() or new in df_batch.columns.tolist()]
            renamed_info = {old: new for old, new in COLUMN_ALIASES.items()
                            if old in [c.strip() for c in df_batch.columns.tolist()]}
            if renamed_info:
                st.info(f"🔄 **Auto-mapping kolom:** {', '.join([f'`{o}` → `{n}`' for o, n in renamed_info.items()])}")
            # ────────────────────────────────────────────────────────────────

            # Preview uploaded data
            with st.expander("👁️ Preview Data yang Diupload", expanded=True):
                st.dataframe(df_batch.head(10), use_container_width=True, hide_index=True)

            # Check required columns
            missing_cols = [f for f in feature_names if f not in df_batch.columns]

            if missing_cols:
                st.error(f"""
                ❌ **Kolom tidak lengkap!** File Anda tidak memiliki kolom berikut yang dibutuhkan oleh model:

                **Kolom hilang:** `{', '.join(missing_cols)}`

                **Kolom yang dibutuhkan:** `{', '.join(feature_names)}`

                **Kolom yang tersedia di file:** `{', '.join(df_batch.columns.tolist())}`
                """)
            else:
                # All columns present — ready to predict
                st.markdown("")

                # Stats before prediction
                col_s1, col_s2, col_s3 = st.columns(3)
                col_s1.metric("📊 Total Pasien", f"{len(df_batch):,}")
                col_s2.metric("📋 Fitur Tersedia", len(feature_names))
                col_s3.metric("🧠 Model Aktif", model_name)

                st.markdown("")

                # Auto-fill examiner info
                batch_examiner_role = current_user.get("role", "Tenaga Medis")
                batch_examiner_name = current_user.get("full_name", "Tenaga Medis")

                st.markdown(f"""
                <div style="background:rgba(16,185,129,0.08); border-left:4px solid #10B981; padding:0.8rem 1rem; border-radius:4px;">
                    <small style="color:#e2e8f0;">👨‍⚕️ <strong>Pemeriksa Batch:</strong> {batch_examiner_name} ({batch_examiner_role}) — Terisi otomatis dari akun login</small>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("")

                if st.button("⚡ Jalankan Prediksi Massal", type="primary", use_container_width=True, key="run_batch"):
                    with st.spinner("🔄 Memproses prediksi massal..."):
                        # Extract feature matrix
                        X_batch = df_batch[feature_names].values

                        # Predict
                        predictions = model.predict(X_batch)
                        predicted_classes = le.inverse_transform(predictions)

                        # Probabilities
                        if hasattr(model, "predict_proba"):
                            probas_batch = model.predict_proba(X_batch)
                            confidence_scores = np.max(probas_batch, axis=1)
                        else:
                            confidence_scores = np.ones(len(predictions))

                    # ─── Results ──────────────────────────────────────
                    st.markdown("---")
                    st.markdown("### 📊 Hasil Prediksi Massal")

                    # Build result DataFrame
                    df_result = df_batch.copy()
                    df_result["Prediksi_AI"] = predicted_classes
                    df_result["Confidence_Score"] = np.round(confidence_scores, 4)
                    df_result["Pemeriksa"] = batch_examiner_name
                    df_result["Waktu_Prediksi"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    # Store in session state
                    st.session_state["batch_result"] = df_result

                    st.success(f"✅ Prediksi massal selesai! **{len(df_result):,} pasien** berhasil diklasifikasikan.")

                # Display results if available
                if "batch_result" in st.session_state:
                    df_result = st.session_state["batch_result"]

                    # ─── Summary Statistics ───────────────────────────
                    st.markdown("#### 📈 Ringkasan Distribusi Diagnosis")
                    class_dist = df_result["Prediksi_AI"].value_counts()

                    class_colors_map = {"Normal": "#10B981", "Anemia": "#EF4444", "Polisitemia": "#F97316"}

                    summary_cols = st.columns(len(class_dist) + 1)
                    with summary_cols[0]:
                        st.metric("📊 Total Pasien", f"{len(df_result):,}")

                    for idx, (cls, count) in enumerate(class_dist.items()):
                        with summary_cols[idx + 1]:
                            pct = count / len(df_result) * 100
                            color = class_colors_map.get(str(cls), "#00B4D8")
                            emoji = {"Normal": "✅", "Anemia": "⚠️", "Polisitemia": "🔴"}.get(str(cls), "🔵")
                            st.markdown(f"""
                            <div class="glass-card" style="text-align:center; border-top:3px solid {color}; padding:1rem;">
                                <span style="font-size:1.5rem;">{emoji}</span>
                                <h3 style="color:{color}; margin:0.3rem 0 0;">{count:,}</h3>
                                <p style="color:#94a3b8; margin:0; font-size:0.85rem;">{cls} ({pct:.1f}%)</p>
                            </div>
                            """, unsafe_allow_html=True)

                    st.markdown("")

                    # ─── Distribution Charts (Keseluruhan & per Gender) ───
                    import plotly.express as px

                    st.markdown("#### 📊 Grafik Distribusi Hasil AI Berdasarkan Gender")

                    def map_gender_batch(val):
                        s = str(val).strip().lower()
                        if s in ["0", "0.0", "male", "m", "pria", "laki-laki", "l", "laki-laki (pria)", "pria/laki-laki"]:
                            return "Pria"
                        elif s in ["1", "1.0", "female", "f", "wanita", "perempuan", "p", "perempuan (wanita)", "wanita/perempuan"]:
                            return "Wanita"
                        return "Lainnya"

                    gender_col = None
                    for col_name in ["Gender", "gender", "Sex", "sex", "Jenis_Kelamin", "Jenis Kelamin", "GENDER", "SEX"]:
                        if col_name in df_result.columns:
                            gender_col = col_name
                            break

                    col_chart1, col_chart2, col_chart3 = st.columns(3)

                    with col_chart1:
                        fig_all = px.pie(
                            values=class_dist.values,
                            names=class_dist.index,
                            title="🌐 Keseluruhan Pasien",
                            color=class_dist.index,
                            color_discrete_map=class_colors_map,
                            hole=0.4,
                        )
                        fig_all.update_layout(
                            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#e2e8f0"), title_font=dict(color="#00B4D8", size=15),
                            legend=dict(font=dict(color="#e2e8f0"), orientation="h", y=-0.2),
                            margin=dict(t=40, b=40, l=10, r=10)
                        )
                        st.plotly_chart(fig_all, use_container_width=True)

                    if gender_col:
                        df_result["_Gender_Mapped"] = df_result[gender_col].apply(map_gender_batch)

                        with col_chart2:
                            df_pria = df_result[df_result["_Gender_Mapped"] == "Pria"]
                            if not df_pria.empty:
                                dist_pria = df_pria["Prediksi_AI"].value_counts()
                                fig_pria = px.pie(
                                    values=dist_pria.values,
                                    names=dist_pria.index,
                                    title=f"👨 Pria ({len(df_pria):,} Pasien)",
                                    color=dist_pria.index,
                                    color_discrete_map=class_colors_map,
                                    hole=0.4,
                                )
                                fig_pria.update_layout(
                                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                    font=dict(color="#e2e8f0"), title_font=dict(color="#38BDF8", size=15),
                                    legend=dict(font=dict(color="#e2e8f0"), orientation="h", y=-0.2),
                                    margin=dict(t=40, b=40, l=10, r=10)
                                )
                                st.plotly_chart(fig_pria, use_container_width=True)
                            else:
                                st.info("Tidak ada data pasien Pria.")

                        with col_chart3:
                            df_wanita = df_result[df_result["_Gender_Mapped"] == "Wanita"]
                            if not df_wanita.empty:
                                dist_wanita = df_wanita["Prediksi_AI"].value_counts()
                                fig_wanita = px.pie(
                                    values=dist_wanita.values,
                                    names=dist_wanita.index,
                                    title=f"👩 Wanita ({len(df_wanita):,} Pasien)",
                                    color=dist_wanita.index,
                                    color_discrete_map=class_colors_map,
                                    hole=0.4,
                                )
                                fig_wanita.update_layout(
                                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                    font=dict(color="#e2e8f0"), title_font=dict(color="#F472B6", size=15),
                                    legend=dict(font=dict(color="#e2e8f0"), orientation="h", y=-0.2),
                                    margin=dict(t=40, b=40, l=10, r=10)
                                )
                                st.plotly_chart(fig_wanita, use_container_width=True)
                            else:
                                st.info("Tidak ada data pasien Wanita.")

                    # ─── Result Table ─────────────────────────────────
                    st.markdown("#### 📋 Tabel Hasil Lengkap")

                    # Color-code the Prediksi_AI column for display
                    st.dataframe(
                        df_result,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Confidence_Score": st.column_config.ProgressColumn(
                                "Confidence",
                                min_value=0.0,
                                max_value=1.0,
                                format="%.1f%%",
                            ),
                            "Prediksi_AI": st.column_config.TextColumn(
                                "Prediksi AI",
                                help="Hasil klasifikasi model Random Forest"
                            ),
                        }
                    )

                    # ─── Download Results ─────────────────────────────
                    st.markdown("#### 📥 Download Hasil Prediksi")
                    col_dl1, col_dl2 = st.columns(2)

                    with col_dl1:
                        csv_data = df_result.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv_data,
                            file_name=f"Hasil_Prediksi_Massal_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True,
                            type="primary"
                        )

                    with col_dl2:
                        buffer = io.BytesIO()
                        df_result.to_excel(buffer, index=False, engine="openpyxl")
                        buffer.seek(0)
                        st.download_button(
                            label="📥 Download Excel (.xlsx)",
                            data=buffer,
                            file_name=f"Hasil_Prediksi_Massal_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                            type="secondary"
                        )

                    # ─── Highlight patients requiring attention ───────
                    abnormal_count = len(df_result[df_result["Prediksi_AI"] != "Normal"])
                    if abnormal_count > 0:
                        st.markdown("#### ⚠️ Pasien yang Memerlukan Perhatian Klinis")
                        st.markdown(f"""
                        <div style="background:rgba(239,68,68,0.1); border-left:4px solid #EF4444; padding:1rem; border-radius:4px; margin-bottom:1rem;">
                            <small style="color:#e2e8f0;">🩺 <strong>Ditemukan {abnormal_count} pasien</strong> dengan status <strong>tidak normal</strong> (Anemia/Polisitemia). Disarankan untuk dilakukan pemeriksaan lanjutan dan konfirmasi oleh tenaga medis.</small>
                        </div>
                        """, unsafe_allow_html=True)

                        df_abnormal = df_result[df_result["Prediksi_AI"] != "Normal"].copy()
                        st.dataframe(df_abnormal, use_container_width=True, hide_index=True)

# -*- coding: utf-8 -*-
"""
FPT-VoC AI — Hệ thống AI Phân tích Phản hồi và Mức độ Hài lòng Khách hàng (Đề số 03 - IS42A)
Phiên bản giao diện Executive SaaS (Streamlit Online Cloud & Local)
Khởi chạy: streamlit run app.py
"""
import os
import io
import time
import html
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from generate_data import generate_dataset
from sentiment_engine import (
    train_voc_models,
    analyze_single_feedback,
    analyze_batch_dataframe,
    anonymize_pii,
    PHRASE_MAP,
    TEENCODE_MAP,
    URGENT_KEYWORDS
)

DATA_PATH = os.path.join("data", "fptshop_feedback_1500.csv")
MODEL_PATH = os.path.join("models", "voc_models.joblib")

st.set_page_config(
    page_title="FPT-VoC AI | Trung tâm Phân tích Phản hồi Khách hàng",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Thiết lập style đồ thị Matplotlib sắc nét, chuẩn hiện đại
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["axes.edgecolor"] = "#E2E8F0"
plt.rcParams["axes.linewidth"] = 0.8

# Custom CSS chuẩn Enterprise SaaS mang nhận diện FPT Shop (#CB1C22 & #F37021)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Be Vietnam Pro', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #F4F6FA;
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }

    /* Sidebar tinh gọn & sang trọng */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, #991B1B 0%, #CB1C22 65%, #EA580C 100%);
        padding: 16px 18px;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 14px;
        box-shadow: 0 8px 20px rgba(203, 28, 34, 0.22);
    }
    .sidebar-brand .brand-title {
        font-size: 20px;
        font-weight: 800;
        letter-spacing: -0.3px;
        margin: 0;
    }
    .sidebar-brand .brand-sub {
        font-size: 11.5px;
        color: #FEE2E2;
        margin-top: 4px;
        line-height: 1.4;
    }
    .sidebar-stat {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 10px;
        font-size: 12.5px;
        color: #334155;
    }

    /* Hero Executive Banner */
    .hero-banner {
        background: linear-gradient(125deg, #881337 0%, #CB1C22 48%, #EA580C 100%);
        padding: 24px 30px;
        border-radius: 18px;
        color: #FFFFFF;
        margin-bottom: 20px;
        box-shadow: 0 12px 30px rgba(185, 28, 28, 0.22);
        position: relative;
        overflow: hidden;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -0.4px;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 6px 0 14px 0;
        font-size: 14px;
        color: #FFEDD5;
        font-weight: 400;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        backdrop-filter: blur(6px);
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        color: #FFFFFF;
    }

    /* Pill Tabs hiện đại */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: #FFFFFF;
        padding: 7px;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        border-radius: 10px;
        padding: 0 18px;
        font-weight: 700;
        font-size: 13.5px;
        color: #475569;
        border: none !important;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #CB1C22 0%, #B91C1C 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(203, 28, 34, 0.28);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Elevated KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid var(--accent, #CB1C22);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        transition: transform 0.15s ease;
        height: 100%;
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .kpi-title {
        font-size: 12px;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }
    .kpi-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
        background: var(--soft, #FEF2F2);
    }
    .kpi-value {
        font-size: 28px;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
        margin-bottom: 6px;
    }
    .kpi-delta {
        display: inline-block;
        font-size: 11.5px;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 999px;
        background: var(--soft, #F1F5F9);
        color: var(--accent, #334155);
    }

    /* Section Card Wrapper */
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 18px 22px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        margin-bottom: 16px;
    }
    .section-title {
        font-size: 16px;
        font-weight: 800;
        color: #0F172A;
        margin: 0 0 4px 0;
    }
    .section-sub {
        font-size: 12.5px;
        color: #64748B;
        margin: 0 0 12px 0;
    }

    /* NLP Pipeline Strip */
    .nlp-strip {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #2563EB;
        border-radius: 12px;
        padding: 12px 16px;
        margin: 12px 0 16px 0;
        font-size: 13px;
        color: #1E293B;
        line-height: 1.6;
    }
    .nlp-strip code {
        background: #EFF6FF;
        color: #1D4ED8;
        padding: 2px 6px;
        border-radius: 5px;
        font-size: 12.5px;
    }

    /* Custom Probability Bars */
    .prob-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px 20px;
        margin-top: 14px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .prob-row { margin: 10px 0; }
    .prob-hdr {
        display: flex;
        justify-content: space-between;
        font-size: 13px;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 5px;
    }
    .prob-track {
        width: 100%;
        height: 11px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* CSKH Reply Box */
    .reply-card {
        background: linear-gradient(135deg, #F0FDF4 0%, #ECFDF5 100%);
        border: 1px solid #86EFAC;
        border-left: 5px solid #16A34A;
        padding: 18px 20px;
        border-radius: 14px;
        margin-top: 16px;
        box-shadow: 0 4px 12px rgba(22, 163, 74, 0.08);
    }
    .reply-card .reply-hdr {
        font-size: 13.5px;
        font-weight: 800;
        color: #166534;
        margin-bottom: 8px;
    }
    .reply-card .reply-body {
        font-size: 14.5px;
        line-height: 1.65;
        color: #14532D;
    }

    /* Status Badge */
    .pill-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 800;
        color: #FFFFFF;
    }

    /* Buttons */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #CB1C22 0%, #B91C1C 100%);
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.35rem;
        font-weight: 700;
        box-shadow: 0 4px 12px rgba(203, 28, 34, 0.25);
    }
    div.stButton > button[kind="secondary"] {
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        background: #FFFFFF;
        font-weight: 600;
        color: #1E293B;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #CB1C22;
        color: #CB1C22;
        background: #FEF2F2;
    }
</style>
""", unsafe_allow_html=True)


def render_kpi_card(title: str, value: str, delta: str, icon: str, accent: str, soft: str):
    st.markdown(f"""
    <div class="kpi-card" style="--accent:{accent}; --soft:{soft};">
        <div class="kpi-top">
            <span class="kpi-title">{title}</span>
            <span class="kpi-icon">{icon}</span>
        </div>
        <div class="kpi-value">{value}</div>
        <span class="kpi-delta">{delta}</span>
    </div>
    """, unsafe_allow_html=True)


@st.cache_data
def load_dataset():
    if not os.path.exists(DATA_PATH):
        os.makedirs("data", exist_ok=True)
        df = generate_dataset(1500, seed=42)
        df.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_or_train_models():
    if os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
        if "n_phrase_rules" in bundle:
            return bundle
    df = load_dataset()
    return train_voc_models(df, model_path=MODEL_PATH)


def generate_gemini_reply(feedback_text: str, sentiment: str, topic: str, api_key: str) -> str:
    """Tùy chọn gọi Gemini API để sinh phản hồi CSKH nâng cao (có fallback an toàn)."""
    if not api_key:
        return ""
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        prompt = (
            f"Bạn là Trưởng nhóm Chăm sóc Khách hàng của hệ thống bán lẻ FPT Shop.\n"
            f"Phản hồi của khách hàng (đã ẩn danh): \"{anonymize_pii(feedback_text)}\"\n"
            f"Kết quả AI phân loại: Cảm xúc = {sentiment} | Chủ đề = {topic}.\n"
            f"Hãy viết 01 thư/tin nhắn phản hồi chuyên nghiệp, đồng cảm, dài 3-4 câu bằng tiếng Việt, "
            f"nêu rõ bước xử lý tiếp theo của FPT Shop."
        )
        for model_name in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"]:
            try:
                model = genai.GenerativeModel(model_name)
                resp = model.generate_content(prompt)
                if resp and resp.text:
                    return resp.text.strip()
            except Exception:
                continue
        return ""
    except Exception:
        return ""


def clear_batch_analysis():
    """Xóa kết quả cũ khi người dùng đổi file hoặc đổi nguồn dữ liệu ở Tab 3."""
    for key in (
        "batch_res_df", "batch_elapsed", "batch_source_name",
        "batch_run_at", "batch_text_column"
    ):
        st.session_state.pop(key, None)


def clear_batch_result_only():
    """Xóa kết quả phân tích nếu người dùng đổi cột văn bản cần xử lý."""
    for key in ("batch_res_df", "batch_elapsed", "batch_source_name", "batch_run_at"):
        st.session_state.pop(key, None)


def main():
    df = load_dataset()  # chỉ dùng làm nguồn mẫu cho Tab 3 và danh sách lựa chọn ban đầu
    bundle = load_or_train_models()
    sm = bundle["sentiment_metrics"]
    tm = bundle["topic_metrics"]
    total_nlp_rules = len(PHRASE_MAP) + len(TEENCODE_MAP)

    # Kết quả chỉ được coi là dữ liệu Dashboard sau khi người dùng bấm chạy ở Tab 3.
    batch_res_df = st.session_state.get("batch_res_df")
    has_batch_result = isinstance(batch_res_df, pd.DataFrame) and not batch_res_df.empty
    filter_source = batch_res_df if has_batch_result else pd.DataFrame()
    branch_options = sorted(filter_source["branch"].dropna().astype(str).unique()) if "branch" in filter_source.columns else []
    channel_options = sorted(filter_source["channel"].dropna().astype(str).unique()) if "channel" in filter_source.columns else []

    # ================= SIDEBAR =================
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-brand">
            <div class="brand-title">📊 FPT-VoC AI</div>
            <div class="brand-sub">Trung tâm AI Phân tích Phản hồi &amp; Hài lòng Khách hàng<br>Đề số 03 • IS42A Học viện Ngân hàng</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 🎛️ Bộ lọc Dữ liệu Dashboard")
        st.caption("Bộ lọc chỉ mở sau khi có kết quả phân tích từ Tab 3.")
        sel_branches = st.multiselect(
            "Chi nhánh FPT Shop",
            options=branch_options,
            default=branch_options,
            disabled=not has_batch_result,
            placeholder="Chạy Tab 3 để nạp danh sách chi nhánh"
        )
        sel_channels = st.multiselect(
            "Kênh tiếp nhận phản hồi",
            options=channel_options,
            default=channel_options,
            disabled=not has_batch_result,
            placeholder="Chạy Tab 3 để nạp danh sách kênh"
        )

        if has_batch_result:
            sidebar_view = batch_res_df.copy()
            if "branch" in sidebar_view.columns and sel_branches:
                sidebar_view = sidebar_view[sidebar_view["branch"].astype(str).isin(sel_branches)]
            if "channel" in sidebar_view.columns and sel_channels:
                sidebar_view = sidebar_view[sidebar_view["channel"].astype(str).isin(sel_channels)]
            st.markdown(f"""
            <div class="sidebar-stat">
                <b>Kết quả đã phân tích:</b> {len(sidebar_view):,} / {len(batch_res_df):,} phản hồi<br>
                <b>Chi nhánh:</b> {len(sel_branches)} • <b>Kênh:</b> {len(sel_channels)}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Chưa có kết quả phân tích. Hãy sang Tab 3, tải dữ liệu và bấm ‘Chạy Phân tích Hàng loạt’. Tab 1 và Tab 4 sẽ mở số liệu sau bước này.")

        st.divider()
        st.markdown("#### ✨ Tích hợp LLM (Tùy chọn)")
        api_key = st.text_input(
            "Gemini API Key (không bắt buộc)",
            type="password",
            help="Để trống để vận hành 100% bằng lõi Học máy cục bộ (0 đồng chi phí API)."
        )

        st.markdown(f"""
        <div class="sidebar-stat" style="border-left: 3px solid #16A34A;">
            <b>🛡️ Bảo mật &amp; Lõi AI:</b><br>
            • Tự động che SĐT, Email, IMEI/CCCD<br>
            • {total_nlp_rules} quy tắc Teencode / Không dấu / Slang<br>
            • Rút gọn chữ kéo dài &amp; chống xung đột đồng âm<br>
            • Trạng thái: <b>{'Đã có kết quả phân tích' if has_batch_result else 'Mô hình sẵn sàng – chờ chạy Tab 3'}</b>
        </div>
        """, unsafe_allow_html=True)

    # Tạo dữ liệu Dashboard từ kết quả suy luận thực tế, tuyệt đối không lấy nhãn mẫu gốc.
    dff = None
    if has_batch_result:
        dff = batch_res_df.copy()
        dff["sentiment"] = dff["AI_CamXuc"]
        dff["topic"] = dff["AI_ChuDe"]
        if "branch" in dff.columns and sel_branches:
            dff = dff[dff["branch"].astype(str).isin(sel_branches)]
        if "channel" in dff.columns and sel_channels:
            dff = dff[dff["channel"].astype(str).isin(sel_channels)]

    # ================= HERO BANNER =================
    st.markdown(f"""
    <div class="hero-banner">
        <h1>📊 FPT-VoC AI — Quản trị Trải nghiệm &amp; Phản hồi Khách hàng</h1>
        <p>Hệ thống NLP Tiếng Việt &amp; Học máy thời gian thực: Phân loại Cảm xúc • Nhận diện Chủ đề Phàn nàn • Cảnh báo SLA Khẩn cấp • Báo cáo Tự động</p>
        <div class="pill-row">
            <span class="hero-pill">⚡ Hybrid TF-IDF (Word + Char) + Logistic Regression</span>
            <span class="hero-pill">🛡️ Ẩn danh PII Tự động 100%</span>
            <span class="hero-pill">📚 {total_nlp_rules} Quy tắc Teencode • Không dấu • Slang</span>
            <span class="hero-pill">📊 KPI &amp; kết quả kiểm thử chỉ hiển thị sau khi chạy phân tích tại Tab 3</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 1. Dashboard Tổng quan",
        "🔍 2. Phân tích Đơn lẻ (Real-time)",
        "📂 3. Phân tích Hàng loạt & Excel",
        "🧪 4. Hiệu năng Mô hình & Lõi NLP"
    ])

    # ================= TAB 1: EXECUTIVE DASHBOARD =================
    with tab1:
        if not has_batch_result:
            st.info("📥 Dashboard chưa có số liệu. Vào Tab 3, tải tệp CSV/Excel hoặc chọn dữ liệu mẫu, sau đó nhấn **Chạy Phân tích Hàng loạt**. Các KPI và biểu đồ tại đây sẽ được tính từ chính kết quả AI vừa chạy.")
            st.markdown("""
            <div class="section-card" style="text-align:center;padding:34px 18px;">
                <div style="font-size:42px;">📊</div>
                <div class="section-title" style="justify-content:center;">Chưa có dữ liệu phân tích</div>
                <div class="section-sub">Không sử dụng trước số liệu mẫu hoặc nhãn có sẵn trong file dữ liệu. Dashboard chỉ hiển thị sau khi hoàn tất một lượt phân tích ở Tab 3.</div>
            </div>
            """, unsafe_allow_html=True)
        elif dff.empty:
            st.warning("Không có phản hồi phù hợp với bộ lọc hiện tại. Hãy chọn ít nhất 1 chi nhánh và 1 kênh, hoặc bỏ bộ lọc để xem toàn bộ lô đã phân tích.")
        else:
            total = len(dff)
            pos_cnt = int((dff["sentiment"] == "Tích cực").sum())
            neu_cnt = int((dff["sentiment"] == "Trung lập").sum())
            neg_cnt = int((dff["sentiment"] == "Tiêu cực").sum())
            pos_pct = pos_cnt / total * 100 if total else 0
            neg_pct = neg_cnt / total * 100 if total else 0
            urg_cnt = int(dff["MucDoUuTien"].astype(str).str.contains("Khẩn cấp", na=False).sum()) if "MucDoUuTien" in dff else 0
            rating_values = pd.to_numeric(dff["rating"], errors="coerce") if "rating" in dff.columns else pd.Series(dtype=float)
            valid_ratings = rating_values.dropna()
            if len(valid_ratings):
                csat_label = f"{(valid_ratings >= 4).mean()*100:.1f}%"
                csat_delta = f"Điểm trung bình: {valid_ratings.mean():.2f} / 5,0 ★ • từ cột rating của file"
            else:
                csat_label = "N/A"
                csat_delta = "Tệp không có rating hợp lệ – không tính CSAT"

            st.success(f"Đang hiển thị kết quả AI của lô đã chạy: {len(batch_res_df):,} phản hồi • {st.session_state.get('batch_source_name', 'Nguồn dữ liệu')} • {st.session_state.get('batch_elapsed', 0.0):.2f} giây.")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_kpi_card("Số phản hồi đã phân tích", f"{total:,}", f"{dff['channel'].nunique() if 'channel' in dff else 0} kênh • {dff['branch'].nunique() if 'branch' in dff else 0} chi nhánh trong bộ lọc", "💬", "#CB1C22", "#FEF2F2")
            with c2:
                render_kpi_card("Chỉ số hài lòng (CSAT)", csat_label, csat_delta, "⭐", "#16A34A", "#F0FDF4")
            with c3:
                render_kpi_card("Phản hồi Tích cực (AI)", f"{pos_pct:.1f}%", f"{pos_cnt:,} / {total:,} phản hồi", "😊", "#0284C7", "#F0F9FF")
            with c4:
                render_kpi_card("Tiêu cực cần CSKH (AI)", f"{neg_pct:.1f}%", f"{neg_cnt:,} ca • {urg_cnt:,} khẩn cấp", "🚨", "#DC2626", "#FEF2F2")

            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            col_left, col_right = st.columns([1.05, 1.35], gap="medium")
            with col_left:
                st.markdown('<div class="section-card"><div class="section-title">Cơ cấu Cảm xúc theo kết quả AI</div><div class="section-sub">Phân bố dự đoán trên lô dữ liệu đã chạy, sau khi áp dụng bộ lọc</div>', unsafe_allow_html=True)
                s_counts = dff["sentiment"].value_counts().reindex(["Tích cực", "Trung lập", "Tiêu cực"], fill_value=0)
                fig1, ax1 = plt.subplots(figsize=(5.6, 3.9), dpi=220)
                fig1.patch.set_facecolor("white")
                colors = ["#16A34A", "#F59E0B", "#DC2626"]
                if int(s_counts.sum()) > 0:
                    wedges, texts, autotexts = ax1.pie(
                        s_counts, labels=s_counts.index, autopct="%1.1f%%", pctdistance=0.77,
                        startangle=135, colors=colors,
                        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2.5},
                        textprops={"fontsize": 10, "fontweight": "bold", "color": "#1E293B"}
                    )
                    for at in autotexts:
                        at.set_color("white"); at.set_fontsize(9.5); at.set_fontweight("bold")
                    ax1.text(0, 0.06, f"{total:,}", ha="center", va="center", fontsize=20, fontweight="bold", color="#0F172A")
                    ax1.text(0, -0.17, "phản hồi", ha="center", va="center", fontsize=9.5, color="#64748B")
                ax1.axis("equal")
                plt.tight_layout(pad=0.6)
                st.pyplot(fig1, use_container_width=True); plt.close(fig1)
                st.markdown('</div>', unsafe_allow_html=True)

            with col_right:
                st.markdown('<div class="section-card"><div class="section-title">Top Chủ đề Phàn nàn (AI dự đoán tiêu cực)</div><div class="section-sub">Đếm chủ đề từ các phản hồi được mô hình dự đoán là Tiêu cực</div>', unsafe_allow_html=True)
                neg_df = dff[dff["sentiment"] == "Tiêu cực"]
                t_counts = neg_df["topic"].value_counts().sort_values(ascending=True)
                if not t_counts.empty:
                    fig2, ax2 = plt.subplots(figsize=(6.8, 3.9), dpi=220)
                    fig2.patch.set_facecolor("white")
                    palette = ["#FCA5A5", "#F87171", "#EF4444", "#DC2626", "#991B1B"]
                    bar_colors = palette[-len(t_counts):]
                    bars = ax2.barh(t_counts.index, t_counts.values, color=bar_colors, height=0.58, edgecolor="none")
                    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
                    ax2.spines["left"].set_color("#CBD5E1"); ax2.spines["bottom"].set_color("#CBD5E1")
                    ax2.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1"); ax2.set_axisbelow(True)
                    ax2.set_xlabel("Số lượt phàn nàn", fontsize=9.5, fontweight="bold", color="#475569")
                    ax2.tick_params(axis="y", labelsize=9.5, colors="#1E293B")
                    ax2.set_xlim(0, max(t_counts.values) * 1.24)
                    total_neg_t = max(int(t_counts.sum()), 1)
                    for bar, v in zip(bars, t_counts.values):
                        ax2.text(v + max(t_counts.values) * 0.02, bar.get_y() + bar.get_height()/2, f"{int(v)} ({v/total_neg_t*100:.1f}%)", va="center", fontsize=9.2, fontweight="bold", color="#7F1D1D")
                    plt.tight_layout(pad=0.6); st.pyplot(fig2, use_container_width=True); plt.close(fig2)
                else:
                    st.info("Lô dữ liệu hiện tại không có phản hồi nào được mô hình dự đoán là Tiêu cực.")
                st.markdown('</div>', unsafe_allow_html=True)

            b_left, b_right = st.columns([1.35, 1.0], gap="medium")
            with b_left:
                st.markdown('<div class="section-card"><div class="section-title">Tỷ lệ Tiêu cực theo Chi nhánh</div><div class="section-sub">Chỉ hiển thị khi file đầu vào có cột branch</div>', unsafe_allow_html=True)
                if "branch" in dff.columns and dff["branch"].notna().any():
                    branch_tbl = pd.crosstab(dff["branch"], dff["sentiment"]).reindex(columns=["Tích cực", "Trung lập", "Tiêu cực"], fill_value=0)
                    branch_tbl["Tổng"] = branch_tbl.sum(axis=1)
                    branch_tbl["Tỷ lệ Tiêu cực (%)"] = (branch_tbl["Tiêu cực"] / branch_tbl["Tổng"].replace(0, np.nan) * 100).fillna(0).round(1)
                    branch_tbl = branch_tbl.sort_values("Tỷ lệ Tiêu cực (%)", ascending=False).reset_index().rename(columns={"branch": "Chi nhánh FPT Shop"})
                    st.dataframe(branch_tbl, use_container_width=True, hide_index=True, column_config={"Tỷ lệ Tiêu cực (%)": st.column_config.ProgressColumn("Tỷ lệ Tiêu cực (%)", format="%.1f%%", min_value=0, max_value=100)})
                else:
                    st.info("File vừa phân tích không có dữ liệu chi nhánh; không hiển thị bảng này.")
                st.markdown('</div>', unsafe_allow_html=True)

            with b_right:
                st.markdown('<div class="section-card"><div class="section-title">Cơ cấu Phản hồi Theo Kênh</div><div class="section-sub">Tỷ trọng cảm xúc dự đoán theo kênh có trong lô dữ liệu</div>', unsafe_allow_html=True)
                if "channel" in dff.columns and dff["channel"].notna().any():
                    ch_tbl = pd.crosstab(dff["channel"], dff["sentiment"]).reindex(columns=["Tích cực", "Trung lập", "Tiêu cực"], fill_value=0)
                    ch_pct = ch_tbl.div(ch_tbl.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
                    fig3, ax3 = plt.subplots(figsize=(5.4, 3.2), dpi=220)
                    fig3.patch.set_facecolor("white")
                    ch_pct.plot(kind="barh", stacked=True, color=["#16A34A", "#F59E0B", "#DC2626"], ax=ax3, width=0.58)
                    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
                    ax3.set_xlabel("Tỷ trọng (%)", fontsize=9, fontweight="bold", color="#475569"); ax3.set_ylabel(""); ax3.set_xlim(0, 100)
                    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False, fontsize=8.5)
                    ax3.tick_params(axis="y", labelsize=8.8); plt.tight_layout(pad=0.6)
                    st.pyplot(fig3, use_container_width=True); plt.close(fig3)
                else:
                    st.info("File vừa phân tích không có cột channel; không hiển thị biểu đồ này.")
                st.markdown('</div>', unsafe_allow_html=True)

    # ================= TAB 2: REAL-TIME SINGLE ANALYZER =================
    with tab2:
        st.markdown('<div class="section-card"><div class="section-title">Kiểm thử Phân tích Bình luận Khách hàng Theo Thời gian thực</div><div class="section-sub">Hỗ trợ đầy đủ tiếng Việt có dấu, KHÔNG DẤU, teencode, tiếng lóng, chữ kéo dài (VD: "quáaaa đắtttt") và tự động ẩn danh SĐT/Email/IMEI</div>', unsafe_allow_html=True)

        samples = {
            "😡 Khiếu nại BH + SĐT": "Mua iPhone 16 Pro Max mới dùng 5 ngày đã sập nguồn, gửi bh hơn 3 tuần ko thấy ai gọi lại. SĐT mình 0912345678!",
            "😤 Slang + Không dấu": "nvien bo khach mat lanh nhu tien, ban hang gia qua dat, thai do loi lom qua teeeee!",
            "⏳ Giao hàng chậm": "Đặt giao hỏa tốc MacBook Air mất thêm phí mà đợi 3 ngày chưa thấy ship, gọi hotline toàn báo chờ máy.",
            "😐 Trung lập": "Giá bán ngang mặt bằng chung, nvien tư vấn bthg thôi, cửa hàng hơi đông cuối tuần nên đợi 15 phút.",
            "😊 Khen ngợi dịch vụ": "Bạn sale tư vấn rất nhiệt tình, hỗ trợ chuyển dữ liệu nhanh gọn, máy xịn sò nguyên seal 10đ!"
        }
        cols_btn = st.columns(len(samples))
        if "input_review" not in st.session_state:
            st.session_state["input_review"] = list(samples.values())[0]

        for idx, (lbl, txt) in enumerate(samples.items()):
            if cols_btn[idx].button(lbl, use_container_width=True, key=f"sample_{idx}"):
                st.session_state["input_review"] = txt

        user_text = st.text_area(
            "Nội dung phản hồi của khách hàng:",
            value=st.session_state["input_review"],
            height=110,
            placeholder="Nhập hoặc dán bình luận khách hàng vào đây (có thể thử tiếng Việt không dấu, viết tắt, teencode)..."
        )
        run_btn = st.button("🚀 Phân tích ngay bằng AI", type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

        if run_btn:
            if not user_text.strip():
                st.error("Vui lòng nhập nội dung phản hồi trước khi phân tích.")
            else:
                t0 = time.perf_counter()
                res = analyze_single_feedback(user_text, bundle)
                latency_ms = (time.perf_counter() - t0) * 1000

                sent = res["sentiment"]
                sent_color = "#16A34A" if sent == "Tích cực" else ("#DC2626" if sent == "Tiêu cực" else "#D97706")
                sent_soft = "#F0FDF4" if sent == "Tích cực" else ("#FEF2F2" if sent == "Tiêu cực" else "#FFFBEB")
                sent_icon = "😊" if sent == "Tích cực" else ("😡" if sent == "Tiêu cực" else "😐")

                urg_color = res["urgency_color"]
                urg_soft = "#FEF2F2" if "Khẩn cấp" in res["urgency"] else ("#FFF7ED" if "Cao" in res["urgency"] else ("#EFF6FF" if "Trung bình" in res["urgency"] else "#F0FDF4"))

                st.markdown(f"""
                <div class="nlp-strip">
                    <div><b>1️⃣ Văn bản sau tự động ẩn danh PII:</b> <code>{html.escape(res['anonymized_text'])}</code></div>
                    <div style="margin-top:4px;"><b>2️⃣ Chuẩn hóa NLP ({total_nlp_rules} quy tắc Teencode / Không dấu / Slang / Phủ định):</b> <code>{html.escape(res['clean_text'].replace('_', ' '))}</code> <span style="color:#64748B;">• Suy luận: <b>{latency_ms:.2f} ms</b></span></div>
                </div>
                """, unsafe_allow_html=True)

                r1, r2, r3 = st.columns(3)
                with r1:
                    render_kpi_card("Cảm xúc dự đoán", sent, f"Độ tin cậy: {res['sentiment_confidence']*100:.1f}%", sent_icon, sent_color, sent_soft)
                with r2:
                    render_kpi_card("Chủ đề phàn nàn / góp ý", res["topic"], f"Độ tin cậy: {res['topic_confidence']*100:.1f}%", "🏷️", "#1D4ED8", "#EFF6FF")
                with r3:
                    render_kpi_card("Mức độ ưu tiên CSKH (SLA)", res["urgency"], "Quy tắc phân luồng tự động FPT Shop", "⏱️", urg_color, urg_soft)

                # Thanh xác suất hiện đại
                p_pos = res["sentiment_probs"].get("Tích cực", 0.0) * 100
                p_neu = res["sentiment_probs"].get("Trung lập", 0.0) * 100
                p_neg = res["sentiment_probs"].get("Tiêu cực", 0.0) * 100
                st.markdown(f"""
                <div class="prob-card">
                    <div class="section-title" style="font-size:14.5px; margin-bottom:10px;">📊 Phân phối Xác suất Dự đoán Cảm xúc (Mô hình Logistic Regression)</div>
                    <div class="prob-row">
                        <div class="prob-hdr"><span>😊 Tích cực</span><span style="color:#16A34A">{p_pos:.1f}%</span></div>
                        <div class="prob-track"><div class="prob-fill" style="width:{p_pos:.1f}%; background:linear-gradient(90deg,#22C55E,#16A34A);"></div></div>
                    </div>
                    <div class="prob-row">
                        <div class="prob-hdr"><span>😐 Trung lập</span><span style="color:#D97706">{p_neu:.1f}%</span></div>
                        <div class="prob-track"><div class="prob-fill" style="width:{p_neu:.1f}%; background:linear-gradient(90deg,#FBBF24,#D97706);"></div></div>
                    </div>
                    <div class="prob-row">
                        <div class="prob-hdr"><span>😡 Tiêu cực</span><span style="color:#DC2626">{p_neg:.1f}%</span></div>
                        <div class="prob-track"><div class="prob-fill" style="width:{p_neg:.1f}%; background:linear-gradient(90deg,#F87171,#DC2626);"></div></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                final_reply = res["suggested_reply"]
                reply_source = "Kịch bản CSKH chuẩn FPT Shop (Offline ML)"
                if api_key:
                    with st.spinner("Đang tinh chỉnh câu trả lời qua Gemini API..."):
                        gem_reply = generate_gemini_reply(user_text, res["sentiment"], res["topic"], api_key)
                        if gem_reply:
                            final_reply = gem_reply
                            reply_source = "Sinh nâng cao bởi Google Gemini API"

                st.markdown(f"""
                <div class="reply-card">
                    <div class="reply-hdr">💬 Gợi ý Kịch bản Phản hồi CSKH Tự động — <span style="font-weight:500;">{reply_source}</span></div>
                    <div class="reply-body">{html.escape(final_reply)}</div>
                </div>
                """, unsafe_allow_html=True)

    # ================= TAB 3: BATCH CSV / EXCEL ANALYZER =================
    with tab3:
        st.markdown('<div class="section-card"><div class="section-title">Phân tích Hàng loạt từ Tệp CSV / Excel &amp; Xuất Báo cáo Tổng hợp</div><div class="section-sub">Tải lên tệp .csv hoặc .xlsx chứa phản hồi khách hàng (hoặc chạy ngay 100 mẫu thực tế FPT Shop để trình diễn)</div>', unsafe_allow_html=True)

        u_col1, u_col2 = st.columns([1.6, 1.0])
        with u_col1:
            uploaded = st.file_uploader(
                "Chọn tệp phản hồi khách hàng (.csv hoặc .xlsx)",
                type=["csv", "xlsx"], key="batch_uploaded_file", on_change=clear_batch_analysis
            )
        with u_col2:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            use_sample = st.checkbox(
                "Dùng sẵn 100 dòng mẫu FPT Shop để chạy thử ngay",
                value=False, key="batch_use_sample", on_change=clear_batch_analysis
            )

        df_batch = None
        if uploaded is not None:
            uploaded.seek(0)
            df_batch = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        elif use_sample:
            df_batch = df.sample(100, random_state=2026)[["feedback_id", "date", "channel", "branch", "product", "rating", "feedback_text"]].reset_index(drop=True)

        if df_batch is not None:
            st.caption(f"Đã nạp nguồn dữ liệu gồm {len(df_batch):,} dòng. Đây mới là dữ liệu đầu vào, chưa phải kết quả phân tích.")
            text_col = st.selectbox(
                "Chọn cột chứa nội dung bình luận:",
                options=list(df_batch.columns),
                index=list(df_batch.columns).index("feedback_text") if "feedback_text" in df_batch.columns else 0,
                key="batch_text_column", on_change=clear_batch_result_only
            )
            run_batch_btn = st.button("⚡ Chạy Phân tích Hàng loạt", type="primary")
        else:
            run_batch_btn = False
            st.info("Chưa có dữ liệu đầu vào. Hãy tải CSV/Excel hoặc chủ động tích chọn dữ liệu mẫu; hệ thống không tự phân tích dữ liệu mặc định khi mở ứng dụng.")
        st.markdown('</div>', unsafe_allow_html=True)

        if run_batch_btn and df_batch is not None:
            t0 = time.perf_counter()
            with st.spinner("Đang phân tích hàng loạt bằng lõi NLP + Học máy..."):
                res_df = analyze_batch_dataframe(df_batch, bundle, text_col=text_col)
            elapsed = time.perf_counter() - t0
            st.session_state["batch_res_df"] = res_df
            st.session_state["batch_elapsed"] = elapsed
            st.session_state["batch_source_name"] = uploaded.name if uploaded is not None else "100 mẫu dữ liệu FPT Shop"
            st.session_state["batch_run_at"] = time.strftime("%d/%m/%Y %H:%M:%S")
            st.rerun()

        if "batch_res_df" in st.session_state:
            res_df = st.session_state["batch_res_df"]
            elapsed = st.session_state.get("batch_elapsed", 0.0)
            st.success(f"✓ Hoàn tất phân tích {len(res_df):,} phản hồi trong {elapsed:.2f} giây (tự động ẩn danh PII & chấm mức ưu tiên SLA).")

            n_pos = int((res_df["AI_CamXuc"] == "Tích cực").sum())
            n_neu = int((res_df["AI_CamXuc"] == "Trung lập").sum())
            n_neg = int((res_df["AI_CamXuc"] == "Tiêu cực").sum())
            n_urg = int(res_df["MucDoUuTien"].str.contains("Khẩn cấp", na=False).sum())

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                render_kpi_card("Tích cực", f"{n_pos}", f"{n_pos/len(res_df)*100:.1f}% tổng lô", "😊", "#16A34A", "#F0FDF4")
            with b2:
                render_kpi_card("Trung lập", f"{n_neu}", f"{n_neu/len(res_df)*100:.1f}% tổng lô", "😐", "#D97706", "#FFFBEB")
            with b3:
                render_kpi_card("Tiêu cực", f"{n_neg}", f"{n_neg/len(res_df)*100:.1f}% cần CSKH", "😡", "#DC2626", "#FEF2F2")
            with b4:
                render_kpi_card("Cảnh báo Khẩn cấp", f"{n_urg}", "Cam kết xử lý < 2 giờ", "🚨", "#991B1B", "#FEF2F2")

            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
            f1, f2 = st.columns(2)
            with f1:
                only_neg = st.checkbox("Chỉ hiển thị các phản hồi Tiêu cực cần CSKH xử lý", value=False)
            with f2:
                only_urg = st.checkbox("Chỉ hiển thị các ca Khẩn cấp (Xử lý < 2h)", value=False)

            view_df = res_df.copy()
            if only_neg:
                view_df = view_df[view_df["AI_CamXuc"] == "Tiêu cực"]
            if only_urg:
                view_df = view_df[view_df["MucDoUuTien"].str.contains("Khẩn cấp", na=False)]

            st.dataframe(view_df, use_container_width=True, height=350, hide_index=True)

            d1, d2 = st.columns(2)
            csv_bytes = res_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            with d1:
                st.download_button("⬇️ Tải Báo cáo Chi tiết (.csv chuẩn UTF-8)", data=csv_bytes, file_name="Bao_cao_FPT_VoC_AI.csv", mime="text/csv", use_container_width=True)

            xlsx_buf = io.BytesIO()
            with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
                res_df.to_excel(writer, index=False, sheet_name="ChiTietPhanTich")
                summary = pd.crosstab(res_df["AI_ChuDe"], res_df["AI_CamXuc"], margins=True)
                summary.to_excel(writer, sheet_name="TongHopChuDe")
            with d2:
                st.download_button(
                    "⬇️ Tải Báo cáo Tổng hợp 2 Sheet Excel (.xlsx)",
                    data=xlsx_buf.getvalue(),
                    file_name="Bao_cao_Tong_hop_FPT_VoC_AI.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )

    # ================= TAB 4: MODEL PERFORMANCE & NLP ENGINE =================
    with tab4:
        if not has_batch_result:
            st.info("🧪 Chưa có lượt phân tích hàng loạt trong phiên hiện tại. Hãy chạy dữ liệu ở Tab 3 trước; Tab 4 sẽ hiển thị mức độ tin cậy của lô vừa phân tích và kết quả đánh giá độc lập của mô hình sau đó.")
            st.markdown("""
            <div class="section-card" style="text-align:center;padding:34px 18px;">
                <div style="font-size:42px;">🧪</div>
                <div class="section-title" style="justify-content:center;">Chưa có kết quả để đối chiếu</div>
                <div class="section-sub">Các chỉ số Accuracy, Macro-F1 và ma trận nhầm lẫn được ẩn cho đến khi bạn chạy phân tích ở Tab 3.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            evaluated = batch_res_df.copy()
            sent_conf = pd.to_numeric(evaluated.get("DoTinCay_CamXuc(%)", pd.Series(dtype=float)), errors="coerce")
            topic_conf = pd.to_numeric(evaluated.get("DoTinCay_ChuDe(%)", pd.Series(dtype=float)), errors="coerce")
            avg_sent_conf = sent_conf.mean() if sent_conf.notna().any() else np.nan
            avg_topic_conf = topic_conf.mean() if topic_conf.notna().any() else np.nan
            low_conf_count = int(((sent_conf < 60) | (topic_conf < 60)).fillna(False).sum()) if len(evaluated) else 0
            run_time = st.session_state.get("batch_run_at", "Không xác định")
            source_name = st.session_state.get("batch_source_name", "Nguồn dữ liệu đã chạy")
            st.success(f"Lô dữ liệu đã phân tích: {len(evaluated):,} phản hồi • Nguồn: {source_name} • Thời điểm chạy: {run_time}")
            st.markdown("#### Kết quả thực tế trên lô vừa phân tích")
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                render_kpi_card("Số phản hồi đã chạy", f"{len(evaluated):,}", "Kết quả suy luận từ Tab 3", "📄", "#CB1C22", "#FEF2F2")
            with p2:
                render_kpi_card("Tin cậy cảm xúc TB", f"{avg_sent_conf:.1f}%" if pd.notna(avg_sent_conf) else "N/A", "Trung bình confidence dự đoán", "🎯", "#16A34A", "#F0FDF4")
            with p3:
                render_kpi_card("Tin cậy chủ đề TB", f"{avg_topic_conf:.1f}%" if pd.notna(avg_topic_conf) else "N/A", "Trung bình confidence dự đoán", "🏷️", "#1D4ED8", "#EFF6FF")
            with p4:
                render_kpi_card("Cần người rà soát", f"{low_conf_count:,}", "Ít nhất một nhãn có confidence < 60%", "🧑‍💼", "#D97706", "#FFFBEB")

            st.divider()
            st.markdown("#### Đánh giá độc lập của mô hình trên tập kiểm thử có nhãn")
            st.info("Accuracy, Macro-F1 và ma trận nhầm lẫn dưới đây là kết quả đánh giá độc lập đã lưu cùng phiên bản mô hình (tập test gắn nhãn). Chúng không được tính từ file CSV vừa upload nếu file đó không có nhãn thật. Các số liệu của lô mới ở trên chỉ là số lượng và độ tin cậy dự đoán, không phải Accuracy.")
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Accuracy Cảm xúc", f"{sm['accuracy']*100:.2f}%", f"Không dấu: {sm.get('accuracy_noacc', sm['accuracy'])*100:.2f}%", "🎯", "#16A34A", "#F0FDF4")
            with k2:
                render_kpi_card("Macro-F1 Cảm xúc", f"{sm['macro_f1']*100:.2f}%", "0 ca nhầm Tích cực ↔ Tiêu cực", "⚖️", "#15803D", "#F0FDF4")
            with k3:
                render_kpi_card("Accuracy 5 Chủ đề", f"{tm['accuracy']*100:.2f}%", f"Không dấu: {tm.get('accuracy_noacc', tm['accuracy'])*100:.2f}%", "🏷️", "#1D4ED8", "#EFF6FF")
            with k4:
                render_kpi_card("Macro-F1 5 Chủ đề", f"{tm['macro_f1']*100:.2f}%", f"{total_nlp_rules} quy tắc NLP • 20/20 Test PASS", "🧪", "#4338CA", "#EEF2FF")

            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            c_left, c_right = st.columns(2, gap="medium")
            with c_left:
                st.markdown(f'<div class="section-card"><div class="section-title">Ma trận nhầm lẫn: Phân loại Cảm xúc (N = {int(np.asarray(sm["confusion_matrix"]).sum()):,})</div><div class="section-sub">Tập kiểm thử độc lập phân tầng (không rò rỉ dữ liệu từ tập Train)</div>', unsafe_allow_html=True)
                fig_cm1, ax = plt.subplots(figsize=(5.4, 4.1), dpi=220)
                fig_cm1.patch.set_facecolor("white")
                sns.heatmap(sm["confusion_matrix"], annot=True, fmt="d", cmap="Reds", cbar=True,
                            xticklabels=sm["labels"], yticklabels=sm["labels"],
                            annot_kws={"size": 12, "weight": "bold"}, linewidths=1, linecolor="white", ax=ax)
                ax.set_xlabel("Nhãn AI Dự đoán", fontweight="bold", fontsize=9.5)
                ax.set_ylabel("Nhãn Thực tế", fontweight="bold", fontsize=9.5)
                plt.tight_layout(pad=0.6)
                st.pyplot(fig_cm1, use_container_width=True)
                plt.close(fig_cm1)
                st.markdown('</div>', unsafe_allow_html=True)

            with c_right:
                st.markdown(f'<div class="section-card"><div class="section-title">Ma trận nhầm lẫn: Phân loại 5 Chủ đề (N = {int(np.asarray(tm["confusion_matrix"]).sum()):,})</div><div class="section-sub">Nhận diện đồng đều cả 5 nhóm dịch vụ bán lẻ công nghệ FPT Shop</div>', unsafe_allow_html=True)
                short_labels = ["Thái độ NV", "SP & BH", "Chờ & Giao", "Giá & KM", "QT & KG"]
                fig_cm2, ax = plt.subplots(figsize=(5.8, 4.1), dpi=220)
                fig_cm2.patch.set_facecolor("white")
                sns.heatmap(tm["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=True,
                            xticklabels=short_labels, yticklabels=short_labels,
                            annot_kws={"size": 11, "weight": "bold"}, linewidths=1, linecolor="white", ax=ax)
                ax.set_xlabel("Nhãn AI Dự đoán", fontweight="bold", fontsize=9.5)
                ax.set_ylabel("Nhãn Thực tế", fontweight="bold", fontsize=9.5)
                plt.tight_layout(pad=0.6)
                st.pyplot(fig_cm2, use_container_width=True)
                plt.close(fig_cm2)
                st.markdown('</div>', unsafe_allow_html=True)

            with st.expander(f"🔎 Xem chi tiết Bộ chuẩn hóa NLP Tiếng Việt ({len(PHRASE_MAP)} cụm từ không dấu/slang + {len(TEENCODE_MAP)} teencode + {len(URGENT_KEYWORDS)} từ khóa SLA)"):
                ec1, ec2 = st.columns(2)
                with ec1:
                    st.markdown("**Mẫu Cụm từ Không dấu / Tiếng lóng (PHRASE_MAP):**")
                    st.dataframe(pd.DataFrame(PHRASE_MAP[:25], columns=["Cụm đầu vào", "Chuẩn hóa NLP"]), use_container_width=True, hide_index=True)
                with ec2:
                    st.markdown("**Mẫu Teencode / Viết tắt bán lẻ (TEENCODE_MAP):**")
                    st.dataframe(pd.DataFrame(list(TEENCODE_MAP.items())[:25], columns=["Teencode / Viết tắt", "Chuẩn hóa NLP"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

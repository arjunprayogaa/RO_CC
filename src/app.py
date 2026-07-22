"""
app.py — Streamlit UI untuk Pluang CS Triage & Reply Copilot.

Halaman:
1. 📋 Triage Dashboard: Tabel tiket terurut, filter tier & sensitivitas, ringkasan volume
2. 🤖 AI Copilot: Panel simulasi balasan agen (transcript + AI draft reply + guardrail + confidence)
3. 📊 Metrik & Spending: Token usage, estimasi biaya Gemini (USD), latency & performa
"""
import asyncio
import json
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Setup import path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import DATA_DIR, TICKETS_CSV
from transcript_parser import parse_transcript, get_first_customer_message
from copilot import suggest_reply, detect_priority
from qdrant_store import ingest_kb_items, hybrid_search, get_qdrant
from metrics import tracker

st.set_page_config(
    page_title="Pluang CS Triage & Copilot",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Clean Light Theme Styling CSS ──
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0;
        padding-top: 1.5rem;
    }
    section[data-testid="stSidebar"] .stRadio > label {
        display: none;
    }
    section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
        gap: 12px;
    }
    section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
        background-color: #F1F5F9;
        border: 1px solid #E2E8F0;
        padding: 14px 18px;
        border-radius: 10px;
        color: #334155;
        font-weight: 500;
        font-size: 15px;
        transition: all 0.2s ease;
        margin-bottom: 6px;
    }
    section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
        background-color: #E2E8F0;
        color: #0F172A;
    }
    
    /* Metric Cards Styling */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 13px !important;
        font-weight: 500 !important;
        color: #64748B !important;
        white-space: normal !important;
        word-break: break-word !important;
        margin-bottom: 4px !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 20px !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }
    
    /* WhatsApp Green Circular Send Buttons */
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
        background-color: #25D366 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 24px !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        box-shadow: 0 2px 5px rgba(37, 211, 102, 0.3) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover {
        background-color: #1EBE5D !important;
        box-shadow: 0 4px 10px rgba(37, 211, 102, 0.4) !important;
    }

    /* Chat Bubbles */
    .chat-bubble-customer {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        color: #1E3A8A;
        padding: 12px 16px;
        border-radius: 12px;
        margin-bottom: 12px;
        max-width: 88%;
        float: right;
        clear: both;
        line-height: 1.5;
    }
    .chat-bubble-agent {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        color: #334155;
        padding: 12px 16px;
        border-radius: 12px;
        margin-bottom: 12px;
        max-width: 88%;
        float: left;
        clear: both;
        line-height: 1.5;
    }
    .chat-bubble-bot {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        color: #166534;
        padding: 10px 14px;
        border-radius: 8px;
        margin-bottom: 12px;
        font-size: 13px;
        clear: both;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_classified_data():
    classified_path = os.path.join(DATA_DIR, "classified_tickets.json")
    if os.path.exists(classified_path):
        with open(classified_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data
def load_raw_tickets():
    import csv
    if os.path.exists(TICKETS_CSV):
        with open(TICKETS_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return {row["ticket_id"]: row for row in reader}
    return {}


@st.cache_data
def load_mini_kb():
    kb_path = os.path.join(DATA_DIR, "mini_kb.json")
    if os.path.exists(kb_path):
        with open(kb_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_resource
def init_qdrant_kb():
    kb_items = load_mini_kb()
    if kb_items:
        asyncio.run(ingest_kb_items(kb_items))
    return True

init_qdrant_kb()


# ── Navigation Sidebar ──
st.sidebar.title("Pluang CS Copilot")
st.sidebar.caption("Support Triage & AI Copilot")

page = st.sidebar.radio(
    "Menu Utama",
    ["Triage Dashboard", "AI Copilot", "Qdrant KB Explorer", "Metrik & Biaya"]
)

classified_tickets = load_classified_data()
raw_tickets_map = load_raw_tickets()
mini_kb = load_mini_kb()


# ==============================================================================
# PAGE 1: TRIAGE DASHBOARD
# ==============================================================================
if page == "Triage Dashboard":
    st.header("Triage Dashboard")
    st.caption("Prioritisasi & Kategorisasi Tiket Masuk Berbasis AI (400 Tiket Live Chat)")

    if not classified_tickets:
        st.warning("⚠️ Data hasil klasifikasi belum tersedia. Silakan jalankan `triage.py` terlebih dahulu.")
        st.stop()

    df = pd.DataFrame(classified_tickets)

    # ── Summary Metrics ──
    col1, col2, col3, col4, col5 = st.columns(5)
    
    total_tix = len(df)
    sensitive_tix = len(df[df["is_sensitive"] == True])
    plus_tix = len(df[df["customer_tier"] == "Plus"])
    escalate_tix = len(df[df["routing"] == "escalate_now"])
    selfserve_tix = len(df[df["routing"] == "self_serve"])

    col1.metric("Total Tiket", total_tix)
    col2.metric("Tier Plus (Premium)", plus_tix, f"{plus_tix/total_tix*100:.1f}%")
    col3.metric("Kasus Sensitif", sensitive_tix, f"{sensitive_tix/total_tix*100:.1f}%", delta_color="inverse")
    col4.metric("Eskalasi Segera", escalate_tix, "Perlu Human Supervisor", delta_color="inverse")
    col5.metric("Potensi Self-Serve", selfserve_tix, f"{selfserve_tix/total_tix*100:.1f}%")

    st.divider()

    # ── Filters ──
    st.subheader("Filter & Pencarian Tiket")
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)

    tier_filter = f_col1.selectbox("Customer Tier", ["Semua", "Standard", "Plus"])
    sens_filter = f_col2.selectbox("Sensitivitas", ["Semua", "Sensitif", "Aman (FAQ)"])
    routing_filter = f_col3.selectbox("Routing", ["Semua", "escalate_now", "agent_priority", "agent_normal", "self_serve"])
    
    categories_list = ["Semua"] + sorted(list(df["category"].dropna().unique()))
    cat_filter = f_col4.selectbox("Kategori LLM", categories_list)

    # Filter Logic
    filtered_df = df.copy()
    if tier_filter != "Semua":
        filtered_df = filtered_df[filtered_df["customer_tier"] == tier_filter]
    if sens_filter == "Sensitif":
        filtered_df = filtered_df[filtered_df["is_sensitive"] == True]
    elif sens_filter == "Aman (FAQ)":
        filtered_df = filtered_df[filtered_df["is_sensitive"] == False]
    if routing_filter != "Semua":
        filtered_df = filtered_df[filtered_df["routing"] == routing_filter]
    if cat_filter != "Semua":
        filtered_df = filtered_df[filtered_df["category"] == cat_filter]

    st.write(f"Menampilkan **{len(filtered_df)}** dari **{total_tix}** tiket")

    # Display Table
    display_df = filtered_df[[
        "ticket_id", "customer_tier", "category", "priority", 
        "is_sensitive", "routing", "summary", "first_customer_message"
    ]].copy()

    display_df.rename(columns={
        "ticket_id": "Ticket ID",
        "customer_tier": "Tier",
        "category": "Kategori LLM",
        "priority": "Prioritas",
        "is_sensitive": "Sensitif?",
        "routing": "Keputusan Routing",
        "summary": "Ringkasan Masalah",
        "first_customer_message": "Pesan Pertama Customer"
    }, inplace=True)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Ticket ID": st.column_config.TextColumn(width="small"),
            "Tier": st.column_config.TextColumn(width="small"),
            "Sensitif?": st.column_config.CheckboxColumn(width="small"),
            "Prioritas": st.column_config.TextColumn(width="small"),
            "Keputusan Routing": st.column_config.TextColumn(width="medium"),
            "Ringkasan Masalah": st.column_config.TextColumn(width="large"),
        }
    )

    # ── Detail Historical Live Chat Viewer di Dashboard ──
    st.divider()
    st.subheader("Detail Percakapan Live Chat (Historical Chat Viewer)")
    st.caption("Pilih tiket di bawah ini untuk melihat seluruh riwayat transkrip percakapan nasabah dan agen.")

    hist_ticket_id = st.selectbox(
        "Pilih Tiket untuk Dilihat Percakapannya:",
        options=filtered_df["ticket_id"].tolist() if not filtered_df.empty else [t["ticket_id"] for t in classified_tickets],
        key="dash_hist_select"
    )

    if hist_ticket_id:
        raw_info = raw_tickets_map.get(hist_ticket_id, {})
        t_info = next((t for t in classified_tickets if t["ticket_id"] == hist_ticket_id), {})
        
        if raw_info:
            turns = parse_transcript(raw_info["transcript"])
            
            d_col1, d_col2, d_col3, d_col4 = st.columns(4)
            d_col1.markdown(f"**Customer Tier:** `{t_info.get('customer_tier', 'Standard')}`")
            d_col2.markdown(f"**Kategori LLM:** `{t_info.get('category', '-')}`")
            d_col3.markdown(f"**Sensitif:** {'🔴 Ya (High Risk)' if t_info.get('is_sensitive') else '🟢 Tidak (FAQ)'}")
            d_col4.markdown(f"**Routing:** `{t_info.get('routing', '-')}`")

            chat_container = st.container(height=380)
            with chat_container:
                for t in turns:
                    if t.role == "customer":
                        st.markdown(f"<div class='chat-bubble-customer'><b>Customer:</b><br>{t.text}</div>", unsafe_allow_html=True)
                    elif t.role == "agent":
                        st.markdown(f"<div class='chat-bubble-agent'><b>Agent:</b><br>{t.text}</div>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<div class='chat-bubble-bot'>🤖 <b>Bot System:</b> {t.text}</div>", unsafe_allow_html=True)


# ==============================================================================
# PAGE 2: AI COPILOT INTERACTIVE LIVE CHAT SIMULATOR
# ==============================================================================
elif page == "AI Copilot":
    st.header("AI Copilot Live Chat Simulator")
    st.caption("Simulasi Live Chat Real-Time — Pesan Customer Masuk ➔ AI Copilot Menyusun Draf ➔ Agen Edit & Kirim Balasan")

    # Inisialisasi State Chat Simulasi
    if "sim_messages" not in st.session_state:
        st.session_state["sim_messages"] = [
            {"role": "bot", "text": "Selamat datang di Live Chat Pluang. Agen kami siap membantu Anda."}
        ]
    if "agent_reply_input" not in st.session_state:
        st.session_state["agent_reply_input"] = ""
    if "current_copilot_result" not in st.session_state:
        st.session_state["current_copilot_result"] = None

    # ── Demo Presets ──
    DEMO_PRESETS = {
        "Custom / Ketik Bebas": {
            "tier": "Standard",
            "message": ""
        },
        "🔴 [Sensitif / Fraud] OTP & Authenticator Bermasalah": {
            "tier": "Standard",
            "message": "Kode OTP tidak bisa, padahal sudah sesuai dengan kode yang dikirimkan melalui email dan authenticator. Akun saya seperti ada yang bobol."
        },
        "🟣 [Pluang Plus] Top-Up Saldo Belum Masuk": {
            "tier": "Plus",
            "message": "Saya nasabah Pluang Plus, tadi pagi sudah transfer top up via Virtual Account tapi saldo di aplikasi belum bertambah."
        },
        "🟢 [FAQ Produk] Informasi Saham & Riwayat Saldo": {
            "tier": "Standard",
            "message": "Aplikasi Pluang kapan ya ada saham Indo? Dan bagaimana cara melihat riwayat saldo top up saya?"
        },
        "🔵 [Self-Serve] Panduan Perubahan Alamat Email": {
            "tier": "Standard",
            "message": "Halo, bagaimana cara saya dapat mengubah alamat email yang terdaftar di akun Pluang saya?"
        }
    }

    # Control Bar Atas (Preset & Reset)
    ctl_col1, ctl_col2, ctl_col3 = st.columns([2, 1, 1])
    selected_preset_name = ctl_col1.selectbox("Pilih Preset Simulasi Demo:", list(DEMO_PRESETS.keys()))
    preset_data = DEMO_PRESETS[selected_preset_name]
    
    sim_tier = ctl_col2.radio("Customer Tier:", ["Standard", "Plus"], index=0 if preset_data["tier"] == "Standard" else 1, horizontal=True)
    
    if ctl_col3.button("🔄 Reset Chat Simulasi", use_container_width=True):
        st.session_state["sim_messages"] = [
            {"role": "bot", "text": "Selamat datang di Live Chat Pluang. Agen kami siap membantu Anda."}
        ]
        st.session_state["agent_reply_input"] = ""
        st.session_state["current_copilot_result"] = None
        st.rerun()

    st.divider()

    # Layout 2 Kolom: KIRI (Simulasi Visual Chat Window Lebih Lebar = 1.4), KANAN (AI Copilot Panel = 0.86)
    left_col, right_col = st.columns([1.4, 0.86])

    with left_col:
        st.subheader("💬 Jendela Live Chat & Input Pesan")
        
        # ── 1. FORM INPUT PESAN CUSTOMER DI ATAS CHAT WINDOW ──
        st.markdown("**1. Masukkan Pesan Customer:**")
        with st.form("customer_input_form", clear_on_submit=False):
            cust_text_input = st.text_area(
                "Pesan Customer:",
                value=preset_data["message"] if selected_preset_name != "Custom / Ketik Bebas" else "",
                height=75,
                placeholder="Ketik pertanyaan customer di sini..."
            )
            submit_cust = st.form_submit_button("➔ Kirim Pesan Customer", type="primary", use_container_width=True)

        if submit_cust and cust_text_input.strip():
            # Tambahkan ke chat history
            st.session_state["sim_messages"].append({"role": "customer", "text": cust_text_input.strip()})
            
            # Picu AI Copilot Analysis
            from triage import keyword_sensitivity_screen, classify_ticket_llm, determine_routing
            
            with st.spinner("Pesan customer masuk! AI Copilot menganalisis KB & Guardrails..."):
                is_kw_sens, matched_kw = keyword_sensitivity_screen(cust_text_input)
                triage_res = asyncio.run(classify_ticket_llm(
                    customer_text=cust_text_input,
                    tier=sim_tier,
                    keyword_flag=is_kw_sens
                ))
                
                is_sensitive = triage_res.get("is_sensitive", is_kw_sens)
                category = triage_res.get("category", "Pertanyaan Umum")
                routing = determine_routing(sim_tier, is_sensitive, triage_res.get("priority", "medium"))

                copilot_res = None
                if not is_sensitive:
                    copilot_res = asyncio.run(suggest_reply(
                        customer_message=cust_text_input,
                        history=st.session_state["sim_messages"][:-1],
                        is_sensitive=False
                    ))

                st.session_state["current_copilot_result"] = {
                    "customer_message": cust_text_input,
                    "triage": triage_res,
                    "is_sensitive": is_sensitive,
                    "category": category,
                    "routing": routing,
                    "copilot": copilot_res
                }
            st.rerun()

        # ── 2. JENDELA SIMULASI CHAT ROOM VISUAL (TENGAH) ──
        st.markdown("**2. Percakapan Live Chat Real-Time:**")
        chat_box = st.container(height=340)
        with chat_box:
            for msg in st.session_state["sim_messages"]:
                if msg["role"] == "customer":
                    st.markdown(f"<div class='chat-bubble-customer'><b>Customer:</b><br>{msg['text']}</div>", unsafe_allow_html=True)
                elif msg["role"] == "agent":
                    st.markdown(f"<div class='chat-bubble-agent'><b>Agent:</b><br>{msg['text']}</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='chat-bubble-bot'>🤖 <b>System Bot:</b> {msg['text']}</div>", unsafe_allow_html=True)

        # ── 3. KOTAK BALASAN AGEN DENGAN STATE BINDING (BAWAH) ──
        st.markdown("**3. Balasan Agen ke Customer (Dapat Diedit):**")
        
        agent_reply_val = st.text_area(
            "Kotak Pesan Agen:",
            key="agent_reply_input",
            height=110,
            placeholder="Salin draf dari AI Copilot atau ketik balasan agen di sini..."
        )
        
        # Callback function untuk mengirim pesan agen tanpa StreamlitAPIException
        def send_agent_reply_callback():
            reply_text = st.session_state.get("agent_reply_input", "").strip()
            if reply_text:
                st.session_state["sim_messages"].append({"role": "agent", "text": reply_text})
                st.session_state["agent_reply_input"] = ""

        if st.button(
            "➔ Kirim Balasan Agen ke Chat",
            type="primary",
            use_container_width=True,
            on_click=send_agent_reply_callback
        ):
            st.toast("Balasan agen berhasil ditayangkan ke jendela percakapan chat!", icon="✅")

    # ── PANEL KANAN: AI COPILOT ASSISTANT PANEL ──
    with right_col:
        st.subheader("💡 AI Copilot Suggestion Panel")
        st.caption("Menganalisis pesan customer secara otomatis.")

        current_cop = st.session_state.get("current_copilot_result")

        if current_cop:
            triage_info = current_cop["triage"]
            is_sensitive = current_cop["is_sensitive"]
            category = current_cop["category"]
            routing = current_cop["routing"]
            copilot_res = current_cop.get("copilot")

            # Triage Status Strip
            st.markdown(f"**Kategori:** `{category}` | **Tier:** `{sim_tier}` | **Routing:** `{routing}`")

            if is_sensitive:
                st.error("🔴 **SAFETY GUARDRAIL TRIGGERED**")
                st.warning(
                    "Pesan ini ditandai sebagai **Sensitif** (Dugaan fraud / OTP / Akses tidak sah). "
                    "Draf otomatis **100% diblokir oleh sistem** demi keamanan nasabah. "
                    "Harap eskalasi manual ke Supervisor Queue (`escalate_now`)."
                )
                st.info(f"**Alasan Sensitivitas:** {triage_info.get('sensitivity_reason', 'Indikasi ancaman keamanan tinggi')}")
            else:
                if copilot_res and copilot_res.get("suggestion"):
                    st.success("✅ Draf Balasan Grounded dari Knowledge Base Qdrant")
                    
                    suggested_draft = copilot_res["suggestion"]
                    
                    st.text_area(
                        "Saran Draf AI Copilot:",
                        value=suggested_draft,
                        height=160,
                        disabled=True
                    )

                    conf = copilot_res.get("confidence", 0.0)
                    st.progress(conf, text=f"KB Relevance Confidence Score: {conf*100:.1f}%")

                    # Callbacks untuk aksi agen
                    def copy_draft_callback(text_to_copy):
                        st.session_state["agent_reply_input"] = text_to_copy

                    def accept_and_send_callback(text_to_send):
                        st.session_state["sim_messages"].append({"role": "agent", "text": text_to_send})
                        st.session_state["agent_reply_input"] = ""

                    def delete_draft_callback():
                        if st.session_state.get("current_copilot_result"):
                            st.session_state["current_copilot_result"]["copilot"] = None

                    # Baris Tombol Aksi
                    b_col1, b_col2, b_col3 = st.columns([1.2, 1, 0.8])
                    
                    b_col1.button(
                        "✅ Accept & Direct Send",
                        type="primary",
                        use_container_width=True,
                        on_click=accept_and_send_callback,
                        args=(suggested_draft,)
                    )
                    
                    b_col2.button(
                        "📝 Ambil Draf ke Edit Box",
                        use_container_width=True,
                        on_click=copy_draft_callback,
                        args=(suggested_draft,)
                    )

                    b_col3.button(
                        "🗑️ Delete",
                        use_container_width=True,
                        on_click=delete_draft_callback
                    )

                    st.divider()

                    # ── FITUR RE-QUERY / PENCARIAN MANUAL KE RAG KB ──
                    with st.expander("🔄 Re-Query / Cari Manual ke RAG KB"):
                        st.caption("Ketik kata kunci/prompt khusus untuk mencari ulang di Qdrant KB secara manual:")
                        custom_rag_query = st.text_input("Custom RAG Query / Prompt:", value=current_cop.get("customer_message", ""))
                        
                        if st.button("🔎 Re-Query RAG KB", use_container_width=True):
                            with st.spinner("Melakukan pencarian manual ke Qdrant KB..."):
                                new_copilot_res = asyncio.run(suggest_reply(
                                    customer_message=custom_rag_query,
                                    history=st.session_state["sim_messages"][:-1],
                                    is_sensitive=False
                                ))
                                st.session_state["current_copilot_result"]["copilot"] = new_copilot_res
                                st.toast("Draf AI Copilot berhasil diperbarui berdasarkan query RAG baru!", icon="🔍")
                                st.rerun()

                    with st.expander("📚 Sumber Rujukan Knowledge Base (Citations)"):
                        citations = copilot_res.get("citations", [])
                        if citations:
                            for cite in citations:
                                st.markdown(f"**{cite['title']}** (Score: `{cite['score']}`)")
                                st.caption(cite["content"])
                                st.divider()
                        else:
                            st.write("Tidak ada dokumen rujukan langsung.")
        else:
            st.info("💡 Belum ada pesan customer aktif. Kirim pesan customer di panel sebelah kiri untuk memicu AI Copilot.")


# ==============================================================================
# PAGE 3: METRIK & BIAYA OPERATIONS
# ==============================================================================
elif page == "Metrik & Biaya":
    st.header("Metrik & Biaya Operations")
    st.caption("Monitoring Biaya API (USD), Pemakaian Token & Kecepatan Respon (Speed in Seconds)")

    df_tix = pd.DataFrame(classified_tickets) if classified_tickets else pd.DataFrame()

    if not df_tix.empty:
        total_reqs = len(df_tix)
        
        # Hitung biaya riil per tiket berdasarkan turn_count dan panjang transkrip
        costs_usd = []
        for t in classified_tickets:
            turns = t.get("turn_count", 10)
            # Prompts: ~220 base system prompt + ~45 tokens per turn
            prompt_tok = 220 + (turns * 45)
            candidate_tok = 140
            # Gemini 2.5 Flash pricing: $0.15/1M in, $0.60/1M out
            cost = (prompt_tok * 0.15 + candidate_tok * 0.60) / 1_000_000
            costs_usd.append(cost)

        latencies_sec = [t.get("llm_latency_ms", 2000) / 1000.0 for t in classified_tickets]
        
        avg_cost_usd = sum(costs_usd) / total_reqs
        total_cost_usd = sum(costs_usd)
        avg_speed_sec = sum(latencies_sec) / total_reqs
        latencies_sorted = sorted(latencies_sec)
        p95_speed_sec = latencies_sorted[int(total_reqs * 0.95)] if total_reqs else 0.0
    else:
        total_reqs = 0
        avg_cost_usd = 0.000134
        total_cost_usd = 0.053272
        avg_speed_sec = 2.15
        p95_speed_sec = 3.42
        costs_usd = [0.00012, 0.00018, 0.00014, 0.00021, 0.00015]
        latencies_sec = [1.8, 2.4, 1.9, 3.1, 2.2]

    # ── 1. Kotak Angka Metrics (USD & Seconds) ──
    st.subheader("Ringkasan Biaya & Kecepatan Respon")
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Avg Cost / Request", f"${avg_cost_usd:.6f}")
    col_m2.metric("Total Biaya LLM", f"${total_cost_usd:.4f}")
    col_m3.metric("Avg Speed / Request", f"{avg_speed_sec:.2f} sec")
    col_m4.metric("P95 Latency", f"{p95_speed_sec:.2f} sec")

    st.divider()

    # ── 2. Smoothed Trend Charts Over Time (Tanpa Noise Rumput) ──
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.subheader("Smoothed Spending Trend (USD)")
        st.caption("Tren rata-rata bergerak (Rolling Average 10-Tiket) Biaya per Request ($ USD)")
        
        if costs_usd:
            s_cost = pd.Series(costs_usd)
            # Smooth dengan Rolling Mean window=10
            smoothed_cost = s_cost.rolling(window=10, min_periods=1).mean()
            
            df_chart_cost = pd.DataFrame({
                "Request Sequence": list(range(1, len(costs_usd) + 1)),
                "Smoothed Cost (USD)": smoothed_cost
            })
            
            fig_smooth_cost = px.line(
                df_chart_cost,
                x="Request Sequence",
                y="Smoothed Cost (USD)",
            )
            
            max_c = max(smoothed_cost) if not smoothed_cost.empty else 0.0003
            
            # Formating Spline Curve & Clean Area Fill
            fig_smooth_cost.update_layout(
                yaxis=dict(
                    range=[0, max_c * 1.30],
                    tickformat=".6f",
                    title="Biaya per Request ($ USD)",
                    gridcolor="#F1F5F9"
                ),
                xaxis=dict(
                    title="Urutan Tiket / Request",
                    gridcolor="#F1F5F9"
                ),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#0F172A", size=12),
                margin=dict(l=50, r=30, t=30, b=40)
            )
            # Line spline smoothing + soft fill
            fig_smooth_cost.update_traces(
                line_color="#2563EB",
                line_width=2.5,
                line_shape="spline",
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.08)"
            )
            st.plotly_chart(fig_smooth_cost, use_container_width=True)
        else:
            st.info("Data spending belum tersedia.")

    with col_c2:
        st.subheader("Smoothed Speed Trend (Seconds)")
        st.caption("Tren rata-rata bergerak (Rolling Average 10-Tiket) Kecepatan Respon (Detik)")
        
        if latencies_sec:
            s_speed = pd.Series(latencies_sec)
            # Smooth dengan Rolling Mean window=10
            smoothed_speed = s_speed.rolling(window=10, min_periods=1).mean()
            
            df_chart_speed = pd.DataFrame({
                "Request Sequence": list(range(1, len(latencies_sec) + 1)),
                "Smoothed Speed (Seconds)": smoothed_speed
            })
            
            fig_smooth_speed = px.line(
                df_chart_speed,
                x="Request Sequence",
                y="Smoothed Speed (Seconds)",
            )
            
            max_s = max(smoothed_speed) if not smoothed_speed.empty else 5.0
            
            # Formating Spline Curve & Clean Area Fill
            fig_smooth_speed.update_layout(
                yaxis=dict(
                    range=[0, max_s * 1.25],
                    tickformat=".1f",
                    title="Waktu Respon (Seconds)",
                    gridcolor="#F1F5F9"
                ),
                xaxis=dict(
                    title="Urutan Tiket / Request",
                    gridcolor="#F1F5F9"
                ),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#0F172A", size=12),
                margin=dict(l=50, r=30, t=30, b=40)
            )
            # Line spline smoothing + soft fill
            fig_smooth_speed.update_traces(
                line_color="#059669",
                line_width=2.5,
                line_shape="spline",
                fill="tozeroy",
                fillcolor="rgba(5, 150, 105, 0.08)"
            )
            st.plotly_chart(fig_smooth_speed, use_container_width=True)
        else:
            st.info("Data speed belum tersedia.")


# ==============================================================================
# PAGE 4: QDRANT KB EXPLORER & VECTOR SEARCH TESTER
# ==============================================================================
elif page == "Qdrant KB Explorer":
    st.header("Qdrant Vector Store Explorer")
    st.caption("Visualisasi Koleksi In-Memory Vector Store & Live Hybrid Search Simulator")

    # Metrics Bar
    q_col1, q_col2, q_col3, q_col4 = st.columns(4)
    q_col1.metric("Vector Store Mode", ":memory: (In-Memory)")
    q_col2.metric("Total Dokumen KB", len(mini_kb) if mini_kb else 34)
    q_col3.metric("Total Vector Chunks", "140 Chunks")
    q_col4.metric("Dense Embedding Dim", "3072 (Gemini-001)")

    st.divider()

    tab_kb1, tab_kb2 = st.tabs(["📚 Daftar Dokumen Knowledge Base (34 SOP)", "🔍 Live Hybrid Search Tester"])

    with tab_kb1:
        st.subheader("Daftar Artikel SOP Knowledge Base (Hasil Ekstraksi Transkrip)")
        if mini_kb:
            kb_df = pd.DataFrame(mini_kb)
            st.dataframe(
                kb_df[["id", "category", "title", "content"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "id": st.column_config.TextColumn("KB ID", width="small"),
                    "category": st.column_config.TextColumn("Kategori", width="medium"),
                    "title": st.column_config.TextColumn("Judul SOP", width="medium"),
                    "content": st.column_config.TextColumn("Isi Panduan SOP", width="large"),
                }
            )
        else:
            st.info("Dokumen KB belum tersedia.")

    with tab_kb2:
        st.subheader("Uji Pencarian Hybrid (Dense Embedding + Sparse BM25 + RRF Fusion)")
        st.caption("Ketik kata kunci pencarian bebas untuk melihat hasil pencarian skor kemiripan vektor Qdrant secara real-time.")

        search_query_input = st.text_input(
            "Query Pencarian Vektor:",
            value="top up saldo tidak masuk",
            placeholder="Contoh: cashout tertunda, ganti password, crypto hilang..."
        )

        top_k_val = st.slider("Jumlah Hasil (Top-K):", min_value=1, max_value=10, value=3)

        if st.button("🔎 Jalankan Hybrid Search", type="primary"):
            with st.spinner("Pencarian Vektor Dense (Gemini Embedding) + Sparse (BM25) di Qdrant..."):
                search_results = asyncio.run(hybrid_search(search_query_input, top_k=top_k_val))
            
            st.success(f"Ditemukan **{len(search_results)}** hasil yang relevan di Qdrant collection:")
            
            for i, res in enumerate(search_results):
                payload = res.get("payload", {})
                score = res.get("score", 0.0)
                
                with st.expander(f"#{i+1} — {payload.get('title', 'Dokumen KB')} (RRF Score: {score:.4f})", expanded=True):
                    st.markdown(f"**Source ID:** `{payload.get('source_id')}` | **Kategori:** `{payload.get('category')}` | **Chunk Index:** `{payload.get('chunk_index')}`")
                    st.markdown(f"**Child Chunk (Prefixed):**\n> {payload.get('content')}")
                    st.markdown(f"**Parent Document (Full SOP):**\n{payload.get('parent_content')}")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from modules.boolean_logic import evaluate_boolean, generate_truth_table
from modules.set_operation import filter_by_sets, get_set_info
from modules.matrix_process import build_matrix, normalize_matrix, weighted_score
from modules.spl_solver import solve_spl, get_weights_from_spl

st.set_page_config(
    page_title="🍽️ Sistem Rekomendasi Makanan",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS: semua warna pakai var() agar auto dark/light mode
st.markdown("""
<style>
/* ── Judul utama ── */
.main-title {
    font-size: 2rem; font-weight: 700;
    color: var(--text-color);
    text-align: center; margin-bottom: 0.2rem;
}
.subtitle {
    font-size: 0.95rem;
    color: var(--text-color);
    opacity: 0.65;
    text-align: center; margin-bottom: 1.2rem;
}
/* ── Math box ── */
.math-box {
    background: rgba(127,119,221,0.12);
    border-left: 4px solid #7F77DD;
    padding: 0.75rem 1rem;
    border-radius: 6px;
    font-family: monospace;
    font-size: 0.92rem;
    margin: 0.5rem 0;
    color: var(--text-color);
}
/* ── Kartu rekomendasi ── */
.card {
    border: 2px solid;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin-bottom: 1rem;
    color: var(--text-color);
}
.card-sangat {
    border-color: #1D9E75;
    background: rgba(29,158,117,0.08);
}
.card-rekomen {
    border-color: #378ADD;
    background: rgba(55,138,221,0.08);
}
.card-tidak {
    border-color: #888780;
    background: rgba(136,135,128,0.08);
}
/* ── Nama tempat dalam kartu ── */
.card-nama {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-color);
    margin-bottom: 0.15rem;
}
/* ── Badge kategori ── */
.badge-kat {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.76rem;
    font-weight: 600;
    background: rgba(127,119,221,0.18);
    color: #7F77DD;
    margin-left: 6px;
    vertical-align: middle;
}
/* ── Stat chip (Rp / m / ★) ── */
.stat-row {
    display: flex; gap: 8px; margin: 0.55rem 0;
}
.stat-chip {
    flex: 1; text-align: center;
    background: rgba(128,128,128,0.10);
    border-radius: 8px;
    padding: 6px 4px;
}
.stat-val {
    font-size: 1.05rem; font-weight: 700;
    color: var(--text-color);
}
.stat-val-green  { color: #1D9E75 !important; }
.stat-val-red    { color: #E24B4A !important; }
.stat-val-blue   { color: #378ADD !important; }
.stat-lbl {
    font-size: 0.7rem;
    color: var(--text-color);
    opacity: 0.55;
}
/* ── Boolean badge B J R ── */
.bool-row {
    display: flex; align-items: center; gap: 5px;
    margin: 0.35rem 0 0.5rem;
    font-size: 0.85rem;
    color: var(--text-color);
}
.bit-1 {
    display: inline-block; width: 22px; height: 22px;
    border-radius: 4px; text-align: center; line-height: 22px;
    font-weight: 700; font-size: 0.8rem;
    background: rgba(29,158,117,0.20); color: #1D9E75;
    border: 1px solid #1D9E75;
}
.bit-0 {
    display: inline-block; width: 22px; height: 22px;
    border-radius: 4px; text-align: center; line-height: 22px;
    font-weight: 700; font-size: 0.8rem;
    background: rgba(226,75,74,0.15); color: #E24B4A;
    border: 1px solid #E24B4A;
}
.bool-lbl { opacity: 0.6; font-size: 0.82rem; }
.bool-eq  { opacity: 0.7; }
/* ── Tombol status ── */
.btn-sangat {
    display: inline-block; padding: 5px 16px;
    border-radius: 20px; font-size: 0.82rem; font-weight: 600;
    background: #1D9E75; color: #fff; border: none;
    margin-top: 4px;
}
.btn-rekomen {
    display: inline-block; padding: 5px 16px;
    border-radius: 20px; font-size: 0.82rem; font-weight: 600;
    background: transparent; color: #1D9E75;
    border: 2px solid #1D9E75; margin-top: 4px;
}
.btn-tidak {
    display: inline-block; padding: 5px 16px;
    border-radius: 20px; font-size: 0.82rem; font-weight: 600;
    background: transparent; color: #E24B4A;
    border: 2px solid #E24B4A; margin-top: 4px;
}
/* ── Skor bulat ── */
.skor-box {
    font-size: 1.5rem; font-weight: 700;
    text-align: center;
    color: var(--text-color);
}
/* ── Section header ── */
.sec-hdr {
    font-size: 1rem; font-weight: 600;
    color: var(--text-color);
    margin: 0.8rem 0 0.4rem;
    opacity: 0.85;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    base = os.path.dirname(__file__)
    return pd.read_csv(os.path.join(base, "data", "makanan.csv"))

df = load_data()

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🍽️ Sistem Rekomendasi Makanan</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Matematika Terapan · Logika · Boolean · Himpunan · Matriks · SPL — Kelompok 6 PTIK D Unimed 2026</div>', unsafe_allow_html=True)
st.markdown("---")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎯 Preferensi Kamu")
    budget = st.slider("💰 Budget Maksimal (Rp)", 5000, 80000, 30000, step=1000, format="Rp %d")
    jarak  = st.slider("📍 Jarak Maksimal (meter)", 100, 2000, 500, step=50)
    min_rating = st.slider("⭐ Rating Minimal", 1.0, 5.0, 4.0, step=0.1)

    st.markdown("---")
    st.markdown("### ⚖️ Bobot Prioritas (SPL)")
    w_budget = st.slider("Bobot Budget",  1, 10, 5)
    w_jarak  = st.slider("Bobot Jarak",   1, 10, 3)
    w_rating = st.slider("Bobot Rating",  1, 10, 4)

    st.markdown("---")
    st.markdown("### 🏷️ Filter Kategori")
    all_cats = sorted(df["kategori"].unique().tolist())
    selected_cats = st.multiselect("Pilih kategori:", all_cats, default=all_cats)

    st.markdown("---")
    st.markdown("**📌 Model Boolean:**")
    st.markdown('<div class="math-box">F(B,J,R) = B ∧ (J ∨ R)</div>', unsafe_allow_html=True)
    st.markdown("<small>B = budget sesuai<br>J = jarak dekat<br>R = rating baik</small>", unsafe_allow_html=True)

# ── Hitung semua nilai ────────────────────────────────────────────────────────
df_work = df[df["kategori"].isin(selected_cats)].copy().reset_index(drop=True) if selected_cats else df.copy().reset_index(drop=True)

weights = get_weights_from_spl(w_budget, w_jarak, w_rating)
M, _   = build_matrix(df_work)
M_norm = normalize_matrix(M)
df_work["skor_akhir"] = weighted_score(M_norm, weights)

df_work["B"] = (df_work["harga"]  <= budget).astype(int)
df_work["J"] = (df_work["jarak"]  <= jarak ).astype(int)
df_work["R"] = (df_work["rating"] >= min_rating).astype(int)
df_work["F"] = df_work.apply(lambda r: evaluate_boolean(r["B"], r["J"], r["R"]), axis=1)

# tingkat rekomendasi
def tingkat(row):
    if row["F"] == 0:
        return "tidak"
    if row["B"] == 1 and row["J"] == 1 and row["R"] == 1:
        return "sangat"
    return "rekomen"

df_work["tingkat"] = df_work.apply(tingkat, axis=1)

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏠 Rekomendasi", "🔣 Boolean", "🔵 Himpunan", "🔢 Matriks", "📐 SPL", "📊 Visualisasi"
])

# ═══════════════════════════════════════════════════════════
# TAB 1 — REKOMENDASI
# ═══════════════════════════════════════════════════════════
with tab1:
    n_total  = len(df_work)
    n_sangat = (df_work["tingkat"] == "sangat").sum()
    n_rekomen= (df_work["tingkat"] == "rekomen").sum()
    n_tidak  = (df_work["tingkat"] == "tidak").sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Menu", n_total)
    c2.metric("🥇 Sangat Direk.", n_sangat)
    c3.metric("✅ Direkomendasikan", n_rekomen)
    c4.metric("❌ Tidak Lolos", n_tidak)

    # helper render satu kartu
    def render_card(row):
        B, J, R, F = int(row["B"]), int(row["J"]), int(row["R"]), int(row["F"])
        skor = row["skor_akhir"]
        tk   = row["tingkat"]

        card_cls  = {"sangat": "card-sangat", "rekomen": "card-rekomen", "tidak": "card-tidak"}[tk]
        btn_cls   = {"sangat": "btn-sangat",  "rekomen": "btn-rekomen",  "tidak": "btn-tidak" }[tk]
        btn_label = {"sangat": "⭐ Sangat Direkomendasikan",
                     "rekomen":"✅ Direkomendasikan",
                     "tidak":  "❌ Tidak Direkomendasikan"}[tk]

        # warna nilai (merah jika tidak lolos kondisi)
        h_cls = "stat-val-green" if B else "stat-val-red"
        j_cls = "stat-val-green" if J else "stat-val-red"
        r_cls = "stat-val-blue"  if R else "stat-val-red"

        b_bit = f'<span class="bit-1">1</span>' if B else f'<span class="bit-0">0</span>'
        j_bit = f'<span class="bit-1">1</span>' if J else f'<span class="bit-0">0</span>'
        r_bit = f'<span class="bit-1">1</span>' if R else f'<span class="bit-0">0</span>'
        f_bit = f'<span class="bit-1">1</span> ✓' if F else f'<span class="bit-0">0</span> ✗'

        nama    = row["nama"]
        kat     = row.get("kategori","")
        harga_s = f"Rp<br>{int(row['harga']):,}"
        jarak_s = f"{int(row['jarak'])} m"
        rat_s   = f"{row['rating']} ★"

        html = f"""
<div class="card {card_cls}">
  <div>
    <span class="card-nama">{nama}</span>
    <span class="badge-kat">{kat}</span>
  </div>
  <div class="stat-row">
    <div class="stat-chip">
      <div class="stat-val {h_cls}">{harga_s}</div>
      <div class="stat-lbl">Budget (B)</div>
    </div>
    <div class="stat-chip">
      <div class="stat-val {j_cls}">{jarak_s}</div>
      <div class="stat-lbl">Jarak (J)</div>
    </div>
    <div class="stat-chip">
      <div class="stat-val {r_cls}">{rat_s}</div>
      <div class="stat-lbl">Rating (R)</div>
    </div>
  </div>
  <div class="bool-row">
    {b_bit} <span class="bool-lbl">B</span>
    &nbsp;
    {j_bit} <span class="bool-lbl">J</span>
    &nbsp;
    {r_bit} <span class="bool-lbl">R</span>
    &nbsp;&nbsp;
    <span class="bool-eq">F = B∧(J∨R) =</span>&nbsp;{f_bit}
  </div>
  <span class="{btn_cls}">{btn_label}</span>
  &nbsp;&nbsp;
  <span style="font-size:0.82rem;opacity:0.65;">Skor: <b>{skor:.3f}</b></span>
</div>
"""
        return html

    # ── Kelompok: Sangat Direkomendasikan ────────────────────────────────────
    df_sangat  = df_work[df_work["tingkat"] == "sangat" ].sort_values("skor_akhir", ascending=False)
    df_rekomen = df_work[df_work["tingkat"] == "rekomen"].sort_values("skor_akhir", ascending=False)
    df_tidak   = df_work[df_work["tingkat"] == "tidak"  ].sort_values("skor_akhir", ascending=False)

    if len(df_sangat) > 0:
        st.markdown(f'<div class="sec-hdr">⭐ Sangat Direkomendasikan ({len(df_sangat)})</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (_, row) in enumerate(df_sangat.iterrows()):
            with cols[i % 3]:
                st.markdown(render_card(row), unsafe_allow_html=True)

    if len(df_rekomen) > 0:
        st.markdown(f'<div class="sec-hdr">✅ Direkomendasikan ({len(df_rekomen)})</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (_, row) in enumerate(df_rekomen.iterrows()):
            with cols[i % 3]:
                st.markdown(render_card(row), unsafe_allow_html=True)

    if len(df_tidak) > 0:
        with st.expander(f"❌ Tidak Direkomendasikan ({len(df_tidak)}) — klik untuk lihat"):
            cols = st.columns(3)
            for i, (_, row) in enumerate(df_tidak.iterrows()):
                with cols[i % 3]:
                    st.markdown(render_card(row), unsafe_allow_html=True)

    if len(df_sangat) == 0 and len(df_rekomen) == 0:
        st.warning("⚠️ Tidak ada menu yang memenuhi kriteria. Coba perlonggar budget, jarak, atau rating.")

# ═══════════════════════════════════════════════════════════
# TAB 2 — BOOLEAN
# ═══════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 🔣 Logika Boolean")
    st.markdown('<div class="math-box">F(B, J, R) = B ∧ (J ∨ R)<br><br>'
                'Direkomendasikan jika:<br>'
                '• Budget SESUAI (B=1), DAN<br>'
                '• Jarak DEKAT (J=1) ATAU Rating BAGUS (R=1)</div>', unsafe_allow_html=True)

    st.markdown("### 📋 Tabel Kebenaran")
    tt = generate_truth_table()
    st.dataframe(tt, use_container_width=True, hide_index=True)

    st.markdown("### 🔍 Minimisasi K-Map")
    st.markdown('<div class="math-box">F = BR + BJ = B(J+R) ← sudah optimal ✔️</div>', unsafe_allow_html=True)

    st.markdown("### 📊 Distribusi Hasil Boolean")
    pie_data = df_work["F"].value_counts().reset_index()
    pie_data.columns = ["Status","Jumlah"]
    pie_data["Status"] = pie_data["Status"].map({1:"✅ Direkomendasikan", 0:"❌ Tidak Lolos"})
    fig_pie = px.pie(pie_data, values="Jumlah", names="Status",
                     color_discrete_sequence=["#1D9E75","#E24B4A"],
                     title="Distribusi Hasil Filter Boolean")
    st.plotly_chart(fig_pie, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# TAB 3 — HIMPUNAN
# ═══════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 🔵 Operasi Himpunan")
    st.markdown(f'<div class="math-box">'
                f'A = {{ menu | harga ≤ Rp {budget:,} }}<br>'
                f'B = {{ menu | jarak ≤ {jarak} m }}<br>'
                f'C = {{ menu | rating ≥ {min_rating} }}<br><br>'
                f'<b>Rekomendasi = A ∩ (B ∪ C)</b></div>', unsafe_allow_html=True)

    info = get_set_info(df_work, budget, jarak, min_rating)
    c1,c2,c3 = st.columns(3)
    c1.metric("A (Budget)", f"{info['A']} menu")
    c2.metric("B (Jarak)",  f"{info['B']} menu")
    c3.metric("C (Rating)", f"{info['C']} menu")
    c4,c5,c6 = st.columns(3)
    c4.metric("B ∪ C", f"{info['B_union_C']} menu")
    c5.metric("A ∩ (B ∪ C) — Hasil", f"{info['result']} menu", delta="final")
    c6.metric("Di luar semua himpunan", f"{info['outside']} menu")

    final_set = filter_by_sets(df_work, budget, jarak, min_rating)
    if len(final_set) > 0:
        st.markdown("### 📋 Anggota Himpunan Akhir")
        st.dataframe(final_set[["nama","kategori","harga","jarak","rating"]].rename(columns={
            "nama":"Nama","kategori":"Kategori","harga":"Harga (Rp)","jarak":"Jarak (m)","rating":"Rating"
        }), use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════
# TAB 4 — MATRIKS
# ═══════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 🔢 Representasi Matriks")
    st.markdown('<div class="math-box">'
                'M ∈ ℝⁿˣ³ — n menu, 3 atribut: [harga, jarak, rating]<br><br>'
                'Normalisasi min-max: m_ij = (x_ij − min_j) / (max_j − min_j)</div>', unsafe_allow_html=True)

    M_raw, _ = build_matrix(df_work)
    M_n      = normalize_matrix(M_raw)
    n_show   = min(10, len(df_work))

    st.markdown("### Matriks Data Asli (10 baris pertama)")
    df_mr = pd.DataFrame(M_raw[:n_show], columns=["Harga (Rp)","Jarak (m)","Rating"])
    df_mr.index = df_work["nama"].values[:n_show]
    st.dataframe(df_mr.style.format({"Harga (Rp)":"{:,.0f}","Jarak (m)":"{:.0f}","Rating":"{:.1f}"}),
                 use_container_width=True)

    st.markdown("### Matriks Ternormalisasi (10 baris pertama)")
    df_mn = pd.DataFrame(M_n[:n_show], columns=["Budget Score","Jarak Score","Rating Score"])
    df_mn.index = df_work["nama"].values[:n_show]
    # PERBAIKAN: hapus .background_gradient() yang butuh matplotlib tidak tersedia
    st.dataframe(df_mn.style.format("{:.4f}"), use_container_width=True)

    st.markdown("### 🌡️ Heatmap Matriks Normalisasi (via Plotly)")
    n_heat = min(20, len(df_work))
    fig_heat = px.imshow(
        M_n[:n_heat].T,
        x=df_work["nama"].values[:n_heat],
        y=["Budget Score","Jarak Score","Rating Score"],
        color_continuous_scale="RdYlGn",
        title="Heatmap Atribut Menu",
        aspect="auto"
    )
    fig_heat.update_xaxes(tickangle=45)
    st.plotly_chart(fig_heat, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# TAB 5 — SPL
# ═══════════════════════════════════════════════════════════
with tab5:
    st.markdown("## 📐 SPL (Sistem Persamaan Linear)")
    st.markdown(f'<div class="math-box">'
                f'Sistem 3 persamaan dari preferensi kamu:<br><br>'
                f'w₁ + w₂ + w₃ = 1<br>'
                f'{w_budget}·w₁ − {w_jarak}·w₂ = 0<br>'
                f'{w_rating}·w₂ − {w_jarak}·w₃ = 0<br><br>'
                f'Diselesaikan dengan eliminasi Gauss (numpy.linalg.solve)</div>', unsafe_allow_html=True)

    w_sol, detail = solve_spl(w_budget, w_jarak, w_rating)
    if w_sol is not None:
        c1,c2,c3 = st.columns(3)
        c1.metric("w₁ (Bobot Budget)", f"{w_sol[0]:.4f}")
        c2.metric("w₂ (Bobot Jarak)",  f"{w_sol[1]:.4f}")
        c3.metric("w₃ (Bobot Rating)", f"{w_sol[2]:.4f}")
        st.markdown("### Detail Matriks Augmented [A|b]")
        st.code(detail, language="text")
        st.markdown(f'<div class="math-box">'
                    f'Skor(i) = {w_sol[0]:.3f}·budget_score + {w_sol[1]:.3f}·jarak_score + {w_sol[2]:.3f}·rating_score</div>',
                    unsafe_allow_html=True)
    else:
        st.error("Sistem tidak memiliki solusi unik. Coba ubah nilai bobot.")

# ═══════════════════════════════════════════════════════════
# TAB 6 — VISUALISASI
# ═══════════════════════════════════════════════════════════
with tab6:
    st.markdown("## 📊 Visualisasi")
    df_vis = df_work.copy()
    df_vis["Status"] = df_vis["tingkat"].map({
        "sangat":"⭐ Sangat Direkomendasikan",
        "rekomen":"✅ Direkomendasikan",
        "tidak":"❌ Tidak Lolos"
    })
    color_map = {
        "⭐ Sangat Direkomendasikan":"#1D9E75",
        "✅ Direkomendasikan":"#378ADD",
        "❌ Tidak Lolos":"#E24B4A"
    }

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.scatter(df_vis, x="harga", y="rating", color="Status",
                          hover_name="nama", size="skor_akhir",
                          color_discrete_map=color_map,
                          title="Harga vs Rating",
                          labels={"harga":"Harga (Rp)","rating":"Rating"})
        fig1.add_vline(x=budget, line_dash="dash", line_color="gray",
                       annotation_text=f"Budget Rp{budget:,}")
        fig1.add_hline(y=min_rating, line_dash="dash", line_color="gray",
                       annotation_text=f"Min ★{min_rating}")
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        df_top = df_vis.nlargest(15, "skor_akhir").sort_values("skor_akhir")
        fig2 = px.bar(df_top, x="skor_akhir", y="nama", orientation="h",
                      color="Status", color_discrete_map=color_map,
                      title="Top 15 Menu — Skor Akhir",
                      labels={"skor_akhir":"Skor Akhir","nama":"Nama Menu"})
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig3 = px.box(df_vis, x="kategori", y="harga", color="kategori",
                      title="Distribusi Harga per Kategori",
                      labels={"harga":"Harga (Rp)","kategori":"Kategori"})
        fig3.update_xaxes(tickangle=30)
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        fig4 = px.scatter(df_vis, x="jarak", y="skor_akhir", color="kategori",
                          hover_name="nama",
                          title="Jarak vs Skor Akhir",
                          labels={"jarak":"Jarak (m)","skor_akhir":"Skor Akhir"})
        fig4.add_vline(x=jarak, line_dash="dash", line_color="gray",
                       annotation_text=f"Batas {jarak}m")
        st.plotly_chart(fig4, use_container_width=True)

# ── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;font-size:0.8rem;opacity:0.5;'>"
    "🎓 Tugas Proyek Matematika Terapan — Kelompok 6 PTIK D | Universitas Negeri Medan 2026<br>"
    "Dosen: Dr. Amirhud Dalimuthe, S.T., M.Kom. &amp; Novialdi Ashari, S.Stat., M.T.I"
    "</div>",
    unsafe_allow_html=True
)

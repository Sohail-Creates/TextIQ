"""
app.py
------
TextIQ - Text Classification using TF-IDF with Multiple Models
Streamlit web application.

Run:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dataset  import get_data, get_stats
from pipeline import train_and_evaluate, predict_text, get_top_features, get_tfidf_weights


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title = "TextIQ",
    page_icon  = None,
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

st.markdown("""
<style>
    .title       { font-size:2.2rem; font-weight:700; color:#0f172a; }
    .subtitle    { font-size:1rem;   color:#64748b;   margin-bottom:1.2rem; }
    .card        { background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;
                   padding:16px; text-align:center; }
    .card-val    { font-size:1.7rem; font-weight:700; color:#0f172a; }
    .card-lbl    { font-size:0.7rem; color:#94a3b8; text-transform:uppercase; letter-spacing:.06em; }
    .best-card   { background:#fefce8; border:2px solid #f59e0b; border-radius:10px; padding:16px; }
    .model-card  { background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:16px; }
    .pill        { background:#eff6ff; color:#1d4ed8; border-radius:6px;
                   padding:8px 14px; font-size:0.83rem; margin-bottom:12px; display:block; }
    .result-box  { border-radius:10px; padding:14px 18px; }
    .r-business  { background:#eff6ff; border-left:4px solid #3b82f6; }
    .r-sports    { background:#f0fdf4; border-left:4px solid #22c55e; }
    .r-tech      { background:#fdf4ff; border-left:4px solid #a855f7; }
    .r-politics  { background:#fef2f2; border-left:4px solid #ef4444; }
    .r-health    { background:#fff7ed; border-left:4px solid #f97316; }
    .r-default   { background:#f8fafc; border-left:4px solid #94a3b8; }
    .sec         { font-size:1rem; font-weight:600; color:#1e293b;
                   border-bottom:2px solid #f1f5f9; padding-bottom:6px; margin-bottom:12px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Color maps
# ---------------------------------------------------------------------------

MODEL_COLORS = {
    "Naive Bayes"       : "#6366f1",
    "SVM"               : "#f59e0b",
    "Logistic Regression": "#10b981",
}

CAT_COLORS = {
    "Business"   : "#3b82f6",
    "Sports"     : "#22c55e",
    "Technology" : "#a855f7",
    "Politics"   : "#ef4444",
    "Health"     : "#f97316",
}

CAT_CSS = {
    "Business"   : "r-business",
    "Sports"     : "r-sports",
    "Technology" : "r-tech",
    "Politics"   : "r-politics",
    "Health"     : "r-health",
}

SAMPLE_TEXTS = {
    "Business sample"   : "The stock market rose sharply after the central bank cut interest rates to stimulate economic growth.",
    "Sports sample"     : "The cricket team won the match by six wickets after a brilliant half-century from the opening batsman.",
    "Technology sample" : "The new AI model can generate realistic images from simple text prompts in under one second.",
    "Politics sample"   : "The prime minister announced new legislation aimed at reducing corruption and improving transparency.",
    "Health sample"     : "Researchers found that regular exercise reduces the risk of cardiovascular disease by thirty percent.",
}


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "trained" not in st.session_state:
    st.session_state.trained   = False
    st.session_state.state     = {}


# ---------------------------------------------------------------------------
# Sidebar - settings and train button
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## TextIQ Settings")
    st.markdown("---")

    st.markdown("### TF-IDF")
    st.caption("Settings are applied through the sklearn pipeline automatically.")

    st.markdown("### Naive Bayes")
    nb_alpha = st.slider("Alpha (Laplace smoothing)", 0.01, 2.0, 0.1, 0.01,
                         help="Higher = more smoothing for rare words")

    st.markdown("### SVM")
    svm_c = st.slider("C (regularisation)", 0.1, 10.0, 1.0, 0.1,
                      help="Higher C = less regularisation, more fitting to training data")

    st.markdown("### Logistic Regression")
    lr_c   = st.slider("C (inverse regularisation)", 0.1, 10.0, 1.0, 0.1)
    lr_iter= st.slider("Max iterations", 100, 2000, 1000, 100)

    st.markdown("### Dataset split")
    test_pct = st.slider("Test set size %", 10, 35, 20, 5) / 100

    st.markdown("---")
    train_clicked = st.button("Train All Models", type="primary", use_container_width=True)

    if train_clicked:
        texts, labels = get_data()
        with st.spinner("Training Naive Bayes, SVM, and Logistic Regression..."):
            state = train_and_evaluate(
                texts, labels,
                test_size  = test_pct,
                nb_alpha   = nb_alpha,
                svm_c      = svm_c,
                lr_c       = lr_c,
                lr_max_iter= lr_iter,
            )
            state["texts"]  = texts
            state["labels"] = labels
            st.session_state.state   = state
            st.session_state.trained = True
        st.success("All models trained.")

    if st.session_state.trained:
        st.markdown("---")
        results = st.session_state.state["results"]
        best    = max(results.items(), key=lambda x: x[1]["f1"])
        st.markdown(f"""
        <div class='best-card'>
            <div style='font-size:0.72rem; color:#92400e; text-transform:uppercase; letter-spacing:.06em;'>Best model</div>
            <div style='font-size:1.1rem; font-weight:700; color:#78350f; margin-top:4px;'>{best[0]}</div>
            <div style='font-size:0.85rem; color:#92400e;'>F1: {best[1]['f1']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main area header
# ---------------------------------------------------------------------------

st.markdown("<div class='title'>TextIQ</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Text Classification using TF-IDF "
    "with Naive Bayes, SVM, and Logistic Regression</div>",
    unsafe_allow_html=True,
)

if not st.session_state.trained:
    st.info("Adjust settings in the sidebar then click Train All Models to begin.")
    stats = get_stats()
    cols  = st.columns(len(stats["categories"]) + 1)
    with cols[0]:
        st.markdown(f"<div class='card'><div class='card-val'>{stats['total']}</div><div class='card-lbl'>Total articles</div></div>", unsafe_allow_html=True)
    for col, cat in zip(cols[1:], stats["categories"]):
        with col:
            st.markdown(f"<div class='card'><div class='card-val'>{stats['per_class'][cat]}</div><div class='card-lbl'>{cat}</div></div>", unsafe_allow_html=True)
    st.stop()


# Shortcuts
state   = st.session_state.state
results = state["results"]
classes = state["classes"]
pipes   = state["pipelines"]
texts   = state["texts"]
labels  = state["labels"]


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Model Comparison",
    "Classify Text",
    "Confusion Matrix",
    "Feature Weights",
])


# ===========================================================================
# TAB 1 - Model Comparison
# ===========================================================================

with tab1:
    st.markdown("<div class='sec'>Performance comparison across all three classifiers</div>", unsafe_allow_html=True)

    # Dataset summary cards
    split = state["split_info"]
    c1, c2, c3, c4 = st.columns(4)
    for col, (lbl, val) in zip([c1, c2, c3, c4], [
        ("Training docs",  split["train"]),
        ("Test docs",      split["test"]),
        ("Categories",     len(classes)),
        ("Docs per class", len(texts) // len(classes)),
    ]):
        with col:
            st.markdown(f"<div class='card'><div class='card-val'>{val}</div><div class='card-lbl'>{lbl}</div></div>", unsafe_allow_html=True)

    st.markdown("---")

    # Metrics cards for each model
    cols = st.columns(3)
    sorted_models = sorted(results.items(), key=lambda x: x[1]["f1"], reverse=True)

    for rank, ((name, metrics), col) in enumerate(zip(sorted_models, cols)):
        # Pre-compute all values
        is_best = rank == 0
        border_color = "#f59e0b" if is_best else "#e2e8f0"
        bg_color = "#fefce8" if is_best else "transparent"
        
        acc = metrics['accuracy'] * 100
        f1 = metrics['f1'] * 100
        prec = metrics['precision'] * 100
        rec = metrics['recall'] * 100
        
        # Build HTML using simple string operations
        html_parts = [
            "<div class='model-card' style='border-color:" + border_color + "; background:" + bg_color + ";'>",
            "<div style='font-weight:700; font-size:1rem; color:#0f172a;'>" + name + "</div>",
        ]
        
        if is_best:
            html_parts.append("<span style='background:#fef3c7;color:#92400e;padding:2px 8px;border-radius:10px;font-size:0.72rem;font-weight:600;'>Best</span>")
        
        html_parts.extend([
            "<div style='display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:10px;'>",
            "<div class='card'><div class='card-val' style='font-size:1.3rem;'>" + f"{acc:.1f}" + "%</div><div class='card-lbl'>Accuracy</div></div>",
            "<div class='card'><div class='card-val' style='font-size:1.3rem;'>" + f"{f1:.1f}" + "%</div><div class='card-lbl'>F1 Score</div></div>",
            "<div class='card'><div class='card-val' style='font-size:1.3rem;'>" + f"{prec:.1f}" + "%</div><div class='card-lbl'>Precision</div></div>",
            "<div class='card'><div class='card-val' style='font-size:1.3rem;'>" + f"{rec:.1f}" + "%</div><div class='card-lbl'>Recall</div></div>",
            "</div>",
            "</div>",
        ])
        
        html_card = "".join(html_parts)
        with col:
            st.markdown(html_card, unsafe_allow_html=True)

    st.markdown("---")

    # Side-by-side bar chart
    st.markdown("**All metrics at a glance**")
    rows = []
    for name, metrics in results.items():
        for metric, val in [("Accuracy", metrics["accuracy"]), ("Precision", metrics["precision"]),
                            ("Recall", metrics["recall"]), ("F1 Score", metrics["f1"])]:
            rows.append({"Model": name, "Metric": metric, "Score": round(val * 100, 2)})

    fig = px.bar(pd.DataFrame(rows), x="Metric", y="Score", color="Model",
                 barmode="group", color_discrete_map=MODEL_COLORS,
                 labels={"Score": "Score (%)"})
    fig.update_yaxes(range=[0, 105])
    fig.update_layout(height=300, plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    # Comparison table
    st.markdown("**Summary table**")
    table_rows = []
    for name, m in results.items():
        table_rows.append({
            "Model"     : name,
            "Accuracy"  : f"{m['accuracy']*100:.1f}%",
            "Precision" : f"{m['precision']*100:.1f}%",
            "Recall"    : f"{m['recall']*100:.1f}%",
            "F1 Score"  : f"{m['f1']*100:.1f}%",
        })
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2 - Classify Text
# ===========================================================================

with tab2:
    st.markdown("<div class='sec'>Classify any text with all three models</div>", unsafe_allow_html=True)
    st.markdown(
        "<span class='pill'>Enter any text below. All three classifiers will predict its category "
        "using their trained TF-IDF representations.</span>",
        unsafe_allow_html=True,
    )

    sample_choice = st.selectbox(
        "Pick a sample or type your own below",
        ["-- type your own --"] + list(SAMPLE_TEXTS.keys()),
    )
    default = SAMPLE_TEXTS.get(sample_choice, "")
    user_input = st.text_area("Input text", value=default, height=100,
                               placeholder="Type or paste any text here...")

    if st.button("Classify", type="primary") and user_input.strip():
        predictions = predict_text(user_input, pipes, classes)

        # Result boxes
        col_a, col_b, col_c = st.columns(3)
        for col, (model_name, pred) in zip([col_a, col_b, col_c], predictions.items()):
            css = CAT_CSS.get(pred["label"], "r-default")
            with col:
                st.markdown(f"""
                <div class='result-box {css}' style='margin-bottom:12px;'>
                    <div style='font-weight:600; font-size:0.8rem; color:#475569;'>{model_name}</div>
                    <div style='font-size:1.4rem; font-weight:700; color:#0f172a; margin:4px 0;'>{pred["label"]}</div>
                    <div style='font-size:0.85rem; color:#64748b;'>Confidence: {pred["confidence"]*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

        # Agreement indicator
        all_labels = [p["label"] for p in predictions.values()]
        if len(set(all_labels)) == 1:
            st.success(f"All three models agree: this text belongs to the {all_labels[0]} category.")
        else:
            st.warning(f"Models disagree. Check probability charts below for details.")

        st.markdown("---")

        # Probability charts
        col1, col2, col3 = st.columns(3)
        for col, (model_name, pred) in zip([col1, col2, col3], predictions.items()):
            cats   = list(pred["proba"].keys())
            probs  = [pred["proba"][c] * 100 for c in cats]
            colors = [CAT_COLORS.get(c, "#94a3b8") for c in cats]

            fig_p = go.Figure(go.Bar(
                x=cats, y=probs,
                marker_color=colors,
                text=[f"{p:.1f}%" for p in probs],
                textposition="auto",
            ))
            fig_p.update_layout(
                title_text=model_name,
                height=260,
                yaxis=dict(range=[0, 105], title="Probability (%)"),
                margin=dict(l=0, r=0, t=30, b=0),
                plot_bgcolor="white", paper_bgcolor="white",
                showlegend=False,
            )
            fig_p.update_xaxes(tickangle=-20)
            with col:
                st.plotly_chart(fig_p, use_container_width=True)

        # TF-IDF word weights for this input
        st.markdown("---")
        st.markdown("**TF-IDF scores for words in your input**")
        st.markdown(
            "<span class='pill'>These are the words with the highest TF-IDF weights in your text. "
            "Higher weight means the word is more distinctive and more influential in the classification.</span>",
            unsafe_allow_html=True,
        )
        nb_pipe   = pipes["Naive Bayes"]
        word_wts  = get_tfidf_weights(nb_pipe, user_input, top_n=12)
        if word_wts:
            df_wts = pd.DataFrame(word_wts, columns=["Word", "TF-IDF Weight"])
            fig_wts = px.bar(df_wts, x="Word", y="TF-IDF Weight",
                             color="TF-IDF Weight", color_continuous_scale="Blues")
            fig_wts.update_layout(height=240, plot_bgcolor="white", paper_bgcolor="white",
                                   margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
            st.plotly_chart(fig_wts, use_container_width=True)
        else:
            st.info("No vocabulary words matched. Try a longer or more specific text.")


# ===========================================================================
# TAB 3 - Confusion Matrix
# ===========================================================================

with tab3:
    st.markdown("<div class='sec'>Confusion matrix - which categories get confused?</div>", unsafe_allow_html=True)
    st.markdown(
        "<span class='pill'>Diagonal cells show correct predictions. Off-diagonal cells show where the model "
        "confused one category for another. A perfect model has only diagonal values.</span>",
        unsafe_allow_html=True,
    )

    model_sel = st.radio("Select model to inspect", list(results.keys()), horizontal=True)

    cm     = results[model_sel]["confusion_matrix"]
    fig_cm = go.Figure(go.Heatmap(
        z            = cm,
        x            = [f"Pred: {c}" for c in classes],
        y            = [f"True: {c}" for c in classes],
        text         = cm,
        texttemplate = "%{text}",
        colorscale   = "Blues",
        showscale    = True,
    ))
    fig_cm.update_layout(
        height=420, margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(tickfont=dict(size=11)),
        yaxis=dict(tickfont=dict(size=11)),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    # Per class F1 bar chart for all models
    st.markdown("---")
    st.markdown("**Per-category F1 comparison across models**")

    from sklearn.metrics import f1_score

    f1_rows = []
    y_test  = state["y_test"]
    for mname, y_pred in state["y_preds"].items():
        for cls in classes:
            y_t_bin = [1 if y == cls else 0 for y in y_test]
            y_p_bin = [1 if y == cls else 0 for y in y_pred]
            f1 = f1_score(y_t_bin, y_p_bin, zero_division=0)
            f1_rows.append({"Category": cls, "Model": mname, "F1": round(f1 * 100, 2)})

    fig_f1 = px.bar(pd.DataFrame(f1_rows), x="Category", y="F1",
                    color="Model", barmode="group",
                    color_discrete_map=MODEL_COLORS,
                    labels={"F1": "F1 Score (%)"})
    fig_f1.update_yaxes(range=[0, 105])
    fig_f1.update_layout(height=280, plot_bgcolor="white", paper_bgcolor="white",
                          margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
    st.plotly_chart(fig_f1, use_container_width=True)


# ===========================================================================
# TAB 4 - Feature Weights
# ===========================================================================

with tab4:
    st.markdown("<div class='sec'>Top TF-IDF words per category (Naive Bayes)</div>", unsafe_allow_html=True)
    st.markdown(
        "<span class='pill'>These are the words with the highest log-probability in each category "
        "according to the Naive Bayes model. They represent the vocabulary most associated with each topic.</span>",
        unsafe_allow_html=True,
    )

    nb_pipe      = pipes["Naive Bayes"]
    top_features = get_top_features(nb_pipe, classes, top_n=15)

    if top_features:
        cat_sel = st.selectbox("Select a category to explore", classes)
        feat    = top_features.get(cat_sel, [])
        if feat:
            words  = [w for w, _ in feat]
            scores = [s for _, s in feat]
            color  = CAT_COLORS.get(cat_sel, "#6366f1")

            fig_feat = go.Figure(go.Bar(
                x            = words,
                y            = scores,
                marker_color = color,
                text         = [f"{s:.2f}" for s in scores],
                textposition = "auto",
            ))
            fig_feat.update_layout(
                height=280, plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(l=0, r=0, t=10, b=0),
                yaxis_title="Log probability",
                xaxis_title="Word / Bigram",
                showlegend=False,
            )
            st.plotly_chart(fig_feat, use_container_width=True)

        st.markdown("---")
        st.markdown("**Top 10 words per category - all at once**")
        col_pairs = [st.columns(2), st.columns(2), st.columns(1)]
        flat_cols = [c for pair in col_pairs for c in pair]
        for col, cls in zip(flat_cols, classes):
            feat = top_features.get(cls, [])[:10]
            if feat:
                words_  = [w for w, _ in feat]
                scores_ = [s for _, s in feat]
                color_  = CAT_COLORS.get(cls, "#6366f1")
                fig_ = go.Figure(go.Bar(
                    x=words_, y=scores_, marker_color=color_,
                ))
                fig_.update_layout(
                    title_text=cls, height=200,
                    plot_bgcolor="white", paper_bgcolor="white",
                    margin=dict(l=0, r=0, t=30, b=0),
                    showlegend=False, yaxis_title="Log prob",
                )
                fig_.update_xaxes(tickangle=-40, tickfont=dict(size=9))
                with col:
                    st.plotly_chart(fig_, use_container_width=True)
    else:
        st.info("Feature weights are only available for the Naive Bayes model.")
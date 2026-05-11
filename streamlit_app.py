"""
Sentiment Analyser — Web App
============================
A Streamlit web interface for the sentiment analyser.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sentiment_analyser import analyse, analyse_multiple

st.set_page_config(
    page_title="Sentiment Analyser",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 Sentiment Analyser")
st.markdown("Paste text below to analyse its emotional tone — powered by the AFINN lexicon.")

# ── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["Single text", "Batch analysis"])

# ── Tab 1: Single ────────────────────────────────────────────────────────────
with tab1:
    EXAMPLES = {
        "Positive review": "This product is absolutely brilliant! I love how easy and enjoyable it is to use. The customer service was outstanding.",
        "Negative review": "Terrible experience. The product broke after two days and customer support was completely useless. I wasted my money.",
        "Mixed review": "The design looks beautiful and the UI is clean, but the performance is frustratingly slow. Decent overall.",
        "News headline": "Scientists make extraordinary breakthrough in cancer research, offering new hope to millions.",
    }

    col1, col2 = st.columns([3, 1])
    with col2:
        example = st.selectbox("Load example", ["— choose —"] + list(EXAMPLES.keys()))

    default = EXAMPLES.get(example, "")
    text_input = st.text_area("Your text", value=default, height=140, placeholder="Type or paste your text here…")

    if st.button("Analyse", type="primary") and text_input.strip():
        result = analyse(text_input)

        # Colour mapping
        colour_map = {"Positive": "green", "Neutral": "gray", "Negative": "red"}
        colour = colour_map[result["label"]]

        # Metric cards
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sentiment", result["label"])
        m2.metric("Score", f"{result['score']:+.2f}")
        m3.metric("Confidence", f"{result['confidence']}%")
        m4.metric("Word count", result["word_count"])

        st.markdown("---")

        # Score gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result["score"],
            number={"suffix": "", "valueformat": "+.2f"},
            gauge={
                "axis": {"range": [-1, 1], "tickwidth": 1},
                "bar": {"color": "#1d9e75"},
                "steps": [
                    {"range": [-1, -0.05], "color": "#fee2e2"},
                    {"range": [-0.05, 0.05], "color": "#f1efea"},
                    {"range": [0.05, 1], "color": "#dcfce7"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 2},
                    "thickness": 0.75,
                    "value": result["score"],
                },
            },
            title={"text": "Sentiment score"},
        ))
        fig.update_layout(height=260, margin=dict(t=40, b=10, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

        # Keyword breakdown
        col_pos, col_neg = st.columns(2)
        with col_pos:
            st.markdown("**✅ Positive words found**")
            if result["positive_words"]:
                for w in result["positive_words"]:
                    st.markdown(f"`{w}` (+{result['breakdown'][w]})")
            else:
                st.caption("None detected")

        with col_neg:
            st.markdown("**❌ Negative words found**")
            if result["negative_words"]:
                for w in result["negative_words"]:
                    st.markdown(f"`{w}` ({result['breakdown'][w]})")
            else:
                st.caption("None detected")

        # Highlighted text
        st.markdown("---")
        st.markdown("**Highlighted text**")
        highlighted = text_input
        for word, score in result["breakdown"].items():
            colour_bg = "#bbf7d0" if score > 0 else "#fecaca"
            highlighted = highlighted.replace(
                word,
                f'<mark style="background:{colour_bg}; padding:1px 4px; border-radius:3px;">{word}</mark>',
            )
        st.markdown(highlighted, unsafe_allow_html=True)

        # JSON output (collapsible)
        with st.expander("View raw JSON output"):
            st.json(result)

# ── Tab 2: Batch ──────────────────────────────────────────────────────────────
with tab2:
    st.markdown("Analyse multiple texts at once. Enter one text per line.")
    batch_input = st.text_area(
        "Texts (one per line)",
        height=180,
        placeholder="I love this!\nThis is terrible.\nIt was okay I guess.",
    )

    if st.button("Analyse all", type="primary") and batch_input.strip():
        texts = [t.strip() for t in batch_input.splitlines() if t.strip()]
        results = analyse_multiple(texts)

        df = pd.DataFrame(results)[["text", "label", "score", "confidence", "word_count"]]
        df.columns = ["Text", "Label", "Score", "Confidence (%)", "Words"]

        # Colour rows
        def colour_row(row):
            c = {"Positive": "#dcfce7", "Negative": "#fee2e2", "Neutral": "#f1efea"}
            return [f"background-color: {c.get(row['Label'], '')}" for _ in row]

        st.dataframe(df.style.apply(colour_row, axis=1), use_container_width=True)

        # Distribution chart
        counts = df["Label"].value_counts().reset_index()
        counts.columns = ["Sentiment", "Count"]
        colour_seq = {"Positive": "#22c55e", "Neutral": "#9ca3af", "Negative": "#ef4444"}
        fig2 = px.bar(
            counts,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            color_discrete_map=colour_seq,
            title="Sentiment distribution",
        )
        fig2.update_layout(showlegend=False, height=300, margin=dict(t=40, b=10))
        st.plotly_chart(fig2, use_container_width=True)

        csv = df.to_csv(index=False)
        st.download_button("📥 Download results as CSV", csv, "sentiment_results.csv", "text/csv")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with Python · AFINN lexicon · Streamlit · Plotly")

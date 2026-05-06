import streamlit as st
import pickle
import numpy as np
import pandas as pd

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="🎬 Movie Success Predictor",
    page_icon="🎬",
    layout="wide"
)

# =====================================================
# LOAD FILES
# =====================================================

@st.cache_resource
def load_files():
    model = pickle.load(open("model.pkl", "rb"))
    mlb = pickle.load(open("mlb.pkl", "rb"))
    features = pickle.load(open("features.pkl", "rb"))

    return model, mlb, features

model, mlb, features = load_files()

# =====================================================
# NETFLIX STYLE UI
# =====================================================

st.markdown("""
<style>

html, body, [class*="css"] {
    background-color: #0b0f1a;
    color: white;
    font-family: 'Segoe UI', sans-serif;
}

.main {
    background: linear-gradient(to bottom right, #0b0f1a, #111827);
}

h1 {
    color: #E50914;
    text-align: center;
    font-size: 3.5rem;
    font-weight: bold;
}

h3 {
    color: #ffffff;
}

.stButton>button {
    background: linear-gradient(90deg, #E50914, #ff4b2b);
    color: white;
    border-radius: 12px;
    border: none;
    padding: 12px 25px;
    font-size: 18px;
    font-weight: bold;
    width: 100%;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.03);
    background: linear-gradient(90deg, #ff4b2b, #E50914);
}

.metric-card {
    background: #141b29;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #2d3748;
}

.insight-box {
    background: #141b29;
    padding: 15px;
    border-radius: 12px;
    margin-top: 10px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# TITLE
# =====================================================

st.markdown("<h1>🎬 Movie Success Predictor</h1>", unsafe_allow_html=True)

st.markdown(
    "<center>AI-powered movie analytics dashboard</center>",
    unsafe_allow_html=True
)

st.divider()

# =====================================================
# INPUT SECTION
# =====================================================

col1, col2 = st.columns(2)

with col1:

    budget = st.number_input(
        "💰 Budget ($)",
        min_value=0.0,
        value=50000000.0,
        step=1000000.0
    )

    runtime = st.number_input(
        "⏱ Runtime (minutes)",
        min_value=30.0,
        value=120.0
    )

with col2:

    rating = st.slider(
        "⭐ Expected IMDb Rating",
        0.0,
        10.0,
        7.0
    )

    votes = st.number_input(
        "🗳 Expected Vote Count",
        min_value=0.0,
        value=5000.0
    )

# =====================================================
# MULTI GENRE SELECTION
# =====================================================

selected_genres = st.multiselect(
    "🎭 Select Genres",
    options=list(mlb.classes_),
    default=["Action"]
)

# =====================================================
# FEATURE ENGINEERING
# =====================================================

def prepare_input():

    input_dict = {}

    # Main features
    input_dict['budget'] = budget
    input_dict['runtime'] = runtime
    input_dict['vote_count'] = votes

    # Engineered features
    input_dict['budget_log'] = np.log1p(budget)
    input_dict['vote_count_log'] = np.log1p(votes)

    input_dict['rating_votes'] = rating * votes

    input_dict['budget_runtime'] = (
        budget / (runtime + 1)
    )

    # Genre encoding
    genre_vector = mlb.transform([selected_genres])[0]

    for i, genre in enumerate(mlb.classes_):
        input_dict[genre] = genre_vector[i]

    # Align features
    final_input = [input_dict.get(col, 0) for col in features]

    return np.array(final_input).reshape(1, -1)

# =====================================================
# PREDICTION BUTTON
# =====================================================

if st.button("🚀 Predict Movie Success"):

    if len(selected_genres) == 0:
        st.warning("⚠️ Please select at least one genre")

    else:

        X_input = prepare_input()

        prediction = model.predict(X_input)[0]

        probability = model.predict_proba(X_input)[0][1]

        st.divider()

        # =================================================
        # RESULT SECTION
        # =================================================

        colA, colB = st.columns(2)

        with colA:

            if prediction == 1:
                st.success("🔥 HIGH CHANCE OF SUCCESS")
            else:
                st.error("❌ LOW SUCCESS PROBABILITY")

        with colB:

            st.metric(
                label="🎯 Success Probability",
                value=f"{probability*100:.2f}%"
            )

        # =================================================
        # CONFIDENCE METER
        # =================================================

        st.subheader("📊 Confidence Meter")

        st.progress(float(probability))

        # =================================================
        # GENRE INSIGHTS
        # =================================================

        st.subheader("🎭 Genre Intelligence")

        genre_text = ", ".join(selected_genres)

        st.markdown(f"""
        <div class="insight-box">
        <b>Selected Genres:</b> {genre_text}
        </div>
        """, unsafe_allow_html=True)

        # =================================================
        # SMART INSIGHTS
        # =================================================

        st.subheader("📈 Movie Success Insights")

        insights = []

        if budget > 100000000:
            insights.append("💰 High-budget films carry higher expectations.")

        if rating >= 8:
            insights.append("⭐ Strong rating expectation boosts success probability.")

        if votes > 10000:
            insights.append("🔥 High audience engagement expected.")

        if "Action" in selected_genres:
            insights.append("🎬 Action movies often perform well globally.")

        if "Comedy" in selected_genres:
            insights.append("😂 Comedy films have broad audience appeal.")

        if "Drama" in selected_genres:
            insights.append("🎭 Drama movies rely heavily on ratings and storytelling.")

        if "Horror" in selected_genres:
            insights.append("👻 Horror films can achieve strong ROI with lower budgets.")

        if "Romance" in selected_genres:
            insights.append("❤️ Romance genre performance depends strongly on audience reception.")

        if len(insights) == 0:
            insights.append("📊 Moderate performance indicators detected.")

        for insight in insights:
            st.markdown(f"""
            <div class="insight-box">
            {insight}
            </div>
            """, unsafe_allow_html=True)

        # =================================================
        # FEATURE IMPORTANCE
        # =================================================

        if hasattr(model, "feature_importances_"):

            st.subheader("📌 Top Prediction Factors")

            importance_df = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            })

            importance_df = (
                importance_df
                .sort_values(by="Importance", ascending=False)
                .head(10)
            )

            st.bar_chart(
                importance_df.set_index("Feature")
            )

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption("🚀 Built with Machine Learning + Streamlit")
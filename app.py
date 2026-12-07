import gzip
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SkyPulse | Passenger Satisfaction", page_icon="✈️", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))


def find_file(name):
    """Look for the file in the repo root and in the model/ folder."""
    for folder in (BASE, os.path.join(BASE, "model")):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return os.path.join(BASE, name)


# Look for the Random Forest file saved by the notebook first, then older names.
MODEL_PATH = find_file("random_forest_model.pkl")
for _name in ("airline_model.pkl.gz", "airline_model.pkl"):
    if not os.path.exists(MODEL_PATH):
        MODEL_PATH = find_file(_name)

# The model was trained on 27 columns in this exact order:
#   9 one-hot columns first, then 18 numeric columns that were standardized
#   (value - mean) / std. The mean/std values below were recovered from the
#   model's own stored training data, so they match the original scaler.
NUMERIC_SCALING = {
    "Age": (39.3940, 15.1275),
    "Flight Distance": (1186.7562, 995.2209),
    "Inflight wifi service": (2.7315, 1.3271),
    "Departure/Arrival time convenient": (3.0608, 1.5267),
    "Ease of Online booking": (2.7581, 1.3987),
    "Gate location": (2.9790, 1.2775),
    "Food and drink": (3.2014, 1.3299),
    "Online boarding": (3.2497, 1.3491),
    "Seat comfort": (3.4364, 1.3196),
    "Inflight entertainment": (3.3583, 1.3328),
    "On-board service": (3.3822, 1.2893),
    "Leg room service": (3.3482, 1.3171),
    "Baggage handling": (3.6334, 1.1792),
    "Checkin service": (3.3035, 1.2636),
    "Inflight service": (3.6407, 1.1751),
    "Cleanliness": (3.2867, 1.3131),
    "Departure Delay in Minutes": (14.8753, 38.4737),
    "Arrival Delay in Minutes": (15.2158, 38.8831),
}

# Rating groups, used to lay out the "Service ratings" tab
RATING_GROUPS = {
    "🛫 Before the flight": [
        "Ease of Online booking",
        "Checkin service",
        "Gate location",
        "Online boarding",
        "Departure/Arrival time convenient",
    ],
    "💺 On board": [
        "Seat comfort",
        "Leg room service",
        "Inflight entertainment",
        "Inflight wifi service",
        "Food and drink",
        "On-board service",
        "Inflight service",
        "Cleanliness",
    ],
    "🧳 After landing": ["Baggage handling"],
}
RATING_COLUMNS = [name for group in RATING_GROUPS.values() for name in group]

PRESETS = {
    "😊 Happy business traveller": dict(
        gender="Female", customer_type="Loyal Customer", travel_type="Business travel",
        travel_class="Business", age=35, distance=1800, dep_delay=0, arr_delay=0, rating=5,
    ),
    "😐 Average economy traveller": dict(
        gender="Male", customer_type="Loyal Customer", travel_type="Personal Travel",
        travel_class="Eco", age=40, distance=900, dep_delay=10, arr_delay=10, rating=3,
    ),
    "😞 Unhappy economy traveller": dict(
        gender="Male", customer_type="disloyal Customer", travel_type="Personal Travel",
        travel_class="Eco", age=24, distance=600, dep_delay=45, arr_delay=50, rating=1,
    ),
}

DEFAULTS = dict(
    gender="Female", customer_type="Loyal Customer", travel_type="Business travel",
    travel_class="Business", age=30, distance=1000, dep_delay=0, arr_delay=0,
)
STEPS = ["Passenger", "Flight", "Ratings", "Result"]

st.session_state.setdefault("step", 0)
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
for name in RATING_COLUMNS:
    st.session_state.setdefault(f"r_{name}", 3)

# Streamlit forgets the value of a widget that is not shown on the current step,
# so we re-assign every value on each run to keep it alive between steps.
for key in list(DEFAULTS) + [f"r_{n}" for n in RATING_COLUMNS]:
    st.session_state[key] = st.session_state[key]


def go_to(step):
    st.session_state["step"] = step


def apply_preset(name):
    p = PRESETS[name]
    for key in DEFAULTS:
        st.session_state[key] = p[key]
    for rating_name in RATING_COLUMNS:
        st.session_state[f"r_{rating_name}"] = p["rating"]
    st.session_state["step"] = 3  # jump straight to the result


def reset_form():
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    for rating_name in RATING_COLUMNS:
        st.session_state[f"r_{rating_name}"] = 3
    st.session_state["step"] = 0


RAW_COLUMNS = [
    "Gender", "Customer Type", "Age", "Type of Travel", "Class", "Flight Distance",
    "Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
    "Gate location", "Food and drink", "Online boarding", "Seat comfort",
    "Inflight entertainment", "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Inflight service", "Cleanliness",
    "Departure Delay in Minutes", "Arrival Delay in Minutes",
]


def make_input(gender, customer_type, travel_type, travel_class, numeric_values):
    """Build the model input.

    The notebook's saved model is a Pipeline (one-hot encoding + scaling + Random Forest),
    so it receives the raw 22 columns and does its own preprocessing. A bare model
    (older file) receives the already-encoded 27 columns instead.
    """
    if hasattr(model, "steps"):
        row = {
            "Gender": gender,
            "Customer Type": customer_type,
            "Type of Travel": travel_type,
            "Class": travel_class,
            **numeric_values,
        }
        return pd.DataFrame([row])[RAW_COLUMNS]
    return build_features(gender, customer_type, travel_type, travel_class, numeric_values)


def build_features(gender, customer_type, travel_type, travel_class, numeric_values):
    """Return a (1, 27) array in the same layout the model was trained on."""
    dummies = [
        gender == "Female",
        gender == "Male",
        customer_type == "Loyal Customer",
        customer_type == "disloyal Customer",
        travel_type == "Business travel",
        travel_type == "Personal Travel",
        travel_class == "Business",
        travel_class == "Eco",
        travel_class == "Eco Plus",
    ]
    scaled = [
        (numeric_values[name] - mean) / std for name, (mean, std) in NUMERIC_SCALING.items()
    ]
    return np.array([[float(d) for d in dummies] + scaled])


@st.cache_resource
def load_model():
    if MODEL_PATH.endswith(".gz"):
        with gzip.open(MODEL_PATH, "rb") as f:
            return joblib.load(f)
    return joblib.load(MODEL_PATH)


# ---------------- Styling ----------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; max-width: 1150px;}
    .hero {
        background: linear-gradient(120deg, #0f2027 0%, #203a43 45%, #2c5364 100%);
        border-radius: 20px; padding: 2rem 2.2rem; margin-bottom: 1.2rem; color: #fff;
        position: relative; overflow: hidden;
    }
    .hero:after {
        content: "✈"; position: absolute; right: 2rem; top: -0.4rem;
        font-size: 9rem; opacity: 0.12; transform: rotate(15deg);
    }
    .hero h1 {margin: 0; font-size: 2.2rem; color: #fff; padding: 0;}
    .hero p {margin: .4rem 0 0 0; opacity: .85; font-size: 1.02rem; max-width: 640px;}
    .pill {
        display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .78rem;
        background: rgba(255,255,255,.15); margin: .8rem .4rem 0 0;
    }
    .result {border-radius: 18px; padding: 1.4rem 1.6rem; margin: .5rem 0 1rem 0; color: #fff;}
    .result.good {background: linear-gradient(120deg, #11998e, #38ef7d);}
    .result.bad {background: linear-gradient(120deg, #cb2d3e, #ef473a);}
    .result h2 {margin: 0; color: #fff; padding: 0; font-size: 1.7rem;}
    .result p {margin: .3rem 0 0 0; opacity: .95;}
    .meter {height: 16px; border-radius: 999px; background: rgba(128,128,128,.25); overflow: hidden;}
    .meter > div {height: 100%; border-radius: 999px; background: linear-gradient(90deg, #ef473a, #f7b733, #38ef7d);}
    .chip {
        display: inline-block; padding: .25rem .7rem; border-radius: 999px; margin: .15rem .25rem .15rem 0;
        background: rgba(239,71,58,.14); border: 1px solid rgba(239,71,58,.45); font-size: .85rem;
    }
    .chip.ok {background: rgba(56,239,125,.14); border-color: rgba(56,239,125,.5);}
    .stepper {display: flex; align-items: center; margin: .2rem 0 1.4rem 0;}
    .step {display: flex; align-items: center; gap: .5rem; font-weight: 600; opacity: .55;}
    .step .dot {
        width: 34px; height: 34px; border-radius: 50%; display: flex; align-items: center;
        justify-content: center; background: rgba(128,128,128,.25); font-size: .95rem;
    }
    .step.active {opacity: 1;}
    .step.active .dot {background: linear-gradient(120deg, #2c5364, #38ef7d); color: #fff;}
    .step.done {opacity: .9;}
    .step.done .dot {background: #11998e; color: #fff;}
    .step-line {flex: 1; height: 3px; margin: 0 .6rem; background: rgba(128,128,128,.3); border-radius: 3px; min-width: 14px;}
    .step-line.done {background: #11998e;}
    @media (max-width: 640px) {.step span.lbl {display: none;} .step.active span.lbl {display: inline;}}
    .bars {margin: .3rem 0 .8rem 0;}
    .bar-row {display: flex; align-items: center; gap: .6rem; margin: .38rem 0;}
    .bar-label {flex: 0 0 42%; font-size: .85rem; line-height: 1.15; overflow-wrap: anywhere;}
    .bar-track {flex: 1; height: 14px; border-radius: 999px; background: rgba(128,128,128,.22); overflow: hidden;}
    .bar-fill {height: 100%; border-radius: 999px; min-width: 4px;}
    .bar-value {flex: 0 0 1.2rem; text-align: right; font-weight: 700; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the model: {type(e).__name__}: {e}")
    st.stop()

# The model name shown in the app is read from the loaded object itself,
# so the label can never disagree with the model that really makes the prediction.
MODEL_NAMES = {
    "RandomForestClassifier": "Random Forest",
    "KNeighborsClassifier": "K-Nearest Neighbors",
    "DecisionTreeClassifier": "Decision Tree",
    "LogisticRegression": "Logistic Regression",
    "GradientBoostingClassifier": "Gradient Boosting",
    "XGBClassifier": "XGBoost",
}
_inner = model.steps[-1][1] if hasattr(model, "steps") else model  # handles sklearn Pipelines
MODEL_CLASS = type(_inner).__name__
MODEL_LABEL = MODEL_NAMES.get(MODEL_CLASS, MODEL_CLASS)
MODEL_DETAIL = (
    f"{MODEL_LABEL} ({_inner.n_estimators} trees)" if hasattr(_inner, "n_estimators") else MODEL_LABEL
)

if getattr(_inner, "n_features_in_", 27) != 27:
    st.error(
        f"The loaded {MODEL_LABEL} model expects {_inner.n_features_in_} input columns, "
        "but this app builds 27. The model file and the app's preprocessing do not match."
    )
    st.stop()

st.markdown(
    f"""
    <div class="hero">
        <h1>✈️ SkyPulse</h1>
        <p>Predict whether a passenger will leave a flight <b>satisfied</b> or
        <b>neutral / dissatisfied</b>, and see which services need attention.</p>
        <span class="pill">🤖 {MODEL_LABEL} model</span>
        <span class="pill">📊 Airline survey data</span>
        <span class="pill">⚡ Instant prediction</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚡ Quick examples")
    st.caption("Load a sample passenger and see the result with one click.")
    for preset_name in PRESETS:
        st.button(preset_name, on_click=apply_preset, args=(preset_name,), use_container_width=True)

    st.divider()
    st.header("ℹ️ About")
    st.write(
        "This tool is built for **airline management and customer-experience teams**. "
        "Enter a passenger's profile, flight details and their service ratings "
        "(usually collected from a post-flight survey) to see how likely they are to be satisfied."
    )
    st.caption(
        "The prediction comes from a machine-learning model trained on past passenger "
        "surveys. It is a decision-support estimate, not a guarantee."
    )
    st.info(f"🧠 Model in use: **{MODEL_DETAIL}**")
    if MODEL_CLASS == "RandomForestClassifier":
        st.caption("Notebook results: test accuracy 96.25%, ROC AUC 0.994.")

# ---------------- Stepper ----------------
step = st.session_state["step"]
parts = []
for i, label in enumerate(STEPS):
    state_cls = "active" if i == step else ("done" if i < step else "")
    icon = "✓" if i < step else str(i + 1)
    parts.append(f'<div class="step {state_cls}"><div class="dot">{icon}</div><span class="lbl">{label}</span></div>')
    if i < len(STEPS) - 1:
        parts.append(f'<div class="step-line {"done" if i < step else ""}"></div>')
st.markdown(f'<div class="stepper">{"".join(parts)}</div>', unsafe_allow_html=True)


def nav_buttons(back_to=None, next_label=None, next_to=None):
    """Back / Next buttons shown at the bottom of each step."""
    cols = st.columns(2)
    with cols[0]:
        if back_to is not None:
            st.button("← Back", on_click=go_to, args=(back_to,), use_container_width=True, key=f"back_{step}")
    with cols[1]:
        st.button(next_label, on_click=go_to, args=(next_to,), type="primary",
                  use_container_width=True, key=f"next_{step}")


# ---------------- Step 1: Passenger ----------------
if step == 0:
    st.subheader("👤 Step 1 of 3: Passenger")
    c1, c2 = st.columns(2)
    with c1:
        st.selectbox("Gender", ["Female", "Male"], key="gender")
        st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"], key="customer_type")
    with c2:
        st.number_input("Age", min_value=7, max_value=85, key="age")
    st.write("")
    nav_buttons(next_label="Next →", next_to=1)

# ---------------- Step 2: Flight ----------------
elif step == 1:
    st.subheader("🛫 Step 2 of 3: Flight")
    c1, c2 = st.columns(2)
    with c1:
        st.selectbox("Type of Travel", ["Business travel", "Personal Travel"], key="travel_type")
        st.selectbox("Class", ["Business", "Eco", "Eco Plus"], key="travel_class")
        st.number_input("Flight Distance (miles)", min_value=30, max_value=5000, key="distance")
    with c2:
        st.number_input("Departure Delay (minutes)", min_value=0, max_value=1600, key="dep_delay")
        st.number_input("Arrival Delay (minutes)", min_value=0, max_value=1600, key="arr_delay")
    st.write("")
    nav_buttons(back_to=0, next_label="Next →", next_to=2)

# ---------------- Step 3: Service ratings ----------------
elif step == 2:
    st.subheader("⭐ Step 3 of 3: Service ratings")
    st.caption("0 = very poor, 5 = excellent")
    for group_name, items in RATING_GROUPS.items():
        st.markdown(f"**{group_name}**")
        cols = st.columns(2)
        for i, name in enumerate(items):
            with cols[i % 2]:
                st.slider(name, 0, 5, key=f"r_{name}")
    st.write("")
    nav_buttons(back_to=1, next_label="🔮 Predict Satisfaction", next_to=3)

# ---------------- Result ----------------
else:
    ratings = {name: st.session_state[f"r_{name}"] for name in RATING_COLUMNS}
    numeric_values = {
        "Age": st.session_state["age"],
        "Flight Distance": st.session_state["distance"],
        **ratings,
        "Departure Delay in Minutes": st.session_state["dep_delay"],
        "Arrival Delay in Minutes": st.session_state["arr_delay"],
    }
    X = make_input(
        st.session_state["gender"],
        st.session_state["customer_type"],
        st.session_state["travel_type"],
        st.session_state["travel_class"],
        numeric_values,
    )

    try:
        proba = dict(zip(model.classes_, model.predict_proba(X)[0]))
        p_sat = float(proba.get("satisfied", 0.0))
        is_sat = p_sat >= 0.5

        if is_sat:
            st.markdown(
                f"""<div class="result good"><h2>😊 Likely Satisfied</h2>
                <p>The model sees a <b>{p_sat * 100:.0f}%</b> chance that this passenger is satisfied.</p></div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="result bad"><h2>😞 Likely Neutral or Dissatisfied</h2>
                <p>The model sees only a <b>{p_sat * 100:.0f}%</b> chance that this passenger is satisfied.</p></div>""",
                unsafe_allow_html=True,
            )

        st.caption(f"Prediction made by: {MODEL_DETAIL}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Satisfied probability", f"{p_sat * 100:.1f}%")
        m2.metric("Neutral / Dissatisfied", f"{(1 - p_sat) * 100:.1f}%")
        m3.metric("Average service rating", f"{np.mean(list(ratings.values())):.1f} / 5")

        st.markdown(
            f'<div class="meter"><div style="width:{p_sat * 100:.0f}%"></div></div>',
            unsafe_allow_html=True,
        )
        st.caption("Meter: left = dissatisfied, right = satisfied")

        st.subheader("🔎 Service snapshot")
        weak = sorted([(n, r) for n, r in ratings.items() if r <= 2], key=lambda x: x[1])
        strong = sorted([(n, r) for n, r in ratings.items() if r >= 4], key=lambda x: -x[1])

        left, right = st.columns(2)
        with left:
            st.markdown("**Needs attention (rated 0 to 2)**")
            if weak:
                st.markdown(
                    "".join(f'<span class="chip">{n}: {r}</span>' for n, r in weak),
                    unsafe_allow_html=True,
                )
            else:
                st.write("Nothing rated poorly. 👍")
        with right:
            st.markdown("**Strengths (rated 4 to 5)**")
            if strong:
                st.markdown(
                    "".join(f'<span class="chip ok">{n}: {r}</span>' for n, r in strong),
                    unsafe_allow_html=True,
                )
            else:
                st.write("No service rated 4 or above.")

        # ---- Ratings chart ----
        st.subheader("📊 Ratings at a glance")
        # Static HTML bars (no zoom/pan, so the page scrolls smoothly on phones)
        rows = []
        for n, r in sorted(ratings.items(), key=lambda x: x[1]):
            color = "#ef473a" if r <= 2 else ("#f7b733" if r == 3 else "#2fd27a")
            rows.append(
                f'<div class="bar-row"><div class="bar-label">{n}</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{r / 5 * 100:.0f}%;background:{color}"></div></div>'
                f'<div class="bar-value">{r}</div></div>'
            )
        st.markdown(f'<div class="bars">{"".join(rows)}</div>', unsafe_allow_html=True)
        st.caption("Sorted from weakest to strongest rating (0 to 5).")

        # ---- What-if analysis ----
        def prob_with(changes):
            """Satisfied probability if some ratings were different."""
            Xw = make_input(
                st.session_state["gender"],
                st.session_state["customer_type"],
                st.session_state["travel_type"],
                st.session_state["travel_class"],
                {**numeric_values, **changes},
            )
            return float(dict(zip(model.classes_, model.predict_proba(Xw)[0])).get("satisfied", 0.0))

        st.subheader("💡 What if services improved?")
        if is_sat and not weak:
            st.write("This passenger is already likely satisfied, so no improvement is needed. 🎉")
        else:
            if weak:
                p_new = prob_with({n: 4 for n, _ in weak})
                w1, w2 = st.columns(2)
                w1.metric(
                    "If every poorly rated service reached 4",
                    f"{p_new * 100:.0f}%",
                    delta=f"{(p_new - p_sat) * 100:+.0f} pts",
                )
                p_best = prob_with({n: 5 for n, r in ratings.items() if r < 5})
                w2.metric(
                    "If every service reached 5",
                    f"{p_best * 100:.0f}%",
                    delta=f"{(p_best - p_sat) * 100:+.0f} pts",
                )
            if not is_sat:
                gains = []
                for n, r in ratings.items():
                    if r < 5:
                        g = prob_with({n: 5}) - p_sat
                        if g > 0:
                            gains.append((g, n))
                gains.sort(reverse=True)
                if gains:
                    st.markdown("**Most effective single improvements (raised to 5):**")
                    st.markdown(
                        "".join(f'<span class="chip ok">{n}: +{g * 100:.0f} pts</span>' for g, n in gains[:4]),
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption(
                        "No single service change would raise the chance on its own. "
                        "Improving several services together works better."
                    )

        # ---- Downloadable report ----
        report = pd.DataFrame([{
            "Gender": st.session_state["gender"],
            "Customer Type": st.session_state["customer_type"],
            "Type of Travel": st.session_state["travel_type"],
            "Class": st.session_state["travel_class"],
            "Age": st.session_state["age"],
            "Flight Distance": st.session_state["distance"],
            "Departure Delay": st.session_state["dep_delay"],
            "Arrival Delay": st.session_state["arr_delay"],
            **ratings,
            "Prediction": "Satisfied" if is_sat else "Neutral or Dissatisfied",
            "Probability Satisfied (%)": round(p_sat * 100, 1),
        }])
        st.download_button(
            "⬇️ Download report (CSV)",
            report.to_csv(index=False),
            file_name="satisfaction_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception as e:
        st.error(f"Prediction error: {type(e).__name__}: {e}")
        st.exception(e)

    st.write("")
    b1, b2 = st.columns(2)
    with b1:
        st.button("← Edit ratings", on_click=go_to, args=(2,), use_container_width=True, key="edit_ratings")
    with b2:
        st.button("🔄 New prediction", on_click=reset_form, type="primary", use_container_width=True, key="new_pred")

st.divider()
st.caption("SkyPulse · Airline Passenger Satisfaction Prediction · Built with Streamlit and scikit-learn")

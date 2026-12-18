
# ============================================================
# ECOSORT AI - COMPLETE STREAMLIT APPLICATION
# DARK 3D ECO NATURE THEME + SCROLLABLE SIDEBAR CHATBOT
# ORIGINAL AI CLASSIFICATION LOGIC PRESERVED
# ============================================================

import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
from datetime import datetime
import json
import hashlib
import sqlite3
import pandas as pd
import uuid

from chatbot_knowledge import get_chatbot_response
from prototype_data import save_pickup_request, get_pickup_requests


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

WEB_DIR = BASE_DIR / "web"
HTML_FILE = WEB_DIR / "welcome.html"

MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "e_waste_mobilenetv2.keras"
CLASS_FILE = MODEL_DIR / "class_names.json"

IMAGE_SIZE = 160

DEFAULT_CLASSES = [
    "Battery",
    "Cable",
    "Keyboard",
    "Laptop",
    "Mobile",
    "Mouse",
    "PCB"
]

st.set_page_config(
    page_title="EcoSort AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. DARK 3D ECO NATURE THEME
# ============================================================

st.markdown("""
<style>

:root {
    --eco-bg: #06100B;
    --eco-sidebar: #07170F;
    --eco-card: rgba(15, 39, 26, 0.82);
    --eco-border: rgba(87, 190, 130, 0.28);
    --eco-green: #38F5A3;
    --eco-text: #F1FFF6;
    --eco-muted: #A9C7B4;
}

html, body, .stApp {
    min-height: 100%;
    background: #06100B !important;
    color: var(--eco-text) !important;
}

.stApp {
    position: relative;
    isolation: isolate;
    overflow-x: hidden;

    background:
        radial-gradient(ellipse at 12% 10%, rgba(19,105,62,.25), transparent 38%),
        radial-gradient(ellipse at 82% 24%, rgba(0,185,112,.13), transparent 34%),
        radial-gradient(ellipse at 50% 100%, rgba(10,75,45,.25), transparent 45%),
        linear-gradient(135deg, #06100B, #091A11 48%, #06110C) !important;

    background-attachment: fixed !important;
}

.stApp::before {
    content: "";
    position: fixed;
    inset: -18%;
    z-index: 0;
    pointer-events: none;

    background:
        radial-gradient(circle at 18% 28%, rgba(41,230,139,.13), transparent 22%),
        radial-gradient(circle at 76% 62%, rgba(20,155,95,.15), transparent 26%),
        radial-gradient(circle at 48% 92%, rgba(95,255,166,.07), transparent 24%);

    filter: blur(24px);
    animation: ecoAurora 20s ease-in-out infinite alternate;
}

.stApp::after {
    content: "";
    position: fixed;
    width: min(38vw, 470px);
    height: min(38vw, 470px);
    min-width: 230px;
    min-height: 230px;
    right: -145px;
    bottom: -170px;
    z-index: 0;
    pointer-events: none;
    border-radius: 50%;

    background:
        radial-gradient(
            circle at 34% 28%,
            rgba(180,255,211,.95) 0%,
            rgba(67,226,139,.78) 5%,
            rgba(13,128,75,.92) 22%,
            rgba(4,55,34,.98) 52%,
            rgba(2,25,16,.25) 68%,
            transparent 72%
        );

    box-shadow:
        0 0 45px rgba(35,230,137,.18),
        0 0 100px rgba(23,174,99,.13);

    animation: ecoPlanetFloat 14s ease-in-out infinite alternate;
}

@keyframes ecoAurora {
    from {
        transform: translate3d(-1.5%, -1%, 0) scale(1);
    }
    to {
        transform: translate3d(1.5%, 1%, 0) scale(1.06);
    }
}

@keyframes ecoPlanetFloat {
    from {
        transform: translate3d(0, 0, 0) rotate(-5deg);
    }
    to {
        transform: translate3d(-18px, -20px, 0) rotate(5deg);
    }
}

[data-testid="stAppViewContainer"] {
    position: relative;
    z-index: 1;
    background: transparent !important;
}

[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: transparent !important;
    color: var(--eco-text) !important;
}

[data-testid="stMainBlockContainer"] {
    position: relative;
    z-index: 1;
}

[data-testid="stHeader"] {
    background: rgba(5,17,10,.76) !important;
    backdrop-filter: blur(14px);
}

/* SIDEBAR SCROLLING FIX */

[data-testid="stSidebar"] {
    position: relative;
    isolation: isolate;

    /* Important: do not hide sidebar overflow */
    overflow: visible !important;

    z-index: 3;

    background:
        radial-gradient(ellipse at 18% 12%, rgba(0,214,126,.16), transparent 34%),
        radial-gradient(ellipse at 88% 78%, rgba(33,170,104,.17), transparent 38%),
        linear-gradient(180deg, rgba(5,24,14,.98), rgba(7,29,18,.96)) !important;

    border-right: 1px solid var(--eco-border) !important;
    backdrop-filter: blur(18px);
}

/* Allow the sidebar content to scroll vertically */

[data-testid="stSidebar"] > div:first-child {
    height: 100vh !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    scrollbar-width: thin;
    scrollbar-color: #20B879 #07170F;
}

/* Sidebar scrollbar for Chrome and Edge */

[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar {
    width: 7px;
}

[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-track {
    background: #07170F;
}

[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb {
    background: #20B879;
    border-radius: 10px;
}

/* Sidebar planet */

[data-testid="stSidebar"]::before {
    content: "";
    position: absolute;
    width: 270px;
    height: 270px;
    right: -155px;
    bottom: 5%;
    z-index: -1;
    pointer-events: none;
    border-radius: 50%;

    background:
        radial-gradient(
            circle at 32% 28%,
            rgba(174,255,205,.82) 0%,
            rgba(50,220,130,.62) 7%,
            rgba(10,119,68,.78) 25%,
            rgba(3,48,28,.94) 54%,
            transparent 72%
        );

    box-shadow:
        0 0 48px rgba(42,240,145,.22),
        0 0 100px rgba(17,170,98,.16);

    animation: ecoPlanetFloat 14s ease-in-out infinite alternate;
}

[data-testid="stSidebar"] > div {
    position: relative;
    z-index: 1;
    background: transparent !important;
}

[data-testid="stSidebar"] * {
    color: var(--eco-text);
}

h1, h2, h3, h4, h5, h6 {
    color: var(--eco-text) !important;
    letter-spacing: -.025em;
}

p, label, li, .stMarkdown,
[data-testid="stCaptionContainer"] {
    color: #C1D8C9;
}

[data-testid="stCaptionContainer"] {
    color: var(--eco-muted) !important;
}

[data-testid="stMetric"] {
    background: var(--eco-card) !important;
    border: 1px solid var(--eco-border) !important;
    border-radius: 16px !important;
    padding: 16px !important;
}

[data-testid="stMetricLabel"] {
    color: var(--eco-muted) !important;
}

[data-testid="stMetricValue"] {
    color: var(--eco-green) !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(110deg, #00B879, #00E096) !important;
    color: #06120C !important;
    border: 1px solid #00E096 !important;
    border-radius: 11px !important;
    font-weight: 700 !important;
    min-height: 43px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #00F0A0 !important;
    color: #06120C !important;
    border-color: #00F0A0 !important;
    transform: translateY(-2px);
}

[data-testid="stFileUploader"] {
    background: var(--eco-card) !important;
    border: 1px dashed #00A86B !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploader"] section {
    background: transparent !important;
}

[data-testid="stFileUploader"] * {
    color: var(--eco-text) !important;
}

[data-testid="stExpander"] {
    background: var(--eco-card) !important;
    border: 1px solid var(--eco-border) !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {
    background: var(--eco-card) !important;
    color: var(--eco-text) !important;
}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input {
    background: var(--eco-card) !important;
    color: var(--eco-text) !important;
    border: 1px solid #365443 !important;
    border-radius: 10px !important;
}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: #82978A !important;
}

[data-baseweb="select"] > div {
    background: var(--eco-card) !important;
    border-color: #365443 !important;
    color: var(--eco-text) !important;
}

[data-testid="stChatMessage"] {
    background: var(--eco-card) !important;
    border: 1px solid var(--eco-border) !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] {
    background: var(--eco-card) !important;
    border: 1px solid #365443 !important;
}

[data-testid="stChatInput"] textarea {
    background: var(--eco-card) !important;
    color: var(--eco-text) !important;
}

.stProgress > div > div > div {
    background: var(--eco-green) !important;
}

hr {
    border-color: var(--eco-border) !important;
}

a {
    color: var(--eco-green) !important;
}

[data-testid="stDataFrame"] {
    background: var(--eco-card) !important;
}

[data-testid="stAlert"] {
    border-radius: 12px !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. E-WASTE INFORMATION
# ============================================================

E_WASTE = {
    "Battery": {
        "icon": "🔋",
        "description": "Electronic batteries and energy storage devices.",
        "destination": "Authorized battery collection centre",
        "tips": [
            "Keep batteries away from heat.",
            "Do not place batteries in regular waste.",
            "Avoid damaging batteries.",
            "Use authorized battery collection points."
        ]
    },
    "Cable": {
        "icon": "🔌",
        "description": "Electronic cables containing recyclable materials.",
        "destination": "Electronic cable recycling centre",
        "tips": [
            "Collect unwanted cables separately.",
            "Never burn cables.",
            "Keep cables dry.",
            "Send them to an authorized recycler."
        ]
    },
    "Keyboard": {
        "icon": "⌨️",
        "description": "Computer keyboards containing electronic components.",
        "destination": "E-waste collection centre",
        "tips": [
            "Remove batteries if applicable.",
            "Keep keyboards separate.",
            "Avoid unnecessary dismantling.",
            "Use authorized collection services."
        ]
    },
    "Laptop": {
        "icon": "💻",
        "description": "Computers containing reusable electronic components.",
        "destination": "Computer recycling facility",
        "tips": [
            "Back up important data.",
            "Sign out of personal accounts.",
            "Erase personal information.",
            "Use an authorized recycler."
        ]
    },
    "Mobile": {
        "icon": "📱",
        "description": "Mobile phones containing recyclable electronics.",
        "destination": "Mobile recycling centre",
        "tips": [
            "Back up important information.",
            "Remove SIM and memory cards.",
            "Erase personal information.",
            "Use an authorized collection point."
        ]
    },
    "Mouse": {
        "icon": "🖱️",
        "description": "Computer pointing devices containing electronics.",
        "destination": "E-waste collection centre",
        "tips": [
            "Remove batteries if applicable.",
            "Keep separate from household waste.",
            "Avoid damaging components.",
            "Use authorized recycling services."
        ]
    },
    "PCB": {
        "icon": "🔧",
        "description": "Printed Circuit Boards containing electronic components.",
        "destination": "Authorized PCB recycling facility",
        "tips": [
            "Handle damaged boards carefully.",
            "Never burn circuit boards.",
            "Keep them separate.",
            "Use authorized PCB recycling."
        ]
    }
}


# ============================================================
# 4. SESSION STATE
# ============================================================

defaults = {
    "page": "Welcome",
    "logged_in": False,
    "username": "",
    "email": "",
    "history": [],
    "last_prediction": None,
    "uploaded_signature": None,
    "chat_messages": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 5. LOAD CLASS NAMES
# ============================================================

@st.cache_data
def load_class_names():

    if not CLASS_FILE.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_FILE}"
        )

    with open(CLASS_FILE, "r", encoding="utf-8") as file:
        names = json.load(file)

    if not isinstance(names, list):
        raise ValueError("class_names.json must contain a list.")

    return names


try:
    CLASS_NAMES = load_class_names()
except Exception as error:
    CLASS_NAMES = DEFAULT_CLASSES
    st.error(f"Class names loading problem: {error}")


# ============================================================
# 6. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )


# ============================================================
# 7. VERIFY MODEL
# ============================================================

def verify_model(model):

    output_count = model.output_shape[-1]

    if output_count != len(CLASS_NAMES):
        raise ValueError(
            f"Model outputs: {output_count}, "
            f"Class names: {len(CLASS_NAMES)}"
        )

    if len(CLASS_NAMES) != len(set(CLASS_NAMES)):
        raise ValueError("Duplicate category names detected.")

    if set(CLASS_NAMES) != set(DEFAULT_CLASSES):
        raise ValueError(
            "Category names do not match the expected classes."
        )


# ============================================================
# 8. IMAGE PREDICTION
# ORIGINAL CLASSIFICATION LOGIC PRESERVED
# ============================================================

def predict_image(image, model):

    image = image.convert("RGB")

    original_width, original_height = image.size

    input_shape = model.input_shape

    height = input_shape[1] or IMAGE_SIZE
    width = input_shape[2] or IMAGE_SIZE

    image = image.resize(
        (width, height),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # IMPORTANT:
    # preprocess_input is already included inside the model.
    # Do not divide by 255 or preprocess a second time.

    predictions = model.predict(
        image_array,
        verbose=0
    )

    probabilities = np.asarray(
        predictions[0],
        dtype=np.float64
    ).flatten()

    if len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            "Prediction output and class names do not match."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Invalid prediction values.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Invalid probability values.")

    if not np.isclose(
        np.sum(probabilities),
        1.0,
        atol=0.01
    ):
        raise ValueError(
            "Prediction probabilities do not sum to 1."
        )

    predicted_index = int(np.argmax(probabilities))

    category = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index] * 100
    )

    debug_information = {
        "original_width": original_width,
        "original_height": original_height,
        "model_width": width,
        "model_height": height,
        "resizing_method": "BILINEAR",
        "input_minimum": float(image_array.min()),
        "input_maximum": float(image_array.max())
    }

    return (
        category,
        confidence,
        probabilities,
        debug_information
    )


# ============================================================
# 9. RECYCLING GUIDE
# ============================================================

def recycling_guide(category):

    data = E_WASTE.get(category)

    if not data:
        st.warning("No recycling information available.")
        return

    st.subheader(
        f"{data['icon']} {category} Recycling Guide"
    )

    st.write(data["description"])

    for tip in data["tips"]:
        st.markdown(f"- {tip}")

    st.success(
        f"Recommended destination: {data['destination']}"
    )


# ============================================================
# 10. WELCOME PAGE - ORIGINAL 3D EARTH
# ============================================================

def welcome_page():

    st.markdown("""
    <style>
    [data-testid="stMainBlockContainer"] {
        padding-top: 0rem;
        padding-bottom: 1rem;
        max-width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

    if not HTML_FILE.exists():
        st.error("welcome.html not found.")
        st.code(str(HTML_FILE))
        return

    with open(HTML_FILE, "r", encoding="utf-8") as file:
        html_code = file.read()

    html_code = html_code.replace(
        '<button class="start-btn" onclick="enterApplication()">',
        '<button class="start-btn" style="display:none;" disabled>'
    )

    extra_css = """
    <style>
    html, body {
        width: 100% !important;
        height: 100% !important;
        min-height: 760px !important;
        margin: 0 !important;
        overflow-x: hidden !important;
        background: #080D0B !important;
    }

    body, .main {
        background: #080D0B !important;
        color: #F1F5F2 !important;
    }

    .hero {
        width: 100% !important;
        min-height: 760px !important;
        background: #080D0B !important;
    }

    .earth-area {
        height: 760px !important;
        min-height: 760px !important;
    }

    #earth-container {
        display: block !important;
        width: 100% !important;
        height: 100% !important;
    }

    .start-btn {
        display: none !important;
    }
    </style>
    """

    html_code = html_code.replace(
        "</head>",
        extra_css + "\n</head>"
    )

    components.html(
        html_code,
        height=780,
        scrolling=False
    )

    st.markdown("""
    <div style="
        text-align:center;
        color:#00E096;
        font-size:13px;
        letter-spacing:2px;
        margin-top:5px;">
        WELCOME TO THE FUTURE OF SMART RECYCLING
    </div>
    """, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 2, 1])

    with center:
        if st.button(
            "🚀 GET STARTED",
            type="primary",
            use_container_width=True,
            key="welcome_get_started"
        ):
            st.session_state.page = "Login"
            st.rerun()


# ============================================================
# 11. LOGIN PAGE
# ============================================================

def login_page():

    left, right = st.columns(
        [1, 1],
        gap="large"
    )

    with left:

        st.title("♻️ EcoSort AI")
        st.header("Welcome Back!")

        st.write(
            "Your journey towards intelligent recycling starts here."
        )

        st.markdown("""
        ### 🌍 Protect Our Planet

        - AI-powered e-waste identification
        - Seven electronic waste categories
        - Smart recycling recommendations
        - Interactive AI dashboard
        """)

    with right:

        with st.container(border=True):

            st.subheader("🔐 User Login")

            with st.form("login_form"):

                username = st.text_input(
                    "Full Name",
                    placeholder="Enter your name"
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="example@email.com"
                )

                password = st.text_input(
                    "Password",
                    type="password"
                )

                submit = st.form_submit_button(
                    "Login →",
                    type="primary",
                    use_container_width=True
                )

                if submit:

                    if not username.strip():
                        st.error("Please enter your name.")

                    elif "@" not in email or "." not in email:
                        st.error("Enter a valid email.")

                    elif not password:
                        st.error("Please enter your password.")

                    else:
                        st.session_state.username = username.strip()
                        st.session_state.email = email.strip()
                        st.session_state.logged_in = True
                        st.session_state.page = "Dashboard"
                        st.rerun()

    if st.button("← Back to Welcome"):
        st.session_state.page = "Welcome"
        st.rerun()


# ============================================================
# 12. SIDEBAR - NAVIGATION + CHATBOT
# CHATBOT EXISTS ONLY IN SIDEBAR
# ============================================================

def sidebar():

    with st.sidebar:

        st.title("♻️ EcoSort AI")

        st.caption("SMART E-WASTE MANAGEMENT")

        st.divider()

        st.write(f"👤 {st.session_state.username}")

        st.caption(st.session_state.email)

        st.divider()

        pages = [
            ("🏠 Dashboard", "Dashboard"),
            ("🔍 AI Classification", "Classification"),
            ("📜 Prediction History", "History"),
            ("♻️ Recycling Guide", "Recycling"),
            ("🚚 Pickup Scheduling", "Pickup"),
            ("📍 Recycler Locations", "Locations"),
            ("💰 Scrap Price Dashboard", "Prices"),
            ("📄 Recycling Certificate", "Certificate"),
            ("🌱 About Project", "About"),
            ("⚙️ Settings", "Settings")
        ]

        for label, page in pages:

            if st.button(
                label,
                use_container_width=True,
                key=f"nav_{page}"
            ):
                st.session_state.page = page
                st.rerun()

        st.divider()

        # SIDEBAR CHATBOT

        with st.expander(
            "🤖 EcoSort AI Chatbot",
            expanded=False
        ):

            st.caption(
                "Ask about e-waste and safe recycling. "
                "No API required."
            )

            if not st.session_state.chat_messages:
                st.markdown(
                    "**Assistant:** Hello! Ask me about batteries, "
                    "cables, laptops, mobiles, keyboards, mice, "
                    "PCBs or recycling."
                )

            for message in st.session_state.chat_messages[-6:]:

                if message["role"] == "user":
                    st.markdown(
                        f"**You:** {message['content']}"
                    )
                else:
                    st.markdown(
                        f"**Assistant:** {message['content']}"
                    )

            with st.form(
                "sidebar_chat_form",
                clear_on_submit=True
            ):

                sidebar_prompt = st.text_input(
                    "Your question",
                    placeholder="Ask EcoSort AI...",
                    label_visibility="collapsed"
                )

                send_sidebar_message = st.form_submit_button(
                    "Send message ➤",
                    use_container_width=True
                )

            if send_sidebar_message:

                if sidebar_prompt.strip():

                    st.session_state.chat_messages.append({
                        "role": "user",
                        "content": sidebar_prompt.strip()
                    })

                    sidebar_answer = get_chatbot_response(
                        sidebar_prompt.strip()
                    )

                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": sidebar_answer
                    })

                    st.rerun()

            if st.session_state.chat_messages:

                if st.button(
                    "🗑️ Clear Chat",
                    key="sidebar_clear_chat",
                    use_container_width=True
                ):
                    st.session_state.chat_messages = []
                    st.rerun()

        st.divider()

        if st.button(
            "🚪 Logout",
            use_container_width=True
        ):
            st.session_state.logged_in = False
            st.session_state.page = "Welcome"
            st.session_state.chat_messages = []
            st.rerun()


# ============================================================
# 13. DASHBOARD
# NO CHATBOT ON DASHBOARD
# ============================================================

def dashboard_page():

    st.title(
        f"Welcome, {st.session_state.username}! 👋"
    )

    st.caption(
        "Your intelligent e-waste management dashboard."
    )

    history = st.session_state.history

    total = len(history)

    average = (
        np.mean([
            item["confidence"]
            for item in history
        ])
        if history else 0
    )

    categories = len(set(
        item["category"]
        for item in history
    ))

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Predictions", total)
    c2.metric("Average Confidence", f"{average:.2f}%")
    c3.metric("Categories Identified", f"{categories}/7")

    st.divider()

    st.subheader("🌱 Supported E-Waste Categories")

    columns = st.columns(4)

    for index, (name, data) in enumerate(E_WASTE.items()):

        with columns[index % 4]:

            with st.container(border=True):

                st.subheader(data["icon"])
                st.write(f"**{name}**")
                st.caption(data["description"])

    st.divider()

    if st.button(
        "🚀 Start AI Classification",
        type="primary",
        use_container_width=True
    ):
        st.session_state.page = "Classification"
        st.rerun()

    if history:

        st.subheader("Recent Predictions")

        for item in reversed(history[-5:]):

            with st.container(border=True):

                st.write(f"**{item['category']}**")

                st.caption(
                    f"{item['confidence']:.2f}% | {item['time']}"
                )


# ============================================================
# 14. AI CLASSIFICATION
# ============================================================

def classification_page():

    st.title("🔍 AI E-Waste Classification")

    st.caption(
        "Upload an image to identify its electronic waste category."
    )

    uploaded_file = st.file_uploader(
        "Upload E-Waste Image",
        type=["jpg", "jpeg", "png"],
        key="ewaste_uploader"
    )

    if uploaded_file is None:

        st.info(
            "Upload a clear image of a battery, cable, laptop, "
            "mobile, keyboard, mouse or PCB."
        )

        st.session_state.last_prediction = None
        st.session_state.uploaded_signature = None
        return

    image_bytes = uploaded_file.getvalue()

    signature = hashlib.sha256(
        image_bytes
    ).hexdigest()

    if signature != st.session_state.uploaded_signature:
        st.session_state.uploaded_signature = signature
        st.session_state.last_prediction = None

    try:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        with left:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"Original image dimensions: "
                f"{image.width} × {image.height}"
            )

        with right:

            st.subheader("AI Analysis")

            st.write("Your image is ready.")

            if st.button(
                "🚀 Classify Image",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("AI is analyzing the image..."):

                    model = load_model()
                    verify_model(model)

                    (
                        category,
                        confidence,
                        probabilities,
                        debug_information
                    ) = predict_image(image, model)

                    result = {
                        "category": category,
                        "confidence": confidence,
                        "probabilities": probabilities.tolist(),
                        "debug": debug_information,
                        "time": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        )
                    }

                    st.session_state.last_prediction = result

                    st.session_state.history.append({
                        "category": category,
                        "confidence": confidence,
                        "time": result["time"]
                    })

        result = st.session_state.last_prediction

        if result:

            st.divider()

            st.subheader("🎯 Prediction Result")

            c1, c2 = st.columns(2)

            c1.metric(
                "Detected Category",
                result["category"]
            )

            c2.metric(
                "Model Score",
                f"{result['confidence']:.2f}%"
            )

            if result["confidence"] < 60:
                st.warning(
                    "Low-confidence prediction. "
                    "Please verify the detected category."
                )

            elif result["confidence"] < 80:
                st.info(
                    "Moderate-confidence prediction. "
                    "Please verify the result."
                )

            else:
                st.success(
                    "The model produced a high prediction score."
                )

            st.caption(
                "Prediction scores are model outputs, "
                "not guaranteed accuracy."
            )

            st.subheader("📊 Prediction Probabilities")

            probability_data = {
                name: probability * 100
                for name, probability in zip(
                    CLASS_NAMES,
                    result["probabilities"]
                )
            }

            sorted_probabilities = sorted(
                probability_data.items(),
                key=lambda item: item[1],
                reverse=True
            )

            st.bar_chart(probability_data)

            st.subheader("Detailed Results")

            for name, probability in sorted_probabilities:

                st.write(
                    f"**{name}: {probability:.2f}%**"
                )

                st.progress(
                    float(probability / 100)
                )

            with st.expander("🔧 Image Processing Details"):

                debug = result["debug"]

                st.write(
                    "Original image:",
                    f"{debug['original_width']} × "
                    f"{debug['original_height']}"
                )

                st.write(
                    "Model image:",
                    f"{debug['model_width']} × "
                    f"{debug['model_height']}"
                )

                st.write(
                    "Resizing method:",
                    debug["resizing_method"]
                )

                st.write(
                    "Input minimum:",
                    debug["input_minimum"]
                )

                st.write(
                    "Input maximum:",
                    debug["input_maximum"]
                )

            st.divider()

            recycling_guide(result["category"])

    except Exception as error:

        st.error("Image classification failed.")

        with st.expander("Technical Error"):
            st.code(str(error))


# ============================================================
# 15. HISTORY
# ============================================================

def history_page():

    st.title("📜 Prediction History")

    history = st.session_state.history

    if not history:
        st.info("No prediction history available.")
        return

    st.metric("Total Predictions", len(history))

    for index, item in enumerate(
        reversed(history),
        start=1
    ):

        with st.container(border=True):

            st.write(
                f"**{index}. {item['category']}**"
            )

            st.write(
                f"Confidence: {item['confidence']:.2f}%"
            )

            st.caption(item["time"])

    if st.button("🗑️ Clear History"):

        st.session_state.history = []
        st.session_state.last_prediction = None
        st.rerun()


# ============================================================
# 16. RECYCLING
# ============================================================

def recycling_page():

    st.title("♻️ Smart Recycling Guide")

    for category, data in E_WASTE.items():

        with st.expander(
            f"{data['icon']} {category}"
        ):

            st.write(data["description"])

            for tip in data["tips"]:
                st.markdown(f"- {tip}")

            st.success(data["destination"])


# ============================================================
# 17. PICKUP SCHEDULING
# ============================================================

def pickup_page():

    st.title("🚚 E-Waste Pickup Scheduling")

    st.write(
        "Submit and view local demo collection requests."
    )

    st.warning(
        "College Project Prototype: requests are saved in the local database. "
        "This does not book or arrange a real-world pickup."
    )

    with st.form("pickup_request_form"):

        st.subheader("Contact Information")

        name = st.text_input(
            "Full Name",
            value=st.session_state.username
        )

        email = st.text_input(
            "Email Address",
            value=st.session_state.email
        )

        phone = st.text_input(
            "Mobile Number",
            placeholder="Enter 10-digit mobile number"
        )

        address = st.text_area(
            "Pickup Address",
            placeholder="Enter your pickup address"
        )

        st.divider()

        st.subheader("E-Waste Details")

        item_category = st.selectbox(
            "Select E-Waste Category",
            DEFAULT_CLASSES
        )

        quantity = st.number_input(
            "Quantity (number of items)",
            min_value=1,
            max_value=100,
            value=1,
            step=1
        )

        notes = st.text_area(
            "Additional Information",
            placeholder="Optional details"
        )

        st.divider()

        st.subheader("Preferred Pickup Schedule")

        pickup_date = st.date_input(
            "Preferred Date",
            min_value=datetime.now().date(),
            value=datetime.now().date()
        )

        pickup_time = st.selectbox(
            "Preferred Time",
            [
                "09:00 AM - 11:00 AM",
                "11:00 AM - 01:00 PM",
                "02:00 PM - 04:00 PM",
                "04:00 PM - 06:00 PM"
            ]
        )

        submitted = st.form_submit_button(
            "📩 Submit Pickup Request",
            use_container_width=True
        )

        if submitted:

            clean_phone = phone.strip()

            if not name.strip():
                st.error("Please enter your name.")

            elif "@" not in email or "." not in email:
                st.error("Please enter a valid email address.")

            elif not clean_phone.isdigit() or len(clean_phone) != 10:
                st.error("Enter a valid 10-digit mobile number.")

            elif not address.strip():
                st.error("Please enter your pickup address.")

            else:

                request_data = {
                    "name": name.strip(),
                    "email": email.strip(),
                    "phone": clean_phone,
                    "address": address.strip(),
                    "item_category": item_category,
                    "quantity": int(quantity),
                    "pickup_date": pickup_date.isoformat(),
                    "pickup_time": pickup_time,
                    "notes": notes.strip()
                }

                try:

                    request_code = save_pickup_request(
                        request_data
                    )

                    st.success(
                        "Your demo pickup request has been saved!"
                    )

                    st.code(request_code, language="text")

                    st.info(
                        "Keep this request ID for your project demonstration."
                    )

                except Exception as error:

                    st.error(
                        f"Unable to save request: {error}"
                    )

    st.divider()

    st.subheader("📋 Saved Pickup Requests")

    try:

        requests = get_pickup_requests()

        if requests:

            st.caption(
                f"Total demo requests: {len(requests)}"
            )

            for request in requests:

                with st.expander(
                    f"{request['request_code']} | "
                    f"{request['item_category']}"
                ):

                    st.write(f"**Name:** {request['name']}")
                    st.write(f"**Email:** {request['email']}")
                    st.write(f"**Phone:** {request['phone']}")
                    st.write(f"**Address:** {request['address']}")
                    st.write(f"**Quantity:** {request['quantity']}")
                    st.write(f"**Date:** {request['pickup_date']}")
                    st.write(f"**Preferred Time:** {request['pickup_time']}")
                    st.write(f"**Status:** {request['status']}")

        else:
            st.info(
                "No pickup requests have been submitted yet."
            )

    except Exception as error:

        st.error(
            f"Unable to load saved requests: {error}"
        )


# ============================================================
# 18. RECYCLER LOCATION MAP - DEMO MARKERS ONLY
# ============================================================

def recycler_locations_page():

    st.title("📍 Recycler Location Map")

    st.write(
        "Explore sample map markers for the EcoSort AI college prototype."
    )

    st.warning(
        "Demo only: these are illustrative map points around Ahmedabad, "
        "not verified recycler businesses or confirmed collection centres. "
        "Contact an authorized e-waste recycler before handing over devices."
    )

    demo_places = pd.DataFrame([
        {
            "name": "Sample Point A (Demo)",
            "area": "West Ahmedabad (illustrative)",
            "lat": 23.0396,
            "lon": 72.5140
        },
        {
            "name": "Sample Point B (Demo)",
            "area": "Central Ahmedabad (illustrative)",
            "lat": 23.0270,
            "lon": 72.5870
        },
        {
            "name": "Sample Point C (Demo)",
            "area": "East Ahmedabad (illustrative)",
            "lat": 23.0250,
            "lon": 72.6500
        },
    ])

    st.map(
        demo_places.rename(
            columns={
                "lat": "latitude",
                "lon": "longitude"
            }
        ),
        latitude="latitude",
        longitude="longitude"
    )

    st.subheader("Illustrative map points")

    for _, place in demo_places.iterrows():

        with st.container(border=True):

            st.write(f"**{place['name']}**")
            st.caption(place["area"])

            st.caption(
                f"Coordinates: {place['lat']:.4f}, "
                f"{place['lon']:.4f}"
            )

    st.info(
        "For a real deployment, replace these sample points with verified "
        "recycler records, addresses, contact details and consented location data."
    )


# ============================================================
# 19. SCRAP PRICE DASHBOARD - ILLUSTRATIVE VALUES
# ============================================================

def scrap_prices_page():

    st.title("💰 E-Waste Scrap Price Dashboard")

    st.write(
        "Compare illustrative sample rates and calculate an example estimate."
    )

    st.warning(
        "Sample prices for demonstration only. They are not live market quotes, "
        "not guaranteed offers, and may differ by material quality, location and recycler."
    )

    price_rows = [
        {
            "Material": "Mixed electronic boards",
            "Sample rate (₹/kg)": 180
        },
        {
            "Material": "Copper-rich cable scrap",
            "Sample rate (₹/kg)": 320
        },
        {
            "Material": "Mixed computer peripherals",
            "Sample rate (₹/kg)": 45
        },
        {
            "Material": "Mixed small electronics",
            "Sample rate (₹/kg)": 65
        },
        {
            "Material": "Battery waste",
            "Sample rate (₹/kg)": 25
        },
    ]

    st.caption(
        f"Prototype sample table • Displayed on "
        f"{datetime.now().strftime('%d %b %Y, %I:%M %p')}"
    )

    st.dataframe(
        pd.DataFrame(price_rows),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Estimate a sample value")

    material = st.selectbox(
        "Choose material",
        [row["Material"] for row in price_rows]
    )

    weight = st.number_input(
        "Approximate weight (kg)",
        min_value=0.1,
        max_value=500.0,
        value=1.0,
        step=0.1
    )

    rate = next(
        row["Sample rate (₹/kg)"]
        for row in price_rows
        if row["Material"] == material
    )

    estimate = rate * weight

    c1, c2 = st.columns(2)

    c1.metric(
        "Illustrative rate",
        f"₹{rate:,.0f}/kg"
    )

    c2.metric(
        "Example estimate",
        f"₹{estimate:,.2f}"
    )

    st.caption(
        "Actual recycler quotations may be lower, higher, or unavailable. "
        "Confirm directly with an authorized recycler."
    )


# ============================================================
# 20. DEMO CERTIFICATE STORAGE
# ============================================================

CERTIFICATE_DB = BASE_DIR / "data" / "ecosort_certificates.db"


def init_certificate_db():

    CERTIFICATE_DB.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with sqlite3.connect(CERTIFICATE_DB) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS demo_certificates (
                certificate_id TEXT PRIMARY KEY,
                person_name TEXT NOT NULL,
                item_category TEXT NOT NULL,
                weight_kg REAL NOT NULL,
                created_at TEXT NOT NULL,
                note TEXT
            )
        """)


def create_demo_certificate(
    person_name,
    item_category,
    weight_kg,
    note
):

    init_certificate_db()

    certificate_id = (
        "ECO-DEMO-" + uuid.uuid4().hex[:8].upper()
    )

    created_at = datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )

    with sqlite3.connect(CERTIFICATE_DB) as connection:

        connection.execute(
            "INSERT INTO demo_certificates VALUES (?, ?, ?, ?, ?, ?)",
            (
                certificate_id,
                person_name,
                item_category,
                float(weight_kg),
                created_at,
                note
            )
        )

    return {
        "certificate_id": certificate_id,
        "person_name": person_name,
        "item_category": item_category,
        "weight_kg": float(weight_kg),
        "created_at": created_at,
        "note": note
    }


def get_demo_certificates():

    init_certificate_db()

    with sqlite3.connect(CERTIFICATE_DB) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute(
            "SELECT * FROM demo_certificates ORDER BY rowid DESC"
        ).fetchall()

    return [dict(row) for row in rows]



# ============================================================
# ECOSORT AI - CREATIVE PDF CERTIFICATE
# ============================================================

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen import canvas
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.utils import ImageReader
import io


CERTIFICATE_DB = BASE_DIR / "data" / "ecosort_certificates.db"


def init_certificate_db():
    CERTIFICATE_DB.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(CERTIFICATE_DB) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS demo_certificates (
                certificate_id TEXT PRIMARY KEY,
                person_name TEXT NOT NULL,
                item_category TEXT NOT NULL,
                weight_kg REAL NOT NULL,
                created_at TEXT NOT NULL,
                note TEXT
            )
        """)


def create_demo_certificate(person_name, item_category, weight_kg, note):
    init_certificate_db()

    certificate_id = "ECO-DEMO-" + uuid.uuid4().hex[:8].upper()
    created_at = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

    with sqlite3.connect(CERTIFICATE_DB) as connection:
        connection.execute(
            """INSERT INTO demo_certificates
            VALUES (?, ?, ?, ?, ?, ?)""",
            (
                certificate_id,
                person_name,
                item_category,
                float(weight_kg),
                created_at,
                note
            )
        )

    return {
        "certificate_id": certificate_id,
        "person_name": person_name,
        "item_category": item_category,
        "weight_kg": float(weight_kg),
        "created_at": created_at,
        "note": note
    }


def get_demo_certificates():
    init_certificate_db()

    with sqlite3.connect(CERTIFICATE_DB) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM demo_certificates ORDER BY rowid DESC"
        ).fetchall()

    return [dict(row) for row in rows]


# ------------------------------------------------------------
# CREATE DESIGNED PDF CERTIFICATE
# ------------------------------------------------------------

def generate_certificate_pdf(record):

    buffer = io.BytesIO()

    width, height = landscape(A4)

    pdf = canvas.Canvas(
        buffer,
        pagesize=landscape(A4)
    )

    # Background
    pdf.setFillColor(HexColor("#071B13"))
    pdf.rect(0, 0, width, height, fill=1, stroke=0)

    # Outer gold border
    pdf.setStrokeColor(HexColor("#D9B65D"))
    pdf.setLineWidth(5)
    pdf.rect(18, 18, width - 36, height - 36)

    # Inner green border
    pdf.setStrokeColor(HexColor("#39D98A"))
    pdf.setLineWidth(1.5)
    pdf.rect(28, 28, width - 56, height - 56)

    # Decorative corner circles
    pdf.setFillColor(HexColor("#123D29"))

    for x, y in [
        (45, 45),
        (width - 45, 45),
        (45, height - 45),
        (width - 45, height - 45)
    ]:
        pdf.circle(x, y, 13, fill=1, stroke=0)

    # Top brand
    pdf.setFillColor(HexColor("#43E69A"))
    pdf.setFont("Helvetica-Bold", 19)
    pdf.drawCentredString(
        width / 2,
        height - 68,
        "♻ ECOSORT AI"
    )

    pdf.setFillColor(HexColor("#D9B65D"))
    pdf.setFont("Helvetica", 10)
    pdf.drawCentredString(
        width / 2,
        height - 88,
        "SMART E-WASTE MANAGEMENT SYSTEM"
    )

    # Certificate heading
    pdf.setFillColor(HexColor("#F2D78A"))
    pdf.setFont("Helvetica-Bold", 30)
    pdf.drawCentredString(
        width / 2,
        height - 145,
        "CERTIFICATE OF PARTICIPATION"
    )

    # Subtitle
    pdf.setFillColor(white)
    pdf.setFont("Helvetica", 12)
    pdf.drawCentredString(
        width / 2,
        height - 175,
        "SUSTAINABILITY & RESPONSIBLE E-WASTE INITIATIVE"
    )

    # Decorative divider
    pdf.setStrokeColor(HexColor("#D9B65D"))
    pdf.setLineWidth(1)
    pdf.line(105, height - 193, width - 105, height - 193)

    # Recipient text
    pdf.setFillColor(HexColor("#B8D9C5"))
    pdf.setFont("Helvetica", 12)
    pdf.drawCentredString(
        width / 2,
        height - 235,
        "THIS DEMO CERTIFICATE IS CREATED FOR"
    )

    # Recipient name
    pdf.setFillColor(HexColor("#FFFFFF"))
    pdf.setFont("Helvetica-Bold", 27)

    name = record["person_name"][:45]

    pdf.drawCentredString(
        width / 2,
        height - 275,
        name
    )

    # Underline
    pdf.setStrokeColor(HexColor("#43E69A"))
    pdf.line(
        width / 2 - 150,
        height - 284,
        width / 2 + 150,
        height - 284
    )

    # Description
    pdf.setFillColor(HexColor("#C5DCCB"))
    pdf.setFont("Helvetica", 12)

    pdf.drawCentredString(
        width / 2,
        height - 320,
        "For participating in the EcoSort AI e-waste management demonstration."
    )

    # Details
    pdf.setFillColor(HexColor("#43E69A"))
    pdf.setFont("Helvetica-Bold", 13)

    pdf.drawCentredString(
        width / 2,
        height - 355,
        f"Category: {record['item_category']}"
    )

    pdf.setFillColor(white)
    pdf.setFont("Helvetica", 12)

    pdf.drawCentredString(
        width / 2,
        height - 380,
        f"Recorded demonstration weight: {record['weight_kg']:.2f} kg"
    )

    # Certificate ID
    pdf.setFillColor(HexColor("#D9B65D"))
    pdf.setFont("Helvetica-Bold", 10)

    pdf.drawCentredString(
        width / 2,
        105,
        f"CERTIFICATE ID: {record['certificate_id']}"
    )

    # Date
    pdf.setFillColor(white)
    pdf.setFont("Helvetica", 10)

    pdf.drawCentredString(
        width / 2,
        87,
        f"Generated on: {record['created_at']}"
    )

    # Disclaimer
    pdf.setFillColor(HexColor("#FFCE82"))
    pdf.setFont("Helvetica-Bold", 9)

    pdf.drawCentredString(
        width / 2,
        60,
        "DEMO CERTIFICATE - NOT OFFICIAL PROOF OF COLLECTION OR RECYCLING"
    )

    pdf.save()

    buffer.seek(0)

    return buffer.getvalue()


# ------------------------------------------------------------
# CERTIFICATE PAGE
# ------------------------------------------------------------

def certificate_page():

    st.title("🏆 EcoSort AI Creative Certificate")

    st.markdown(
        "Create a premium sustainability-themed PDF certificate "
        "for your college project demonstration."
    )

    st.warning(
        "This is a demonstration certificate only. "
        "It does not verify actual collection or recycling."
    )

    with st.form("creative_certificate_form"):

        st.subheader("Recipient Details")

        person = st.text_input(
            "Recipient Name",
            value=st.session_state.get("username", "")
        )

        category = st.selectbox(
            "E-Waste Category",
            DEFAULT_CLASSES
        )

        weight = st.number_input(
            "Recorded Demonstration Weight (kg)",
            min_value=0.1,
            max_value=500.0,
            value=1.0,
            step=0.1
        )

        note = st.text_area(
            "Additional Notes",
            placeholder="Optional project demonstration details"
        )

        generate = st.form_submit_button(
            "✨ Generate Creative Certificate",
            use_container_width=True
        )

    if generate:

        if not person.strip():
            st.error("Please enter the recipient's name.")

        else:

            try:

                record = create_demo_certificate(
                    person.strip(),
                    category,
                    weight,
                    note.strip()
                )

                st.session_state["latest_demo_certificate"] = record

                st.success("Your certificate has been generated!")

            except Exception as error:

                st.error(f"Certificate generation failed: {error}")

    record = st.session_state.get("latest_demo_certificate")

    if record:

        st.divider()

        st.subheader("🎓 Your Creative Certificate")

        st.markdown(f"**Certificate ID:** `{record['certificate_id']}`")

        st.write(f"**Recipient:** {record['person_name']}")
        st.write(f"**Category:** {record['item_category']}")
        st.write(f"**Weight:** {record['weight_kg']:.2f} kg")
        st.write(f"**Issue date:** {record['created_at']}")

        try:

            pdf_bytes = generate_certificate_pdf(record)

            st.download_button(
                label="📥 Download PDF Certificate",
                data=pdf_bytes,
                file_name=f"{record['certificate_id']}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

            st.caption(
                "The PDF includes a decorative green-and-gold design "
                "and a visible demo disclaimer."
            )

        except Exception as error:

            st.error(f"Could not generate PDF: {error}")

    st.divider()

    st.subheader("📚 Previously Generated Certificates")

    try:

        records = get_demo_certificates()

        if not records:

            st.info("No certificates generated yet.")

        else:

            for item in records:

                with st.expander(
                    f"{item['certificate_id']} - {item['person_name']}"
                ):

                    st.write(f"Category: {item['item_category']}")
                    st.write(f"Weight: {item['weight_kg']:.2f} kg")
                    st.write(f"Date: {item['created_at']}")

                    old_pdf = generate_certificate_pdf(item)

                    st.download_button(
                        "⬇️ Download This Certificate",
                        data=old_pdf,
                        file_name=f"{item['certificate_id']}.pdf",
                        mime="application/pdf",
                        key=f"download_{item['certificate_id']}",
                        use_container_width=True
                    )

    except Exception as error:

        st.error(f"Unable to load certificates: {error}")



# ============================================================
# 22. ABOUT
# ============================================================

def about_page():

    st.title("🌱 About EcoSort AI")

    st.write(
        "EcoSort AI is an artificial intelligence application "
        "designed to identify electronic waste using image "
        "classification and encourage responsible recycling."
    )

    st.divider()

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "Streamlit",
        "TensorFlow",
        "MobileNetV2",
        "NumPy",
        "Pillow",
        "Three.js"
    ]

    for technology in technologies:
        st.markdown(f"- {technology}")

    st.divider()

    st.subheader("Project Objectives")

    objectives = [
        "Automatic e-waste identification.",
        "Classification of seven categories.",
        "Display prediction probabilities.",
        "Provide recycling recommendations.",
        "Promote sustainable electronic waste management."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")


# ============================================================
# 23. SETTINGS
# ============================================================

def settings_page():

    st.title("⚙️ Application Settings")

    st.subheader("Profile")

    with st.form("profile_settings"):

        name = st.text_input(
            "Full Name",
            value=st.session_state.username
        )

        email = st.text_input(
            "Email Address",
            value=st.session_state.email
        )

        save = st.form_submit_button("Save Profile")

        if save:

            if not name.strip():
                st.error("Enter your name.")

            elif "@" not in email:
                st.error("Enter a valid email.")

            else:

                st.session_state.username = name.strip()
                st.session_state.email = email.strip()

                st.success("Profile updated.")
                st.rerun()

    st.divider()

    st.subheader("AI Model Status")

    if MODEL_PATH.exists():
        st.success(f"Model found: {MODEL_PATH.name}")
    else:
        st.error("AI model not found.")

    st.write("Model folder:", str(MODEL_DIR))
    st.write("Class names:", CLASS_NAMES)


# ============================================================
# 24. MAIN APPLICATION
# ============================================================

def main():

    if st.session_state.page == "Welcome":

        welcome_page()
        return

    if st.session_state.page == "Login":

        login_page()
        return

    if not st.session_state.logged_in:

        st.session_state.page = "Welcome"
        st.rerun()
        return

    # Sidebar appears on every logged-in page.
    # Chatbot exists only inside sidebar().

    sidebar()

    page = st.session_state.page

    if page == "Dashboard":
        dashboard_page()

    elif page == "Classification":
        classification_page()

    elif page == "History":
        history_page()

    elif page == "Recycling":
        recycling_page()

    elif page == "Pickup":
        pickup_page()

    elif page == "Locations":
        recycler_locations_page()

    elif page == "Prices":
        scrap_prices_page()

    elif page == "Certificate":
        certificate_page()

    elif page == "About":
        about_page()

    elif page == "Settings":
        settings_page()

    else:
        st.session_state.page = "Dashboard"
        st.rerun()

    st.divider()

    st.caption(
        "♻️ EcoSort AI | Artificial Intelligence for a Sustainable Future"
    )


# ============================================================
# 25. RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()


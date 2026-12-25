"""
Streamlit Application for AI-Based Email Phishing Detection
Supports both Classical ML (TF-IDF + Joblib) and Deep Learning (Tokenizer + Keras) models
based on exported metadata.json.
"""

import os
import sys
import json
import re
import string

# ---------------------------------------------------------
# NumPy 1.x / 2.x Cross-Version Unpickling Shim
# ---------------------------------------------------------
# Artifacts exported under NumPy 2.x (e.g. numpy 2.4.6 in metadata.json) reference 'numpy._core'.
# When loaded in an environment with NumPy 1.x (such as standard Colab runtimes),
# this shim maps 'numpy._core' to 'numpy.core' so joblib unpickling succeeds seamlessly.
import numpy as np

if not hasattr(np, "_core"):
    try:
        import numpy.core as _core
        sys.modules["numpy._core"] = _core
        for sub in [
            "multiarray",
            "_multiarray_umath",
            "numeric",
            "numerictypes",
            "umath",
            "fromnumeric",
            "defchararray",
            "records",
            "memmap",
            "function_base",
            "machar",
            "getlimits",
            "shape_base",
            "arrayprint",
        ]:
            if hasattr(_core, sub):
                sys.modules[f"numpy._core.{sub}"] = getattr(_core, sub)
    except Exception:
        pass

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------
# Exact Preprocessing from Notebook
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def init_nltk():
    """Ensure required NLTK resources are available, downloading only if missing."""
    import nltk

    local_nltk_dir = os.path.join(BASE_DIR, "nltk_data")
    if local_nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, local_nltk_dir)

    required_resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, pkg in required_resources:
        try:
            try:
                nltk.data.find(resource_path)
            except LookupError:
                nltk.data.find(f"{resource_path}.zip")
        except LookupError:
            try:
                nltk.download(pkg, download_dir=local_nltk_dir, quiet=True)
            except Exception:
                pass

init_nltk()

try:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    STOP_WORDS = set(stopwords.words("english"))
    LEMMATIZER = WordNetLemmatizer()
    LEMMATIZER.lemmatize("certificates")
except Exception:
    STOP_WORDS = set()
    LEMMATIZER = None

def simple_tokenize(text: str) -> list:
    """Split on non-word characters, filter short tokens (exact notebook function)."""
    return [tok for tok in re.split(r"\W+", str(text)) if len(tok) > 0]

def clean_email_text(text) -> str:
    """
    Exact text preprocessing function used during training in the notebook:
    1. Check for null / pd.isna
    2. Lowercase
    3. Remove HTML tags
    4. Remove URLs
    5. Remove email addresses
    6. Remove numbers
    7. Remove punctuation
    8. Remove extra whitespace
    9. Tokenize (regex-based, no punkt)
    10. Remove stopwords and tokens <= 2 chars, then WordNet lemmatize
    """
    if pd.isna(text) or text is None:
        return ""

    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove numbers
    text = re.sub(r"\d+", " ", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize (regex-based, no punkt)
    tokens = simple_tokenize(text)

    # Remove stopwords and short tokens, then lemmatize
    if LEMMATIZER is not None:
        cleaned_tokens = [
            LEMMATIZER.lemmatize(word)
            for word in tokens
            if word not in STOP_WORDS and len(word) > 2
        ]
    else:
        cleaned_tokens = [
            word for word in tokens
            if word not in STOP_WORDS and len(word) > 2
        ]

    return " ".join(cleaned_tokens)


# ---------------------------------------------------------
# Artifact Loading & Caching (Supports Classical & Deep Learning)
# ---------------------------------------------------------
def _patch_sklearn_compat(estimator):
    """Apply cross-version scikit-learn compatibility shims after unpickling."""
    if estimator is None:
        return
    # scikit-learn >= 1.9 requires _effective_probability on BaseLibSVM estimators (e.g., SVC)
    if hasattr(estimator, "probability") and not hasattr(estimator, "_effective_probability"):
        prob = getattr(estimator, "probability", False)
        estimator._effective_probability = False if prob == "deprecated" else bool(prob)
    for attr in ("estimator", "base_estimator"):
        if hasattr(estimator, attr):
            _patch_sklearn_compat(getattr(estimator, attr))
    if hasattr(estimator, "steps"):
        for _, step in estimator.steps:
            _patch_sklearn_compat(step)
    if hasattr(estimator, "calibrated_classifiers_"):
        for clf in estimator.calibrated_classifiers_:
            _patch_sklearn_compat(getattr(clf, "estimator", getattr(clf, "base_estimator", None)))


def resolve_artifacts_dir(export_dir_path: str) -> str:
    """Resolve artifacts directory relative to CWD or app BASE_DIR."""
    if os.path.exists(export_dir_path):
        return export_dir_path
    candidate = os.path.join(BASE_DIR, export_dir_path)
    if os.path.exists(candidate):
        return candidate
    return export_dir_path


@st.cache_resource(show_spinner=True)
def load_saved_artifacts(export_dir_path: str):
    """
    Loads metadata.json and the corresponding model and preprocessor.
    Caches them with st.cache_resource. Supports either Classical ML or Deep Learning.
    Does NOT retrain or repeat model selection.
    """
    export_dir_path = resolve_artifacts_dir(export_dir_path)
    if not os.path.exists(export_dir_path):
        return None, None, None, f"Artifacts folder '{export_dir_path}' does not exist."

    metadata_path = os.path.join(export_dir_path, "metadata.json")
    if not os.path.exists(metadata_path):
        return None, None, None, f"Metadata file 'metadata.json' not found in '{export_dir_path}'."

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as e:
        return None, None, None, f"Failed to parse metadata.json: {str(e)}"

    model_type = metadata.get("model_type", "Classical ML")
    model_filename = metadata.get("model_file")
    preprocessor_filename = metadata.get("preprocessor_file")

    if not model_filename or not preprocessor_filename:
        return None, None, None, "metadata.json is missing 'model_file' or 'preprocessor_file' entries."

    model_path = os.path.join(export_dir_path, model_filename)
    preprocessor_path = os.path.join(export_dir_path, preprocessor_filename)

    if not os.path.exists(model_path):
        return None, None, None, f"Model file '{model_filename}' not found at '{model_path}'."
    if not os.path.exists(preprocessor_path):
        return None, None, None, f"Preprocessor file '{preprocessor_filename}' not found at '{preprocessor_path}'."

    is_deep_learning = "deep" in model_type.lower() or "keras" in model_filename.lower() or model_filename.endswith(".keras") or model_filename.endswith(".h5")

    try:
        if is_deep_learning:
            # Deep Learning Loader
            import tensorflow as tf
            from tensorflow.keras.preprocessing.text import tokenizer_from_json

            # Load Keras Model
            model = tf.keras.models.load_model(model_path)

            # Load Tokenizer
            if preprocessor_filename.endswith(".json"):
                with open(preprocessor_path, "r", encoding="utf-8") as pf:
                    tokenizer_json = pf.read()
                preprocessor = tokenizer_from_json(tokenizer_json)
            else:
                import joblib
                preprocessor = joblib.load(preprocessor_path)

            return model, preprocessor, metadata, None

        else:
            # Classical ML Loader
            import joblib
            model = joblib.load(model_path)
            _patch_sklearn_compat(model)
            preprocessor = joblib.load(preprocessor_path)

            # Ensure internal __dict__ holds raw idf_ array directly
            if hasattr(preprocessor, "_tfidf"):
                raw_idf = preprocessor._tfidf.__dict__.get("idf_", None)
                if raw_idf is not None:
                    idf_arr = np.asarray(raw_idf, dtype=np.float64)
                    preprocessor._tfidf.__dict__["idf_"] = idf_arr
                    preprocessor.__dict__["idf_"] = idf_arr
                    try:
                        import scipy.sparse as sp
                        n_feats = len(idf_arr)
                        preprocessor._tfidf.__dict__["_idf_diag"] = sp.diags(
                            idf_arr,
                            offsets=0,
                            shape=(n_feats, n_feats),
                            format="csr",
                            dtype=np.float64
                        )
                    except Exception:
                        pass

            return model, preprocessor, metadata, None

    except Exception as e:
        err_msg = str(e)
        if "_core" in err_msg or "numpy" in err_msg.lower():
            err_msg += " -> (Artifacts were serialized under NumPy 2.x. Please run: pip install -U \"numpy>=2.0.0\")"
        return None, None, None, f"Error loading model artifacts: {err_msg}"


def extract_tfidf_features(preprocessor, cleaned_text: str):
    """
    Transforms cleaned text using the vectorizer with universal cross-version support,
    guaranteeing that 'idf vector is not fitted' can never occur regardless of scikit-learn version.
    """
    try:
        return preprocessor.transform([cleaned_text])
    except Exception:
        pass

    # Robust fallback: manual count vectorization + direct __dict__ IDF weighting
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize

    counts = CountVectorizer.transform(preprocessor, [cleaned_text]).tocsr()

    # Extract raw IDF weights directly from __dict__ to bypass any property getter checks
    idf_arr = None
    if hasattr(preprocessor, "_tfidf") and hasattr(preprocessor._tfidf, "__dict__"):
        idf_arr = preprocessor._tfidf.__dict__.get("idf_", None)
        if idf_arr is None and "_idf_diag" in preprocessor._tfidf.__dict__:
            diag = preprocessor._tfidf.__dict__["_idf_diag"]
            if hasattr(diag, "diagonal"):
                idf_arr = diag.diagonal()

    if idf_arr is None and hasattr(preprocessor, "__dict__"):
        idf_arr = preprocessor.__dict__.get("idf_", None)

    if idf_arr is not None:
        counts.data = counts.data * np.asarray(idf_arr)[counts.indices]
        return normalize(counts, norm="l2", copy=False)

    raise RuntimeError("Unable to extract IDF weights from vectorizer for transformation.")


def predict_email(cleaned_text: str, model, preprocessor, metadata: dict):
    """
    Runs prediction using the loaded model and preprocessor.
    Returns:
        prediction_label (str): "Phishing" or "Legitimate"
        phishing_score (float or None): Model-estimated phishing confidence (0.0 to 1.0)
        prediction_int (int): 0 or 1
    """
    model_type = metadata.get("model_type", "Classical ML")
    label_mapping = metadata.get("label_mapping", {"0": "Legitimate", "1": "Phishing"})
    is_deep_learning = "deep" in model_type.lower()

    if is_deep_learning:
        from tensorflow.keras.utils import pad_sequences
        max_seq_len = int(metadata.get("max_sequence_length", 100))
        padding = metadata.get("padding", "post")
        truncating = metadata.get("truncating", "post")
        threshold = float(metadata.get("decision_threshold", 0.5))

        # Deep learning text to sequence & pad
        sequences = preprocessor.texts_to_sequences([cleaned_text])
        padded = pad_sequences(sequences, maxlen=max_seq_len, padding=padding, truncating=truncating)

        raw_pred = float(model.predict(padded, verbose=0).flatten()[0])
        pred_int = 1 if raw_pred >= threshold else 0
        phishing_score = raw_pred
    else:
        # Classical ML TF-IDF Vectorization with universal cross-version support
        features = extract_tfidf_features(preprocessor, cleaned_text)
        pred_int = int(model.predict(features)[0])

        phishing_score = None
        if hasattr(model, "predict_proba"):
            try:
                # Class 1 is phishing
                proba = model.predict_proba(features)
                classes = list(getattr(model, "classes_", [0, 1]))
                if 1 in classes:
                    idx_phish = classes.index(1)
                    phishing_score = float(proba[0, idx_phish])
                elif proba.shape[1] > 1:
                    phishing_score = float(proba[0, 1])
            except Exception:
                phishing_score = None
        elif hasattr(model, "decision_function"):
            try:
                # Raw decision score mapped via sigmoid as an approximate estimate
                raw_score = float(model.decision_function(features)[0])
                phishing_score = 1.0 / (1.0 + np.exp(-raw_score))
            except Exception:
                phishing_score = None

    pred_label = label_mapping.get(str(pred_int), "Phishing" if pred_int == 1 else "Legitimate")
    return pred_label, phishing_score, pred_int


# ---------------------------------------------------------
# Example Emails for Testing
# ---------------------------------------------------------
EXAMPLE_PHISHING = """Subject: URGENT: Your Security Certificate Expired - Immediate Verification Required

Dear User,

Your corporate access credentials have been flagged due to multiple failed login attempts from an unauthorized IP address. To safeguard your email account and prevent imminent suspension, you must verify your identity within 24 hours.

Please access our secure portal immediately at http://security-verification-portal-auth921.com/login?token=847291 to re-authenticate your mailbox settings.

Failure to verify will result in immediate termination of all active sessions and loss of access to your messages.

IT Security Desk
Global Account Support Team"""

EXAMPLE_LEGITIMATE = """Subject: Notes from Q3 Engineering Sync and Sprint Retrospective

Hi Everyone,

Thank you for joining today's sprint retrospective. I have compiled the main takeaways and action items discussed during the session:

1. The API integration test suite coverage reached 92%, resolving the flaky test alerts we saw last week.
2. We agreed to move the code freeze deadline to Thursday 4:00 PM EST to allow more time for staging QA.
3. Robert is finalizing the documentation for the migration script and will share the draft tomorrow morning.

Please review the attached sprint board before our standup on Wednesday. Let me know if anything was missed.

Best regards,
Sarah Jenkins
Lead Project Coordinator"""


# ---------------------------------------------------------
# Main Application UI
# ---------------------------------------------------------
def main():
    st.set_page_config(
        page_title="AI Email Phishing Detector",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS for polished interface
    st.markdown("""
    <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.2rem;
        }
        .sub-header {
            font-size: 1.05rem;
            color: #4B5563;
            margin-bottom: 1.5rem;
        }
        .phishing-banner {
            background-color: #FEE2E2;
            border-left: 6px solid #DC2626;
            padding: 1.2rem;
            border-radius: 8px;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .legitimate-banner {
            background-color: #ECFDF5;
            border-left: 6px solid #059669;
            padding: 1.2rem;
            border-radius: 8px;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .score-box {
            background-color: #F3F4F6;
            border: 1px solid #E5E7EB;
            padding: 1rem;
            border-radius: 8px;
            margin-top: 0.8rem;
        }
        .disclaimer-box {
            background-color: #FFFBEB;
            border: 1px solid #FCD34D;
            color: #92400E;
            padding: 0.9rem;
            border-radius: 6px;
            font-size: 0.88rem;
            margin-top: 1.2rem;
        }
    </style>
    """, unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Sidebar: Model Info & Settings
    # ---------------------------------------------------------
    st.sidebar.title("⚙️ System Status")

    # Auto-detect default export directory
    potential_dirs = [
        "support_vector_machine",
        "./support_vector_machine",
        os.path.join(BASE_DIR, "support_vector_machine"),
        "../support_vector_machine",
        "export",
        "./"
    ]
    default_dir = os.path.join(BASE_DIR, "support_vector_machine")
    for d in potential_dirs:
        if os.path.exists(os.path.join(d, "metadata.json")):
            default_dir = d
            break

    export_dir = st.sidebar.text_input("Artifacts Directory", value=default_dir)
    resolved_export_dir = resolve_artifacts_dir(export_dir)

    # Load model artifacts automatically
    model, preprocessor, metadata, load_error = load_saved_artifacts(resolved_export_dir)

    if load_error:
        st.sidebar.error(f"❌ Load Error: {load_error}")
    else:
        st.sidebar.success("✅ Model Artifacts Loaded")
        m_name = metadata.get("model_name", "Unknown Model")
        m_type = metadata.get("model_type", "Classical ML")
        m_file = metadata.get("model_file", "N/A")
        p_file = metadata.get("preprocessor_file", "N/A")

        st.sidebar.markdown(f"**Loaded Model:** `{m_name}`")
        st.sidebar.markdown(f"**Model Type:** `{m_type}`")
        st.sidebar.markdown(f"**Model File:** `{m_file}`")
        st.sidebar.markdown(f"**Preprocessor:** `{p_file}`")
        if "selection_basis" in metadata:
            st.sidebar.info(f"🏆 Selection Basis: {metadata['selection_basis']}")

    # Benchmark Comparison Table
    comp_csv_path = os.path.join(resolved_export_dir, "model_comparison.csv")
    if os.path.exists(comp_csv_path):
        with st.sidebar.expander("📊 Benchmark Comparison"):
            try:
                df_comp = pd.read_csv(comp_csv_path)
                st.dataframe(df_comp[["Model", "Type", "F1 Score", "ROC-AUC"]], hide_index=True)
            except Exception:
                pass

    # ---------------------------------------------------------
    # Main Header & Interface
    # ---------------------------------------------------------
    st.markdown('<div class="main-header">🛡️ AI Email Phishing Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Automated email analysis using the pre-selected and exported machine learning classifier.</div>',
        unsafe_allow_html=True
    )

    if load_error:
        st.error(
            f"⚠️ **Could not load model artifacts from `{export_dir}`.**\n\n"
            f"Details: {load_error}\n\n"
            "Please ensure the folder contains `metadata.json` along with the model and preprocessor files."
        )
        st.stop()

    # Initialize session state for email input
    if "email_content" not in st.session_state:
        st.session_state["email_content"] = ""

    # Example Buttons
    col_btn1, col_btn2, col_btn3 = st.columns([1.5, 1.5, 3])
    with col_btn1:
        if st.button("📥 Load Phishing Example", use_container_width=True):
            st.session_state["email_content"] = EXAMPLE_PHISHING
            st.rerun()
    with col_btn2:
        if st.button("📥 Load Legitimate Example", use_container_width=True):
            st.session_state["email_content"] = EXAMPLE_LEGITIMATE
            st.rerun()
    with col_btn3:
        if st.button("🧹 Clear Input", use_container_width=False):
            st.session_state["email_content"] = ""
            st.rerun()

    # Email Text Input Area
    email_input = st.text_area(
        "Paste Email Subject & Body Below:",
        key="email_content",
        height=230,
        placeholder="Subject: ...\n\nBody: Paste the full email text here for analysis..."
    )

    # Check Email Button
    check_button = st.button("🔍 Check Email", type="primary", use_container_width=True)

    # ---------------------------------------------------------
    # Prediction & Inference Workflow
    # ---------------------------------------------------------
    if check_button:
        # 1. Handle empty input
        if not email_input.strip():
            st.warning("⚠️ **Empty Input:** Please paste an email's subject and body before running analysis.")
        else:
            # 2. Apply clean_email_text preprocessing
            with st.spinner("Analyzing email textual patterns..."):
                cleaned = clean_email_text(email_input)

            # 3. Handle input that becomes empty after cleaning
            if not cleaned.strip():
                st.warning(
                    "⚠️ **Input Filtered During Cleaning:** The text provided consisted exclusively of elements "
                    "such as URLs, digits, email addresses, punctuation, or generic stopwords that were stripped out. "
                    "No substantive vocabulary remained for the model to classify. Please provide email text with descriptive words."
                )
            else:
                # 4. Predict
                try:
                    pred_label, phishing_score, pred_int = predict_email(cleaned, model, preprocessor, metadata)

                    # 5. Display Prediction Banner
                    if pred_int == 1 or pred_label.lower() == "phishing":
                        st.markdown(
                            f"""
                            <div class="phishing-banner">
                                <h2 style="color: #991B1B; margin: 0; font-size: 1.6rem;">🚨 Phishing Detected</h2>
                                <p style="color: #7F1D1D; margin: 0.3rem 0 0 0; font-size: 1rem;">
                                    This email exhibits textual patterns commonly associated with deceptive or phishing attacks.
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="legitimate-banner">
                                <h2 style="color: #065F46; margin: 0; font-size: 1.6rem;">✅ Legitimate Email</h2>
                                <p style="color: #064E3B; margin: 0.3rem 0 0 0; font-size: 1rem;">
                                    The language and structure of this email closely resemble benign business/personal communications.
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    # 6. Display Score and Metadata
                    col_score, col_meta = st.columns([1.5, 1.5])

                    with col_score:
                        st.markdown('<div class="score-box">', unsafe_allow_html=True)
                        st.markdown("### 📈 Model-Estimated Score")
                        if phishing_score is not None:
                            score_pct = phishing_score * 100.0
                            st.metric(
                                label="Phishing Score",
                                value=f"{score_pct:.2f}%",
                                help="Model-estimated confidence score reflecting resemblance to known phishing patterns."
                            )
                            st.progress(min(max(float(phishing_score), 0.0), 1.0))
                            st.caption(
                                "ℹ️ **Note:** This is an internal model-estimated classification score, "
                                "not a mathematically guaranteed probability."
                            )
                        else:
                            st.info("Direct confidence score is not available for this model configuration.")
                        st.markdown('</div>', unsafe_allow_html=True)

                    with col_meta:
                        st.markdown('<div class="score-box">', unsafe_allow_html=True)
                        st.markdown("### 🏷️ Classification Details")
                        st.write(f"• **Prediction:** `{pred_label}` (Class `{pred_int}`)")
                        st.write(f"• **Model:** `{metadata.get('model_name', 'Trained Classifier')}`")
                        st.write(f"• **Architecture:** `{metadata.get('model_type', 'Classical ML')}`")
                        st.write(f"• **Tokens Evaluated:** `{len(cleaned.split())} words`")
                        st.markdown('</div>', unsafe_allow_html=True)

                    # 7. Preprocessing Inspection Expander
                    with st.expander("🔍 View Preprocessed Clean Text"):
                        st.markdown("**Cleaned Text (passed to feature extractor):**")
                        st.code(cleaned, language="text")

                    # 8. Mandatory Security Disclaimer
                    st.markdown(
                        """
                        <div class="disclaimer-box">
                            <strong>⚠️ Security Notice:</strong> A <em>"Legitimate"</em> prediction indicates that the textual content 
                            matches standard non-phishing patterns evaluated during training. 
                            <strong>However, this does NOT guarantee that hyperlinks, domain origins, or attachments in the email are safe.</strong> 
                            Always verify sender email addresses directly, avoid clicking unverified links, and never share credentials.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                except Exception as e:
                    st.error(f"❌ **Prediction Error:** An error occurred during inference: {str(e)}")
                    with st.expander("Technical Error Details"):
                        st.exception(e)


if __name__ == "__main__":
    main()

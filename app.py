import os, re, io, csv, json, shutil, uuid, hashlib
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import torch
import timm
from timm.data import resolve_model_data_config, create_transform

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
IMAGE_ROOT = APP_DIR / "Snake_Images"
PENDING_DIR = APP_DIR / "pending_uploads"
MODEL_DIR = APP_DIR / "models"
WORKBOOK = DATA_DIR / "Indian_Snake_Identification_Dataset_56_Species.xlsx"
PENDING_CSV = DATA_DIR / "pending_species_submissions.csv"
SHEET = "Snake Reference"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

st.set_page_config(
    page_title="SerpentID | Indian Snake Explorer",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, modern, high-contrast professional theme with visible text and clear inputs
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

:root {
    --bg-main: #f8fafc;
    --surface: #ffffff;
    --ink: #1e293b;
    --muted: #64748b;
    --primary: #0f766e;
    --primary-hover: #115e59;
    --accent: #c2410c;
    --border: #cbd5e1;
}

.stApp {
    background-color: var(--bg-main);
    color: var(--ink);
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: var(--ink);
}

.block-container {
    max-width: 1400px;
    padding: 2rem 2.5rem 3rem;
}

/* Hero Section */
.hero {
    background: linear-gradient(135deg, #0f766e, #134e4a);
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 2rem;
    color: white;
    box-shadow: 0 10px 25px -5px rgba(15, 118, 110, 0.2);
}
.hero .eyebrow {
    color: #99f6e4;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-weight: 700;
    font-size: 0.75rem;
    margin-bottom: 8px;
}
.hero h1 {
    font-family: 'Playfair Display', serif;
    color: white;
    font-size: 2.5rem;
    margin: 0 0 10px 0;
}
.hero p {
    color: #ccfbf1;
    font-size: 1.05rem;
    margin: 0;
    max-width: 700px;
}

/* Spacious, clean sidebar */
[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid var(--border);
    padding: 2rem 1rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 14px;
    border-radius: 10px;
    font-weight: 600;
    color: var(--ink) !important;
    margin-bottom: 4px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background-color: #f1f5f9;
}

/* Panels and Cards */
.panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03);
}

/* Buttons */
div.stButton>button, div.stFormSubmitButton>button {
    border-radius: 10px;
    border: none;
    background-color: var(--primary);
    color: white;
    font-weight: 700;
    padding: 0.6rem 1.2rem;
    min-height: 2.75rem;
    transition: all 0.2s ease;
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.2);
}
div.stButton>button:hover, div.stFormSubmitButton>button:hover {
    background-color: var(--primary-hover);
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(15, 118, 110, 0.3);
}

/* High contrast inputs & labels */
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
    background-color: #ffffff !important;
    color: var(--ink) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 0.75rem !important;
}
[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.15) !important;
}
label, .stMultiSelect span, .stSelectbox label {
    color: var(--ink) !important;
    font-weight: 600 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 2px solid var(--border);
    margin-bottom: 1.5rem;
}
.stTabs [data-baseweb="tab"] {
    background-color: #f1f5f9;
    border-radius: 8px 8px 0 0;
    padding: 12px 20px;
    color: var(--muted);
    font-weight: 700;
}
.stTabs [aria-selected="true"] {
    background-color: var(--primary) !important;
    color: white !important;
}

/* File Uploader */
[data-testid="stFileUploader"] section {
    background: #ffffff;
    border: 2px dashed var(--border);
    border-radius: 14px;
    padding: 20px;
}

/* Expanders & Alerts */
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 10px;
}
[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid var(--border);
}

footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


def norm_name(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


@st.cache_resource
def load_deep_learning_model():
    weights_path = MODEL_DIR / "mobilenetv4_snake.pth"
    labels_path = MODEL_DIR / "class_labels.json"
    config_path = MODEL_DIR / "model_config.json"

    if weights_path.exists() and labels_path.exists():
        try:
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
            config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
            model_name = config.get("architecture", "mobilenetv4_conv_medium.e500_r256_in1k")

            model = timm.create_model(model_name, pretrained=False, num_classes=len(labels))
            model.load_state_dict(torch.load(weights_path, map_location="cpu"))
            model.eval()

            data_config = resolve_model_data_config(model)
            transform = create_transform(**data_config, is_training=False)
            return model, labels, transform
        except Exception as e:
            st.warning(f"Could not load trained model ({e}). Falling back to visual descriptor matching.")
    return None, None, None


dl_model, class_labels, dl_transform = load_deep_learning_model()


def load_data():
    if not WORKBOOK.exists():
        st.error(f"Dataset workbook not found: {WORKBOOK}")
        st.stop()
    df = pd.read_excel(WORKBOOK, sheet_name=SHEET).fillna("")
    for c in df.columns:
        df[c] = df[c].astype(str).replace("nan", "")
    return df


def get_species_images(scientific_name, limit=None):
    folder = IMAGE_ROOT / norm_name(scientific_name)
    if not folder.exists():
        target = norm_name(scientific_name)
        for p in IMAGE_ROOT.iterdir() if IMAGE_ROOT.exists() else []:
            if p.is_dir() and norm_name(p.name) == target:
                folder = p
                break
    if not folder.exists():
        return []
    images = sorted([
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])
    return images[:limit] if limit is not None else images


def combined_text(row):
    fields = [
        "Common name",
        "Scientific name",
        "Colour description",
        "Visual / verbal identification clues",
        "Broad distribution in India",
        "Venom / medical category",
    ]
    return " ".join(str(row.get(f, "")) for f in fields)


def text_matches(query, df, top_n=3):
    corpus = [combined_text(r) for _, r in df.iterrows()]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [query])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    idx = np.argsort(sims)[::-1][:top_n]
    return [(df.iloc[i], float(sims[i])) for i in idx]


def image_descriptor(img):
    img = ImageOps.exif_transpose(img).convert("RGB").resize((160, 160))
    arr = np.asarray(img)
    feats = []
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=16, range=(0, 256), density=True)
        feats.extend(hist.tolist())
    for y in range(4):
        for x in range(4):
            patch = arr[y * 40 : (y + 1) * 40, x * 40 : (x + 1) * 40]
            feats.extend((patch.mean(axis=(0, 1)) / 255).tolist())
    gray = np.asarray(ImageOps.grayscale(img), dtype=np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (9 / (2 * np.pi))
    bins = np.clip(ang.astype(int), 0, 8)
    edge_hist = np.array([mag[bins == i].sum() for i in range(9)], dtype=float)
    edge_hist = edge_hist / (edge_hist.sum() + 1e-9)
    feats.extend(edge_hist.tolist())
    v = np.asarray(feats, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def fallback_image_matches(uploaded_image, df, top_n=3):
    q = image_descriptor(uploaded_image)
    records = []
    for _, row in df.iterrows():
        imgs = get_species_images(row["Scientific name"])
        for path in imgs:
            try:
                with Image.open(path) as im:
                    v = image_descriptor(im)
                score = float(np.dot(q, v))
                records.append((row, score, path))
            except Exception:
                continue
    records.sort(key=lambda x: x[1], reverse=True)
    best = {}
    for row, score, path in records:
        key = row["Scientific name"]
        if key not in best:
            best[key] = (row, score, path)
    return sorted(best.values(), key=lambda x: x[1], reverse=True)[:top_n]


def image_matches(uploaded_image, df, top_n=3):
    if dl_model is None or not class_labels or dl_transform is None:
        return fallback_image_matches(uploaded_image, df, top_n=top_n)

    clean_img = ImageOps.exif_transpose(uploaded_image).convert("RGB")
    tensor_img = dl_transform(clean_img).unsqueeze(0)

    with torch.inference_mode():
        logits = dl_model(tensor_img)
        probabilities = torch.softmax(logits, dim=1)[0]

    top_probs, top_indices = torch.topk(probabilities, k=min(top_n, len(class_labels)))

    results = []
    for prob, idx in zip(top_probs, top_indices):
        species_name = class_labels[int(idx)]
        score = float(prob)

        matched = df[df["Scientific name"].apply(norm_name) == norm_name(species_name)]
        if not matched.empty:
            row = matched.iloc[0]
            imgs = get_species_images(row["Scientific name"])
            path = imgs[0] if imgs else None
            results.append((row, score, path))

    return results


def ensure_pending_file():
    if not PENDING_CSV.exists():
        pd.DataFrame(
            columns=[
                "submission_id",
                "submitted_at",
                "common_name",
                "scientific_name",
                "category",
                "colour_description",
                "identification_clues",
                "distribution",
                "submitted_by",
                "notes",
                "image_path",
                "review_status",
            ]
        ).to_csv(PENDING_CSV, index=False)


def save_pending(common, scientific, category, colour, clues, distribution, submitted_by, notes, image):
    ensure_pending_file()
    sid = datetime.now().strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    img_path = ""
    if image is not None:
        safe = norm_name(scientific or common or "unknown")
        dest_dir = PENDING_DIR / sid
        dest_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(image.name).suffix.lower() or ".jpg"
        img_path = str((dest_dir / (safe + ext)).relative_to(APP_DIR))
        (APP_DIR / img_path).write_bytes(image.getvalue())
    row = {
        "submission_id": sid,
        "submitted_at": datetime.now().isoformat(timespec="seconds"),
        "common_name": common,
        "scientific_name": scientific,
        "category": category,
        "colour_description": colour,
        "identification_clues": clues,
        "distribution": distribution,
        "submitted_by": submitted_by,
        "notes": notes,
        "image_path": img_path,
        "review_status": "Pending expert verification",
    }
    pd.DataFrame([row]).to_csv(PENDING_CSV, mode="a", header=not PENDING_CSV.exists(), index=False)
    return sid


def approve_pending(submission_id):
    pending = pd.read_csv(PENDING_CSV).fillna("")
    match = pending[pending["submission_id"] == submission_id]
    if match.empty:
        return False, "Submission not found."
    rec = match.iloc[0]
    df = load_data()
    if rec["scientific_name"] and (df["Scientific name"].str.lower() == str(rec["scientific_name"]).lower()).any():
        return False, "This scientific name already exists in the verified reference dataset."
    new_row = {
        "Common name": rec["common_name"],
        "Scientific name": rec["scientific_name"],
        "Venom / medical category": rec["category"],
        "Colour description": rec["colour_description"],
        "Visual / verbal identification clues": rec["identification_clues"],
        "Antivenom / treatment coverage note": "Not established. Confirm with qualified clinicians and authoritative regional guidance.",
        "Dataset group": "Pending addition - expert reviewed",
        "Broad distribution in India": rec["distribution"],
        "Caution / taxonomy notes": "Added after manual review. Verify taxonomy, locality and image provenance.",
    }
    import openpyxl

    book = openpyxl.load_workbook(WORKBOOK)
    sheet = book[SHEET]
    sheet.append([new_row.get(c, "") for c in [cell.value for cell in sheet[1]]])
    book.save(WORKBOOK)
    if rec["image_path"]:
        src = APP_DIR / str(rec["image_path"])
        if src.exists():
            dest = IMAGE_ROOT / norm_name(rec["scientific_name"])
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / src.name)
    pending.loc[pending["submission_id"] == submission_id, "review_status"] = "Approved and added to reference dataset"
    pending.to_csv(PENDING_CSV, index=False)
    return True, "Approved. The species record and available image have been added to the reference dataset."


df = load_data()

with st.sidebar:
    st.markdown(
        "<div style='font-size:.75rem;letter-spacing:2px;font-weight:800;color:#0f766e;'>FIELD RESEARCH TOOL</div>"
        "<div style='font-family:Playfair Display,serif;font-size:1.75rem;font-weight:700;margin-top:4px;color:#1e293b;'>SERPENTID</div>"
        "<div style='font-size:0.85rem;color:#64748b;margin-top:4px;margin-bottom:1.5rem;'>Indian snake reference platform</div>",
        unsafe_allow_html=True,
    )
    page_labels = {
        "Identify a Snake": "⌕   Identify a Snake",
        "Species Library": "▦   Species Library",
        "Submit a New / Unknown Snake": "＋   Submit a Candidate",
        "Review Submissions": "✓   Review Submissions",
    }
    selected_label = st.radio("WORKSPACE", list(page_labels.values()), label_visibility="collapsed")
    page = next(k for k, v in page_labels.items() if v == selected_label)

    st.markdown("---")
    if dl_model is not None:
        st.success("MobileNetV4 AI Model: Active")
    else:
        st.warning("MobileNetV4 Model: Not found (using fallback)")

st.markdown("""
<div class="hero">
  <div class="eyebrow">INDIAN SNAKE IDENTIFICATION & REFERENCE PLATFORM</div>
  <h1>SerpentID</h1>
  <p>Explore possible species matches through observed features or a reference photograph.</p>
</div>
""", unsafe_allow_html=True)

if page == "Identify a Snake":
    st.markdown('<div style="font-size:0.75rem;color:#0f766e;font-weight:800;letter-spacing:1.5px;margin-bottom:4px;">IDENTIFICATION WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown('<h2 style="font-family:Playfair Display,serif;margin-top:0;margin-bottom:1rem;">Find a possible species match</h2>', unsafe_allow_html=True)
    st.info("Safety first: do not approach, touch, capture or provoke a snake to take a photograph. Move away and seek medical care after a bite. This tool is educational and cannot confirm a species or guide treatment.")

    tab1, tab2 = st.tabs(["⌕  Describe visible features", "▧  Upload a snake photograph"])

    with tab1:
        left, right = st.columns([1.15, 0.85], gap="large")
        with left:
            desc = st.text_area(
                "Describe what you observed",
                placeholder="Example: A long, brown snake with dark bands, a broad head and a pale underside...",
                height=145,
            )
            extra = st.text_input("Where was it seen? (optional)", placeholder="e.g. garden, field, near water")
            if st.button("Find matching species", key="text_search", use_container_width=True):
                if len(desc.strip()) < 8:
                    st.warning("Please enter a little more detail about the snake.")
                else:
                    query = desc + " " + extra
                    matches = text_matches(query, df, top_n=3)
                    st.session_state["text_results"] = [(r.to_dict(), s) for r, s in matches]
        with right:
            st.markdown(
                '<div class="panel"><b>Helpful details to describe</b>'
                '<p style="color:#64748b;font-size:0.87rem;margin-top:8px;line-height:1.6;">Body colour • bands or spots • body shape • head shape • approximate length • scale or pattern • location seen</p>'
                '<div style="margin-top:12px;"><span style="background:#ccfbf1;color:#115e59;padding:4px 10px;border-radius:20px;font-size:0.75rem;font-weight:700;">No need to get closer</span></div></div>',
                unsafe_allow_html=True,
            )

        if st.session_state.get("text_results"):
            st.markdown("### Top 3 possible species matches")
            for rank, (rec, score) in enumerate(st.session_state["text_results"][:3], 1):
                imgs = get_species_images(rec["Scientific name"], limit=2)
                c1, c2 = st.columns([1, 2], gap="medium")
                with c1:
                    if imgs:
                        for p in imgs:
                            st.image(str(p), caption=p.name, width="stretch")
                    else:
                        st.markdown('<div class="panel" style="text-align:center;color:#64748b;">No local photograph available.</div>', unsafe_allow_html=True)
                with c2:
                    st.markdown(f"**{rank}. {rec['Common name']}**  \n*{rec['Scientific name']}*")
                    st.write(f"**Category:** {rec['Venom / medical category']}")
                    st.write(f"**Colour clues:** {rec['Colour description']}")
                    st.write(f"**Identification clues:** {rec['Visual / verbal identification clues']}")
                    st.write(f"**Distribution:** {rec['Broad distribution in India']}")
                    st.caption(str(rec["Antivenom / treatment coverage note"]))
                st.divider()

    with tab2:
        uploaded = st.file_uploader(
            "Upload a clear snake photograph",
            type=["jpg", "jpeg", "png", "webp"],
            key="snake_image",
        )
        if uploaded:
            pil = Image.open(uploaded).convert("RGB")
            st.image(pil, caption="Uploaded photograph", width=320)
            if st.button("Identify snake species", use_container_width=True):
                with st.spinner("Analyzing photograph..."):
                    matches = image_matches(pil, df, top_n=3)
                st.session_state["image_results"] = [(r.to_dict(), s, str(p) if p else "") for r, s, p in matches]
                st.session_state["image_query_hash"] = hashlib.sha256(uploaded.getvalue()).hexdigest()

        if st.session_state.get("image_results"):
            results = st.session_state["image_results"][:3]
            if not results:
                st.warning("No matching species could be retrieved.")
            else:
                top_score = results[0][1]
                threshold = 0.25 if dl_model is not None else 0.45
                if top_score < threshold:
                    st.warning("Low confidence match. Submit this photograph for expert verification rather than relying on automated classification.")
                else:
                    st.success("Top 3 predicted species matches are shown below.")

                for rank, (rec, score, path) in enumerate(results, 1):
                    all_species_imgs = get_species_images(rec["Scientific name"])
                    if path and Path(path).exists():
                        best_path = Path(path)
                        species_imgs = [best_path] + [p for p in all_species_imgs if p != best_path]
                    else:
                        species_imgs = all_species_imgs

                    # Restrict to maximum 2 reference images per species prediction
                    species_imgs = species_imgs[:2]

                    c1, c2 = st.columns([1, 2], gap="medium")
                    with c1:
                        if species_imgs:
                            for p in species_imgs:
                                st.image(str(p), caption=p.name, width="stretch")
                        else:
                            st.markdown('<div class="panel" style="text-align:center;color:#64748b;">No local reference photograph available.</div>', unsafe_allow_html=True)
                    with c2:
                        confidence_label = f"{score:.1%} confidence" if dl_model is not None else f"{score:.2f} similarity"
                        st.markdown(f"**{rank}. {rec['Common name']}** — *{rec['Scientific name']}* (`{confidence_label}`)")
                        st.write(f"**Category:** {rec['Venom / medical category']}")
                        st.write(f"**Identification clues:** {rec['Visual / verbal identification clues']}")
                        st.write(f"**Distribution:** {rec['Broad distribution in India']}")
                        st.caption(str(rec["Antivenom / treatment coverage note"]))
                    st.divider()

                if dl_model is not None:
                    st.caption("Predictions generated by the fine-tuned MobileNetV4 neural network.")
                else:
                    st.caption("Trained model weights not detected; using offline colour and edge descriptors.")

elif page == "Species Library":
    st.markdown('<h3 style="font-family:Playfair Display,serif;">Indian snake species library</h3>', unsafe_allow_html=True)
    q = st.text_input("Search by common name, scientific name or feature")
    category = st.selectbox(
        "Filter by category",
        ["All"] + sorted([x for x in df["Venom / medical category"].unique() if x]),
    )
    view = df.copy()
    if category != "All":
        view = view[view["Venom / medical category"] == category]
    if q.strip():
        mask = view.apply(lambda row: q.lower() in combined_text(row).lower(), axis=1)
        view = view[mask]
    species_with_images = sum(bool(get_species_images(s)) for s in df["Scientific name"])
    st.caption(f"Showing {len(view)} of {len(df)} reference entries. Local photo coverage: {species_with_images}/{len(df)} species.")

    if species_with_images < len(df):
        st.info("The reference workbook contains more species than the supplied photo collection.")

    for _, rec in view.iterrows():
        with st.expander(f"{rec['Common name']} — {rec['Scientific name']}"):
            imgs = get_species_images(rec["Scientific name"])
            a, b = st.columns([1, 2], gap="medium")
            with a:
                if imgs:
                    st.image([str(p) for p in imgs], caption=[p.name for p in imgs], width="stretch")
                    st.caption(f"{len(imgs)} local image(s) available.")
                else:
                    st.caption("No local image included yet.")
            with b:
                st.write(f"**Category:** {rec['Venom / medical category']}")
                st.write(f"**Colour:** {rec['Colour description']}")
                st.write(f"**Identification clues:** {rec['Visual / verbal identification clues']}")
                st.write(f"**Distribution:** {rec['Broad distribution in India']}")
                st.write(f"**Antivenom note:** {rec['Antivenom / treatment coverage note']}")
                st.caption(rec["Caution / taxonomy notes"])

elif page == "Submit a New / Unknown Snake":
    st.markdown('<h3 style="font-family:Playfair Display,serif;">Submit a possible new or missing species</h3>', unsafe_allow_html=True)
    st.warning("A photograph that does not match the current dataset does not prove that a new species exists. Submit the details for expert verification.")

    with st.form("new_species_form"):
        st.markdown("#### 1. Basic information")
        basic_left, basic_right = st.columns(2)
        with basic_left:
            common = st.text_input("Proposed common name", placeholder="e.g., Indian spectacled cobra")
            local_name = st.text_input("Local / regional name (optional)")
        with basic_right:
            scientific = st.text_input("Scientific name (if known)", placeholder="e.g., Naja naja")
            category = st.selectbox("Possible venom category", ["Unknown / needs review", "Venomous", "Non-venomous", "Rear-fanged / mildly venomous"])

        st.markdown("#### 2. Physical appearance")
        appearance_left, appearance_right = st.columns(2)
        with appearance_left:
            colour = st.text_area("Body colour and pattern", height=100)
            body_shape = st.selectbox("Body shape (optional)", ["Not sure", "Slender", "Medium build", "Thick / stout"])
            approximate_length = st.text_input("Approximate length (optional)")
        with appearance_right:
            head_shape = st.selectbox("Head shape (optional)", ["Not sure", "Rounded", "Triangular / broad", "Narrow"])
            scale_appearance = st.selectbox("Scale appearance (optional)", ["Not sure", "Smooth-looking", "Rough / keeled-looking"])
            clues = st.text_area("Other visible characteristics", height=100)

        st.markdown("#### 3. Habitat and observation location")
        location_left, location_right = st.columns(2)
        with location_left:
            distribution = st.text_input("Location where observed")
            habitat = st.selectbox("Habitat (optional)", ["Not known", "Forest", "Grassland / scrubland", "Agricultural field", "Residential area", "Near a water body", "Wetland", "Other"])
        with location_right:
            observation_date = st.text_input("Date observed (optional)")
            observed_environment = st.text_input("Where was it seen? (optional)")

        st.markdown("#### 4. Photograph")
        photo = st.file_uploader("Choose a snake photograph", type=["jpg", "jpeg", "png", "webp"], key="new_species_photo")
        if photo is not None:
            st.image(photo, caption="Selected photograph", width=320)

        st.markdown("#### 5. Submission details")
        submitted_by = st.text_input("Your name (optional)")
        notes = st.text_area("Additional notes / reference source (optional)", height=100)

        submit = st.form_submit_button("Submit for expert verification", use_container_width=True)

    if submit:
        if not any([common.strip(), scientific.strip(), photo is not None]):
            st.error("Please provide a common name, scientific name, or photograph.")
        else:
            extra_appearance = f"Body shape: {body_shape}. Approximate length: {approximate_length or 'Not provided'}. Head shape: {head_shape}. Scale appearance: {scale_appearance}. Other features: {clues}"
            extra_location = f"{distribution}. Habitat: {habitat}. Environment: {observed_environment or 'Not provided'}. Date observed: {observation_date or 'Not provided'}. Local name: {local_name or 'Not provided'}."
            sid = save_pending(common, scientific, category, colour, extra_appearance, extra_location, submitted_by, notes, photo)
            st.success(f"Submission saved for review. Reference ID: {sid}")

elif page == "Review Submissions":
    st.markdown('<h3 style="font-family:Playfair Display,serif;">Review candidate submissions</h3>', unsafe_allow_html=True)
    st.caption("Use this page only after a qualified reviewer has confirmed the identity.")
    ensure_pending_file()
    pending = pd.read_csv(PENDING_CSV).fillna("")
    if pending.empty:
        st.info("No candidate submissions yet.")
    else:
        for _, rec in pending.iterrows():
            with st.expander(f"{rec['common_name'] or 'Unnamed candidate'} | {rec['submission_id']} | {rec['review_status']}"):
                st.write(f"Scientific name: {rec['scientific_name'] or 'Not supplied'}")
                st.write(f"Category: {rec['category']}")
                st.write(f"Observed features: {rec['colour_description']} {rec['identification_clues']}")
                st.write(f"Location: {rec['distribution']}")
                st.write(f"Notes: {rec['notes']}")
                if rec["image_path"] and (APP_DIR / rec["image_path"]).exists():
                    st.image(str(APP_DIR / rec["image_path"]), width=300)
                if rec["review_status"] == "Pending expert verification":
                    if st.button("Approve and add to verified reference dataset", key=f"approve_{rec['submission_id']}"):
                        ok, msg = approve_pending(rec["submission_id"])
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
                    if st.button("Mark as rejected", key=f"reject_{rec['submission_id']}"):
                        pending.loc[pending["submission_id"] == rec["submission_id"], "review_status"] = "Rejected"
                        pending.to_csv(PENDING_CSV, index=False)
                        st.rerun()
                else:
                    st.caption(rec["review_status"])

st.markdown("---")
st.markdown('<p style="color:#64748b;font-size:0.85rem;">SerpentID is an educational prototype. It cannot confirm snake identity or replace emergency medical care.</p>', unsafe_allow_html=True)
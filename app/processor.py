import os
import io
import json
import csv
import re
import difflib
from typing import List, Dict, Any, Callable, Optional
from PIL import Image
from PyPDF2 import PdfMerger
from google.oauth2 import service_account
from google.api_core.client_options import ClientOptions
from google.cloud import documentai_v1beta3 as documentai
import vertexai
from vertexai.preview.generative_models import GenerativeModel, GenerationConfig
from app.db_library import load_library, save_library
# import threading
from math import isfinite
import mysql.connector

# ==================== CONFIGURATION ====================
# ------------------------------
# --- Google Cloud (Document AI / Vertex AI) ---
# ------------------------------

# Project and location
PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "waayu-ai-ml-automation")
DOCUMENTAI_LOCATION = os.environ.get("DOCUMENTAI_LOCATION", "us")
VERTEXAI_LOCATION = os.environ.get("VERTEXAI_LOCATION", "asia-south1")

# Document AI processor configuration
PROCESSOR_ID = os.environ.get("DOCUMENTAI_PROCESSOR_ID", "5fd3f75550119e4")
PROCESSOR_VERSION_NAME = os.environ.get(
    "DOCUMENTAI_PROCESSOR_VERSION",
    f"projects/{PROJECT_ID}/locations/{DOCUMENTAI_LOCATION}/processors/"
    f"{PROCESSOR_ID}/processorVersions/pretrained-foundation-model-v1.5-pro-2025-06-20",
)

# Service account JSONs (paths injected at deploy)
DOCUMENTAI_SERVICE_ACCOUNT_KEY_PATH = os.environ.get(
    "DOCUMENTAI_SA_KEY", "documentai-sa.json"
)
VERTEXAI_SERVICE_ACCOUNT_KEY_PATH = os.environ.get(
    "VERTEXAI_SA_KEY", "vertexai-sa.json"
)


# ------------------------------
# --- Initialize Vertex AI once at service startup ---
# ------------------------------
if os.path.exists(VERTEXAI_SERVICE_ACCOUNT_KEY_PATH):
    credentials = service_account.Credentials.from_service_account_file(
        VERTEXAI_SERVICE_ACCOUNT_KEY_PATH
    )
    vertexai.init(
        project=PROJECT_ID,
        location=VERTEXAI_LOCATION,
        credentials=credentials,
    )
else:
    raise FileNotFoundError(
        f"Vertex AI service account file not found at {VERTEXAI_SERVICE_ACCOUNT_KEY_PATH}"
    )


# ==================== FILE HELPERS ====================
def get_mime_type(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        return "image/jpeg"
    elif ext == ".png":
        return "image/png"
    elif ext == ".pdf":
        return "application/pdf"
    else:
        raise ValueError(f"Unsupported file extension for file: {ext}")


def images_to_pdf_bytes(image_paths: List[str]) -> bytes:
    images = [Image.open(p).convert("RGB") for p in image_paths]
    pdf_bytes = io.BytesIO()
    images[0].save(pdf_bytes, format="PDF", save_all=True, append_images=images[1:])
    pdf_bytes.seek(0)
    return pdf_bytes.read()


def read_pdf_bytes(pdf_path: str) -> bytes:
    with open(pdf_path, "rb") as f:
        return f.read()


def merge_pdfs(pdf_bytes_list: List[bytes]) -> bytes:
    merger = PdfMerger()
    for pdf_bytes in pdf_bytes_list:
        merger.append(io.BytesIO(pdf_bytes))
    output_stream = io.BytesIO()
    merger.write(output_stream)
    merger.close()
    output_stream.seek(0)
    return output_stream.read()


def prepare_combined_pdf(input_paths: List[str]) -> bytes:
    pdf_bytes_list = []
    image_buffer = []

    for path in input_paths:
        mime_type = get_mime_type(path)
        if mime_type == "application/pdf":
            if image_buffer:
                pdf_bytes_list.append(images_to_pdf_bytes(image_buffer))
                image_buffer.clear()
            pdf_bytes_list.append(read_pdf_bytes(path))
        elif mime_type.startswith("image/"):
            image_buffer.append(path)
        else:
            raise ValueError(f"Unsupported file: {path}")

    if image_buffer:
        pdf_bytes_list.append(images_to_pdf_bytes(image_buffer))

    if not pdf_bytes_list:
        raise ValueError("No valid input files found.")

    return pdf_bytes_list[0] if len(pdf_bytes_list) == 1 else merge_pdfs(pdf_bytes_list)


# ==================== DOC-AI HELPERS + JSON SHORTENER ====================
def _centroid_from_normalized_vertices(norm_verts: list):
    """
    Accepts normalizedVertices list (each dict with 'x','y') and returns (x_mean, y_mean).
    If values missing or invalid, returns (0.0, 0.0).
    """
    try:
        xs = [v.get("x", 0.0) for v in norm_verts if isinstance(v, dict)]
        ys = [v.get("y", 0.0) for v in norm_verts if isinstance(v, dict)]
        if not xs or not ys:
            return 0.0, 0.0
        x = sum(xs) / len(xs)
        y = sum(ys) / len(ys)
        if not isfinite(x):
            x = 0.0
        if not isfinite(y):
            y = 0.0
        return round(x, 4), round(y, 4)
    except Exception:
        return 0.0, 0.0


def _extract_page_ref_bbox(entity: Dict[str, Any]):
    """
    Safely extract first pageRef boundingPoly.normalizedVertices and page index.
    Returns (page_int, normalized_vertices_list) where page_int is 1-based page index.
    """
    pa = entity.get("pageAnchor") or {}
    page_refs = pa.get("pageRefs") or []
    if not page_refs:
        return 1, []
    pr = page_refs[0]
    page_raw = pr.get("page")
    try:
        page_int = int(page_raw) + 1 if page_raw is not None else 1
    except Exception:
        try:
            page_int = int(str(page_raw)) + 1
        except Exception:
            page_int = 1
    bbox = (pr.get("boundingPoly") or {}).get("normalizedVertices") or []
    return page_int, bbox


def _safe_mention_text(entity: Dict[str, Any], doc_text: str):
    """
    Extract mentionText if present; else fallback to slicing doc_text using textAnchor.textSegments.
    Returns stripped string.
    """
    if not entity:
        return ""
    if entity.get("mentionText"):
        return str(entity.get("mentionText", "")).strip()
    ta = entity.get("textAnchor") or {}
    segs = ta.get("textSegments") or []
    txt_parts = []
    for seg in segs:
        try:
            s = int(seg.get("startIndex", 0))
            e = int(seg.get("endIndex", 0))
            if isinstance(doc_text, str) and 0 <= s < e:
                txt_parts.append(doc_text[s:e])
        except Exception:
            continue
    return " ".join(txt_parts).strip()


def remove_images_from_json(obj: Any) -> Any:
    """
    Recursively remove image binary fields named 'image' or blobAssets entries.
    Returns a deep-copied structure without image-heavy fields.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("image", "blobAssets", "blob_asset"):  # remove known heavy fields
                continue
            out[k] = remove_images_from_json(v)
        return out
    elif isinstance(obj, list):
        return [remove_images_from_json(v) for v in obj]
    else:
        return obj


# KEY MAP for reference (short ↔ long). We'll include this mapping in the LLM prompt later.
KEY_MAP = {
    "seq": "seq",
    "s": "seq",
    "page": "page",
    "p": "page",
    "type": "type",
    "t": "type",
    "text": "text",
    "txt": "text",
    "properties": "properties",
    "pr": "properties",
    # property-level short keys
    "prop_type": "type",
    "prop_t": "type",
    "prop_text": "text",
    "prop_txt": "text",
}


def preprocess_docai_json(doc_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Robust preprocessing of DocAI JSON into a geometry-aware element list.
    - Extracts entities (or falls back to page lines).
    - Computes normalized centroid (x,y) per element.
    - Detects columns on a per-page basis (simple 1D clustering on x).
    - Detects category candidates and *only marks explicit heading elements*
      with a category. Regular menu items are NOT assigned a category here.
    - Returns list of elements with fields:
        { "seq", "page", "x", "y", "type", "text", "properties", "category" (None for items) }
    """
    doc_text = doc_json.get("text", "") or ""
    raw_entities = doc_json.get("entities") or []
    elements: List[Dict[str, Any]] = []
    seq = 1

    # --- 1) Build raw elements list from entities (preferred) or lines (fallback) ---
    if raw_entities:
        for ent in raw_entities:
            page, bbox = _extract_page_ref_bbox(ent)
            x, y = _centroid_from_normalized_vertices(bbox or [])
            ent_type = (ent.get("type") or ent.get("mentionType") or "").strip()
            ent_text = _safe_mention_text(ent, doc_text)
            props_out = []
            props = ent.get("properties") or []
            for p in props:
                p_text = p.get("mentionText") or _safe_mention_text(p, doc_text)
                p_type = (p.get("type") or p.get("mentionType") or "").strip()
                p_page, p_bbox = _extract_page_ref_bbox(p)
                px, py = _centroid_from_normalized_vertices(p_bbox or [])
                props_out.append(
                    {
                        "type": p_type,
                        "text": p_text.strip() if isinstance(p_text, str) else "",
                        "page": p_page,
                        "x": px,
                        "y": py,
                    }
                )
            elements.append(
                {
                    "seq": seq,
                    "page": page,
                    "x": x,
                    "y": y,
                    "type": ent_type,
                    "text": ent_text,
                    "properties": props_out,
                }
            )
            seq += 1
    else:
        # fallback to pages -> lines
        pages = doc_json.get("pages") or doc_json.get("document", {}).get("pages", [])
        for page_index, page in enumerate(pages, start=1):
            dims = page.get("dimension", {})
            pw, ph = float(dims.get("width", 1.0)), float(dims.get("height", 1.0))
            source = (
                page.get("lines") or page.get("paragraphs") or page.get("blocks") or []
            )
            for unit in source:
                layout = unit.get("layout", {})
                vertices = (layout.get("boundingPoly") or {}).get("vertices") or []
                if not vertices:
                    continue
                xs = [v.get("x", 0) for v in vertices]
                ys = [v.get("y", 0) for v in vertices]
                try:
                    x_center = sum(xs) / len(xs) / (pw or 1.0)
                    y_center = sum(ys) / len(ys) / (ph or 1.0)
                except Exception:
                    x_center = 0.0
                    y_center = 0.0
                anchor = layout.get("textAnchor") or {}
                txt = ""
                for seg in anchor.get("textSegments", []) or []:
                    try:
                        s = int(seg.get("startIndex", 0))
                        e = int(seg.get("endIndex", 0))
                        txt += doc_text[s:e]
                    except Exception:
                        continue
                txt = txt.strip()
                if txt:
                    elements.append(
                        {
                            "seq": seq,
                            "page": page_index,
                            "x": round(x_center, 3),
                            "y": round(y_center, 3),
                            "type": "line",
                            "text": txt,
                            "properties": [],
                        }
                    )
                    seq += 1

    # --- 2) Organize elements per page for column detection & category linking ---
    pages_map: Dict[int, List[Dict[str, Any]]] = {}
    for e in elements:
        pg = int(e.get("page", 1) or 1)
        pages_map.setdefault(pg, []).append(e)

    def median(lst: List[float]) -> float:
        s = sorted(lst)
        n = len(s)
        if n == 0:
            return 0.0
        mid = n // 2
        if n % 2 == 1:
            return s[mid]
        return (s[mid - 1] + s[mid]) / 2.0

    def cluster_columns(xs: List[float]) -> List[float]:
        if not xs:
            return [0.5]
        xs_sorted = sorted(xs)
        uniq = []
        last = None
        for v in xs_sorted:
            if last is None or abs(v - last) > 1e-6:
                uniq.append(v)
                last = v
        if len(uniq) == 1:
            return [uniq[0]]
        gaps = [uniq[i + 1] - uniq[i] for i in range(len(uniq) - 1)]
        med_gap = median(gaps) if gaps else 0.0
        threshold = max(0.12, med_gap * 2.0)
        clusters: List[List[float]] = []
        current = [uniq[0]]
        for v in uniq[1:]:
            if v - current[-1] <= threshold:
                current.append(v)
            else:
                clusters.append(current)
                current = [v]
        clusters.append(current)
        centers = [sum(c) / len(c) for c in clusters]
        if len(centers) > 4:
            n = len(centers)
            return [centers[0], centers[n // 3], centers[(2 * n) // 3], centers[-1]]
        return centers

    final_elements: List[Dict[str, Any]] = []
    price_pattern = re.compile(r"([0-9]{1,3}(?:[,\.][0-9]{2,3})*(?:[-\.\s]\d{2})?)")

    for pg, page_items in pages_map.items():
        xs = []
        for e in page_items:
            xv = e.get("x")
            if xv is None or not isinstance(xv, (int, float)):
                p_xs = [
                    p.get("x")
                    for p in (e.get("properties") or [])
                    if p.get("x") is not None
                ]
                xv = (sum(p_xs) / len(p_xs)) if p_xs else 0.5
            xs.append(float(xv or 0.5))
        centers = cluster_columns(xs)

        cats: List[Dict[str, Any]] = []
        for e in page_items:
            ex = float(e.get("x", 0.5) or 0.5)
            col_idx = min(range(len(centers)), key=lambda i: abs(centers[i] - ex))
            e["_col"] = int(col_idx)
            e["_x"] = ex
            e["_y"] = float(e.get("y", 0.0) or 0.0)

            is_category = False
            typ = (e.get("type") or "").lower()
            txt = (e.get("text") or "").strip()
            if (
                "category" in typ
                or typ.startswith("menu_category")
                or typ == "category"
            ):
                is_category = True
            else:
                if (not e.get("properties")) and txt:
                    wc = len([w for w in re.split(r"\s+", txt) if w])
                    contains_digit = bool(re.search(r"\d", txt))
                    looks_like_price = bool(price_pattern.search(txt))
                    words = [w for w in re.split(r"\s+", txt) if w]
                    title_like = bool(
                        words and all(w and w[0].isupper() for w in words if w)
                    )
                    upper_like = txt == txt.upper()
                    if (
                        wc <= 4
                        and not contains_digit
                        and not looks_like_price
                        and (title_like or upper_like)
                    ):
                        is_category = True

            if is_category:
                cats.append(
                    {
                        "element": e,
                        "col": e["_col"],
                        "y": e["_y"],
                        "x": e["_x"],
                        "text": txt,
                    }
                )

        cats.sort(key=lambda c: c["y"])

        col_cats: Dict[int, List[Dict[str, Any]]] = {}
        for c in cats:
            col_cats.setdefault(c["col"], []).append(c)

        global_cats: List[Dict[str, Any]] = []
        for c in cats:
            if abs(c["x"] - 0.5) <= 0.18:
                global_cats.append(c)

        # now assign categories to items on this page,
        # BUT: record category *only for explicit heading elements.*
        for e in page_items:
            # if element itself is detected as category heading, keep category text
            if any(c["element"] is e for c in cats):
                e["category"] = (e.get("text") or "").strip() or "Uncategorized"
                continue

            # regular item -> do NOT set category here; leave for LLM/deterministic pass
            e["category"] = None

        final_elements.extend(page_items)

    # --- 3) Final ordering & seq reassignment (page, y, x) ---
    final_elements.sort(
        key=lambda r: (
            int(r.get("page", 1)),
            round(float(r.get("_y", r.get("y", 0.0))), 3),
            float(r.get("_x", r.get("x", 0.0))),
        )
    )
    for i, e in enumerate(final_elements, start=1):
        e["seq"] = i
        e.pop("_col", None)
        e.pop("_x", None)
        e.pop("_y", None)

    # --- 4) Post-check (gentle) ---
    # Keep this light — we intentionally do NOT backfill categories here.

    # return compact representation; category may be None for items
    compact = []
    for e in final_elements:
        compact.append(
            {
                "seq": e.get("seq"),
                "page": e.get("page"),
                "type": e.get("type"),
                "text": e.get("text"),
                "properties": e.get("properties", []),
                "category": e.get("category", None),
                "x": e.get("x"),
                "y": e.get("y"),
            }
        )

    return compact


PASS2_PROMPT = """
You are a JSON-only validator. Input: headings and items.
Headings: [{ "seq":int, "text":str, "category":str }]
Items: [{ "seq":int, "item":str, "variation":str, "price":str, "parsed_category":str, "confidence":float }]
For each item return:
{ "seq":int, "final_category":str, "reason":str, "confidence":float }
Rules:
- Use headings as authoritative categories (you may normalize labels).
- Prefer semantic match (item token contains keywords in heading).
- If parsed_category is high-confidence and matches heading semantically, keep it.
Return ONLY a JSON array of objects. No prose.
"""


def tokenize(s: str) -> List[str]:
    s2 = re.sub(r"[^0-9A-Za-z ]+", " ", (s or "").lower())
    toks = [t for t in re.split(r"\s+", s2) if t]
    return toks


def sem_score(item_name: str, heading: str) -> float:
    """
    Lightweight semantic score: token overlap + fuzzy ratio (difflib).
    Returns 0..1
    """
    if not item_name or not heading:
        return 0.0
    t_item = tokenize(item_name)
    t_heading = tokenize(heading)
    if not t_heading:
        return 0.0
    set_item = set(t_item)
    set_heading = set(t_heading)
    token_overlap = len(set_item & set_heading) / max(1, len(set_heading))
    # fuzzy ratio between core words
    fuzzy = difflib.SequenceMatcher(None, " ".join(t_item), " ".join(t_heading)).ratio()
    score = 0.6 * token_overlap + 0.4 * fuzzy
    return float(score)


def write_debug_line(obj: Dict[str, Any], filename: str = "pipeline_debug.log"):
    try:
        with open(filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


def build_llm_ready_json(doc_json: Dict[str, Any]) -> str:
    """
    From raw DocAI JSON (without images), produce the final LLM input JSON string.
    Each element contains:
      - full keys: seq, page, type, text, properties, category
      - short aliases: s, p, t, txt, pr, c
    Returns pretty-printed JSON (indent=2).
    """
    elements = preprocess_docai_json(doc_json)
    llm_ready: List[Dict[str, Any]] = []

    for e in elements:
        props = e.get("properties", []) or []
        llm_ready.append(
            {
                # full keys
                "seq": e.get("seq"),
                "page": e.get("page"),
                "type": e.get("type"),
                "text": e.get("text"),
                "properties": props,
                "category": e.get("category")
                if e.get("category") is not None
                else None,
                # short aliases
                "s": e.get("seq"),
                "p": e.get("page"),
                "t": e.get("type"),
                "txt": e.get("text"),
                "pr": [
                    {"t": p.get("type", ""), "txt": p.get("text", "")} for p in props
                ],
                "c": e.get("category") if e.get("category") is not None else None,
            }
        )

    return json.dumps(llm_ready, ensure_ascii=False, indent=2)


# ==================== DESCRIPTION LIBRARY CSV ====================
def get_db_connection():
    """Open a MySQL DB connection using env vars"""
    return mysql.connector.connect(
        host=os.environ.get("SQL_HOST", "localhost"),
        user=os.environ.get("SQL_USER", "root"),
        password=os.environ.get("SQL_PASSWORD", ""),
        database=os.environ.get("SQL_DB", "menu_service")
    )

def get_or_generate_description(
    name: str,
    kind: str,  # "item" or "category"
    llm_client: GenerativeModel,
    library: Dict[str, Dict[str, str]],
    category: str = "Uncategorized",  # NEW ARG
):
    """
    Generate or fetch descriptions for either an item or a category.
    Stores in library under different keys depending on kind.
    """

    # Decide which keys to use in library
    if kind == "item":
        s_key, l_key = "item_sdesc", "item_ldesc"
    else:  # category
        s_key, l_key = "cat_sdesc", "cat_ldesc"

    key = (category, name)

    if key in library and library[key].get(s_key):
        return library[key][s_key], library[key][l_key]

    # Build prompt depending on type
    if kind == "item":
        prompt = f"""
        You are a menu copywriter. Generate vivid, visual descriptions for the dish "{name}".
        Return ONLY JSON: {{ "short_description": "7-12 words", "long_description": "15-20 words" }}.
        """
    else:  # category
        prompt = f"""
        You are a menu taxonomy copywriter. Generate semantic descriptions for the category "{name}".
        Return ONLY JSON: {{ "short_description": "5-8 words", "long_description": "12-18 words" }}.
        """

    # Try LLM call
    try:
        response = llm_client.generate_content(
            prompt,
            generation_config=GenerationConfig(response_mime_type="application/json"),
        )
        result = json.loads(response.text)
        short_desc = result.get("short_description", "").strip()
        long_desc = result.get("long_description", "").strip()
    except Exception:
        if kind == "item":
            short_desc = f"Tasty {name}"
            long_desc = f"{name} prepared with quality ingredients."
        else:  # fallback for category
            short_desc = f"{name} dishes"
            long_desc = f"Includes a variety of items in {name}."

    # Save into library
    if key not in library:
        library[key] = {}
    library[key][s_key] = short_desc
    library[key][l_key] = long_desc
    save_library(library)

    return short_desc, long_desc


# ==================== VEG/NON-VEG/Egg DETECTOR ====================
VEG_KEYWORDS = [
    "veg",
    "vegetable",
    "paneer",
    "dal",
    "aloo",
    "gobi",
    "mushroom",
    "soy",
    "tofu",
    "palak",
    "chole",
    "rajma",
    "bhindi",
    "salad",
    "lassi",
]
NONVEG_KEYWORDS = [
    "chicken",
    "chk",
    "chkn",
    "chi",
    "chic",
    "drumstick",
    "lollipop",
    "mutton",
    "lamb",
    "goat",
    "beef",
    "pork",
    "fish",
    "machhi",
    "crab",
    "squid",
    "prawn",
    "prawns",
    "shrimp",
    "duck",
    "quail",
    "biryani (chicken)",
    "keema",
    "tikka",
    "kebab",
]
EGG_KEYWORDS = [
    "egg",
    "anda",
    "omelette",
    "omelet",
    "scrambled",
    "boiled egg",
    "half fry",
]
NEGATIVE_KEYWORDS = ["eggless"]


def is_veg_item(category: str, item: str) -> str:
    txt = _normalize_text_for_keyword(f"{category} {item}")
    # negative overrides
    for ng in NEGATIVE_KEYWORDS:
        if ng in txt:
            return "Yes" if "veg" in ng else "No"
    # detect egg first (so egg does not mark veg incorrectly)
    for kw in EGG_KEYWORDS:
        if kw in txt:
            return "No"
    # veg keywords
    for kw in VEG_KEYWORDS:
        if kw in txt:
            return "Yes"
    # non-veg keywords
    for kw in NONVEG_KEYWORDS:
        if kw in txt:
            return "No"
    # default fallback to "No" (same as your v2--safe default)
    return "No"


def is_egg_item(category: str, item: str) -> str:
    txt = _normalize_text_for_keyword(f"{category} {item}")
    for ng in NEGATIVE_KEYWORDS:
        if ng in txt:
            return "No"
    for kw in EGG_KEYWORDS:
        if kw in txt:
            return "Yes"
    return "No"


# ---------- Liquor exact keyword match (no fuzzy) ----------
# Provide your authoritative liquor list here (from v2.2 or your own final list)
ALL_LIQUOR_KEYWORDS_EXACT = {
    k.strip().lower()
    for k in [
        "whiskey",
        "whisky",
        "scotch",
        "single malt",
        "bourbon",
        "brandy",
        "rum",
        "vodka",
        "gin",
        "wine",
        "champagne",
        "sparkling wine",
        "tequila",
        "beer",
        "cider",
        "breezer",
        "alcopop",
        "cocktail",
        "mocktail",
        "shots",
        "liqueur",
        "aperitif",
        "digestif",
        "jim beam",
        "jim beam white",
        "jim beam black",
        "jim beam extra aged",
        "jim beam double oak",
        "jim beam devil's cut",
        "jim beam single barrel",
        "jim beam rye",
        "jim beam apple",
        "jim beam peach",
        "jim beam honey",
        "jim beam red stag",
        "jim beam vanilla",
        "jim beam orange",
        "jim beam black cherry",
        "jim beam pineapple",
        "jim beam bourbon cream",
        "glenfiddich",
        "glenfiddich 12",
        "glenfiddich single malt",
        "glenlivet",
        "glenlivet 12",
        "glenlivet single malt",
        "jack daniels",
        "jack daniels old no 7",
        "jack daniels honey",
        "johnnie walker",
        "blue label",
        "black label",
        "red label",
        "double black",
        "green label",
        "gold label",
        "platinum label",
        "chivas regal",
        "chivas 12",
        "chivas 18",
        "chivas 25",
        "ballantines",
        "black dog",
        "black dog gold",
        "black dog centenary",
        "teachers",
        "teachers 50",
        "teachers highland cream",
        "vat 69",
        "blenders pride",
        "antiquity blue",
        "signature rare",
        "mcdowell",
        "mcdowell no 1",
        "royal stag",
        "royal challenge",
        "oaksmith",
        "oaksmith gold",
        "imperial blue",
        "officers choice",
        "dsp black",
        "mansion house",
        "hennessy",
        "martell",
        "courvoisier",
        "remy martin",
        "remy martin vsop",
        "camus",
        "campari",
        "aperol",
        "jägermeister",
        "jäger",
        "southern comfort",
        "gordons",
        "gordons london dry gin",
        "bombay sapphire",
        "blue riband",
        "tanqueray",
        "beefeater",
        "hendricks",
        "grey goose",
        "smirnoff",
        "smirnoff ice",
        "absolut",
        "absolut citron",
        "magic moment",
        "ciroc",
        "stolichnaya",
        "belvedere",
        "bacardi",
        "bacardi carta blanca",
        "bacardi white",
        "bacardi black",
        "bacardi gold",
        "bacardi limon",
        "old monk",
        "captain morgan",
        "captain morgan spiced",
        "captain morgan dark",
        "havana club",
        "honey bee",
        "mansion house",
        "old admiral",
        "mc dowell brandy",
        "baileys",
        "baileys irish cream",
        "baileys red velvet",
        "cointreau",
        "kahlua",
        "disaronno",
        "frangelico",
        "sambuca",
        "triple sec",
        "midori",
        "drambuie",
        "grand marnier",
        "sula",
        "sula shiraz",
        "sula cabernet",
        "sula zinfandel",
        "sula sauvignon blanc",
        "sula brut",
        "sula chenin blanc",
        "sula merlot",
        "moet chandon",
        "port wine",
        "bira",
        "bira blonde",
        "bira white",
        "budweiser",
        "budweiser magnum",
        "kingfisher",
        "kingfisher premium",
        "kingfisher ultra",
        "kingfisher strong",
        "tuborg",
        "tuborg strong",
        "carlsberg",
        "heineken",
        "corona",
        "corona extra",
        "hoegaarden",
        "stella artois",
        "amstel",
        "miller",
        "coors",
        "strongbow",
        "kings",
        "haywards",
        "foster's",
        "bacardi breezer",
        "breezers",
        "smirnoff ice",
        "wkd",
        "mike's hard",
        "mojito",
        "virgin mojito",
        "pina colada",
        "virgin colada",
        "spiced rc",
        "rubaab iced and chilly bacardi",
        "tom collins",
        "gimlet",
        "sea breeze",
        "fresh twist",
        "blue lagoon",
        "spiced vodka",
        "black russian",
        "screwdriver",
        "whisky sour",
        "old fashioned",
        "long island iced tea",
        "tequila sunrise",
        "cinnamon swing",
        "earthquake",
        "b52",
        "bmw",
        "kamakazi",
        "shaken up",
        "ginxander",
        "die hard fan",
        "end of the world",
        "heaven on fire",
        "hot shot",
        "flaming shot",
        "layer like a boss",
        "tiramisu shot",
        "bloody mary",
        "negroni",
        "martini",
        "cosmopolitan",
        "margarita",
        "mai tai",
        "caipirinha",
        "daiquiri",
        "irish coffee",
        "baileys irish cream",
        "baileys bourbon cream",
        "baileys red velvet",
        "blue curacao",
        "malibu",
        "triple sec",
        "peach schnapps",
        "cranberry",
        "orange liqueur",
        "sparkling",
        "zinfandel",
        "cabernet",
        "merlot",
        "satori",
        "bourbon cream",
        "red stag",
        "espresso martini",
        "irish cream",
        "100 Pipers",
        "Absolut",
        "Absolut Blue",
        "Absolut Flavours",
        "Antiquity",
        "Antiquity Blue",
        "B52",
        "Bacardi",
        "Bacardi Apple",
        "Bacardi Black",
        "Bacardi Carta Blanca White",
        "Bacardi Lemon",
        "Bacardi White Rum",
        "Baileys",
        "Baileys Irish Cream",
        "Ballantines",
        "Ballantines Scotch Whisky",
        "Beefeaters",
        "Bira (Blonde)",
        "Bira Blonde",
        "Bira White",
        "Bira (White)",
        "Bira 91 White",
        "Bira Blond",
        "Bira Blonde",
        "Black & White",
        "Black Dog",
        "Black Dog Centenary",
        "Black Dog Deluxe Gold",
        "Black Dog Gold",
        "Black Dog Triple Reserve Gold",
        "Black Label",
        "Black Russian",
        "Black Russian On The Rock",
        "Blenders Pride",
        "Blender's Pride",
        "Blender's Pride Reserve",
        "Blue Curacao",
        "Blue Label",
        "Blue Riband",
        "Bombay Sapphire",
        "Bombay Sapphire London Dry Gin",
        "Breezer",
        "Breezers",
        "Budweiser",
        "Budweiser Magnum",
        "Budwiser Magnum",
        "Camino",
        "Caolial Single Malt (10 Years)",
        "Captain Morgan Dark Rum",
        "Caption Morgan",
        "Caption Morgan Spiced",
        "Carlsberg",
        "Carlsberg Elephant",
        "Chivas 12yrs",
        "Chivas Regal 12 Yrs",
        "Chivas Regal Scotch Whisky",
        "Ciroc",
        "Cointreau",
        "Corona",
        "Corona Extra",
        "DIA White",
        "Don Angel Silver",
        "Dr. Brandy",
        "Dsp Black",
        "Glenfiddich 12 Yrs",
        "Glenfiddich 12yrs",
        "Glenfiddich Single Malt (12 Years)",
        "Glenlivet S M 12 Yrs",
        "Glenlivet Single Malt",
        "Gordon's",
        "Gordons London Dry Gin",
        "Grand Masters",
        "Grey Goose",
        "Grey Goose Original",
        "Heineken",
        "Hennessy (VSOP)",
        "Honey bee",
        "Hoegaarden (white Beer)",
        "IB",
        "J & B",
        "J & B Rare",
        "J&B",
        "J&B Rare",
        "J. W. Black Label",
        "J. W. Red Label",
        "Jack Daniel's",
        "Jack Daniel's Tennessee Whiskey",
        "Jack Daniels Old No 7",
        "Jim Beam",
        "Jim Beam Black Bourbon",
        "Jim Beam Bourbon Whiskey",
        "Jim Beam White Bourbon",
        "Johnnie Walker Black Label",
        "Johnnie Walker Blue Label",
        "Johnnie Walker Gold Label",
        "Johnnie Walker Red Label",
        "Kahlua",
        "Ketel One",
        "Kingfisher",
        "Kingfisher Premium",
        "Kingfisher Strong",
        "Kingfisher Ultra",
        "Kingfisher",
        "Tuborg",
        "Lp Strong",
        "Magic Moment",
        "Magic Moments",
        "Magic Moments Flavour",
        "Malibu",
        "Mansion House",
        "Mc. Dowell's Diet",
        "Mc. Dowell's No-1",
        "Mc. Dowell's Platinum",
        "Mcd Celebration",
        "Mcdowell No. 1",
        "Moet & Chandon",
        "Oaksmith Gold",
        "Oaksmith Gold Intl",
        "Oaksmith Silver",
        "Oban 14zyrs Single Malt",
        "Old Monk",
        "Pernod Anise",
        "Port Wine",
        "Port Wine 1000 Gold",
        "Red Lable",
        "Red Label",
        "Remy Martin V.S.O.P",
        "Rio Strong",
        "Romanov",
        "Romanov Flavour",
        "Rose Brut",
        "Royal Challenge",
        "Royal Stag",
        "Royal Stag Barrel",
        "Rubaab Punch",
        "Samara",
        "Sauza",
        "Sauza Gold",
        "Shirak",
        "Signature",
        "Signature Premium",
        "Signature Rare",
        "Smirnoff",
        "Smirnoff Black",
        "Smirnoff Flavour",
        "Smirnoff Red",
        "Smirnoff flavours",
        "Sterling Reserve B-10",
        "Sterling Reserve B-7",
        "Sula Brut",
        "Sula Cabernet Shiraz",
        "Sula Chenin Blanc",
        "Sula Satori Merlot",
        "Sula Sauvignon Blanc",
        "Sula Sauvignon Blanc White",
        "Sula Seco (Sparkling)",
        "Sula Shiraz Cabernet Red Wine",
        "Sula White",
        "Sula Zinfandel",
        "Sula Zinfandel Rose",
        "Talisker 10yrs Single Malt",
        "Talisker Single Malt (10 Years)",
        "Teachers 50",
        "Teachers 50 Scotch Whisky",
        "Teachers Highland",
        "Teachers Highland Cream",
        "Tequilla",
        "Tuborg",
        "Tuborg Strong",
        "VAT 69",
        "Vat 69",
        "White Mischief",
        "Smirnoff Green Apple Twist",
        "Smirnoff Orange Twist",
        "Smirnoff Minty Jamun",
        "Smirnoff Mirchi Mango",
        "Magic Moments Orange",
        "Magic Moments Green Apple",
        "Magic Moments Lemon",
        "Magic Moments Lemongrass & Ginger",
        "Magic Moments Raspberry",
        "Magic Moments Chocolate",
        "Magic Moments Grapefruit & Watermelon",
        "Magic Moments Cucumber & Wildgreen Lemon",
        "Magic Moments Remix Flavoured Vodka Orange",
        "Magic Moments Remix Flavoured Vodka Green Apple",
        "Magic Moments Remix Flavoured Vodka Lemon",
        "Magic Moments Remix Flavoured Vodka Lemongrass & Ginger",
        "Magic Moments Remix Flavoured Vodka Raspberry",
        "Magic Moments Remix Flavoured Vodka Chocolate",
        "Magic Moments Remix Flavoured Vodka Grapefruit & Watermelon",
        "Magic Moments Remix Flavoured Vodka Cucumber & Wildgreen Lemon",
        "Magic Moments Dazzle Gold",
        "Magic Moments Dazzle Vanilla",
        "Magic Moments Verve Cranberry Tease",
        "Magic Moments Verve Lemon Lush",
        "Magic Moments Verve Orange",
        "amrut fusion",
        "amrut peated",
        "amrut cask strength",
        "amrut portonova",
        "amrut single cask",
        "paul john brilliance",
        "paul john edited",
        "paul john bold",
        "paul john nirvana",
        "paul john oloroso",
        "paul john kanya",
        "paul john mithuna",
        "rampur asava",
        "rampur double cask",
        "rampur select",
        "kamet single malt",
        "indri single malt",
        "solan no.1",
        "solan gold",
        "the macallan 12",
        "the macallan 18",
        "macallan double cask",
        "lagavulin 16",
        "laphroaig 10",
        "ardbeg 10",
        "glendronach",
        "glenmorangie",
        "buchanans",
        "makers mark",
        "jameson",
        "wild turkey",
        "mount gay",
        "zacapa",
        "myers's rum",
        "plantation rum",
        "don papa",
        "el dorado",
        "diplomatico",
        "appleton estate",
        "kraken rum",
        "brugal",
        "flor de cana",
        "old monk gold reserve",
        "old monk supreme",
        "old monk deluxe xxx",
        "old monk white rum",
        "old monk orange",
        "old monk lemon",
        "old monk coffee",
        "skyy vodka",
        "svedka",
        "russian standard",
        "finlandia",
        "belvedere",
        "sipsmith gin",
        "malfy gin",
        "bodlees gin",
        "peroni",
        "becks",
        "asahi",
        "sapporo",
        "erdinger",
        "grover zampa la reserve",
        "grover zampa art collection",
        "grover zampa signet",
        "fratelli sette",
        "fratelli gran cuvee",
        "krsma wines",
        "york winery",
        "four seasons wines",
        "charosa",
        "big banyan",
        "jose cuervo",
        "patron tequila",
        "don julio",
        "herradura",
        "olmeca altos",
        "macallan double cask",
        "macallan sherry oak",
        "lagavulin special release",
        "laphroaig cairdeas",
        "ardbeg uigeadail",
        "belvedere vodka",
        "sky vodka",
        "svedka vodka",
        "johnny walker double black",
    ]
}


def _normalize_text_for_keyword(s: str) -> str:
    s2 = re.sub(r"[^0-9a-zA-Z\s]+", " ", (s or "").lower()).strip()
    return re.sub(r"\s+", " ", s2)


# Precompile normalized liquor keyword set
LIQUOR_KEYWORDS_NORM = {
    _normalize_text_for_keyword(k) for k in ALL_LIQUOR_KEYWORDS_EXACT
}


def is_liquor_normalized(norm_text: str) -> bool:
    """Check if normalized row text matches liquor keywords (substring match)."""
    for kw in LIQUOR_KEYWORDS_NORM:
        if kw and kw in norm_text:
            return True
    return False


# ==================== LOCAL FALLBACK PARSER ====================
def _local_fallback_parse(geometry_list: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Fallback parser using heuristics (if LLM fails).
    - Price at end -> item with price
    - Short line, uppercase/title-like -> category
    - Otherwise -> item without price
    """
    rows = []
    current_category = "Uncategorized"

    price_re = re.compile(
        r"(₹|rs\.?|inr)?\s*([0-9]{1,3}(?:[,\.][0-9]{2,3})*(?:\.\d{1,2})?)\s*$",
        re.IGNORECASE,
    )

    def word_count(s: str) -> int:
        return len([w for w in re.split(r"\s+", s.strip()) if w])

    for entry in geometry_list:
        txt = entry.get("text", "").strip()
        if not txt:
            continue

        m = price_re.search(txt)
        if m:
            price_token = m.group(0).strip()
            item_part = txt[: m.start()].strip(" -–—:,.")
            variation = ""
            paren = re.search(r"\((.*?)\)", item_part)
            if paren:
                variation = paren.group(1).strip()
                item_part = re.sub(r"\(.*?\)", "", item_part).strip()
            item_name = item_part or "Unknown"
            rows.append(
                {
                    "category": current_category,
                    "item": item_name,
                    "variation": variation,
                    "price": str(price_token).replace(",", ""),
                }
            )
        else:
            wc = word_count(txt)
            is_upper = txt == txt.upper()
            is_title_like = False
            if wc <= 6:
                words = [w for w in re.split(r"\s+", txt) if w]
                if words and all(w[0].isupper() for w in words if w):
                    is_title_like = True
            if wc <= 6 and (is_upper or is_title_like):
                current_category = txt
            else:
                rows.append(
                    {
                        "category": current_category,
                        "item": txt,
                        "variation": "",
                        "price": "",
                    }
                )
    return rows


# ==================== LLM PARSE ====================
def llm_parse_and_describe(geometry_json: str) -> List[List[str]]:
    """
    Two-pass style logic preserved for parsing + deterministic verification, but
    descriptions are now generated in a single batched LLM call.

    Returns: List of lists in the same format your v2 returned:
      [category, item, variation, price, veg_flag, egg_flag, short_desc, long_desc]
    """
    import difflib
    import re
    import json

    # Primary LLM client (same as v2)
    try:
        llm_client = GenerativeModel("gemini-2.5-pro")
    except Exception:
        # if LLM client instantiation fails, set to None and we will fallback gracefully later
        llm_client = None

    library = load_library()
    # Migrate any legacy single-string keys into tuple keys
    migrated = {}
    for k, v in library.items():
        if isinstance(k, tuple):
            migrated[k] = v
        else:  # legacy: item only
            migrated[("Uncategorized", k)] = v
    library = migrated

    # -----------------------
    # 1) Parse input elements
    # -----------------------
    try:
        elements = json.loads(geometry_json)
        if not isinstance(elements, list):
            raise ValueError("geometry_json did not decode to a list")
        elements.sort(key=lambda e: int(e.get("seq", 0)))
    except Exception as e:
        print(f"Failed to parse geometry JSON: {e}")
        elements = []

    # Build seq -> element map and initial heading lists from preprocess
    seq_to_elem: Dict[int, Dict[str, Any]] = {}
    headings_by_page: Dict[int, List[Dict[str, Any]]] = {}
    seq_to_cat: Dict[int, str] = {}
    for el in elements:
        try:
            s = int(el.get("seq", 0))
        except Exception:
            continue
        page = int(el.get("page", 1) or 1)
        x = el.get("x")
        y = el.get("y")
        typ = (el.get("type") or el.get("t") or "").lower()
        cat_val = el.get("category") or el.get("c") or None
        cat_val = str(cat_val).strip() if cat_val else None
        is_doc_title = bool(el.get("is_document_title", False))
        bbox_w = float(el.get("bbox_w", 0.0) or 0.0)
        bbox_h = float(el.get("bbox_h", 0.0) or 0.0)

        seq_to_elem[s] = {
            "seq": s,
            "page": page,
            "x": float(x) if isinstance(x, (int, float)) else None,
            "y": float(y) if isinstance(y, (int, float)) else None,
            "type": typ,
            "text": el.get("text", "") or el.get("txt", "") or "",
            "category": cat_val or "Uncategorized",
            "is_document_title": is_doc_title,
            "bbox_w": bbox_w,
            "bbox_h": bbox_h,
        }
        seq_to_cat[s] = seq_to_elem[s]["category"]

        # treat explicit category-typed elements as headings
        if (
            "category" in typ
            or typ.startswith("menu_category")
            or typ == "category"
            or (cat_val and cat_val != "Uncategorized")
        ):
            headings_by_page.setdefault(page, []).append(
                {
                    "seq": s,
                    "text": seq_to_elem[s]["text"],
                    "category": seq_to_elem[s]["category"],
                    "x": seq_to_elem[s]["x"],
                    "y": seq_to_elem[s]["y"],
                    "is_doc_title": is_doc_title,
                }
            )

    for p in headings_by_page:
        headings_by_page[p].sort(
            key=lambda h: (float(h.get("y") or 0.0), int(h.get("seq", 0)))
        )

    # -----------------------
    # 2) Pass1: LLM extraction (single call)
    # -----------------------
    payload = json.dumps(elements, ensure_ascii=False)
    pass1_prompt = f"""
You are given a compact JSON array representing OCR-extracted menu entities with short keys.
Each element contains s (seq), p (page), t/type, txt/text, x, y, c/category when available.

Rules:
- Preserve seq order.
- Return a JSON array only.
- Each array element must be either a "heading" or an "item".
  - heading: {{ "kind":"heading","seq":s,"text":txt,"category":c }}
  - item:    {{ "kind":"item","seq":s,"item":<item_name>,"variation":<variation>,"price":<price>,"parsed_category":<category_or_empty>,"confidence":<0.0-1.0> }}
- Expand variation × price into separate item objects.
- Do NOT invent categories outside headings list. If unsure, leave parsed_category empty and set low confidence.
- Keep values plain strings and confidence numeric.

Input JSON (pay attention to seq, page, txt, c):
{payload}
"""
    parsed_rows = []
    try:
        if llm_client is not None:
            resp = llm_client.generate_content(
                pass1_prompt,
                generation_config=GenerationConfig(
                    response_mime_type="application/json"
                ),
            )
            cleaned = (resp.text or "").strip()
            # Try direct parse; fallback to regex extraction of first JSON array
            try:
                parsed_rows = json.loads(cleaned)
                if not isinstance(parsed_rows, list):
                    raise ValueError("LLM returned non-list")
            except Exception:
                m = re.search(r"\[.*\]", cleaned, re.S)
                if m:
                    try:
                        parsed_rows = json.loads(m.group(0))
                    except Exception:
                        parsed_rows = []
                else:
                    parsed_rows = []
        else:
            parsed_rows = []
    except Exception as e:
        print(f"Pass1 LLM failed: {e}")
        parsed_rows = []

    # -----------------------
    # 3) Normalize LLM output
    # -----------------------
    headings_from_llm: List[Dict[str, Any]] = []
    items: List[Dict[str, Any]] = []
    for obj in parsed_rows:
        if not isinstance(obj, dict):
            continue
        kind = (obj.get("kind") or "").lower()
        if kind == "heading":
            headings_from_llm.append(
                {
                    "seq": int(obj.get("seq", 0)),
                    "text": obj.get("text", "") or "",
                    "category": (obj.get("category") or "").strip(),
                }
            )
        elif kind == "item":
            try:
                conf = float(obj.get("confidence", 0.6))
            except Exception:
                conf = 0.6
            items.append(
                {
                    "seq": int(obj.get("seq", 0)),
                    "item": (obj.get("item") or "").strip(),
                    "variation": (obj.get("variation") or "").strip(),
                    "price": (obj.get("price") or "").strip(),
                    "parsed_category": (obj.get("parsed_category") or "").strip(),
                    "confidence": conf,
                }
            )

    # fallback to local parse if LLM produced nothing
    if not items:
        geometry_list = [{"text": e.get("text", "")} for e in elements]
        sanitized_rows = _local_fallback_parse(geometry_list)
        items = []
        for i, r in enumerate(sanitized_rows, start=1):
            items.append(
                {
                    "seq": i,
                    "item": r.get("item", "Unknown"),
                    "variation": r.get("variation", ""),
                    "price": r.get("price", ""),
                    "parsed_category": r.get("category", ""),
                    "confidence": 0.5,
                }
            )

    # -----------------------
    # 4) Combine headings (preprocess + LLM) into map
    # -----------------------
    combined_headings: Dict[int, Dict[str, Any]] = {}
    # from preprocess
    for s, el in seq_to_elem.items():
        if (el.get("type") or "").find("category") != -1 or (
            el.get("category") and el.get("category") != "Uncategorized"
        ):
            combined_headings[s] = {
                "seq": s,
                "text": el.get("text", ""),
                "category": el.get("category"),
                "page": el.get("page"),
                "x": el.get("x"),
                "y": el.get("y"),
                "is_doc_title": el.get("is_document_title", False),
            }
    # from LLM headings
    for h in headings_from_llm:
        if h.get("seq") not in combined_headings:
            el = seq_to_elem.get(h.get("seq"))
            page = el.get("page") if el else 1
            combined_headings[h.get("seq")] = {
                "seq": h.get("seq"),
                "text": h.get("text"),
                "category": h.get("category") or h.get("text"),
                "page": page,
                "x": el.get("x") if el else None,
                "y": el.get("y") if el else None,
                "is_doc_title": False,
            }

    # rebuild headings_by_page from combined_headings
    headings_by_page = {}
    for h in combined_headings.values():
        headings_by_page.setdefault(int(h.get("page", 1) or 1), []).append(h)
    for p in headings_by_page:
        headings_by_page[p].sort(key=lambda hh: int(hh.get("seq", 0)))

    # -----------------------
    # 5) Detect document first header and overassignment ratio
    # -----------------------
    first_header = None
    if seq_to_cat:
        try:
            first_seq = min(k for k in seq_to_cat.keys() if isinstance(k, int))
            first_header = seq_to_cat.get(first_seq)
        except Exception:
            first_header = None

    total_items = len(items)
    first_header_count = sum(
        1
        for it in items
        if it.get("parsed_category")
        and first_header
        and it.get("parsed_category") == first_header
    )
    OVERASSIGNMENT_THRESHOLD = 0.30
    first_header_ratio = (first_header_count / total_items) if total_items > 0 else 0.0

    # debug writer
    debug_logs = []

    def write_debug_line(d: Dict[str, Any]):
        try:
            debug_logs.append(d)
            with open("pipeline_debug.log", "a", encoding="utf-8") as df:
                df.write(json.dumps(d, ensure_ascii=False) + "\n")
        except Exception:
            pass

    write_debug_line(
        {
            "note": "first_header_overassignment_check",
            "first_header": first_header,
            "total_items": total_items,
            "first_header_count": first_header_count,
            "first_header_ratio": round(first_header_ratio, 3),
            "threshold": OVERASSIGNMENT_THRESHOLD,
        }
    )

    # -----------------------
    # helpers: semantic score & heading assigner
    # -----------------------
    def meaningful(cat: Optional[str]) -> bool:
        return bool(cat) and str(cat).strip().lower() not in (
            "",
            "uncategorized",
            "none",
            "null",
        )

    def semantic_score(a: str, b: str) -> float:
        """Rudimentary semantic similarity 0..1 using token overlap + sequence matcher."""
        if not a or not b:
            return 0.0
        a_norm = re.sub(r"[^\w\s]", " ", a.lower()).split()
        b_norm = re.sub(r"[^\w\s]", " ", b.lower()).split()
        if not a_norm or not b_norm:
            return 0.0
        set_a, set_b = set(a_norm), set(b_norm)
        jaccard = len(set_a & set_b) / max(1, len(set_a | set_b))
        seq_ratio = difflib.SequenceMatcher(
            None, " ".join(a_norm), " ".join(b_norm)
        ).ratio()
        # weighted blend
        return float((0.6 * jaccard) + (0.4 * seq_ratio))

    def assign_best_heading_for_item(item_seq):
        elem = seq_to_elem.get(item_seq)
        if not elem:
            return "Uncategorized"
        page = elem.get("page")
        item_x = elem.get("x")
        item_y = elem.get("y")
        page_headings = headings_by_page.get(page, [])
        if not page_headings:
            all_headings = [h for hl in headings_by_page.values() for h in hl]
            if not all_headings:
                return seq_to_cat.get(item_seq, "Uncategorized")
            best = min(all_headings, key=lambda h: abs(int(h.get("seq", 0)) - item_seq))
            return best.get("category") or seq_to_cat.get(item_seq, "Uncategorized")

        # prefer headings above (y <= item_y)
        above = []
        if item_y is not None:
            above = [
                h
                for h in page_headings
                if h.get("y") is not None and float(h.get("y")) <= float(item_y) + 1e-6
            ]
        candidates = above if above else page_headings

        best = None
        best_score = None
        for h in candidates:
            hy = h.get("y")
            hx = h.get("x")
            ydist = (
                abs((item_y or 0.0) - (hy or 0.0))
                if (isinstance(item_y, (int, float)) and isinstance(hy, (int, float)))
                else 0.0
            )
            xdist = (
                abs((item_x or 0.0) - (hx or 0.0))
                if (isinstance(item_x, (int, float)) and isinstance(hx, (int, float)))
                else 0.0
            )
            # weight vertical proximity higher for headings above
            if above:
                score = ydist + 0.5 * xdist
            else:
                score = ydist + xdist
            if best_score is None or score < best_score:
                best_score = score
                best = h
        return (
            best.get("category") if best else seq_to_cat.get(item_seq, "Uncategorized")
        )

    # -----------------------
    # 6) Per-item deterministic resolution
    # -----------------------
    resolved: List[Dict[str, Any]] = []
    for it in items:
        seq_val = int(it.get("seq", 0))
        parsed_cat = (it.get("parsed_category") or "").strip()
        parsed_conf = float(it.get("confidence", 0.6) or 0.6)
        original_cat = seq_to_cat.get(seq_val, "Uncategorized")
        best_cat = assign_best_heading_for_item(seq_val) or "Uncategorized"

        score_parsed_vs_best = (
            semantic_score(parsed_cat, best_cat) if parsed_cat else 0.0
        )
        score_best_vs_original = (
            semantic_score(best_cat, original_cat) if best_cat else 0.0
        )

        final_cat = parsed_cat or original_cat or best_cat
        action = "keep_parsed_by_default"

        # RULE A: If parsed missing, prefer original (preprocess) then best
        if not meaningful(parsed_cat):
            if meaningful(original_cat):
                final_cat = original_cat
                action = "use_original_missing_parsed"
            elif meaningful(best_cat):
                final_cat = best_cat
                action = "use_best_missing_parsed"
            else:
                final_cat = "Uncategorized"
                action = "unknown_missing_all"

        else:
            # RULE B: If parsed equals original or best -> keep parsed
            if parsed_cat == original_cat or parsed_cat == best_cat:
                final_cat = parsed_cat
                action = "parsed_matches_original_or_best"
            # RULE C: If parsed equals document's first header and overassignment detected -> prefer best_cat
            elif (
                first_header
                and parsed_cat == first_header
                and first_header_ratio > OVERASSIGNMENT_THRESHOLD
                and meaningful(best_cat)
            ):
                final_cat = best_cat
                action = f"override_first_header_ratio_{round(first_header_ratio, 2)}"
            # RULE D: If parsed_conf high AND semantic similarity to best_cat high -> keep parsed
            elif parsed_conf >= 0.8 and score_parsed_vs_best >= 0.55:
                final_cat = parsed_cat
                action = "keep_parsed_high_conf_and_similar_to_best"
            # RULE E: If best_cat is meaningful and appears semantically stronger than parsed vs original -> choose best_cat
            elif (
                meaningful(best_cat)
                and score_parsed_vs_best < 0.35
                and score_best_vs_original >= 0.35
            ):
                final_cat = best_cat
                action = "prefer_best_low_parsed_sim"
            # RULE F: if original is meaningful and parsed weak/low-conf -> prefer original
            elif (
                meaningful(original_cat)
                and parsed_conf < 0.65
                and score_parsed_vs_best < 0.35
            ):
                final_cat = original_cat
                action = "prefer_original_low_conf_parsed"
            else:
                # ambiguous: flag for pass2 if low confidence or low semantic scores
                if (
                    parsed_conf < 0.65
                    or max(score_parsed_vs_best, score_best_vs_original) < 0.35
                ):
                    action = "flag_for_pass2_ambiguous"
                    # keep parsed for now but flagged
                    final_cat = parsed_cat
                else:
                    final_cat = parsed_cat
                    action = "keep_parsed_default"

        resolved.append(
            {
                "seq": seq_val,
                "category": final_cat or "Uncategorized",
                "item": it.get("item") or "Unknown",
                "variation": it.get("variation") or "",
                "price": it.get("price") or "",
                "parsed_category": parsed_cat,
                "original_category": original_cat,
                "best_category": best_cat,
                "parsed_conf": parsed_conf,
                "score_parsed_vs_best": round(score_parsed_vs_best, 3),
                "score_best_vs_original": round(score_best_vs_original, 3),
                "action": action,
            }
        )
        # write per-item debug
        write_debug_line(
            {
                "note": "per_item_resolution",
                "seq": seq_val,
                "item": it.get("item"),
                "action": action,
                "parsed_cat": parsed_cat,
                "original_cat": original_cat,
                "best_cat": best_cat,
                "parsed_conf": parsed_conf,
                "score_parsed_vs_best": round(score_parsed_vs_best, 3),
                "score_best_vs_original": round(score_best_vs_original, 3),
            }
        )

    # -----------------------
    # 7) Ordering: stable sequence -> group by first-occurrence category
    # -----------------------
    resolved.sort(key=lambda r: int(r.get("seq", 0)))
    cat_order: List[str] = []
    for r in resolved:
        c = r.get("category") or "Uncategorized"
        if c not in cat_order:
            cat_order.append(c)

    grouped_ordered: List[Dict[str, Any]] = []
    for c in cat_order:
        items_for_c = [
            r for r in resolved if (r.get("category") or "Uncategorized") == c
        ]
        items_for_c.sort(key=lambda r: int(r.get("seq", 0)))
        grouped_ordered.extend(items_for_c)

    # -----------------------
    # 8) Enrich and produce final CSV rows (with batched descriptions)
    # -----------------------
    # Collect unique items that need a description (not in library, not liquor)
    unique_to_generate = []
    seen_new = set()
    for r in grouped_ordered:
        item = (r.get("item") or "Unknown").strip()
        cat = (r.get("category") or "Uncategorized").strip()
        if not item:
            continue
        key = (cat, item)

        if key in library:
            continue
        if key in seen_new:
            continue
        # use exact-key liquor detection helper already in your code
        cat = (r.get("category") or "").strip()
        itm = (r.get("item") or "").strip()
        norm_text = _normalize_text_for_keyword(f"{cat} {itm}")

        if is_liquor_normalized(norm_text):
            seen_new.add(itm)
            continue

        seen_new.add(item)
        unique_to_generate.append(item)

    # Inner helper: single batched LLM call to generate descriptions for all unseen items
    def _batch_generate_descriptions(
        items_list: List[str],
        category_map: Dict[str, str],
    ) -> Dict[str, Dict[str, str]]:
        """
        Returns mapping item -> {"short_desc":..., "long_desc":...}
        Uses llm_client (if available) and updates/returns library entries.
        Falls back to simple autogenerated strings if LLM unavailable/fails.
        """
        out_map: Dict[str, Dict[str, str]] = {}
        if not items_list:
            return out_map

        # Build prompt in the v2.2 style focused on food-image descriptions
        items_json_list = json.dumps(items_list, ensure_ascii=False)
        prompt = f"""
You are a menu copywriter specialized for AI food-image generation.
Rules:
- For each dish in the input list, produce a short and long description focused on appearance, texture, garnishing and presentation.
- Skip alcoholic liquor items only. 
- Do not skip fruit juices, soft drinks, tea, coffee, mocktails, milkshakes, smoothies, or other non-alcoholic beverages.
- Keep short_description as one short sentence (5-12 words).
- Keep long_description 1-2 sentences (15-25 words) describing visual presentation and garnishes.
Input Items: {items_json_list}

Return a JSON object mapping each dish to an object:
{{ "Dish Name": {{ "short_description": "...", "long_description": "..." }}, ... }}
Return ONLY the JSON object. No prose.
"""
        parsed = {}
        if llm_client is not None:
            try:
                resp = llm_client.generate_content(
                    prompt,
                    generation_config=GenerationConfig(
                        response_mime_type="application/json"
                    ),
                )
                cleaned = (resp.text or "").strip()
                try:
                    parsed = json.loads(cleaned)
                except Exception:
                    # try to extract first JSON object
                    m = re.search(r"\{.*\}", cleaned, re.S)
                    if m:
                        try:
                            parsed = json.loads(m.group(0))
                        except Exception:
                            parsed = {}
                    else:
                        parsed = {}
            except Exception:
                parsed = {}

        # On failure or missing keys, fallback to naive descriptions
        for it in items_list:
            obj = parsed.get(it) if isinstance(parsed, dict) else None
            short_desc = ""
            long_desc = ""
            if isinstance(obj, dict):
                short_desc = (obj.get("short_description") or "").strip()
                long_desc = (obj.get("long_description") or "").strip()
            # if empty, fallback to simple templated text
            if not short_desc:
                short_desc = f"Tasty {it}"
            if not long_desc:
                long_desc = f"{it} prepared with quality ingredients and garnishing."
            # store to out_map and library
            out_map[it] = {"item_sdesc": short_desc, "item_ldesc": long_desc}
            cat = category_map.get(it, "Uncategorized")
            key = (cat, it)
            library.setdefault(key, {})
            library[key]["item_sdesc"] = short_desc
            library[key]["item_ldesc"] = long_desc

        return out_map

    # generate batched descriptions once
    batched_desc_map = {}
    if unique_to_generate:
        category_map = {r["item"]: r["category"] for r in grouped_ordered}
        batched_desc_map = _batch_generate_descriptions(
            unique_to_generate, category_map
        )

    # -----------------------
    # FILTER OUT LIQUOR ROWS ENTIRELY (with normalization)
    # -----------------------
    filtered_grouped = []
    for r in grouped_ordered:
        item = (r.get("item") or "").strip()
        cat = (r.get("category") or "").strip()
        norm_text = _normalize_text_for_keyword(f"{cat} {item}")

        if is_liquor_normalized(norm_text):
            # optional debug
            write_debug_line(
                {
                    "note": "skipped_liquor_row",
                    "seq": r.get("seq"),
                    "item": item,
                    "category": cat,
                }
            )
            continue
        filtered_grouped.append(r)

    # Finally build the CSV-like rows
    final_rows: List[List[str]] = []
    for r in filtered_grouped:
        item = (r.get("item") or "Unknown").strip()
        category = r.get("category") or "Uncategorized"
        variation = r.get("variation") or ""
        price = r.get("price") or ""

        # Use (category, item) as the unique library key
        key = (category, item)

        # --- Item descriptions ---
        if key in library and library[key].get("item_sdesc"):
            short_desc = library[key]["item_sdesc"]
            long_desc = library[key]["item_ldesc"]
        elif item in batched_desc_map:
            short_desc = batched_desc_map[item].get("item_sdesc", "")
            long_desc = batched_desc_map[item].get("item_ldesc", "")
            library.setdefault(key, {})
            library[key]["item_sdesc"] = short_desc
            library[key]["item_ldesc"] = long_desc
        else:
            short_desc = f"Tasty {item}"
            long_desc = f"{item} prepared with quality ingredients."
            library.setdefault(key, {})
            library[key]["item_sdesc"] = short_desc
            library[key]["item_ldesc"] = long_desc

        # --- Category descriptions ---
        if key in library and library[key].get("cat_sdesc"):
            cat_sdesc = library[key]["cat_sdesc"]
            cat_ldesc = library[key]["cat_ldesc"]
        else:
            cat_sdesc, cat_ldesc = get_or_generate_description(
                category, "category", llm_client, library, category
            )
            library.setdefault(key, {})
            library[key]["cat_sdesc"] = cat_sdesc
            library[key]["cat_ldesc"] = cat_ldesc

        # Veg/Egg flags
        veg_flag = is_veg_item(category, item)
        egg_flag = is_egg_item(category, item)

        # --- Append final row ---
        final_rows.append(
            [
                category,
                item,
                variation,
                price,
                veg_flag,
                egg_flag,
                short_desc,
                long_desc,
                cat_sdesc,
                cat_ldesc,
            ]
        )

    # Persist library once at the end
    try:
        save_library(library)
    except Exception:
        pass

    return final_rows


def process_menu_documents(
    file_paths: List[str],
    on_progress: Optional[Callable[[int, str], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
):
    """Main pipeline with progress callbacks. Returns output CSV path."""

    def p(pct: int, msg: str = ""):
        if on_progress:
            on_progress(pct, msg)
        if on_log and msg:
            on_log(msg)

    try:
        p(0, "Preparing files…")
        combined_pdf_bytes = prepare_combined_pdf(file_paths)
        p(10, "Files combined into a single PDF.")

        p(20, "Connecting to Document AI…")
        docai_credentials = service_account.Credentials.from_service_account_file(
            DOCUMENTAI_SERVICE_ACCOUNT_KEY_PATH
        )
        client = documentai.DocumentProcessorServiceClient(
            credentials=docai_credentials,
            client_options=ClientOptions(
                api_endpoint=f"{DOCUMENTAI_LOCATION}-documentai.googleapis.com"
            ),
        )
        raw_document = documentai.RawDocument(
            content=combined_pdf_bytes, mime_type="application/pdf"
        )
        request = documentai.ProcessRequest(
            name=PROCESSOR_VERSION_NAME, raw_document=raw_document
        )
        p(35, "Processing Menu with Document AI…")
        result = client.process_document(request=request)

        p(50, "Serializing Document AI output…")
        doc_json = json.loads(documentai.Document.to_json(result.document))
        with open("raw_docai.json", "w", encoding="utf-8") as f:
            json.dump(doc_json, f, ensure_ascii=False, indent=2)

        p(60, "Removing embedded images / heavy blobs…")
        doc_json_no_images = remove_images_from_json(doc_json)
        with open("raw_docai_noimg.json", "w", encoding="utf-8") as f:
            json.dump(doc_json_no_images, f, ensure_ascii=False, indent=2)

        p(65, "Building LLM-ready JSON with short keys…")
        geometry_json = build_llm_ready_json(doc_json_no_images)
        # Save human-readable LLM input for debugging (pretty-printed)
        with open("geometry_docai.json", "w", encoding="utf-8") as f:
            f.write(geometry_json)

        p(75, "Parsing items with LLM + generating descriptions…")
        final_rows = llm_parse_and_describe(geometry_json)

        p(90, "Writing CSV output…")

        # Output filename based on first input file
        first_file = os.path.basename(file_paths[0])
        base_name, _ = os.path.splitext(first_file)
        output_csv = f"{base_name}_output.csv"

        with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "category",
                    "item",
                    "variation",
                    "price",
                    "veg_flag",
                    "egg_flag",
                    "item_sdesc",
                    "item_ldesc",
                    "cat_sdesc",
                    "cat_ldesc",
                ]
            )
            writer.writerows(final_rows)

        p(100, f"Done. Output saved to {output_csv}")
        return output_csv
    except Exception as exc:
        p(100, f"Error: {exc}")
        raise

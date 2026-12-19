"""Bhashini (ULCA) translation client for NeerRakshak Situation Advisory (22+ languages)."""
import json
import os
import urllib.error
import urllib.request
from functools import lru_cache

BHASHINI_CONFIG_URL = "https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline"
BHASHINI_DEFAULT_INFER_URL = "https://dhruva-api.bhashini.gov.in/services/inference/pipeline"
DEFAULT_PIPELINE_ID = "64392f96daac500b55c543cd"  # MeitY Bhashini standard pipeline

LANGUAGES = {
    "English": "en",
    "Hindi (हिन्दी)": "hi",
    "Marathi (मराठी)": "mr",
    "Bengali (বাংলা)": "bn",
    "Telugu (తెలుగు)": "te",
    "Tamil (தமிழ்)": "ta",
    "Gujarati (ગુજરાતી)": "gu",
    "Kannada (ಕನ್ನಡ)": "kn",
    "Malayalam (മലയാളം)": "ml",
    "Odia (ଓଡ଼ିଆ)": "or",
    "Punjabi (ਪੰਜਾਬੀ)": "pa",
    "Assamese (অসমীয়া)": "as",
    "Urdu (اردو)": "ur",
    "Nepali (नेपाली)": "ne",
    "Sanskrit (संस्कृतम्)": "sa",
    "Konkani (कोंकणी)": "gom",
    "Maithili (मैथिली)": "mai",
    "Dogri (डोगरी)": "doi",
    "Manipuri (মৈতৈলোন্)": "mni",
    "Bodo (बड़ो)": "brx",
    "Santali (ᱥᱟᱱᱛᱟᱲᱤ)": "sat",
    "Sindhi (سنڌي)": "sd",
    "Kashmiri (कॉशुर)": "ks",
}


def _get_creds():
    user_id = os.environ.get("BHASHINI_USER_ID", "").strip()
    ulca_key = os.environ.get("BHASHINI_ULCA_API_KEY", "").strip()
    infer_key = os.environ.get("BHASHINI_INFERENCE_API_KEY", "").strip()
    if not (user_id and ulca_key):
        try:
            import streamlit as st
            user_id = user_id or str(st.secrets.get("BHASHINI_USER_ID", "")).strip()
            ulca_key = ulca_key or str(st.secrets.get("BHASHINI_ULCA_API_KEY", "")).strip()
            infer_key = infer_key or str(st.secrets.get("BHASHINI_INFERENCE_API_KEY", "")).strip()
        except Exception:
            pass
    return user_id, ulca_key, infer_key


def is_configured() -> bool:
    user_id, ulca_key, _ = _get_creds()
    return bool(user_id and ulca_key)


@lru_cache(maxsize=64)
def _get_nmt_config(target_lang: str, user_id: str, ulca_key: str):
    payload = {
        "pipelineTasks": [
            {"taskType": "translation", "config": {"language": {"sourceLanguage": "en", "targetLanguage": target_lang}}}
        ],
        "pipelineRequestConfig": {"pipelineId": DEFAULT_PIPELINE_ID},
    }
    req = urllib.request.Request(
        BHASHINI_CONFIG_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "userID": user_id, "ulcaApiKey": ulca_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ep = data.get("pipelineInferenceAPIEndPoint", {})
    infer_url = ep.get("callbackUrl") or BHASHINI_DEFAULT_INFER_URL
    auth_hdr = ep.get("inferenceApiKey", {})
    auth_name = auth_hdr.get("name", "Authorization")
    auth_val = auth_hdr.get("value", "")
    service_id = ""
    for item in data.get("pipelineResponseConfig", []):
        if item.get("taskType") == "translation":
            cfgs = item.get("config", [])
            if cfgs:
                service_id = cfgs[0].get("serviceId", "")
                break
    return infer_url, auth_name, auth_val, service_id


@lru_cache(maxsize=512)
def translate_text(text: str, target_lang: str) -> str:
    """Translate a single English string into `target_lang` via Bhashini ULCA NMT.
    Returns original text if `target_lang == 'en'` or credentials are missing."""
    if not text or target_lang == "en":
        return text
    user_id, ulca_key, infer_key = _get_creds()
    if not (user_id and ulca_key):
        return text
    try:
        infer_url, auth_name, auth_val, service_id = _get_nmt_config(target_lang, user_id, ulca_key)
        auth_val = infer_key or auth_val
        payload = {
            "pipelineTasks": [
                {
                    "taskType": "translation",
                    "config": {
                        "language": {"sourceLanguage": "en", "targetLanguage": target_lang},
                        **({"serviceId": service_id} if service_id else {}),
                    },
                }
            ],
            "inputData": {"input": [{"source": text}]},
        }
        headers = {"Content-Type": "application/json"}
        if auth_val:
            headers[auth_name] = auth_val
        req = urllib.request.Request(infer_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=12) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        return out["pipelineResponse"][0]["output"][0]["target"]
    except Exception:
        return text


def translate_advisory(ctx: dict, target_lang: str) -> dict:
    """Return a copy of advisory `ctx` with user-facing fields translated to `target_lang`."""
    if target_lang == "en" or not is_configured():
        return ctx
    out = dict(ctx)
    out["headline"] = translate_text(ctx["headline"], target_lang)
    out["preventive"] = [translate_text(x, target_lang) for x in ctx["preventive"]]
    out["conservation"] = [translate_text(x, target_lang) for x in ctx["conservation"]]
    out["crops_avoid"] = translate_text(ctx["crops_avoid"], target_lang)
    out["farmer_care"] = [translate_text(x, target_lang) for x in ctx["farmer_care"]]
    return out

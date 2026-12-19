#!/usr/bin/env python3
"""Enumerate candidate ancestor checkpoints on the Hugging Face Hub.

Runs author listings and keyword searches against the public HF API (no token),
then writes every hit with basic metadata to results/hf_search_hits.json.
Usage: python 01_enumerate_candidates.py [--out results/hf_search_hits.json]
"""
import argparse, json, time, urllib.parse, urllib.request

API = "https://huggingface.co/api/models"
UA = {"User-Agent": "lineage-audit-script"}

AUTHORS = [
    "formospeech", "yfliao", "NYCU", "NTUT", "NTUT-NLP", "ntut-speech", "NYCUSpeech", "nycu-speech",
    "Speech-AI-Research-Center", "SARC", "MediaTek-Research", "TWMAN", "taiwanmobile", "TaiwanMobile",
    "twm", "adi-gov-tw", "moda-gov-tw", "ntuspeechlab", "NTU-NLP-sg", "NUTN-KWS", "JacobLinCool",
    "andybi7676", "ChrisTorng", "Jobaula", "thomas0104", "TSukiLen", "jethrowang", "DuckyBlender",
    "hhim8826", "EricChang", "xmzhu", "cathyi", "voidful", "yentinglin", "MR-Eder", "Jingmiao",
    "cdactvm", "ENERGY-DRINK-LOVE", "tetf", "aiasr", "TaiwanAILabs", "taiwan-ai-labs", "ailabs",
    "NCHC", "nchc", "ITRI", "itri", "iii", "CLiC-Lab", "sinica", "ckiplab", "asus-aics", "APMIC",
    "Hakka-AI", "hakkaAI", "formosa", "FormoSpeech", "ChineseTaigi", "ithuan", "i3thuan5", "suisiann",
    "UDA-LIDI", "united-link", "Yating", "yating", "lianghsun", "aqweteddy", "ZoneTwelve",
    "FunAudioLLM", "BELLE-2", "jonatasgrosman", "alvanlii", "simonl0909", "Oblivion208", "MonoHime",
]
KEYWORDS = [
    "whisper taiwanese", "whisper hakka", "whisper hokkien", "whisper taigi", "whisper nan", "whisper hak",
    "whisper formosan", "whisper zh-TW", "whisper zh_tw", "whisper taiwan", "whisper-large-v2 zh",
    "whisper-large-v2 tw", "whisper-large-v2 taiwanese", "whisper-large-v2 hakka", "whisper-large-v2 nan",
    "whisper-large-v2 chinese", "whisper-large-v2 mandarin", "whisper minnan", "whisper min-nan", "whisper tw",
    "whisper tat", "whisper tai", "whisper formosa", "whisper fsr", "whisper cool", "whisper ntut",
    "whisper nycu", "whisper sixian", "whisper hailu", "whisper tailo", "whisper hanlo", "whisper hat",
    "whisper mandarin", "whisper cantonese", "whisper code-switch", "whisper cs", "whisper zh en",
    "whisper ntuml", "whisper moe", "whisper pts", "whisper ascend", "whisper seame",
    "taiwanese asr", "hakka asr", "taigi", "hakka", "hokkien", "Taiwan-Tongues", "breeze-asr", "breeze asr",
    "large-v2 taiwanese", "large-v2 hakka", "large-v2 nan", "large-v2 hak", "large-v2 tw", "large-v2 zh",
    "large-v2 taigi", "large-v2 hokkien", "large-v2 taiwan",
]

def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:  # retry on transient errors
            err = e; time.sleep(2 * (i + 1))
    return {"error": str(err)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/hf_search_hits.json")
    a = ap.parse_args()
    hits, log = {}, []
    def add(res, why):
        if isinstance(res, dict):
            log.append({"query": why, "error": res.get("error")}); return
        log.append({"query": why, "n": len(res)})
        for m in res:
            h = hits.setdefault(m["id"], {"id": m["id"], "createdAt": m.get("createdAt"), "downloads": m.get("downloads"),
                                          "tags": m.get("tags"), "pipeline_tag": m.get("pipeline_tag"), "found_by": []})
            h["found_by"].append(why)
    for au in AUTHORS:
        add(get(f"{API}?author={urllib.parse.quote(au)}&limit=1000&full=false"), f"author={au}")
    for kw in KEYWORDS:
        add(get(f"{API}?search={urllib.parse.quote(kw)}&limit=1000&full=false"), f"search={kw}")
    json.dump({"queries": log, "hits": sorted(hits.values(), key=lambda x: x["id"])}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(len(hits), "models;", sum(1 for q in log if q.get("n")), "non-empty queries of", len(log))

if __name__ == "__main__":
    main()

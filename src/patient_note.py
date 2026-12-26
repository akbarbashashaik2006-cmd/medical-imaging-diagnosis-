"""Patient explanation: the case result in simple English, Hindi and Telugu.

Every sentence is pre-written. The case facts only choose WHICH sentences are used, and the LLM is not involved:
when Llama 3.2 3B was asked to translate this text (2026-12-21) it turned "do not take antibiotics on your own" into
"take antibiotics" in Telugu, and "chest" into "stretcher" in Hindi. That is not acceptable in text for patients.

The note is a preview until a clinician signs the case. After that it follows the clinician's diagnosis, not the AI's.
"""
from __future__ import annotations

LANGS = {"en": "English", "hi": "हिन्दी", "te": "తెలుగు"}

# Set a language to True once a clinician who speaks it has read every sentence below. The app tells staff until then.
WORDING_REVIEWED = {"en": False, "hi": False, "te": False}

TEXT = {
    "en": {
        "title": "Your chest X-ray result",
        "h_result": "What the X-ray shows",
        "h_next": "What to do now",
        "h_danger": "Go to a hospital immediately if you have",
        "h_medicine": "About medicines",
        "opacity_both": "There are hazy white areas in both lungs. This can be a sign of pneumonia, which is an infection of the lungs.",
        "opacity_right": "There is a hazy white area in the right lung. This can be a sign of pneumonia, which is an infection of the lungs.",
        "opacity_left": "There is a hazy white area in the left lung. This can be a sign of pneumonia, which is an infection of the lungs.",
        "opacity_unknown": "There is a hazy white area in the lungs. This can be a sign of pneumonia, which is an infection of the lungs.",
        "other": "The X-ray does not look completely normal, but it does not look like pneumonia. A doctor needs to find out the reason.",
        "normal": "No clear problem was seen in the lungs.",
        "not_excluded": "But pneumonia cannot be ruled out from this X-ray alone.",
        "by_ai": "A computer program read this X-ray. This is not a final result. A doctor must check it.",
        "by_doctor": "A doctor has checked this result.",
        "next_today": "See a doctor today. Take this paper and your X-ray with you.",
        "next_soon": "See a doctor in the next few days. Take this paper and your X-ray with you.",
        "next_well": "If your cough, fever or breathing trouble continues or gets worse, see a doctor again.",
        "next_signed": "Follow your doctor's advice. If you feel worse, go back to the doctor the same day.",
        "danger": ["trouble breathing", "strong chest pain", "blue lips or face", "confusion, or being very hard to wake", "blood when you cough"],
        "medicine": "Do not take antibiotics on your own. Take only the medicines your doctor gives you.",
    },
    "hi": {
        "title": "आपके सीने के एक्स-रे का नतीजा",
        "h_result": "एक्स-रे में क्या दिखा",
        "h_next": "अब क्या करें",
        "h_danger": "इनमें से कुछ भी हो तो तुरंत अस्पताल जाएँ",
        "h_medicine": "दवा के बारे में",
        "opacity_both": "दोनों फेफड़ों में धुंधले सफ़ेद हिस्से दिखे हैं। यह निमोनिया, यानी फेफड़ों के संक्रमण, का संकेत हो सकता है।",
        "opacity_right": "दाएँ फेफड़े में एक धुंधला सफ़ेद हिस्सा दिखा है। यह निमोनिया, यानी फेफड़ों के संक्रमण, का संकेत हो सकता है।",
        "opacity_left": "बाएँ फेफड़े में एक धुंधला सफ़ेद हिस्सा दिखा है। यह निमोनिया, यानी फेफड़ों के संक्रमण, का संकेत हो सकता है।",
        "opacity_unknown": "फेफड़ों में एक धुंधला सफ़ेद हिस्सा दिखा है। यह निमोनिया, यानी फेफड़ों के संक्रमण, का संकेत हो सकता है।",
        "other": "एक्स-रे पूरी तरह सामान्य नहीं है, लेकिन यह निमोनिया जैसा नहीं लगता। इसकी वजह डॉक्टर को पता करनी होगी।",
        "normal": "फेफड़ों में कोई साफ़ समस्या नहीं दिखी।",
        "not_excluded": "लेकिन सिर्फ़ इस एक्स-रे से यह नहीं कहा जा सकता कि निमोनिया नहीं है।",
        "by_ai": "यह एक्स-रे कंप्यूटर प्रोग्राम ने पढ़ा है। यह अंतिम नतीजा नहीं है। डॉक्टर से इसकी जाँच कराना ज़रूरी है।",
        "by_doctor": "डॉक्टर ने इस नतीजे की जाँच कर ली है।",
        "next_today": "आज ही डॉक्टर को दिखाएँ। यह काग़ज़ और अपना एक्स-रे साथ ले जाएँ।",
        "next_soon": "अगले कुछ दिनों में डॉक्टर को दिखाएँ। यह काग़ज़ और अपना एक्स-रे साथ ले जाएँ।",
        "next_well": "अगर खाँसी, बुखार या साँस की तकलीफ़ बनी रहे या बढ़े, तो फिर से डॉक्टर को दिखाएँ।",
        "next_signed": "डॉक्टर की सलाह मानें। तबीयत बिगड़े तो उसी दिन दोबारा डॉक्टर के पास जाएँ।",
        "danger": ["साँस लेने में तकलीफ़", "सीने में तेज़ दर्द", "होंठ या चेहरा नीला पड़ना", "भ्रम होना या मुश्किल से जागना", "खाँसी में खून आना"],
        "medicine": "अपने आप एंटीबायोटिक दवा न लें। सिर्फ़ वही दवा लें जो डॉक्टर ने दी हो।",
    },
    "te": {
        "title": "మీ ఛాతీ ఎక్స్-రే ఫలితం",
        "h_result": "ఎక్స్-రేలో ఏమి కనిపించింది",
        "h_next": "ఇప్పుడు ఏమి చేయాలి",
        "h_danger": "వీటిలో ఏది ఉన్నా వెంటనే ఆసుపత్రికి వెళ్ళండి",
        "h_medicine": "మందుల గురించి",
        "opacity_both": "రెండు ఊపిరితిత్తుల్లోనూ మసకగా తెల్లటి భాగాలు కనిపించాయి. ఇది న్యుమోనియాకు, అంటే ఊపిరితిత్తుల ఇన్ఫెక్షన్‌కు, సంకేతం కావచ్చు.",
        "opacity_right": "కుడి ఊపిరితిత్తిలో మసకగా తెల్లటి భాగం కనిపించింది. ఇది న్యుమోనియాకు, అంటే ఊపిరితిత్తుల ఇన్ఫెక్షన్‌కు, సంకేతం కావచ్చు.",
        "opacity_left": "ఎడమ ఊపిరితిత్తిలో మసకగా తెల్లటి భాగం కనిపించింది. ఇది న్యుమోనియాకు, అంటే ఊపిరితిత్తుల ఇన్ఫెక్షన్‌కు, సంకేతం కావచ్చు.",
        "opacity_unknown": "ఊపిరితిత్తుల్లో మసకగా తెల్లటి భాగం కనిపించింది. ఇది న్యుమోనియాకు, అంటే ఊపిరితిత్తుల ఇన్ఫెక్షన్‌కు, సంకేతం కావచ్చు.",
        "other": "ఎక్స్-రే పూర్తిగా సాధారణంగా లేదు, కానీ ఇది న్యుమోనియాలా కనిపించడం లేదు. కారణం ఏమిటో డాక్టర్ చూసి చెప్పాలి.",
        "normal": "ఊపిరితిత్తుల్లో స్పష్టమైన సమస్య ఏదీ కనిపించలేదు.",
        "not_excluded": "కానీ ఈ ఎక్స్-రే ఒక్కదానితోనే న్యుమోనియా లేదని చెప్పలేము.",
        "by_ai": "ఈ ఎక్స్-రేను కంప్యూటర్ ప్రోగ్రామ్ చదివింది. ఇది తుది ఫలితం కాదు. డాక్టర్ దీన్ని తప్పకుండా పరిశీలించాలి.",
        "by_doctor": "డాక్టర్ ఈ ఫలితాన్ని పరిశీలించారు.",
        "next_today": "ఈ రోజే డాక్టర్‌కు చూపించుకోండి. ఈ కాగితాన్ని, మీ ఎక్స్-రేను వెంట తీసుకెళ్ళండి.",
        "next_soon": "కొద్ది రోజుల్లో డాక్టర్‌కు చూపించుకోండి. ఈ కాగితాన్ని, మీ ఎక్స్-రేను వెంట తీసుకెళ్ళండి.",
        "next_well": "దగ్గు, జ్వరం లేదా శ్వాస ఇబ్బంది తగ్గకపోయినా, పెరిగినా మళ్ళీ డాక్టర్‌కు చూపించుకోండి.",
        "next_signed": "డాక్టర్ చెప్పిన సలహా పాటించండి. ఆరోగ్యం క్షీణిస్తే అదే రోజు మళ్ళీ డాక్టర్ దగ్గరికి వెళ్ళండి.",
        "danger": ["శ్వాస తీసుకోవడంలో ఇబ్బంది", "ఛాతీలో తీవ్రమైన నొప్పి", "పెదవులు లేదా ముఖం నీలంగా మారడం", "అయోమయం, లేదా నిద్ర లేపడం కష్టంగా ఉండటం", "దగ్గినప్పుడు రక్తం పడటం"],
        "medicine": "మీ అంతట మీరే యాంటీబయాటిక్ మందులు వేసుకోవద్దు. డాక్టర్ ఇచ్చిన మందులు మాత్రమే వేసుకోండి.",
    },
}


def _choose(case: dict) -> tuple[list[str], list[str], str]:
    """The case facts -> (result keys, next-step keys, state). state: preview | signed | rejected."""
    sign = case.get("signoff") or {}
    status = sign.get("status")
    if status == "rejected":
        return [], [], "rejected"
    signed = bool(status)
    ai_label = case["vision"]["label"]
    label = (sign.get("final_diagnosis") or ai_label) if signed else ai_label

    if label == "Lung Opacity":
        # The AI's side is used only if the clinician kept both the AI's label and its impression text.
        keep_side = label == ai_label and not case["report"].get("clinician_impression")
        sides = {l["side"] for l in case["findings"]["lesions"]} if keep_side else set()
        result = ["opacity_both" if len(sides) == 2 else f"opacity_{sides.pop()}" if sides else "opacity_unknown"]
    else:
        result = ["other" if label == "Other Abnormality" else "normal"]

    if signed:
        return result + ["by_doctor"], ["next_signed"] + (["next_well"] if label == "Normal" else []), "signed"
    priority = case["priority"]
    if label != "Lung Opacity" and priority in ("URGENT", "HIGH"):
        result.append("not_excluded")
    nxt = {"URGENT": "next_today", "HIGH": "next_today", "ROUTINE": "next_soon"}.get(priority, "next_well")
    return result + ["by_ai"], [nxt], "preview"


def build(case: dict) -> dict:
    """The note in every language. `notes` is empty when the clinician rejected the AI report."""
    result, nxt, state = _choose(case)
    sign = case.get("signoff") or {}
    notes = {} if state == "rejected" else {
        lang: {"title": t["title"], "h_result": t["h_result"], "result": [t[k] for k in result],
               "h_next": t["h_next"], "next": [t[k] for k in nxt],
               "h_danger": t["h_danger"], "danger": t["danger"], "h_medicine": t["h_medicine"], "medicine": t["medicine"]}
        for lang, t in TEXT.items()}
    return {"state": state, "languages": LANGS, "notes": notes, "wording_reviewed": WORDING_REVIEWED,
            "case_id": case["case_id"], "clinician": sign.get("clinician", ""), "time": sign.get("time", "")}

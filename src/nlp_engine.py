import re
from sentence_transformers import SentenceTransformer
import numpy as np

AR_POS = {"رائع", "ممتاز", "جيد", "جميل", "شكرا", "سعيد", "مبسوط"}
AR_NEG = {"سيء", "حزين", "غاضب", "糟", "كرهت", "مش راضي", "زعلان", "سيئ"}
EN_POS = {"great", "good", "awesome", "love", "thanks", "happy"}
EN_NEG = {"bad", "sad", "angry", "hate", "upset"}


def detect_lang(text: str) -> str:
    return "ar" if re.search(r"[\u0600-\u06FF]", text) else "en"


class NLPEngine:
    def __init__(self, emb_model_name: str):
        self.model = SentenceTransformer(emb_model_name)

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return np.array(vecs, dtype="float32")

    def sentiment(self, text: str) -> str:
        lang = detect_lang(text)
        t = text.lower()
        if lang == "ar":
            if any(w in t for w in AR_POS):
                return "positive"
            if any(w in t for w in AR_NEG):
                return "negative"
        else:
            if any(w in t for w in EN_POS):
                return "positive"
            if any(w in t for w in EN_NEG):
                return "negative"
        return "neutral"

    def intent(self, text: str) -> str:
        t = text.strip().lower()
        if any(k in t for k in ["ما هو", "what is", "اشرح", "explain"]):
            return "ask_explain"
        if any(k in t for k in ["خطوات", "how to", "كيف"]):
            return "ask_procedure"
        if any(k in t for k in ["ذكرني", "remind", "تذكير"]):
            return "set_reminder"
        if any(k in t for k in ["بحث", "search", "ابحث"]):
            return "search"
        return "chitchat"

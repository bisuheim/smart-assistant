from src.cache import MemoryStore
from src.nlp import NLPEngine

# src/assistant.py (مقتطف)
class LocalAssistant:
    def __init__(self, cfg: dict):
        db_path = cfg.get("db_path", "./data/memory.sqlite")
        model_name = cfg.get(
            "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.mem = MemoryStore(db_path)
        self.nlp = NLPEngine(model_name)
        # باقي التهيئة...

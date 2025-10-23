import os
import faiss
import numpy as np
import pickle
from typing import List, Tuple


class VectorIndex:
    def __init__(self, dim: int, index_path: str):
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        self.dim = dim
        self.index_path = index_path
        self.ids: List[int] = []
        self._load_or_init()

    def _load_or_init(self):
        meta_path = self.index_path + ".ids.pkl"
        if os.path.exists(self.index_path) and os.path.exists(meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(meta_path, "rb") as f:
                self.ids = pickle.load(f)
        else:
            self.index = faiss.IndexFlatIP(self.dim)
            self.ids = []

    def add(self, vec: np.ndarray, msg_id: int):
        v = vec.astype("float32")
        faiss.normalize_L2(v)
        self.index.add(v)
        self.ids.append(msg_id)

    def search(self, vec: np.ndarray, k: int) -> List[Tuple[int, float]]:
        v = vec.astype("float32")
        faiss.normalize_L2(v)
        D, indices = self.index.search(v, k)
        out = []
        for j, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            out.append((self.ids[idx], float(D[0][j])))
        return out

    def persist(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.index_path + ".ids.pkl", "wb") as f:
            pickle.dump(self.ids, f)

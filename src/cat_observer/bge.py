"""Optional local BGE retrieval. No network access or model downloads."""
from functools import lru_cache
from pathlib import Path

import numpy as np


class BgeRanker:
    """Encode only the records allowed by the caller's identity and date filters."""

    def __init__(self, directory: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        model = directory / "model_optimized.onnx"
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.encode_documents = lru_cache(maxsize=16)(self._encode)

    def _encode(self, texts: tuple[str, ...]) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), 16):
            tokens = self.tokenizer.encode_batch(list(texts[start:start + 16]))
            inputs = {
                "input_ids": [item.ids for item in tokens],
                "attention_mask": [item.attention_mask for item in tokens],
                "token_type_ids": [item.type_ids for item in tokens],
            }
            data = {name: np.asarray(inputs[name], dtype=np.int64) for name in self.inputs}
            hidden = self.session.run(["last_hidden_state"], data)[0]
            vectors = hidden[:, 0, :]
            batches.append(vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12))
        return np.concatenate(batches)

    def __call__(self, records: list[dict], query: str) -> list[dict]:
        if not records:
            return []
        texts = tuple(f"{row['category']} {row['text']}" for row in records)
        docs = self.encode_documents(texts)
        question = self._encode(("为这个句子生成表示以用于检索相关文章：" + query,))[0]
        scores = docs @ question
        return [records[i] for i in np.argsort(-scores, kind="stable")]

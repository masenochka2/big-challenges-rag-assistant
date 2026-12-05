import numpy as np


MODELS = {
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
               "e8f8c211226b894fcb81acc59f3b34ba3efd5f42", 128),
    "e5": ("intfloat/multilingual-e5-small",
           "614241f622f53c4eeff9890bdc4f31cfecc418b3", 512),
    "reranker": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                 "1427fd652930e4ba29e8149678df786c240d8825", 512),
}

MODELS.update({
    "e5_base": ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a", 512),
    "e5_large": ("intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", 512),
})


class Encoder:
    def __init__(self, name, directory, threads):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        ort.disable_telemetry_events()
        self.name = name
        self.limit = MODELS[name][2]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory/name/"model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(directory/name/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.limit)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.inputs = {x.name for x in self.session.get_inputs()}

    def run(self, texts):
        enc = self.tokenizer.encode_batch(texts)
        mask = np.array([x.attention_mask for x in enc], dtype=np.int64)
        values = {
            "input_ids": np.array([x.ids for x in enc], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([x.type_ids for x in enc], dtype=np.int64),
        }
        output = self.session.run(None, {k: v for k, v in values.items() if k in self.inputs})[0]
        return output, mask

    def prepare(self, text, is_query=False):
        if self.name.startswith("e5"):
            return ("query: " if is_query else "passage: ") + text
        return text

    def embedding(self, texts, is_query=False, batch=8):
        out = []
        texts = [self.prepare(t, is_query) for t in texts]
        for i in range(0, len(texts), batch):
            hidden, mask = self.run(texts[i:i+batch])
            pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            out.append((pooled/np.maximum(norms, 1e-12)).astype(np.float32))
        return np.vstack(out)

    def corpus_truncation(self, texts):
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        lengths = [len(self.tokenizer.encode(self.prepare(t)).ids) for t in texts]
        self.tokenizer.enable_truncation(max_length=self.limit)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        return {"max_length": self.limit, "truncated_cards": sum(x>self.limit for x in lengths),
                "median_tokens": float(np.median(lengths)), "max_tokens": max(lengths)}

    def rerank(self, query, texts):
        scores = []
        # Cross-encoder sees the query and passage together, unlike the bi-encoder.
        for start in range(0, len(texts), 8):
            out, _ = self.run([(query, text) for text in texts[start:start+8]])
            scores.extend(np.asarray(out).reshape(-1).tolist())
        assert len(scores) == len(texts)
        return np.array(scores)

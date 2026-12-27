"""
Purpose: Official TinyLlama tokenizer from assets/tokenizer or a local Hub cache.
Inputs: Tokenizer directory or hub id.
Outputs: Token ids. Pad id stays 2, never 32000.
"""

from __future__ import annotations

from pathlib import Path


class OfficialTokenizer:
    def __init__(self, tokenizer_dir=None, hub_id=None):
        self.backend = None
        self.tok = None
        self._kind = None
        directory = Path(tokenizer_dir) if tokenizer_dir else None
        if directory is not None and (directory / "tokenizer.json").is_file():
            self._load_dir(directory)
            self.backend = "local_dir"
            return
        if hub_id:
            try:
                from transformers import AutoTokenizer

                self.tok = AutoTokenizer.from_pretrained(hub_id, local_files_only=True)
                self._kind = "transformers"
                self.backend = "hub_cache"
                return
            except Exception:
                self.tok = None
        raise FileNotFoundError("official TinyLlama tokenizer is not local")

    def _load_dir(self, directory):
        try:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
            self._kind = "transformers"
            return
        except Exception:
            pass
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        # tokenizers 1.0 keeps encode/decode on the compiled object.
        if not hasattr(tok, "encode") and hasattr(tok, "compile"):
            tok = tok.compile()
        self.tok = tok
        self._kind = "tokenizers"

    def encode(self, text, add_bos=False):
        if self._kind == "transformers":
            ids = self.tok.encode(text, add_special_tokens=False)
            bos = self.tok.bos_token_id
        else:
            encoded = self.tok.encode(str(text), add_special_tokens=False)
            ids = list(encoded.ids) if hasattr(encoded, "ids") else list(encoded)
            bos = 1
        if add_bos:
            ids = [bos] + ids
        return ids

    def decode(self, ids):
        ids = [int(i) for i in ids]
        if self._kind == "transformers":
            return self.tok.decode(ids, skip_special_tokens=True)
        return self.tok.decode(ids, skip_special_tokens=True)


class DummyTokenizer:
    """Word-level fallback. Not the official tokenizer."""

    def __init__(self, vocab_size=32000):
        self.vocab_size = vocab_size
        self.backend = "dummy_word_level"

    def encode(self, text, add_bos=False):
        pieces = str(text).replace("\n", " ").split()
        ids = []
        for piece in pieces:
            acc = 0
            for ch in piece:
                acc = (acc * 131 + ord(ch)) % (self.vocab_size - 4)
            ids.append(3 + acc)
        if add_bos:
            ids = [1] + ids
        return ids or [3]

    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)

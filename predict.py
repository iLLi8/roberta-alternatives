# predict.py
from typing import List, Dict, Any
import torch
from transformers import RobertaTokenizer, RobertaForMaskedLM

class Predictor:
    def setup(self):
        # Load model + tokenizer once
        self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
        self.model = RobertaForMaskedLM.from_pretrained("roberta-base")
        self.model.eval()

    def predict(self, text: str, target_words: List[str], top_k: int = 5, min_conf: float = 0.05) -> Dict[str, Any]:
        """
        Inputs:
          text: full input text (sentence or paragraph)
          target_words: words you want alternatives for (e.g. ["foundation","improve"])
          top_k: how many suggestions per word
          min_conf: confidence threshold to filter weak suggestions

        Output:
          {"alternatives": {"foundation": ["base","framework",...], ...}}
        """
        if not text or not text.strip():
            return {"alternatives": {}}

        # Tokenize once
        enc = self.tokenizer(text, return_tensors="pt")
        input_ids = enc["input_ids"][0]
        tokens = [self.tokenizer.decode([tid]).strip() for tid in input_ids.tolist()]

        # Normalize targets
        targets = set([w.lower() for w in (target_words or []) if isinstance(w, str) and w.strip()])

        results: Dict[str, List[str]] = {}

        # If no explicit targets provided, consider all alphabetic tokens (small inputs)
        consider_all = len(targets) == 0

        for idx, tok in enumerate(tokens):
            tok_l = tok.lower()

            # Skip special tokens and non-alpha
            if tok in (self.tokenizer.cls_token, self.tokenizer.sep_token, self.tokenizer.pad_token):
                continue
            if not tok_l.isalpha():
                continue

            if not consider_all and tok_l not in targets:
                continue

            # Mask exact token index
            masked = input_ids.clone()
            masked[idx] = self.tokenizer.mask_token_id

            with torch.no_grad():
                out = self.model(input_ids=masked.unsqueeze(0))
                logits = out.logits[0, idx]
                probs = torch.softmax(logits, dim=-1)

            top_probs, top_ids = torch.topk(probs, k=top_k)
            candidates = []
            for p, wid in zip(top_probs.tolist(), top_ids.tolist()):
                cand = self.tokenizer.decode([wid]).strip()
                if cand.isalpha() and p >= min_conf and cand.lower() != tok_l:
                    candidates.append(cand)

            if candidates:
                # Key by the original token (lowercased)
                results[tok_l] = candidates

        return {"alternatives": results}

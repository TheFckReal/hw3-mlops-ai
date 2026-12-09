"""BM25+ и объединение рангов на небольшом корпусе доступных фрагментов."""

import re

from rank_bm25 import BM25Plus

_TOKEN = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_DASHES = str.maketrans("‐‑–", "---")
_RRF_K = 60


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold().translate(_DASHES))


def hybrid_top_k(dense: list[dict], query: str, k: int) -> list[dict]:
    terms = list(dict.fromkeys(_tokens(query)))
    if not terms or not dense or k <= 0:
        return dense[:max(0, k)]

    corpus = [_tokens(f"{hit['title']}\n{hit['text']}") for hit in dense]
    query_terms = set(terms)
    if not any(query_terms.intersection(tokens) for tokens in corpus):
        return dense[:k]

    scores = BM25Plus(corpus).get_scores(terms)
    matching = (i for i, tokens in enumerate(corpus) if query_terms.intersection(tokens))
    sparse = sorted(matching, key=lambda i: (-scores[i], dense[i]["chunk_id"]))[:k]
    dense_ranks = {i: i + 1 for i in range(min(k, len(dense)))}
    sparse_ranks = {i: rank for rank, i in enumerate(sparse, 1)}

    def key(i: int):
        score = sum(1 / (_RRF_K + ranks[i]) for ranks in (dense_ranks, sparse_ranks) if i in ranks)
        return -score, i not in sparse_ranks, dense[i]["chunk_id"]

    fused = sorted(dense_ranks.keys() | sparse_ranks.keys(), key=key)[:k]
    return [{**dense[i], "lexical_match": i in sparse_ranks} for i in fused]

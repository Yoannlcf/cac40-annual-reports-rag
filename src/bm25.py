"""BM25: the classic keyword-ranking formula used by search engines.

Our naive keyword search (search_keyword.py) needed the exact phrase.
BM25 is smarter: it splits the question into words and gives each text a
score. A word counts more when:
  * it appears often in the text (but with diminishing returns, k1),
  * it is rare in the whole corpus ("Buberl" is worth more than "groupe"),
  * the text is short (a word in a 3-line chunk matters more, b).

We code it ourselves (about 40 lines) to understand it. It will be one
half of the hybrid search later on.
"""

import math
import re
import unicodedata
from collections import Counter

# Very common French words that carry no meaning for search.
STOPWORDS = set("""
a au aux avec ce ces cette d dans de des du elle en est et il ils l la le les
leur leurs lui mais me meme n ne ni nos notre nous on ou par pas pour qu que
qui s sa se ses son sont sur ta te tes ton tu un une vos votre vous y ete etre
a-t-il quel quelle quels quelles combien comment
""".split())

_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase, remove accents, split into words, drop stopwords."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [w for w in _WORD.findall(text) if w not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / max(len(self.docs), 1)
        n = len(self.docs)
        df = Counter(word for d in self.docs for word in d)  # in how many texts
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        words = [w for w in tokenize(query) if w in self.idf]
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            for w in words:
                tf = doc.get(w, 0)
                if tf:
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out

    def top(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Return the k best (index, score), best first."""
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        return sorted(scored, key=lambda x: -x[1])[:k]

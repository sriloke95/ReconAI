"""Local policy retrieval with offline lexical and optional semantic backends."""
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"
MODEL = POLICY_DIR.parent / "artifacts" / "embedding-model"


class PolicyIndex:
    def __init__(self, semantic=False):
        paths = sorted(POLICY_DIR.glob("*.md"))
        self.ids = [path.stem for path in paths]
        self.documents = [path.read_text(encoding="utf-8") for path in paths]
        self.collection = None
        if semantic:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(str(MODEL), local_files_only=True)
            settings = chromadb.Settings(anonymized_telemetry=False)
            self.collection = chromadb.EphemeralClient(settings=settings).get_or_create_collection("recon_policies")
            self.collection.upsert(ids=self.ids, documents=self.documents,
                                   embeddings=self.encode(self.documents))
        else:
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            self.matrix = self.vectorizer.fit_transform(self.documents)

    def encode(self, texts):
        return self.encoder.encode(texts, normalize_embeddings=True).tolist()

    def search(self, question, limit=2):
        if self.collection is not None:
            result = self.collection.query(query_embeddings=self.encode([question]), n_results=limit)
            return [{"source": key, "excerpt": doc}
                    for key, doc in zip(result["ids"][0], result["documents"][0])]
        scores = (self.matrix @ self.vectorizer.transform([question]).T).toarray().ravel()
        ranked = scores.argsort()[::-1][:limit]
        return [{"source": self.ids[i], "excerpt": self.documents[i]} for i in ranked if scores[i] >= .08]

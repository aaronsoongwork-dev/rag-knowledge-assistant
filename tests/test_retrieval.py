from types import SimpleNamespace

import pytest

from app.embeddings import CohereEmbedder, HashingEmbedder, PineconeEmbedder
from app.models import Chunk, ProviderError
from app.retrieval import BM25Index, reciprocal_rank_fusion
from app.retrieval.rerank import CohereReranker
from app.vectorstore import LocalVectorStore, PineconeVectorStore


def test_bm25_ranks_matching_documents_and_ignores_stopwords():
    index = BM25Index()
    index.build([
        ("a", "The vacation policy grants twenty vacation days."),
        ("b", "Password rules: use a long password."),
        ("c", "The office is closed on public holidays."),
    ])
    assert [i for i, _ in index.search("vacation days", 3)] == ["a"]
    assert index.search("password", 3)[0][0] == "b"
    assert index.search("the and of", 3) == []  # only stopwords
    assert index.search("", 3) == []
    assert BM25Index().search("anything", 3) == []


def test_bm25_scores_are_positive_even_for_common_terms():
    index = BM25Index()
    index.build([("a", "policy one"), ("b", "policy two"), ("c", "policy three")])
    results = index.search("policy", 3)
    assert len(results) == 3 and all(score > 0 for _, score in results)


def test_bm25_stemming_matches_plurals():
    index = BM25Index()
    index.build([("a", "Our laptop policies"), ("b", "Kitchen rules")])
    assert index.search("laptops policy", 2)[0][0] == "a"


def test_rrf_math_and_ranks():
    fused = reciprocal_rank_fusion({"bm25": ["a", "b", "c"], "vector": ["b", "d"]}, k=60)
    scores = {h.id: h.score for h in fused}
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert [h.id for h in fused][0] == "b"
    assert next(h for h in fused if h.id == "b").ranks == {"bm25": 2, "vector": 1}
    # duplicates within one list are ignored
    dup = reciprocal_rank_fusion({"x": ["a", "a", "b"]}, k=60)
    assert {h.id: h.ranks["x"] for h in dup} == {"a": 1, "b": 2}
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"x": ["a"]}, k=0)


def _chunk(i: str, text: str = "text") -> Chunk:
    return Chunk(id=i, doc_id="d", filename="f.txt", chunk_index=0, text=text)


def test_local_vector_store_cosine_search_persist_delete(settings):
    from app.docstore import DocStore

    store_db = DocStore(settings.db_path)
    store_db.add_document(doc_id="d", filename="f.txt", file_type="txt", sha256="h", size_bytes=1,
                          chunks=[_chunk("x"), _chunk("y"), _chunk("z")])
    store = LocalVectorStore(store_db)
    store.upsert([_chunk("x"), _chunk("y"), _chunk("z")], [[1, 0], [0.7, 0.7], [0, 1]])
    assert [cid for cid, _ in store.query([1, 0.1], 2)] == ["x", "y"]
    assert store.query([0, 0], 2) == []
    # persisted: a fresh store loads the same vectors
    assert [cid for cid, _ in LocalVectorStore(store_db).query([0, 1], 1)] == ["z"]
    # upsert replaces rather than duplicates
    store.upsert([_chunk("x")], [[0, 1]])
    assert len(store.query([1, 0], 10)) == 3
    store.delete(["z"])
    assert {cid for cid, _ in store.query([0, 1], 10)} == {"x", "y"}
    with pytest.raises(ProviderError):
        store.upsert([_chunk("x")], [[1, 0, 0]])
    store.clear()
    assert store.query([1, 0], 5) == []
    store_db.close()


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(dim=64)
    v1, v2 = e.embed_query("vacation policy"), e.embed_documents(["vacation policy"])[0]
    assert v1 == v2 and len(v1) == 64
    assert sum(x * x for x in v1) == pytest.approx(1.0)
    assert e.embed_query("the of and") == [0.0] * 64


def test_cohere_embedder_batches_and_uses_input_types():
    calls = []

    def embed(**kw):
        calls.append(kw)
        return SimpleNamespace(embeddings=SimpleNamespace(float_=[[0.1, 0.2]] * len(kw["texts"])))

    e = CohereEmbedder("key", "embed-v4.0", client=SimpleNamespace(embed=embed))
    assert len(e.embed_documents([f"t{i}" for i in range(100)])) == 100
    assert [len(c["texts"]) for c in calls] == [96, 4]
    assert calls[0]["input_type"] == "search_document" and calls[0]["embedding_types"] == ["float"]
    e.embed_query("q")
    assert calls[-1]["input_type"] == "search_query"


def test_pinecone_embedder_parses_dense_embeddings():
    calls = []

    def embed(**kw):
        calls.append(kw)
        return SimpleNamespace(data=[SimpleNamespace(values=[1.0, 2.0]) for _ in kw["inputs"]])

    e = PineconeEmbedder("key", "llama-text-embed-v2", client=SimpleNamespace(inference=SimpleNamespace(embed=embed)))
    assert e.embed_documents(["a", "b"]) == [[1.0, 2.0], [1.0, 2.0]]
    assert calls[0]["parameters"]["input_type"] == "passage"
    assert e.embed_query("q") == [1.0, 2.0] and calls[-1]["parameters"]["input_type"] == "query"


def test_cohere_reranker_maps_indexes_and_sorts():
    def rerank(**kw):
        assert kw["top_n"] == 2 and kw["documents"][0].startswith("f.txt\n")
        return SimpleNamespace(results=[SimpleNamespace(index=2, relevance_score=0.4),
                                        SimpleNamespace(index=0, relevance_score=0.9)])

    r = CohereReranker("key", "rerank-v3.5", client=SimpleNamespace(rerank=rerank))
    assert r.rerank("q", [_chunk("a"), _chunk("b"), _chunk("c")], 2) == [(0, 0.9), (2, 0.4)]
    assert r.rerank("q", [], 2) == []


class FakePineconeIndex:
    def __init__(self):
        self.records = {}

    def upsert(self, vectors, namespace):
        for v in vectors:
            self.records[v["id"]] = v

    def query(self, vector, top_k, namespace, include_metadata):
        matches = [SimpleNamespace(id=i, score=1.0) for i in list(self.records)[:top_k]]
        return SimpleNamespace(matches=matches)

    def delete(self, ids=None, delete_all=False, namespace=""):
        if delete_all:
            self.records.clear()
        for i in ids or []:
            self.records.pop(i, None)


class FakePinecone:
    def __init__(self, existing_dim=None):
        self.index = FakePineconeIndex()
        self.created = None
        self.existing_dim = existing_dim

    def has_index(self, name):
        return self.existing_dim is not None or self.created is not None

    def create_index(self, **kw):
        self.created = kw

    def describe_index(self, name):
        return SimpleNamespace(dimension=self.existing_dim or self.created["dimension"])

    def Index(self, name):
        return self.index


def test_pinecone_store_creates_index_lazily_and_round_trips():
    pc = FakePinecone()
    store = PineconeVectorStore(api_key="k", index_name="kb", namespace="ns", cloud="aws", region="us-east-1", client=pc)
    assert store.query([1.0, 0.0], 5) == []  # no index yet: nothing to search, nothing created
    assert pc.created is None
    chunk = Chunk(id="c1", doc_id="d", filename="f.pdf", chunk_index=0, text="hello", page=3, heading=None)
    store.upsert([chunk], [[1.0, 0.0]])
    assert pc.created["dimension"] == 2 and pc.created["metric"] == "cosine"
    meta = pc.index.records["c1"]["metadata"]
    assert meta == {"doc_id": "d", "filename": "f.pdf", "chunk_index": 0, "text": "hello", "page": 3}  # no None values
    assert store.query([1.0, 0.0], 5) == [("c1", 1.0)]
    store.delete(["c1"])
    assert store.query([1.0, 0.0], 5) == []


def test_pinecone_store_rejects_dimension_mismatch():
    store = PineconeVectorStore(api_key="k", index_name="kb", namespace="ns", cloud="aws", region="us-east-1",
                                client=FakePinecone(existing_dim=1024))
    with pytest.raises(ProviderError, match="dimension 1024"):
        store.upsert([_chunk("a")], [[1.0, 0.0]])

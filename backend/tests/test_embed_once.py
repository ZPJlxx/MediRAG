"""_search_core 的 embed-once 保障：首查先初始化运行时，再单次查询向量化。

回归背景：_embeddings 原本在 get_retriever 内才初始化，_search_core 直接
embed_query 必然 AttributeError，退化为每文件各调一次 embedding API。
"""

import sys

from app.rag.knowledge_manager import KnowledgeManager

# 注意：`from app.rag import knowledge_manager` 拿到的是 __init__.py 重导出的单例实例，
# 不是模块本身；patch 模块级函数必须从 sys.modules 取真实模块对象。
km_module = sys.modules["app.rag.knowledge_manager"]


class _FakeEmbeddings:
    def __init__(self):
        self.query_calls = 0

    def embed_query(self, text):
        self.query_calls += 1
        return [0.1, 0.2, 0.3]


def _fresh_manager():
    """绕过单例缓存造一个未初始化运行的实例（模拟进程首查前状态）。"""
    manager = KnowledgeManager.__new__(KnowledgeManager)
    manager._initialize()
    assert manager._embeddings is None
    return manager


def _patch_runtime_status(monkeypatch, knowledge_ready=True):
    """隔离指纹探测与 rerank 客户端，让 _ensure_runtime 完全走本地路径（无网络）。"""
    monkeypatch.setattr(
        km_module,
        "get_retrieval_runtime_status",
        lambda: {
            "embedding": {
                "provider": "test",
                "model": "fake-embedding",
                "fingerprint": "test-fp" if knowledge_ready else None,
                "status_message": "ok" if knowledge_ready else "缺少 API Key",
            },
            "rerank": {"provider": "disabled", "model": "", "enabled": False, "available": False},
            "knowledge_ready": knowledge_ready,
        },
    )


def test_first_search_initializes_runtime_and_embeds_once(monkeypatch):
    manager = _fresh_manager()
    fake_embeddings = _FakeEmbeddings()
    monkeypatch.setattr(km_module, "get_embedding_client", lambda: fake_embeddings)
    _patch_runtime_status(monkeypatch)

    received = {}

    class _FakeRetriever:
        def invoke_with_vector(self, query, query_vector):
            received["vector"] = list(query_vector)
            return []

        def invoke(self, query):
            received["vector"] = None
            return []

    monkeypatch.setattr(manager, "get_retriever", lambda file_name: _FakeRetriever())
    monkeypatch.setattr(manager, "list_files", lambda: ["a.md"])

    manager.search("青霉素过敏用什么药")

    assert fake_embeddings.query_calls == 1  # embed-once：查询只向量化一次
    assert received["vector"] == [0.1, 0.2, 0.3]  # 预算向量透传给各文件检索器


def test_runtime_not_ready_degrades_without_crash(monkeypatch):
    """embedding 不可用时保持旧行为：向量化降级为无向量路径，检索器不可用则跳过。"""
    manager = _fresh_manager()
    _patch_runtime_status(monkeypatch, knowledge_ready=False)

    monkeypatch.setattr(manager, "get_retriever", lambda file_name: None)
    monkeypatch.setattr(manager, "list_files", lambda: ["a.md"])

    assert manager.search("任意问题") == []
    assert manager._embeddings is None

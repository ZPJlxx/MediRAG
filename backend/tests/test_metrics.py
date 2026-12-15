"""Prometheus 指标回归测试：/metrics 暴露、路由模板标签、业务埋点、护栏计数。

指标是进程级单例，断言一律比较「调用前后的增量」，不依赖绝对值。
全部不联网、不需要密钥：LLM / 检索 / rerank / embedding 均用假对象。
"""

import inspect
import time
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

_DIST_ASSETS = Path(__file__).resolve().parents[2] / "frontend" / "dist" / "assets"


def _sample(name: str, labels: dict | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """登录限流按 IP 全局累计：本模块的登录请求不能挤占其他测试模块的配额。"""
    from app.api import rate_limit

    rate_limit._limiter.reset()
    yield
    rate_limit._limiter.reset()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """(TestClient, 临时库会话工厂)。隔离方式与 test_observability 一致。"""
    import app.core.database as db_mod
    from app.core.database import Base
    import app.models.entities  # noqa: F401

    test_engine = create_engine(
        f"sqlite:///{(tmp_path / 'metrics.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    monkeypatch.setattr(db_mod, "engine", test_engine)
    monkeypatch.setattr(db_mod, "SessionLocal", TestSessionLocal)
    import app.medical.workflow as workflow_mod
    monkeypatch.setattr(workflow_mod, "SessionLocal", TestSessionLocal)
    # 启动自检按 settings.database_url 探测，测试环境指向临时 SQLite
    from app.core.config import settings as app_settings
    probe_url = f"sqlite:///{(tmp_path / 'probe.db').as_posix()}"
    monkeypatch.setattr(type(app_settings), "database_url", property(lambda self: probe_url), raising=False)
    monkeypatch.setattr(type(app_settings), "is_sqlite", property(lambda self: True), raising=False)
    Base.metadata.create_all(bind=test_engine)

    from app.core.security import hash_password
    from app.models.entities import InquiryRecord, SysUser
    from app.schemas.medical import InquiryStatus
    session = TestSessionLocal()
    doctor = SysUser(username="doctor", password_hash=hash_password("doctor123"), nickname="d", role="doctor")
    session.add(doctor)
    session.flush()
    # 依次为：等待化验 ×2（id 1、2）、等待补充信息（id 3）、已完成（id 4）
    for status in (InquiryStatus.WAITING_LAB, InquiryStatus.WAITING_LAB,
                   InquiryStatus.WAITING_CLARIFICATION, InquiryStatus.COMPLETED):
        session.add(InquiryRecord(doctor_id=doctor.id, patient_name=f"p{status.value}", main_status=status.value,
                                  symptom_description="头晕", allergy_history="[]", use_rag=True))
    session.commit()
    session.close()

    from app.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c, TestSessionLocal


@pytest.fixture()
def client(env):
    return env[0]


@pytest.fixture()
def sessions(env):
    return env[1]


# ---------- HTTP 层 ----------
def test_metrics_endpoint_exposed(client):
    # 不跟随重定向：Prometheus 抓取的是 /metrics 本身（app.mount 会把它 307 到 /metrics/）
    resp = client.get("/metrics", follow_redirects=False)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert "medirag_http_requests_total" in resp.text
    assert "python_info" in resp.text  # 默认 registry 自带运行时指标


def test_process_metrics_exposed(client):
    """进程指标不依赖 prometheus_client 的 process_*（Windows 上为空），由 psutil 采集器补齐。"""
    pytest.importorskip("psutil")
    text = client.get("/metrics").text
    for name in ("medirag_process_cpu_seconds_total", "medirag_process_memory_bytes",
                 "medirag_process_threads", "medirag_system_cpu_ratio", "medirag_system_memory_bytes"):
        assert name in text, f"缺少进程指标 {name}"


def test_route_table_matches_static_before_parametrised():
    """路由模板表：静态段优先，参数段归一为模板，未知路径记 unmatched。"""
    from app.core.middleware import UNMATCHED, MetricsMiddleware, build_route_table
    from app.main import app

    handler = MetricsMiddleware(app=None, route_table=build_route_table(app))._handler
    assert handler("/api/workflow/list/history") == "/api/workflow/list/history"
    assert handler("/api/patient/chat/history") == "/api/patient/chat/history"
    assert handler("/api/patient/chat") == "/api/patient/chat"
    assert handler("/api/workflow/42/status") == "/api/workflow/{inquiry_id}/status"
    assert handler("/api/workflow/42/events") == "/api/workflow/{inquiry_id}/events"
    assert handler("/api/v1/algorithm/diagnosis/tasks/7/lab-results") == (
        "/api/v1/algorithm/diagnosis/tasks/{task_id}/lab-results"
    )
    assert handler("/api/knowledge/files/高血压诊疗要点.md") == "/api/knowledge/files/{filename}"
    assert handler("/totally/unknown") == UNMATCHED


def test_http_metrics_grouped_by_route_template(client):
    """标签里是 {inquiry_id} 模板而不是真实 ID；未带 token 的 401 同样按模板归组。"""
    labels = {"method": "GET", "handler": "/api/workflow/{inquiry_id}/status", "status": "401"}
    before = _sample("medirag_http_requests_total", labels)
    assert client.get("/api/workflow/987654/status").status_code == 401
    assert _sample("medirag_http_requests_total", labels) == before + 1

    assert client.get("/api/workflow/list/history").status_code == 401
    assert _sample("medirag_http_requests_total",
                   {"method": "GET", "handler": "/api/workflow/list/history", "status": "401"}) >= 1
    # 原始 ID 绝不能出现在指标里
    assert "987654" not in client.get("/metrics").text


def test_unmatched_path_recorded_as_unmatched(client):
    labels = {"method": "GET", "handler": "unmatched", "status": "404"}
    before = _sample("medirag_http_requests_total", labels)
    assert client.get("/nope/xyz").status_code == 404
    assert _sample("medirag_http_requests_total", labels) == before + 1
    assert "/nope/xyz" not in client.get("/metrics").text


def test_metrics_scrape_not_instrumented(client):
    client.get("/metrics")
    assert 'handler="/metrics' not in client.get("/metrics").text


@pytest.mark.skipif(not _DIST_ASSETS.is_dir(), reason="frontend/dist 未构建")
def test_static_assets_grouped_by_mount(client):
    """静态资源按挂载点归组，带哈希的文件名不进标签。"""
    asset = next(p for p in _DIST_ASSETS.iterdir() if p.is_file())
    assert client.get(f"/assets/{asset.name}").status_code == 200
    assert _sample("medirag_http_requests_total",
                   {"method": "GET", "handler": "/assets/*", "status": "200"}) >= 1
    assert asset.name not in client.get("/metrics").text


def test_unhandled_exception_counted_as_500(client, monkeypatch):
    from app.api import auth_routes

    def _boom(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(auth_routes, "verify_password", _boom)
    labels = {"method": "POST", "handler": "/api/auth/login", "status": "500"}
    before_requests = _sample("medirag_http_requests_total", labels)
    before_errors = _sample("medirag_errors_total", {"code": "SYS-0500"})
    assert client.post("/api/auth/login", json={"username": "doctor", "password": "doctor123"}).status_code == 500
    assert _sample("medirag_http_requests_total", labels) == before_requests + 1
    assert _sample("medirag_errors_total", {"code": "SYS-0500"}) == before_errors + 1
    # 在途计数必须归零，否则仪表盘上会显示永远处理不完的请求
    assert _sample("medirag_http_requests_in_progress",
                   {"method": "POST", "handler": "/api/auth/login"}) == 0


def test_error_code_counter(client):
    before_422 = _sample("medirag_errors_total", {"code": "SYS-0400"})
    before_401 = _sample("medirag_errors_total", {"code": "HTTP-401"})
    # 空请求体 → LoginRequest 校验失败（本模块每个测试前已清空登录限流窗口，必为 422）
    assert client.post("/api/auth/login", json={}).status_code == 422
    # 路由依赖抛出的 fastapi.HTTPException 走统一处理器
    assert client.get("/api/workflow/987654/status").status_code == 401
    assert _sample("medirag_errors_total", {"code": "SYS-0400"}) == before_422 + 1
    assert _sample("medirag_errors_total", {"code": "HTTP-401"}) == before_401 + 1


def test_rate_limit_rejections_counted():
    from app.api import algorithm_deps
    from app.api import rate_limit

    key = "203.0.113.7"
    before = _sample("medirag_rate_limit_rejections_total", {"scope": "login"})
    assert rate_limit._limiter.allow("login", key, limit=1, window_seconds=60) is True
    assert rate_limit._limiter.allow("login", key, limit=1, window_seconds=60) is False
    assert _sample("medirag_rate_limit_rejections_total", {"scope": "login"}) == before + 1

    before = _sample("medirag_rate_limit_rejections_total", {"scope": "api_key"})
    assert algorithm_deps._limiter.allow(424242, qps=1) is True
    assert algorithm_deps._limiter.allow(424242, qps=1) is False
    assert _sample("medirag_rate_limit_rejections_total", {"scope": "api_key"}) == before + 1
    algorithm_deps._limiter._hits.clear()


# ---------- LLM 网关 ----------
def _fake_response(content='{"ok": true}', prompt_tokens=120, completion_tokens=30):
    message = SimpleNamespace(content=content, reasoning_content=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class _FakeOpenAi:
    """假的 OpenAI 客户端：按调用次序依次抛错 / 返回。"""

    def __init__(self, outcomes):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._outcomes = list(outcomes)

    def _create(self, **kwargs):
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _llm_client(outcomes):
    from app.medical.llm_client import LLMClient

    client = LLMClient.__new__(LLMClient)  # 绕过 __init__（需要真实 API key）
    client.model = "fake-model"
    client.client = _FakeOpenAi(outcomes)
    return client


def test_llm_success_records_tokens():
    client = _llm_client([_fake_response(prompt_tokens=120, completion_tokens=30)])
    labels = {"operation": "diagnosis", "model": "fake-model"}
    prompt_before = _sample("medirag_llm_tokens_total", labels | {"type": "prompt"})
    completion_before = _sample("medirag_llm_tokens_total", labels | {"type": "completion"})
    done_before = _sample("medirag_llm_requests_total", labels | {"status": "success"})

    assert client._chat("sys", "user", operation="diagnosis") == '{"ok": true}'

    assert _sample("medirag_llm_tokens_total", labels | {"type": "prompt"}) == prompt_before + 120
    assert _sample("medirag_llm_tokens_total", labels | {"type": "completion"}) == completion_before + 30
    assert _sample("medirag_llm_requests_total", labels | {"status": "success"}) == done_before + 1
    assert _sample("medirag_llm_in_flight", {"operation": "diagnosis"}) == 0


def test_llm_retry_then_success(monkeypatch):
    """重试一次后成功：attempts = error +1 / success +1，requests = success +1（差值即重试）。"""
    import app.medical.llm_client as llm_mod

    monkeypatch.setattr(llm_mod, "time", SimpleNamespace(sleep=lambda seconds: None))
    client = _llm_client([RuntimeError("timeout"), _fake_response()])
    labels = {"operation": "treatment", "model": "fake-model"}
    error_before = _sample("medirag_llm_attempts_total", labels | {"outcome": "error"})
    success_before = _sample("medirag_llm_attempts_total", labels | {"outcome": "success"})
    done_before = _sample("medirag_llm_requests_total", labels | {"status": "success"})

    assert client._chat("sys", "user", operation="treatment") == '{"ok": true}'

    assert _sample("medirag_llm_attempts_total", labels | {"outcome": "error"}) == error_before + 1
    assert _sample("medirag_llm_attempts_total", labels | {"outcome": "success"}) == success_before + 1
    assert _sample("medirag_llm_requests_total", labels | {"status": "success"}) == done_before + 1


def test_llm_retries_exhausted(monkeypatch):
    import app.medical.llm_client as llm_mod

    monkeypatch.setattr(llm_mod, "time", SimpleNamespace(sleep=lambda seconds: None))
    client = _llm_client([RuntimeError("gateway down")] * llm_mod.LLM_MAX_RETRIES)
    labels = {"operation": "treatment", "model": "fake-model"}
    attempts_before = _sample("medirag_llm_attempts_total", labels | {"outcome": "error"})
    done_before = _sample("medirag_llm_requests_total", labels | {"status": "error"})

    with pytest.raises(RuntimeError):
        client._chat("sys", "user", operation="treatment")

    # 每次尝试都记 error，但逻辑调用只在重试耗尽时记一次
    assert (_sample("medirag_llm_attempts_total", labels | {"outcome": "error"})
            == attempts_before + llm_mod.LLM_MAX_RETRIES)
    assert _sample("medirag_llm_requests_total", labels | {"status": "error"}) == done_before + 1
    assert _sample("medirag_llm_in_flight", {"operation": "treatment"}) == 0


def test_llm_empty_content_recorded():
    client = _llm_client([_fake_response(content="   ")])
    labels = {"operation": "intent_classification", "model": "fake-model"}
    empty_before = _sample("medirag_llm_requests_total", labels | {"status": "empty"})
    ok_before = _sample("medirag_llm_attempts_total", labels | {"outcome": "success"})

    with pytest.raises(ValueError):
        client._chat("sys", "user", operation="intent_classification")

    assert _sample("medirag_llm_requests_total", labels | {"status": "empty"}) == empty_before + 1
    # 网关调用本身是成功的（HTTP 200），只是没吐出内容
    assert _sample("medirag_llm_attempts_total", labels | {"outcome": "success"}) == ok_before + 1


def test_llm_operation_names_reach_every_public_method():
    """每个公开方法都把自己的操作名传到指标（漏传会落进默认的 chat 标签）。"""
    import app.medical.llm_client as llm_mod

    for name, member in inspect.getmembers(llm_mod.LLMClient, inspect.isfunction):
        source = inspect.getsource(member)
        if "self._chat" in source and not name.startswith("_chat"):
            assert 'operation="' in source, f"LLMClient.{name} 调用 _chat 但未传 operation"


# ---------- RAG ----------
def test_rag_query_status_counts(monkeypatch):
    from langchain_core.documents import Document

    from app.rag.knowledge_manager import knowledge_manager

    def status(name):
        return _sample("medirag_rag_queries_total", {"status": name})

    empty_before, error_before, ok_before = status("empty"), status("error"), status("ok")
    results_before = _sample("medirag_rag_results_count")

    monkeypatch.setattr(knowledge_manager, "_search_core", lambda query, top_k: [])
    assert knowledge_manager.search_citations("头晕") == []

    def _boom(query, top_k):
        raise RuntimeError("embedding down")

    monkeypatch.setattr(knowledge_manager, "_search_core", _boom)
    with pytest.raises(RuntimeError):
        knowledge_manager.search("头晕")

    monkeypatch.setattr(knowledge_manager, "_search_core",
                        lambda query, top_k: [Document(page_content="a"), Document(page_content="b")])
    assert len(knowledge_manager.search("头晕")) == 2

    assert status("empty") == empty_before + 1
    assert status("error") == error_before + 1
    assert status("ok") == ok_before + 1
    # 检索异常不计入证据条数分布，否则会用 0 拉低平均证据数
    assert _sample("medirag_rag_results_count") == results_before + 2


def test_rerank_fallback_counted(monkeypatch):
    from langchain_core.documents import Document

    from app.rag import model_clients

    docs = [Document(page_content="a"), Document(page_content="b")]
    fallback_before = _sample("medirag_rerank_requests_total", {"status": "fallback"})
    success_before = _sample("medirag_rerank_requests_total", {"status": "success"})

    def _timeout(**kwargs):
        raise RuntimeError("timeout")

    reranker = model_clients.DashScopeRerankV2(api_key="fake")
    monkeypatch.setattr(model_clients.TextReRank, "call", _timeout)
    assert reranker.compress_documents(docs, "q") == docs  # 异常：回退原序

    monkeypatch.setattr(model_clients.TextReRank, "call",
                        lambda **kwargs: SimpleNamespace(status_code=500, output=None))
    assert reranker.compress_documents(docs, "q") == docs  # 非 200：回退原序

    results = [SimpleNamespace(index=1), SimpleNamespace(index=0)]
    monkeypatch.setattr(model_clients.TextReRank, "call",
                        lambda **kwargs: SimpleNamespace(status_code=200, output=SimpleNamespace(results=results)))
    assert reranker.compress_documents(docs, "q") == [docs[1], docs[0]]

    assert _sample("medirag_rerank_requests_total", {"status": "fallback"}) == fallback_before + 2
    assert _sample("medirag_rerank_requests_total", {"status": "success"}) == success_before + 1


def test_embedding_batch_outcomes(monkeypatch):
    from app.rag import vector_store

    monkeypatch.setattr(vector_store, "time", SimpleNamespace(sleep=lambda seconds: None))

    class _Embeddings:
        def __init__(self, first_call_error):
            self.calls = 0
            self.first_call_error = first_call_error

        def embed_documents(self, batch):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError(self.first_call_error)
            return [[0.1, 0.2] for _ in batch]

    def outcome(status):
        return _sample("medirag_embedding_requests_total", {"kind": "batch", "status": status})

    texts = [f"chunk {i}" for i in range(vector_store.BATCH_SIZE * 2)]  # 恰好两批
    throttled_before, success_before, error_before = outcome("throttled"), outcome("success"), outcome("error")

    # 先调用的一批首撞限流（退避后重试成功），另一批一次成功
    fake = SimpleNamespace(embedding_function=_Embeddings("Throttling.RateQuota"), collection_name="c")
    assert len(vector_store.VectorStoreBase._embed_batch(fake, texts)) == len(texts)
    assert outcome("throttled") == throttled_before + 1
    assert outcome("success") == success_before + 2

    fake = SimpleNamespace(embedding_function=_Embeddings("invalid api key"), collection_name="c")
    with pytest.raises(RuntimeError):
        vector_store.VectorStoreBase._embed_batch(fake, texts)
    assert outcome("error") == error_before + 1


# ---------- Agent 与工作流 ----------
def test_agent_run_counters(sessions, monkeypatch):
    import app.medical.agents.base as base_mod
    from app.medical.agents.base import BaseMedicalAgent
    from app.rag.knowledge_manager import knowledge_manager
    from app.schemas.medical import AgentType

    monkeypatch.setattr(base_mod, "SessionLocal", sessions)
    # 知识目录里可能有真实文件：这里不触发任何检索 / embedding 调用
    monkeypatch.setattr(knowledge_manager, "list_files", lambda: [])

    class _Result:
        citations = []

        def to_json(self):
            return "{}"

        def model_dump(self):
            return {}

    class _Agent(BaseMedicalAgent):
        agent_type = AgentType.SYMPTOM_ANALYSIS
        fail = False

        def build_retrieval_query(self, request):
            return "头晕"

        def call_llm(self, request, reference_block, patient_history):
            if self.fail:
                raise RuntimeError("gateway down")
            return {}

        def validate(self, llm_result):
            return _Result()

        def persist(self, session, inquiry_record_id, result_json, citations_json):
            pass

    def runs(status):
        return _sample("medirag_agent_runs_total", {"agent": "symptom_analysis", "status": status})

    agent = _Agent()
    ok_before, failed_before = runs("success"), runs("failed")
    evidence_before = _sample("medirag_agent_evidence_count", {"agent": "symptom_analysis"})
    assert agent.execute(None, inquiry_record_id=1)["success"] is True
    agent.fail = True
    assert agent.execute(None, inquiry_record_id=1)["success"] is False
    assert runs("success") == ok_before + 1
    assert runs("failed") == failed_before + 1
    assert _sample("medirag_agent_evidence_count", {"agent": "symptom_analysis"}) == evidence_before + 2


def test_timed_stage_classifies_outcomes():
    from langgraph.errors import GraphInterrupt
    from langgraph.types import Interrupt

    from app.core.metrics import timed_stage

    def ok(state):
        return {"x": 1}

    def boom(state):
        raise ValueError("node failed")

    def pause(state):
        raise GraphInterrupt([Interrupt(value={"type": "wait_for_lab"})])

    def runs(stage, status):
        return _sample("medirag_workflow_stage_runs_total", {"stage": stage, "status": status})

    before = {(stage, status): runs(stage, status)
              for stage, status in [("merge_verifications", "ok"), ("diagnosis_analysis", "error"),
                                    ("wait_for_lab", "interrupted")]}
    interrupts_before = _sample("medirag_workflow_interrupts_total", {"type": "lab"})
    seconds_before = _sample("medirag_workflow_stage_duration_seconds_count", {"stage": "wait_for_lab"})

    assert timed_stage("merge_verifications", ok)({"x": 0}) == {"x": 1}
    with pytest.raises(ValueError):
        timed_stage("diagnosis_analysis", boom)({})
    with pytest.raises(GraphInterrupt):
        timed_stage("wait_for_lab", pause)({})

    assert runs("merge_verifications", "ok") == before[("merge_verifications", "ok")] + 1
    assert runs("diagnosis_analysis", "error") == before[("diagnosis_analysis", "error")] + 1
    # interrupt() 暂停是正常的人工协同，不是失败
    assert runs("wait_for_lab", "interrupted") == before[("wait_for_lab", "interrupted")] + 1
    assert _sample("medirag_workflow_interrupts_total", {"type": "lab"}) == interrupts_before + 1
    assert (_sample("medirag_workflow_stage_duration_seconds_count", {"stage": "wait_for_lab"})
            == seconds_before + 1)


def test_timed_stage_preserves_node_signature():
    """LangGraph 的 add_node 靠类型注解 + 签名推断节点入参，包装后必须原样保留。"""
    from app.core.metrics import timed_stage

    class _Workflow:
        def node(self, state: dict) -> dict:
            return state

    bound = _Workflow().node
    wrapped = timed_stage("node", bound)
    assert wrapped.__name__ == "node"
    assert inspect.signature(wrapped) == inspect.signature(bound)
    assert get_type_hints(wrapped) == {"state": dict, "return": dict}
    assert get_type_hints(wrapped) == get_type_hints(bound)
    assert wrapped({"a": 1}) == {"a": 1}


def test_slot_wait_result_recorded():
    from app.core import metrics

    timeout_before = _sample("medirag_workflow_queue_waits_total", {"result": "timeout"})
    seconds_before = _sample("medirag_workflow_queue_wait_seconds_count")
    metrics.record_slot_wait(time.perf_counter(), acquired=False)
    assert _sample("medirag_workflow_queue_waits_total", {"result": "timeout"}) == timeout_before + 1
    assert _sample("medirag_workflow_queue_wait_seconds_count") == seconds_before + 1


def test_workflow_finished_counter(sessions):
    from app.dao.medical import InquiryRecordDAO
    from app.models.entities import InquiryRecord
    from app.schemas.medical import InquiryStatus

    def finished(status):
        return _sample("medirag_workflow_completed_total", {"status": status})

    completed_before, failed_before = finished("completed"), finished("failed")
    session = sessions()
    record = InquiryRecord(doctor_id=1, patient_name="x", main_status=InquiryStatus.SYMPTOM_ANALYSIS.value,
                           symptom_description="y", allergy_history="[]", use_rag=True)
    session.add(record)
    session.commit()

    assert InquiryRecordDAO.update_status(session, record.id, InquiryStatus.DIAGNOSIS_ANALYSIS) is True
    assert finished("completed") == completed_before  # 非终态不计数
    assert finished("failed") == failed_before

    assert InquiryRecordDAO.update_status(session, record.id, InquiryStatus.COMPLETED) is True
    assert finished("completed") == completed_before + 1
    assert InquiryRecordDAO.update_status(session, record.id, InquiryStatus.FAILED, failed_reason="x") is True
    assert finished("failed") == failed_before + 1
    session.close()


def test_waiting_gauge_counts_only_waiting_states(client):
    """等待数采集时查库：夹具里 2 条待化验、1 条待补充信息、1 条已完成。"""
    text = client.get("/metrics").text
    assert 'medirag_workflow_waiting{reason="lab"} 2.0' in text
    assert 'medirag_workflow_waiting{reason="clarification"} 1.0' in text


def test_patient_chat_intent_counter(sessions, monkeypatch):
    import app.medical.patient_chat as chat_mod
    from app.medical.patient_chat import patient_chat_service

    monkeypatch.setattr(chat_mod, "SessionLocal", sessions)
    monkeypatch.setattr(patient_chat_service, "_generate_reply",
                        lambda message, history, intent: ("你好", []))
    labels = {"intent": "chitchat", "by_rule": "true"}
    before = _sample("medirag_patient_chat_total", labels)

    result = patient_chat_service.handle_chat("pchat_metrics", "")  # 空消息走规则快路径

    assert result["intent"] == "chitchat" and result["by_rule"] is True
    assert _sample("medirag_patient_chat_total", labels) == before + 1


def test_sse_connection_gauge_released_after_stream(client):
    token = client.post("/api/auth/login", json={"username": "doctor", "password": "doctor123"}).json()["token"]
    # 记录 4 是夹具里的已完成问诊：推一帧终态快照后收流
    with client.stream("GET", f"/api/workflow/4/events?token={token}") as resp:
        assert resp.status_code == 200
        assert "event: status" in "".join(resp.iter_lines())
    # 任何出口都必须回减，否则仪表盘上会显示永远断不开的连接
    assert _sample("medirag_sse_connections_active") == 0

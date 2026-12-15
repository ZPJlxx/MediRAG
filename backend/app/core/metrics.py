"""Prometheus 指标中心：全部 medirag_* 指标在此集中定义，业务代码只调用埋点助手。

约定：
- 指标注册到默认 registry，由 main.py 挂载的 /metrics 端点统一输出，Prometheus 定时拉取；
  进程资源指标由文末的 psutil 采集器补齐（默认 registry 的 process_* 在 Windows 上为空）
- 标签只取有界枚举值（操作名 / 阶段名 / 状态码 / 路由模板），禁止带问诊 ID、
  患者信息、原始 URL——既防标签基数爆炸，也不让指标泄露业务数据
- 指标是进程内状态：--reload 重启即清零；多 worker 部署需启用 PROMETHEUS_MULTIPROC_DIR
"""

import functools
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from langgraph.errors import GraphInterrupt
from prometheus_client import REGISTRY, Counter, Gauge, Histogram
from prometheus_client.metrics_core import CounterMetricFamily, GaugeMetricFamily

METRICS_PATH = "/metrics"

# ---- 直方图桶 ----
# 默认桶上限 10s，装不下同步跑多次 LLM 的工作流请求（单请求数分钟）和 600s 的 SSE 长连接
HTTP_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)
LLM_BUCKETS = (0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60, 90, 120)
RAG_BUCKETS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 30)
INDEX_BUILD_BUCKETS = (1, 2.5, 5, 10, 20, 30, 60, 120, 300, 600)
STAGE_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 240, 480)
QUEUE_BUCKETS = (0.01, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
COUNT_BUCKETS = (0.5, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50)

# ---- HTTP（由 core/middleware.py 的 MetricsMiddleware 写入）----
HTTP_REQUESTS = Counter(
    "medirag_http_requests_total", "HTTP 请求累计数", ["method", "handler", "status"]
)
HTTP_DURATION = Histogram(
    "medirag_http_request_duration_seconds",
    "HTTP 请求耗时（流式响应计到流结束）",
    ["method", "handler"],
    buckets=HTTP_BUCKETS,
)
HTTP_IN_PROGRESS = Gauge(
    "medirag_http_requests_in_progress", "处理中的 HTTP 请求", ["method", "handler"]
)

# ---- LLM 网关 ----
LLM_REQUESTS = Counter(
    "medirag_llm_requests_total",
    "LLM 逻辑调用累计数（重试耗尽只记一次）",
    ["operation", "model", "status"],
)
LLM_ATTEMPTS = Counter(
    "medirag_llm_attempts_total",
    "LLM 网关单次尝试累计数（与 requests 的差值即重试次数）",
    ["operation", "model", "outcome"],
)
LLM_ATTEMPT_DURATION = Histogram(
    "medirag_llm_attempt_duration_seconds",
    "LLM 网关单次尝试耗时",
    ["operation", "model"],
    buckets=LLM_BUCKETS,
)
LLM_TOKENS = Counter(
    "medirag_llm_tokens_total", "LLM token 用量", ["operation", "model", "type"]
)
LLM_IN_FLIGHT = Gauge("medirag_llm_in_flight", "进行中的 LLM 调用", ["operation"])

# ---- RAG 检索 ----
RAG_QUERIES = Counter("medirag_rag_queries_total", "RAG 检索累计数", ["status"])
RAG_QUERY_DURATION = Histogram(
    "medirag_rag_query_duration_seconds",
    "RAG 检索耗时（含 embedding、BM25/向量召回与 rerank）",
    buckets=RAG_BUCKETS,
)
RAG_RESULTS = Histogram("medirag_rag_results", "单次检索返回的证据条数", buckets=COUNT_BUCKETS)
EMBEDDING_REQUESTS = Counter(
    "medirag_embedding_requests_total", "embedding API 调用累计数", ["kind", "status"]
)
RERANK_REQUESTS = Counter(
    "medirag_rerank_requests_total",
    "rerank 调用累计数（fallback=失败后回退原序）",
    ["status"],
)
RERANK_DURATION = Histogram(
    "medirag_rerank_duration_seconds", "rerank 调用耗时", buckets=RAG_BUCKETS
)
RAG_INDEX_BUILDS = Counter(
    "medirag_rag_index_builds_total", "知识文件索引构建累计数", ["status"]
)
RAG_INDEX_BUILD_DURATION = Histogram(
    "medirag_rag_index_build_duration_seconds",
    "知识文件索引构建耗时（解析 + 切块 + 向量入库）",
    buckets=INDEX_BUILD_BUCKETS,
)

# ---- Agent 与诊疗工作流 ----
AGENT_RUNS = Counter("medirag_agent_runs_total", "Agent 执行累计数", ["agent", "status"])
AGENT_EVIDENCE = Histogram(
    "medirag_agent_evidence", "单次 Agent 执行检索到的证据条数", ["agent"], buckets=COUNT_BUCKETS
)
WORKFLOW_STARTED = Counter("medirag_workflow_started_total", "诊疗工作流启动累计数")
WORKFLOW_COMPLETED = Counter(
    "medirag_workflow_completed_total", "诊疗工作流进入终态累计数", ["status"]
)
WORKFLOW_STAGE_DURATION = Histogram(
    "medirag_workflow_stage_duration_seconds", "工作流节点耗时", ["stage"], buckets=STAGE_BUCKETS
)
WORKFLOW_STAGE_RUNS = Counter(
    "medirag_workflow_stage_runs_total", "工作流节点执行累计数", ["stage", "status"]
)
WORKFLOW_INTERRUPTS = Counter(
    "medirag_workflow_interrupts_total", "工作流人工中断累计数", ["type"]
)
WORKFLOW_QUEUE_WAIT = Histogram(
    "medirag_workflow_queue_wait_seconds", "并发闸门排队等待耗时", buckets=QUEUE_BUCKETS
)
WORKFLOW_QUEUE_WAITS = Counter("medirag_workflow_queue_waits_total", "并发闸门获取结果", ["result"])
WORKFLOW_IN_FLIGHT = Gauge(
    "medirag_workflow_in_flight", "处理中的工作流请求（含排队）", ["action"]
)

# ---- 护栏 ----
RATE_LIMIT_REJECTIONS = Counter("medirag_rate_limit_rejections_total", "限流拒绝累计数", ["scope"])
ERRORS = Counter("medirag_errors_total", "统一错误响应累计数", ["code"])
SSE_CONNECTIONS = Gauge("medirag_sse_connections_active", "活跃 SSE 连接数")
PATIENT_CHAT = Counter(
    "medirag_patient_chat_total", "患者端消息累计数", ["intent", "by_rule"]
)


# =====================================================================
# 埋点助手（业务代码只用这些，不直接碰指标对象）
# =====================================================================
class _LlmObservation:
    """一次 LLM 尝试的观测句柄：SDK 调用返回后回填 token 用量。"""

    __slots__ = ("_operation", "_model")

    def __init__(self, operation: str, model: str) -> None:
        self._operation = operation
        self._model = model

    def record_usage(self, usage) -> None:
        """读取 OpenAI 兼容响应的 usage（字段缺失或非整数时静默跳过）。"""
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        if isinstance(prompt_tokens, int):
            LLM_TOKENS.labels(self._operation, self._model, "prompt").inc(prompt_tokens)
        if isinstance(completion_tokens, int):
            LLM_TOKENS.labels(self._operation, self._model, "completion").inc(completion_tokens)


@contextmanager
def observe_llm_attempt(operation: str, model: str) -> Iterator[_LlmObservation]:
    """包住一次 LLM SDK 调用：计时、在途计数、成败记账。

    用法::

        with observe_llm_attempt("diagnosis", self.model) as observation:
            response = self.client.chat.completions.create(...)
            observation.record_usage(getattr(response, "usage", None))
    """
    observation = _LlmObservation(operation, model)
    LLM_IN_FLIGHT.labels(operation).inc()
    started = time.perf_counter()
    try:
        yield observation
    except Exception:
        LLM_ATTEMPTS.labels(operation, model, "error").inc()
        raise
    else:
        LLM_ATTEMPTS.labels(operation, model, "success").inc()
    finally:
        LLM_ATTEMPT_DURATION.labels(operation, model).observe(time.perf_counter() - started)
        LLM_IN_FLIGHT.labels(operation).dec()


def record_llm_result(operation: str, model: str, status: str) -> None:
    """一次逻辑调用的最终结局：success / error / empty。"""
    LLM_REQUESTS.labels(operation, model, status).inc()


def record_agent_run(agent: str, status: str) -> None:
    AGENT_RUNS.labels(agent, status).inc()


def record_agent_evidence(agent: str, count: int) -> None:
    AGENT_EVIDENCE.labels(agent).observe(count)


def record_rag_query(status: str, started: float, count: int | None = None) -> None:
    """status=ok / empty / error；count 为 None（检索异常）时不计入证据条数分布。"""
    RAG_QUERY_DURATION.observe(time.perf_counter() - started)
    RAG_QUERIES.labels(status).inc()
    if count is not None:
        RAG_RESULTS.observe(count)


def record_embedding(kind: str, status: str) -> None:
    """kind=query（单条查询向量化）/ batch（建索引的批量向量化）。"""
    EMBEDDING_REQUESTS.labels(kind, status).inc()


def record_rerank(status: str, started: float) -> None:
    RERANK_DURATION.observe(time.perf_counter() - started)
    RERANK_REQUESTS.labels(status).inc()


def record_index_build(status: str, started: float) -> None:
    RAG_INDEX_BUILD_DURATION.observe(time.perf_counter() - started)
    RAG_INDEX_BUILDS.labels(status).inc()


# interrupt() 暂停会以 GraphInterrupt 异常穿出节点，属正常人工协同而非失败
_INTERRUPT_TYPE_BY_STAGE = {"wait_for_clarification": "clarification", "wait_for_lab": "lab"}


def timed_stage(stage: str, node: Callable) -> Callable:
    """给工作流节点包一层计时：耗时直方图 + 执行计数（ok / error / interrupted）。

    必须用 functools.wraps 保留原方法的注解与签名：LangGraph 的 add_node 靠
    get_type_hints / inspect.signature 推断节点的入参类型。
    """
    @functools.wraps(node)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            result = node(*args, **kwargs)
        except GraphInterrupt:
            interrupt_type = _INTERRUPT_TYPE_BY_STAGE.get(stage)
            if interrupt_type:
                WORKFLOW_INTERRUPTS.labels(interrupt_type).inc()
            WORKFLOW_STAGE_RUNS.labels(stage, "interrupted").inc()
            raise
        except Exception:
            WORKFLOW_STAGE_RUNS.labels(stage, "error").inc()
            raise
        else:
            WORKFLOW_STAGE_RUNS.labels(stage, "ok").inc()
            return result
        finally:
            WORKFLOW_STAGE_DURATION.labels(stage).observe(time.perf_counter() - started)

    return wrapper


def record_slot_wait(started: float, acquired: bool) -> None:
    """并发闸门（_llm_slots）的排队等待。"""
    WORKFLOW_QUEUE_WAIT.observe(time.perf_counter() - started)
    WORKFLOW_QUEUE_WAITS.labels("acquired" if acquired else "timeout").inc()


def tracked_run(action: str) -> Callable:
    """装饰工作流公开入口：统计处理中的请求数（含在并发闸门上排队的时间）。"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            WORKFLOW_IN_FLIGHT.labels(action).inc()
            try:
                return func(*args, **kwargs)
            finally:
                WORKFLOW_IN_FLIGHT.labels(action).dec()

        return wrapper

    return decorator


def record_workflow_finished(status) -> None:
    """终态落库时记账；status 为 InquiryStatus，标签取其小写名（completed / failed）。"""
    WORKFLOW_COMPLETED.labels(status.name.lower()).inc()


def record_rate_limit_rejection(scope: str) -> None:
    RATE_LIMIT_REJECTIONS.labels(scope).inc()


def record_error(code: str) -> None:
    ERRORS.labels(code).inc()


def record_patient_chat(intent: str, by_rule: bool) -> None:
    PATIENT_CHAT.labels(intent, str(bool(by_rule)).lower()).inc()


# =====================================================================
# 等待人工介入的工作流数：采集时查库
# =====================================================================
def _waiting_reasons() -> dict[int, str]:
    from app.schemas.medical import InquiryStatus

    return {
        InquiryStatus.WAITING_LAB.value: "lab",
        InquiryStatus.WAITING_CLARIFICATION.value: "clarification",
    }


def _count_waiting_workflows(reasons: dict[int, str]) -> dict[str, int]:
    from sqlalchemy import func

    from app.core.database import SessionLocal
    from app.models.entities import InquiryRecord

    # 延迟导入：测试会替换 app.core.database.SessionLocal，调用时取才能命中替换后的会话工厂
    with SessionLocal() as session:
        rows = (
            session.query(InquiryRecord.main_status, func.count())
            .filter(InquiryRecord.main_status.in_(list(reasons)))
            .group_by(InquiryRecord.main_status)
            .all()
        )
    return {reasons[status]: count for status, count in rows}


class _WaitingWorkflowsCollector:
    """等待态可能跨越进程重启（等化验数小时），进程内计数器会失真，所以采集时查库。"""

    def collect(self):
        family = GaugeMetricFamily(
            "medirag_workflow_waiting",
            "等待人工介入（化验 / 补充信息）的工作流数",
            labels=["reason"],
        )
        try:
            reasons = _waiting_reasons()
            counts = _count_waiting_workflows(reasons)
        except Exception:
            # DB 不可用时不出该指标，不能让一次抓取整体失败
            return
        for label in reasons.values():
            family.add_metric([label], counts.get(label, 0))
        yield family


REGISTRY.register(_WaitingWorkflowsCollector())


# =====================================================================
# 进程资源指标
# =====================================================================
class _ProcessResourceCollector:
    """后端进程的 CPU / 内存 / 线程数，以及所在机器的负载。

    prometheus_client 自带的 process_* 指标只在 Linux/macOS 上产出，Windows 上为空；
    这里用 psutil 补一份跨平台的（带 medirag_ 前缀，避免在 Linux 上与之重名）。
    """

    def __init__(self, psutil_module) -> None:
        self._psutil = psutil_module
        self._process = psutil_module.Process()
        self._psutil.cpu_percent()  # 首次调用只建基线，之后每次返回「自上次调用以来」的均值

    def collect(self):
        cpu = self._process.cpu_times()
        yield CounterMetricFamily(
            "medirag_process_cpu_seconds_total", "后端进程累计 CPU 时间（用户态 + 内核态）",
            value=cpu.user + cpu.system,
        )
        yield GaugeMetricFamily(
            "medirag_process_memory_bytes", "后端进程常驻内存", value=self._process.memory_info().rss
        )
        yield GaugeMetricFamily("medirag_process_threads", "后端进程线程数", value=self._process.num_threads())
        yield GaugeMetricFamily(
            "medirag_system_cpu_ratio", "系统 CPU 使用率（自上次采集以来的均值，0~1）",
            value=self._psutil.cpu_percent() / 100,
        )
        yield GaugeMetricFamily(
            "medirag_system_memory_bytes", "系统内存使用量", value=self._psutil.virtual_memory().used
        )


try:
    import psutil as _psutil
except ImportError:  # 软依赖：没装就不出进程指标，不影响应用启动
    _psutil = None

if _psutil is not None:
    REGISTRY.register(_ProcessResourceCollector(_psutil))

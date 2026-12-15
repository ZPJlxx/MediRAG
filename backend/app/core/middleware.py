"""可观测性中间件：request-id 全链路追踪 + 结构化访问日志 + Prometheus HTTP 指标。"""

import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Mount
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import request_id_var
from app.core.metrics import (
    HTTP_DURATION,
    HTTP_IN_PROGRESS,
    HTTP_REQUESTS,
    METRICS_PATH,
)

# 不记录访问日志的路径（探活/静态资源噪音；/metrics 每 15s 被抓取一次）
_QUIET_PATHS = {"/health", "/favicon.ico", METRICS_PATH}


class RequestIdMiddleware(BaseHTTPMiddleware):
    """为每个请求生成（或透传上游的）X-Request-ID，并贯穿日志上下文。

    响应头带回归属请求，前端/调用方报障时只需提供该 ID，
    即可在日志文件中 grep 出这条请求的全部处理轨迹。
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        # 上游网关已生成则透传（微服务链路拼接），否则本地生成
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        request.state.request_id = rid
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)

        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = rid
        if request.url.path not in _QUIET_PATHS:
            # 结构化访问日志：一行看全 谁(routing_key) 在哪(path) 花了多久
            from loguru import logger

            logger.info(
                f"ACCESS {request.method} {request.url.path} -> {response.status_code} "
                f"{elapsed_ms:.1f}ms client={_client_ip(request)}"
            )
        return response


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# OpenAPI 收录不到的非业务路由，给固定标签
_EXTRA_HANDLERS = ("/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json")
# 没匹配到任何路由（404 等）：不能落原始 URL，否则每个乱敲的路径都成为一条新序列
UNMATCHED = "unmatched"


def _template_to_regex(template: str) -> str:
    """路由模板转正则：'/api/workflow/{inquiry_id}/status' → '/api/workflow/[^/]+/status'。"""
    literal_parts = re.split(r"\{[^/]+\}", template)
    pattern = "[^/]+".join(re.escape(part) for part in literal_parts)
    return pattern.replace(re.escape("*"), ".+")


def build_route_table(app) -> list[tuple[re.Pattern[str], str]]:
    """编排「请求路径 → 路由模板」匹配表，让指标按接口而不是原始 URL 分组。

    模板取自 app.openapi()（公开 API），不读 scope["route"]：当前 FastAPI 的
    include_router 是懒加载，那里拿到的是不带前缀的原始路由对象。
    按路径参数个数升序，静态段多的模板优先匹配。
    """
    templates = set(app.openapi()["paths"]) | set(_EXTRA_HANDLERS)
    for route in app.routes:
        if isinstance(route, Mount):
            # 静态资源按挂载点归组，避免把带哈希的文件名带进标签
            templates.add(f"{route.path.rstrip('/')}/*")
    table = [(re.compile(f"^{_template_to_regex(template)}$"), template) for template in templates]
    table.sort(key=lambda entry: entry[1].count("{"))
    return table


class MetricsMiddleware:
    """Prometheus HTTP 指标中间件（纯 ASGI）：请求量、耗时、在途并发。

    不用 BaseHTTPMiddleware：它的 call_next() 在响应头发出时就返回，流式响应
    （SSE）的 body 还在传输，量不到流的全程；这里等最后一个 body 消息发出后才结算，
    且每个请求少一层任务与内存流。
    """

    def __init__(self, app: ASGIApp, route_table: list[tuple[re.Pattern[str], str]]) -> None:
        self.app = app
        self._route_table = route_table

    def _handler(self, path: str) -> str:
        for pattern, template in self._route_table:
            if pattern.match(path):
                return template
        return UNMATCHED

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope["path"]
        if path == METRICS_PATH or path.startswith(METRICS_PATH + "/"):
            # 抓取自身不计入，只会制造一条与业务无关的噪声序列
            await self.app(scope, receive, send)
            return

        method = scope["method"]
        handler = self._handler(path)
        in_progress = HTTP_IN_PROGRESS.labels(method, handler)
        in_progress.inc()
        # 响应头没发出就结束（客户端断开 / 被取消）按 499 记，不算服务端 5xx
        status = "499"
        response_started = False
        started = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = str(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            if not response_started:
                status = "500"
            raise
        finally:
            HTTP_DURATION.labels(method, handler).observe(time.perf_counter() - started)
            HTTP_REQUESTS.labels(method, handler, status).inc()
            in_progress.dec()

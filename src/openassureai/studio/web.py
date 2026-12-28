"""Bounded HTTP layer and request models shared by Studio and the enterprise service."""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import uuid
from typing import Annotated, Literal

from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr

from ..monitoring import canonical

LOG = logging.getLogger("openassure.http")


class Metrics:
    """Process-local bounded-label Prometheus text exposition."""
    BOUNDS=(.01,.05,.1,.5,1,5,10,30)
    def __init__(self):
        self.lock=threading.Lock()
        self.requests={}; self.operations={}
    def request(self,route,status,seconds):
        # Route templates chosen by the app, never raw paths or tenant/model IDs.
        key=(route,str(status))
        with self.lock:
            v=self.requests.setdefault(key,[0,0.,[0]*len(self.BOUNDS)])
            v[0]+=1; v[1]+=seconds
            for i,b in enumerate(self.BOUNDS):
                v[2][i]+=seconds<=b
    def operation(self,kind,outcome):
        with self.lock:
            key=(kind,outcome); self.operations[key]=self.operations.get(key,0)+1
    def text(self):
        lines=["# TYPE openassure_http_requests_total counter","# TYPE openassure_http_request_duration_seconds histogram",
               "# TYPE openassure_worker_operations_total counter"]
        with self.lock:
            for (route,status),(count,total,buckets) in sorted(self.requests.items()):
                labels=f'route="{route}",status="{status}"'
                lines.append(f"openassure_http_requests_total{{{labels}}} {count}")
                for b,n in zip(self.BOUNDS,buckets):
                    lines.append(f'openassure_http_request_duration_seconds_bucket{{{labels},le="{b}"}} {n}')
                lines.extend([f'openassure_http_request_duration_seconds_bucket{{{labels},le="+Inf"}} {count}',
                    f"openassure_http_request_duration_seconds_count{{{labels}}} {count}",
                    f"openassure_http_request_duration_seconds_sum{{{labels}}} {total:.9f}"])
            for (kind,outcome),n in sorted(self.operations.items()):
                lines.append(f'openassure_worker_operations_total{{kind="{kind}",outcome="{outcome}"}} {n}')
        return "\n".join(lines)+"\n"


class _Boundary:
    """Bound bytes (also chunked), concurrent requests, correlation, safe logs."""
    def __init__(self,app,metrics,max_body,max_inflight,telemetry=None):
        self.app,self.metrics,self.max_body=app,metrics,max_body
        self.telemetry=telemetry
        self.gate=threading.BoundedSemaphore(max_inflight)

    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":
            return await self.app(scope,receive,send)
        start=time.perf_counter(); status=500; sent=False; rid=uuid.uuid4().hex; acquired=False
        headers=dict(scope["headers"])
        tp=headers.get(b"traceparent",b"").decode("latin1")
        match=re.fullmatch(r"00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})",tp)
        trace=match.group(1) if match and int(match.group(1),16) and int(match.group(2),16) else uuid.uuid4().hex
        trace_handle=None
        if self.telemetry is not None:
            trace_handle=self.telemetry.begin_http(tp,scope.get("method",""))
            trace=trace_handle[2]
        scope.setdefault("state",{}).update(request_id=rid,trace_id=trace)
        async def wrapped(message):
            nonlocal status,sent
            if message["type"]=="http.response.start":
                status=message["status"]; sent=True
                message.setdefault("headers",[]).extend([(b"x-request-id",rid.encode()),
                    (b"x-trace-id",trace.encode()),(b"cache-control",b"no-store"),
                    (b"x-content-type-options",b"nosniff"),(b"referrer-policy",b"no-referrer"),
                    (b"x-frame-options",b"DENY")])
            await send(message)
        async def reject(code,key):
            await JSONResponse({"error":key,"request_id":rid},status_code=code)(scope,receive,wrapped)
        try:
            acquired=self.gate.acquire(blocking=False)
            if not acquired:
                return await reject(503,"service_busy")
            if headers.get(b"content-encoding",b"identity").lower()!=b"identity":
                return await reject(415,"unsupported_content_encoding")
            keys=[key.lower() for key,_ in scope["headers"]]
            if any(keys.count(k)>1 for k in (b"authorization",b"content-type",b"content-length",b"content-encoding",b"transfer-encoding")) or (b"content-length" in keys and b"transfer-encoding" in keys):
                return await reject(400,"ambiguous_headers")
            raw_length=headers.get(b"content-length")
            if raw_length is not None:
                try:
                    if not raw_length.isdigit(): raise ValueError
                    length=int(raw_length)
                    if length<0:
                        raise ValueError
                except ValueError:
                    return await reject(400,"invalid_content_length")
                if length>self.max_body:
                    return await reject(413,"body_too_large")
            chunks=[]; size=0
            while True:
                message=await receive()
                if message["type"]=="http.disconnect":
                    return
                b=message.get("body",b""); size+=len(b)
                if size>self.max_body:
                    return await reject(413,"body_too_large")
                chunks.append(b)
                if not message.get("more_body",False):
                    break
            if raw_length is not None and size!=length: return await reject(400,"invalid_content_length")
            body=b"".join(chunks)
            if size and headers.get(b"content-type",b"").split(b";")[0].strip().lower()!=b"application/json":
                return await reject(415,"expected_json")
            if size:
                def pairs(items):
                    obj={}
                    for k,v in items:
                        if k in obj:
                            raise ValueError("duplicate JSON key")
                        obj[k]=v
                    return obj
                def invalid_constant(_):
                    raise ValueError("nonfinite JSON")
                try:
                    def finite(x):
                        n=float(x)
                        if not math.isfinite(n): raise ValueError("Nonfinite number")
                        return n
                    json.loads(body.decode("utf-8"),object_pairs_hook=pairs,parse_constant=invalid_constant,parse_float=finite)
                except (ValueError,UnicodeError,RecursionError):
                    return await reject(400,"invalid_json")
            delivered=False
            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered=True
                    return {"type":"http.request","body":body,"more_body":False}
                return await receive()
            await self.app(scope,replay,wrapped)
        except Exception:
            # Do not log private exception strings or traceback to an external server.
            if not sent:
                await reject(500,"execution_failed")
            else:
                raise
        finally:
            if acquired:
                self.gate.release()
            route=getattr(scope.get("route"),"path","unmatched")
            elapsed=time.perf_counter()-start
            self.metrics.request(route,status,elapsed)
            if trace_handle is not None:
                self.telemetry.end_http(trace_handle,route,status)
            LOG.info(canonical({"event":"http.request","route":route,"status":status,
                                "request_id":rid,"trace_id":trace,"duration_ms":round(elapsed*1000,3)}))


class Wire(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True,allow_inf_nan=False)


Target=StrictStr|StrictInt


Number=StrictInt|StrictFloat


# One input cell: a number, a word, or null for a missing value. The model binding
# decides which of these each column accepts.
Cell=StrictInt|StrictFloat|Annotated[StrictStr,Field(max_length=128)]|None


class Explain(Wire):
    values: dict[str,Cell]
    target: Target
    method: Literal["exact","shap","lime"]="exact"
    audit: StrictBool=False


class Global(Wire):
    rows: list[dict[str,Cell]]=Field(min_length=2,max_length=200)
    target: Target
    repeats: StrictInt=Field(default=3,ge=1,le=10)


class Counterfactual(Wire):
    values: dict[str,Cell]
    target: Target
    threshold: Number=Field(default=.5,gt=0,lt=1)
    direction: Literal["increase","decrease","flip"]="flip"
    max_attempts: StrictInt=Field(default=300,ge=1,le=1000)
    n_alternatives: StrictInt=Field(default=3,ge=1,le=10)


"""Startup connectivity preflight for the network-driven entrypoints.

run_eval touches up to five independent network services (policy vLLM,
answerer relay, judge relay, embedding endpoint, qdrant). Before this module,
a dead one surfaced only minutes into the rollout — as ``error:
APIConnectionError`` tool outputs *inside trajectories* (tool errors are
rendered back to the agent, so the rollout keeps running and produces garbage
records that still burn the full GPU/API budget). The preflight probes every
service the run WILL use, in parallel, in seconds, and fails the run up front
with a per-service report.

Fidelity rule: probes go through the SAME client stacks as production traffic —
the openai SDK for chat/embeddings (inherits proxy env vars, TLS and base_url
handling exactly like ``ExternalAnswerer`` / mem0's embedder) and httpx for
plain HTTP (qdrant-client is httpx underneath). A probe on a different stack
could pass while the real call path fails — e.g. the http_proxy hijack this
repo has been bitten by before (see the RL4MEMORY_AIRGAPPED notes): httpx
routes intranet/localhost through a configured proxy unless no_proxy covers
the host, so the probe must inherit the same env to reproduce it. Failures
where proxy vars are set get an explicit hint appended.

Checks planned for run_eval (each skipped when the run won't use the service):
  policy-vllm   GET {--vllm-base-url}/models
  answerer      1-token chat.completions against the answerer relay
                (only with --external-answerer or --mem0-aligned-pass)
  judge         1-token chat.completions against the judge relay
                (only with --judge != none; deduped if same target as answerer)
  embedder      embeddings.create("ping") on the resolved mem0 embedder;
                also verifies the returned vector dims match
                vector_store.embedding_model_dims — qdrant pins dims per
                collection, so a mismatch fails every memory write later
  qdrant        GET /collections/{collection_name} on the configured host:port
                — liveness AND, when the collection already exists, an
                assertion that its stored vector size matches the configured
                dims (skipped for file-backed --mem0-config with a ``path``)

The two dim assertions catch DIFFERENT halves of the same footgun and neither
subsumes the other:

  embedder  endpoint-returned dims vs the CONFIGURED embedding_model_dims
            → catches "--embedder-dims is wrong for this model"
  qdrant    configured dims vs the EXISTING collection's stored vector size
            → catches "config is self-consistent but --collection-name points
              at a collection built at a different dim"

The second case would otherwise sail through startup: mem0's ``Qdrant.create_col``
short-circuits on an existing collection and inspects only its sparse-vector slot,
never comparing ``VectorParams.size``, and its ``insert`` has no try/except — so
the first memory write dies on a raw qdrant 400 mid-rollout.

The mem0 checks are planned by ``plan_mem0_checks`` and shared with the SFT data
generator (``sft/generate_sft_data.py``), which drives the same mem0 backend but
none of the eval-only services.

The last two are planned by ``plan_mem0_checks`` and shared with the SFT data
generator (``sft/generate_sft_data.py``), which drives the same mem0 backend but
none of the eval-only services.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    latency_s: float = 0.0


@dataclass
class PlannedCheck:
    """A check to run: ``kind`` picks the probe, ``params`` are its kwargs.

    Split from execution so tests (and callers) can assert on WHAT would be
    probed without any network / fake clients.
    """

    name: str
    kind: str  # "http" | "chat" | "embedding"
    params: dict[str, Any] = field(default_factory=dict)


def mask_key(key: str | None) -> str:
    """Elide a credential for logging. Public so other entry points can echo the
    resolved config without re-inventing (or accidentally NOT) masking."""
    if not key:
        return "(unset)"
    return key[:6] + "…" if len(key) > 6 else "***"


_mask_key = mask_key  # internal alias — the failure-message call sites below


def _proxy_hint() -> str:
    """One-line hint appended to failures when proxy env vars are set.

    The corp-proxy hijack is this repo's most-seen connectivity failure mode:
    http(s)_proxy set → httpx/openai route intranet targets through the proxy
    → APIConnectionError, while curl-with-no_proxy from a shell works fine.
    """
    proxies = sorted(
        k
        for k in ("http_proxy", "https_proxy", "all_proxy",
                  "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
        if os.environ.get(k)
    )
    if not proxies:
        return ""
    no_proxy = os.environ.get("no_proxy") or os.environ.get("NO_PROXY") or "(unset)"
    return (
        f" [hint: proxy vars set ({', '.join(proxies)}), no_proxy={no_proxy} — "
        "intranet/localhost services must be covered by no_proxy or both this "
        "probe and the real calls get hijacked by the proxy]"
    )


# ------------------------------------------------------------------ probes


def check_http_get(name: str, *, url: str, timeout: float = 20.0) -> CheckResult:
    """GET ``url``; any 2xx/3xx counts as alive. Never raises."""
    t0 = time.monotonic()
    try:
        import httpx  # lazy: ships with the openai SDK, present on both envs

        resp = httpx.get(url, timeout=timeout, follow_redirects=True)
        latency = time.monotonic() - t0
        if resp.status_code >= 400:
            return CheckResult(name, False, f"HTTP {resp.status_code} from {url}", latency)
        return CheckResult(name, True, f"{url} → HTTP {resp.status_code}", latency)
    except Exception as e:  # noqa: BLE001 — a probe reports, never raises
        return CheckResult(
            name, False,
            f"{type(e).__name__}: {e} (url={url}){_proxy_hint()}",
            time.monotonic() - t0,
        )


def check_chat_endpoint(
    name: str, *, model: str, api_key: str | None, base_url: str | None,
    timeout: float = 20.0, extra_body: dict | None = None,
) -> CheckResult:
    """1-token chat completion — end-to-end proof the relay resolves the model.

    ``extra_body`` MUST mirror what the real call will send (see the fidelity
    rule above): a relay-served model can REQUIRE a vendor field (Qwen3-30B-A3B
    rejects a non-streaming call without ``enable_thinking: false``) or REJECT it
    (OpenAI 400s on that same field). A probe that omits it would fail while the
    run works — or, worse, pass while the run fails.
    """
    target = f"model={model} @ {base_url or 'https://api.openai.com/v1 (default)'}"
    if not api_key:
        return CheckResult(
            name, False,
            f"api key unset ({target}) — set OPENAI_API_KEY or the matching --*-api-key flag",
        )
    t0 = time.monotonic()
    try:
        from openai import OpenAI  # lazy: keep module import side-effect-free

        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=1,
            temperature=0.0,
            **({"extra_body": dict(extra_body)} if extra_body else {}),
        )
        return CheckResult(name, True, target, time.monotonic() - t0)
    except Exception as e:  # noqa: BLE001
        return CheckResult(
            name, False,
            f"{type(e).__name__}: {e} ({target}, key={_mask_key(api_key)}){_proxy_hint()}",
            time.monotonic() - t0,
        )


def check_embedding_endpoint(
    name: str, *, model: str, api_key: str | None, base_url: str | None,
    expect_dims: int | None = None, timeout: float = 20.0,
) -> CheckResult:
    """embeddings.create("ping") + dim assertion against the vector store config.

    The dim check front-loads the classic footgun: qdrant pins dims per
    collection, so an embedder/dims mismatch would otherwise fail on the first
    memory write mid-rollout (or silently hit a stale collection).
    """
    target = f"model={model} @ {base_url or 'https://api.openai.com/v1 (default)'}"
    if not api_key:
        return CheckResult(
            name, False,
            f"api key unset ({target}) — check EMBEDDING_API_KEY / EMBEDDING_BASE_URL in .env",
        )
    t0 = time.monotonic()
    try:
        from openai import OpenAI  # lazy

        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        resp = client.embeddings.create(model=model, input="ping")
        dims = len(resp.data[0].embedding)
        latency = time.monotonic() - t0
        if expect_dims is not None and int(expect_dims) != dims:
            return CheckResult(
                name, False,
                f"dims mismatch: endpoint returned {dims}, "
                f"vector_store.embedding_model_dims={expect_dims} — qdrant will "
                f"reject writes; fix --embedder-dims / the mem0 yaml ({target})",
                latency,
            )
        return CheckResult(name, True, f"{target}, dims={dims}", latency)
    except Exception as e:  # noqa: BLE001
        return CheckResult(
            name, False,
            f"{type(e).__name__}: {e} ({target}, key={_mask_key(api_key)}){_proxy_hint()}",
            time.monotonic() - t0,
        )


# ------------------------------------------------------------------ planning


def _dense_vector_size(vectors: Any) -> int | None:
    """Pull the dense vector size out of a qdrant collection's params.

    Two layouts exist. mem0 creates the dense vector UNNAMED
    (``create_collection(vectors_config=VectorParams(size=...), ...)``), which
    serializes as ``{"size": N, "distance": "Cosine"}``. A named-vector
    collection instead nests ``{"<name>": {"size": N, ...}}``. Returns None when
    the shape is anything else, or when named vectors disagree — the caller
    treats None as "can't tell" and passes, because a preflight that
    false-fails on an unrecognised payload is worse than one that misses.
    """
    if not isinstance(vectors, dict):
        return None
    size = vectors.get("size")
    if isinstance(size, int):
        return size
    sizes = {
        v["size"] for v in vectors.values()
        if isinstance(v, dict) and isinstance(v.get("size"), int)
    }
    return sizes.pop() if len(sizes) == 1 else None


def check_qdrant_collection(
    name: str, *, base_url: str, collection: str | None = None,
    expect_dims: int | None = None, timeout: float = 20.0,
) -> CheckResult:
    """Liveness + stored-dims assertion for the target qdrant collection.

    A 404 is a PASS, not a failure: a fresh ``--collection-name`` is the normal
    first-run path and mem0 creates the collection on first use. The 404 still
    proves qdrant answered, so this subsumes the old ``GET /collections``
    liveness probe rather than being an extra round trip.

    The failure this exists for is the opposite one — the collection DOES exist
    but was built at a different dim. mem0 will happily attach to it (see the
    module docstring) and then die on the first write.
    """
    root = str(base_url).rstrip("/")
    if not collection:
        # No collection name in the config: fall back to bare liveness rather
        # than guessing at mem0's default. Better a weaker check than a wrong one.
        return check_http_get(name, url=root + "/collections", timeout=timeout)

    url = f"{root}/collections/{collection}"
    t0 = time.monotonic()
    try:
        import httpx  # lazy: ships with the openai SDK, present on both envs

        resp = httpx.get(url, timeout=timeout, follow_redirects=True)
        latency = time.monotonic() - t0
        if resp.status_code == 404:
            dims = f" (mem0 will create it at dims={expect_dims})" if expect_dims else ""
            return CheckResult(
                name, True, f"{root} up; collection '{collection}' not created yet{dims}", latency,
            )
        if resp.status_code >= 400:
            return CheckResult(name, False, f"HTTP {resp.status_code} from {url}", latency)

        target = f"{root} / collection={collection}"
        if expect_dims is None:
            return CheckResult(name, True, f"{target} exists", latency)
        try:
            params = (resp.json() or {}).get("result", {}).get("config", {}).get("params", {})
        except Exception:  # noqa: BLE001 — a non-JSON 200 still proves liveness
            return CheckResult(name, True, f"{target} exists (unparsable body)", latency)
        actual = _dense_vector_size(params.get("vectors"))
        if actual is None:
            return CheckResult(name, True, f"{target} exists (dims not reported)", latency)
        if int(actual) != int(expect_dims):
            return CheckResult(
                name, False,
                f"collection '{collection}' already exists at dims={actual}, but this run "
                f"is configured for dims={expect_dims} — qdrant pins dims per collection, so "
                f"every memory write would 400. Pass a fresh --collection-name (convention: "
                f"put the dim in the name, e.g. rl4mem_d{expect_dims}_<tag>), or drop the "
                f"stale collection.",
                latency,
            )
        return CheckResult(name, True, f"{target}, dims={actual}", latency)
    except Exception as e:  # noqa: BLE001 — a probe reports, never raises
        return CheckResult(
            name, False,
            f"{type(e).__name__}: {e} (url={url}){_proxy_hint()}",
            time.monotonic() - t0,
        )


def plan_mem0_checks(mem0_cfg: dict[str, Any] | None) -> list[PlannedCheck]:
    """Embedder + qdrant probes derived from the RESOLVED mem0 config.

    ``mem0_cfg`` must be the post-override, post-env-injection config
    (``Mem0Factory.current_config()``), or None for mock mode — the plan skips
    both probes exactly when the run won't touch them.

    Split out of ``plan_run_eval_checks`` so non-eval entry points (SFT data
    generation) probe the memory backend with byte-identical logic instead of a
    drifting copy. That matters more here than elsewhere: the embedder name and
    dims are NOT part of ``spec_hash``, so an SFT/RL mismatch is invisible to the
    manifest check and only ever shows up as bad retrieval.
    """
    checks: list[PlannedCheck] = []
    if not mem0_cfg:
        return checks
    embedder = mem0_cfg.get("embedder") or {}
    vs = mem0_cfg.get("vector_store") or {}
    vs_conf = vs.get("config") or {}
    if embedder.get("provider") == "openai":
        econf = embedder.get("config") or {}
        checks.append(PlannedCheck("embedder", "embedding", {
            "model": econf.get("model"),
            # configure_mem0._inject_embedder_env already resolved these
            # from EMBEDDING_API_KEY / EMBEDDING_BASE_URL (yaml wins).
            "api_key": econf.get("api_key"),
            "base_url": econf.get("openai_base_url"),
            "expect_dims": vs_conf.get("embedding_model_dims"),
        }))
    if vs.get("provider") == "qdrant" and not vs_conf.get("path"):
        url = vs_conf.get("url")
        if not url:
            host = vs_conf.get("host", "localhost")
            port = vs_conf.get("port", 6333)
            url = f"http://{host}:{port}"
        checks.append(PlannedCheck("qdrant", "qdrant_collection", {
            "base_url": str(url).rstrip("/"),
            "collection": vs_conf.get("collection_name"),
            # Same number the embedder probe asserts against, deliberately: the
            # two probes bracket the config from opposite sides (endpoint→config
            # and config→existing collection), so a run only starts when the
            # model, the yaml and the collection on disk all agree.
            "expect_dims": vs_conf.get("embedding_model_dims"),
        }))
    return checks


def plan_run_eval_checks(args: Any, mem0_cfg: dict[str, Any] | None) -> list[PlannedCheck]:
    """Derive the check list from run_eval args + the RESOLVED mem0 config.

    ``mem0_cfg`` must be the post-override, post-env-injection config
    (``Mem0Factory.current_config()``), or None for mock mode — the plan skips
    embedder/qdrant probes exactly when the run won't touch them.
    """
    checks: list[PlannedCheck] = []

    # Policy probe depends on HOW the policy is driven. ``getattr`` defaults keep
    # run_eval (which has no --policy-transport) on the original http path.
    #   vllm_completions — a local vLLM server: GET /models proves it is up.
    #   openai_chat      — a relay-served chat model: GET /models would only
    #                      prove the RELAY is up, not that it serves this model,
    #                      so probe the real call path (1-token chat) instead.
    transport = getattr(args, "policy_transport", "vllm_completions")
    if transport == "openai_chat":
        checks.append(PlannedCheck("policy-chat", "chat", {
            "model": getattr(args, "policy_model", None),
            "api_key": getattr(args, "policy_api_key", None) or os.environ.get("OPENAI_API_KEY"),
            "base_url": getattr(args, "policy_base_url", None) or os.environ.get("OPENAI_BASE_URL"),
            "extra_body": getattr(args, "policy_extra_body", None),
        }))
    else:
        vllm_base = str(args.vllm_base_url).rstrip("/")
        checks.append(PlannedCheck("policy-vllm", "http", {"url": vllm_base + "/models"}))

    # Answerer relay — used live during rollout (external mode) and/or by the
    # post-hoc mem0-aligned pass. Env fallbacks mirror ExternalAnswerer.__init__.
    answerer_params: dict[str, Any] | None = None
    if getattr(args, "external_answerer", False) or getattr(args, "mem0_aligned_pass", False):
        answerer_params = {
            "model": args.answerer_model,
            "api_key": args.answerer_api_key or os.environ.get("OPENAI_API_KEY"),
            "base_url": args.answerer_base_url or os.environ.get("OPENAI_BASE_URL"),
            "extra_body": getattr(args, "answerer_extra_body", None),
        }
        checks.append(PlannedCheck("answerer", "chat", answerer_params))

    if getattr(args, "judge", "none") != "none":
        judge_params = {
            "model": args.judge_model,
            "api_key": args.judge_api_key or os.environ.get("OPENAI_API_KEY"),
            "base_url": args.judge_base_url or os.environ.get("OPENAI_BASE_URL"),
            "extra_body": getattr(args, "judge_extra_body", None),
        }
        # Same (model, key, url, extra_body) as the answerer → one probe answers
        # for both. extra_body participates in the comparison, so an arm that
        # differs ONLY by that field still gets its own probe.
        if judge_params != answerer_params:
            checks.append(PlannedCheck("judge", "chat", judge_params))

    if mem0_cfg:
        checks.extend(plan_mem0_checks(mem0_cfg))

    return checks


# ------------------------------------------------------------------ execution


_RUNNERS = {
    "http": check_http_get,
    "chat": check_chat_endpoint,
    "embedding": check_embedding_endpoint,
    "qdrant_collection": check_qdrant_collection,
}


def execute_checks(planned: list[PlannedCheck], *, timeout: float = 20.0) -> list[CheckResult]:
    """Run all checks concurrently (a down service costs one timeout, not a sum)."""

    def _run(pc: PlannedCheck) -> CheckResult:
        runner = _RUNNERS.get(pc.kind)
        if runner is None:
            return CheckResult(pc.name, False, f"unknown check kind {pc.kind!r}")
        try:
            return runner(pc.name, timeout=timeout, **pc.params)
        except Exception as e:  # noqa: BLE001 — probes report, never raise
            return CheckResult(pc.name, False, f"{type(e).__name__}: {e}")

    if not planned:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(planned))) as pool:
        return list(pool.map(_run, planned))


def run_eval_preflight(args: Any, *, logger: Any) -> bool:
    """Plan + execute + log the run_eval preflight. True iff every check passed."""
    from ..tools.mem0_factory import Mem0Factory

    planned = plan_run_eval_checks(args, Mem0Factory.current_config())
    timeout = float(getattr(args, "preflight_timeout", 20.0))
    logger.info(
        "[preflight] probing %d service(s) (timeout %.0fs each): %s",
        len(planned), timeout, ", ".join(pc.name for pc in planned),
    )
    results = execute_checks(planned, timeout=timeout)
    all_ok = True
    for r in results:
        if r.ok:
            logger.info("[preflight] ok   %-12s %5.1fs  %s", r.name, r.latency_s, r.detail)
        else:
            all_ok = False
            logger.error("[preflight] FAIL %-12s %5.1fs  %s", r.name, r.latency_s, r.detail)
    if all_ok:
        logger.info("[preflight] all %d service checks passed", len(results))
    return all_ok

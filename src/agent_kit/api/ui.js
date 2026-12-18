"use strict";
const $ = (id) => document.getElementById(id);
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const fmt = (v, n = 2) => (v == null ? "—" : Number(v).toFixed(n));
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const labels = { bm25: "BM25", vector: "TF-IDF", hybrid: "Hybrid RRF" };
const welcome = $("messages").innerHTML;
let bootstrap,
  threadId = null,
  active = null,
  pending = null,
  evalReport = null,
  toastTimer,
  selection = 0;
let config = { mode: "mock", provider: "openai", model: "", api_key: null };
let docs = [];
async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (options.body && !(options.body instanceof FormData))
    headers.set("Content-Type", "application/json");
  const res = await fetch(path, {
    ...options,
    headers,
    credentials: "same-origin",
  });
  if (!res.ok) {
    let item = {};
    try {
      item = await res.json();
    } catch {}
    throw new Error(
      typeof item.detail === "string"
        ? item.detail
        : `请求失败 HTTP ${res.status}`,
    );
  }
  return res.json();
}
const post = (path, data = {}) =>
  api(path, { method: "POST", body: JSON.stringify(data) });
function toast(message) {
  $("toast").textContent = message;
  $("toast").classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").classList.add("hidden"), 4500);
}
function busy(on) {
  $("send").disabled = on || !!pending;
  $("stop").classList.toggle("hidden", !on);
  $("query").disabled = on || !!pending;
  $("newThread").disabled = on;
  document.querySelectorAll(".thread-item").forEach((b) => (b.disabled = on));
}
function nav(view) {
  document
    .querySelectorAll(".view")
    .forEach((s) => s.classList.toggle("active", s.id === view));
  document
    .querySelectorAll(".nav")
    .forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  if (view === "kb") loadKB();
}
document
  .querySelectorAll(".nav")
  .forEach((b) => b.addEventListener("click", () => nav(b.dataset.view)));
function renderThreads(list) {
  $("threads").innerHTML = list.length
    ? list
        .map(
          (t) =>
            `<button class="thread-item ${t.id === threadId ? "active" : ""}" data-thread="${esc(t.id)}" ${active ? "disabled" : ""}><strong>${esc(t.title)}</strong><small>${esc(t.id.slice(0, 12))} · ${new Date(t.updated * 1000).toLocaleDateString()}</small></button>`,
        )
        .join("")
    : '<p class="small muted padded">暂无会话</p>';
}
async function loadThreads() {
  const list = await api("/api/threads");
  renderThreads(list);
  return list;
}
function scrollMessages() {
  const m = $("messages");
  m.scrollTop = m.scrollHeight;
}
function message(role, text, css = "") {
  if ($("messages").querySelector(".welcome")) $("messages").replaceChildren();
  const root = document.createElement("article");
  root.className = `message ${role} ${css}`;
  const header = document.createElement("div");
  header.className = "role";
  header.textContent = role === "user" ? "YOU" : "AGENT / RESULT";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  root.append(header, bubble);
  $("messages").append(root);
  scrollMessages();
  return bubble;
}
function renderAnswer(element, text, citations = []) {
  const ids = new Set(citations);
  element.innerHTML = esc(text)
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[([A-Za-z0-9_-]+)\]/g, (m, id) =>
      ids.has(id)
        ? `<button class="citation-link" data-cite="${id}">${m}</button>`
        : m,
    );
}
function traceRender(trace = []) {
  $("trace").innerHTML = trace.length
    ? trace.map((t) => `<li>${esc(t)}</li>`).join("")
    : '<li class="muted">暂无运行记录</li>';
  const nodes = trace.map((t) =>
    t.startsWith("router")
      ? "router"
      : t.startsWith("retrieve")
        ? "retrieve"
        : t.startsWith("grade")
          ? "grade_docs"
          : t.startsWith("rewrite")
            ? "rewrite_query"
            : t.startsWith("hitl")
              ? "high_risk_approval"
              : t.startsWith("generate")
                ? "generate"
                : t,
  );
  document
    .querySelectorAll("[data-node]")
    .forEach((el) =>
      el.classList.toggle("visited", nodes.includes(el.dataset.node)),
    );
}
function sourceCard(d, rank) {
  return `<details class="source-card" data-doc="${esc(d.doc_id)}"><summary><b>${rank ? rank + ". " : ""}${esc(d.title)}</b></summary><span class="tag">${esc(d.chunk_id)}${d.page ? " · 页 " + d.page : ""}</span><div class="score"><span title="BM25 候选排名">BM25 ${fmt(d.bm25_score)}<br>#${d.bm25_rank ?? "—"}</span><span title="TF-IDF cosine 候选排名">COS ${fmt(d.vector_score, 3)}<br>#${d.vector_rank ?? "—"}</span><span title="RRF 仅融合候选排名">RRF ${fmt((d.bm25_rank ? 1 / (60 + d.bm25_rank) : 0) + (d.vector_rank ? 1 / (60 + d.vector_rank) : 0), 4)}</span></div><p>${esc(d.content)}</p></details>`;
}
function renderDocs(items = []) {
  docs = items;
  $("docCount").textContent = `证据片段 · ${items.length}`;
  $("sources").innerHTML = items.length
    ? items.map((d, i) => sourceCard(d, i + 1)).join("")
    : '<p class="muted small">暂无召回片段</p>';
}
function renderMetrics(metrics = {}) {
  $("ttft").textContent =
    metrics.request_ttft_ms == null
      ? "—"
      : `${fmt(metrics.request_ttft_ms, 0)} ms`;
  $("latency").textContent =
    metrics.total_ms == null ? "—" : `${fmt(metrics.total_ms, 0)} ms`;
}
function showStatus(s) {
  $("runBadge").textContent = s?.toUpperCase() || "IDLE";
  $("runStatus").textContent =
    {
      running: "正在执行…",
      completed: "运行完成",
      interrupted: "等待审批",
      incomplete: "上次请求未完成",
      error: "请求失败",
      cancelled: "请求已停止",
    }[s] || "等待提问";
}
function showApproval(data) {
  pending = data || null;
  const el = $("approval");
  el.classList.toggle("hidden", !data);
  if (data) {
    el.innerHTML = `<b>⚠ 人工审批 · 模拟环境</b><p class="small">${esc(data.query)}</p><p class="small">${esc(data.message)}</p><div class="actions"><input id="reviewer" value="operator" maxlength="80" aria-label="审批人"><input id="approvalNote" placeholder="审批备注（可选）" maxlength="500"><button class="button primary" data-decision="approve">通过</button><button class="button outline" data-decision="reject">拒绝</button></div>`;
  } else el.replaceChildren();
  busy(!!active);
}
function renderResult(result) {
  $("routeLabel").textContent = result.route || "待运行";
  showStatus(result.status);
  traceRender(result.trace || []);
  if (result.status === "completed" && result.run_id)
    document.querySelector('[data-node="finalize"]').classList.add("visited");
  renderDocs(result.documents || []);
  renderMetrics(result.metrics || {});
  $("effectiveQuery").textContent = result.effective_query
    ? `Query: ${result.effective_query}`
    : "";
  $("modelInfo").textContent = result.model
    ? `${result.llm_mode === "openai" ? "真实模型" : "确定性演示"} · ${result.model}`
    : "等待运行";
  showApproval(result.interrupt);
}
async function selectThread(id) {
  if (active) return;
  const marker = ++selection;
  try {
    const data = await api(`/api/threads/${encodeURIComponent(id)}`);
    if (marker !== selection) return;
    threadId = id;
    $("threadTitle").textContent = data.title;
    $("threadId").textContent = `thread ${id}`;
    $("messages").innerHTML = welcome;
    for (const m of data.messages || []) {
      const bubble = message(m.role, m.content);
      if (m.role === "assistant") renderAnswer(bubble, m.content, m.citations);
    }
    if (data.status === "interrupted" && data.query)
      message("user", data.query);
    else if (data.status === "incomplete" && data.query) {
      message("user", data.query);
      message("assistant", "上一请求未完成。可重新提问。", "error");
    }
    renderResult(data);
    await loadThreads();
  } catch (e) {
    toast(e.message);
  }
}
async function newThread() {
  if (active) return;
  try {
    const t = await post("/api/threads");
    await selectThread(t.id);
    $("query").focus();
  } catch (e) {
    toast(e.message);
  }
}
$("threads").addEventListener("click", (e) => {
  const b = e.target.closest("[data-thread]");
  if (b) selectThread(b.dataset.thread);
});
$("newThread").addEventListener("click", newThread);
$("messages").addEventListener("click", (e) => {
  const p = e.target.closest("[data-prompt]");
  if (p && !active && !pending) {
    $("query").value = p.dataset.prompt;
    $("query").focus();
  }
  const c = e.target.closest("[data-cite]");
  if (c) {
    const card = [...$("sources").querySelectorAll("[data-doc]")].find(
      (d) => d.dataset.doc === c.dataset.cite,
    );
    if (card) {
      card.open = true;
      card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    } else {
      nav("kb");
      openDoc(c.dataset.cite);
    }
  }
});
// SSE framing is independent of TCP/UTF-8 chunk boundaries. Handle CRLF and
// a trailing frame; no unescaped HTML from upstream is inserted.
async function readSSE(response, onEvent) {
  if (!response.ok) {
    let data = {};
    try {
      data = await response.json();
    } catch {}
    throw new Error(
      typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`,
    );
  }
  const reader = response.body.getReader(),
    decoder = new TextDecoder();
  let buffer = "",
    doneSeen = false;
  const frame = (raw) => {
    let event = "message",
      lines = [];
    for (const line of raw.split(/\r?\n/)) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      if (line.startsWith("data:")) lines.push(line.slice(5).trimStart());
    }
    if (!lines.length) return;
    const data = lines.join("\n");
    if (data === "[DONE]") {
      doneSeen = true;
      return;
    }
    onEvent(event, JSON.parse(data));
  };
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      let match;
      while ((match = /\r?\n\r?\n/.exec(buffer))) {
        frame(buffer.slice(0, match.index));
        buffer = buffer.slice(match.index + match[0].length);
      }
      if (done) {
        if (buffer.trim()) frame(buffer);
        break;
      }
    }
    if (!doneSeen) throw new Error("流式连接提前结束。");
  } finally {
    try {
      await reader.cancel();
    } catch {}
    reader.releaseLock();
  }
}
$("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("query").value.trim();
  if (!q || active || pending) return;
  if (!threadId) {
    await newThread();
    if (!threadId) return;
  }
  const controller = new AbortController();
  const current = { controller, id: threadId };
  active = current;
  busy(true);
  $("query").value = "";
  message("user", q);
  const bubble = message("assistant", "");
  let answer = "",
    resultSeen = false;
  renderDocs([]);
  traceRender([]);
  renderMetrics();
  showStatus("running");
  $("routeLabel").textContent = "routing";
  try {
    const configCopy = { ...config };
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: q,
        thread_id: current.id,
        retrieval_mode: $("retrievalMode").value,
        top_k: +$("chatK").value,
        model_config_request: configCopy,
      }),
      credentials: "same-origin",
      signal: controller.signal,
    });
    await readSSE(response, (type, data) => {
      if (active !== current) return;
      if (type === "meta") {
        $("modelInfo").textContent =
          `${data.llm_mode === "openai" ? "真实模型" : "确定性演示"} · ${data.model}`;
      } else if (type === "node") {
        traceRender(data.trace);
        if (data.route) $("routeLabel").textContent = data.route;
        if (data.documents) renderDocs(data.documents);
        if (data.effective_query)
          $("effectiveQuery").textContent = `Query: ${data.effective_query}`;
      } else if (type === "message") {
        answer += data.choices?.[0]?.delta?.content || "";
        bubble.textContent = answer;
        scrollMessages();
      } else if (type === "interrupt") {
        showApproval(data);
        bubble.textContent = "工作流已挂起，等待人工决策。";
      } else if (type === "result") {
        resultSeen = true;
        renderResult(data);
        if (data.status === "completed")
          renderAnswer(bubble, data.answer, data.citations);
        else if (data.status === "interrupted")
          bubble.textContent = "工作流已挂起，等待人工决策。";
      } else if (type === "error") throw new Error(data.message || "运行失败");
    });
    if (!resultSeen) throw new Error("未收到完整结果。");
  } catch (err) {
    const stopped = err.name === "AbortError";
    bubble.textContent =
      (answer ? answer + "\n\n" : "") +
      (stopped ? "[已停止 · 回答未完成]" : `[运行失败：${err.message}]`);
    bubble.parentElement.classList.add("error");
    showStatus(stopped ? "cancelled" : "error");
  } finally {
    if (active === current) {
      active = null;
      busy(false);
      try {
        const list = await loadThreads();
        const t = list.find((t) => t.id === threadId);
        if (t) $("threadTitle").textContent = t.title;
      } catch {}
      scrollMessages();
    }
  }
});
$("query").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("chatForm").requestSubmit();
  }
});
$("stop").addEventListener("click", () => active?.controller.abort());
$("approval").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-decision]");
  if (!b || !pending || active) return;
  const currentId = threadId;
  const buttons = $("approval").querySelectorAll("button");
  buttons.forEach((x) => (x.disabled = true));
  try {
    const data = await post("/api/chat/resume", {
      thread_id: currentId,
      approved: b.dataset.decision === "approve",
      reviewer: $("reviewer").value || "operator",
      note: $("approvalNote").value,
      approval_id: pending.approval_id,
    });
    if (threadId !== currentId) return;
    await selectThread(currentId);
    renderResult(data);
    toast("审批决策已写入 checkpoint");
  } catch (err) {
    toast(err.message);
    buttons.forEach((x) => (x.disabled = false));
  }
});
function updateModelForm() {
  const mode = $("modelMode").value;
  $("byokFields").classList.toggle("hidden", mode !== "byok");
}
$("modelBtn").addEventListener("click", () => {
  $("modelDialog").showModal();
  updateModelForm();
});
$("closeModel").addEventListener("click", () => $("modelDialog").close());
$("modelMode").addEventListener("change", updateModelForm);
$("provider").addEventListener("change", () => {
  $("modelName").value =
    bootstrap.providers.find((p) => p.id === $("provider").value)?.models[0] ||
    "";
});
$("modelForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const mode = $("modelMode").value;
  if (mode === "byok" && !$("apiKey").value.trim()) {
    toast("请输入 API Key");
    return;
  }
  config = {
    mode,
    provider: $("provider").value,
    model: $("modelName").value.trim(),
    api_key: mode === "byok" ? $("apiKey").value.trim() : null,
  };
  if (mode !== "byok") $("apiKey").value = "";
  $("modelLabel").textContent =
    mode === "byok"
      ? `BYOK · ${config.model || config.provider}`
      : mode === "server"
        ? "Server"
        : "Mock";
  $("modelDialog").close();
  toast("运行模式配置已更新");
});
async function loadKB() {
  try {
    const data = await api("/api/knowledge");
    $("kbCount").textContent = data.documents.length + " docs";
    $("documents").innerHTML = data.documents
      .map(
        (d) =>
          `<div class="doc-row"><button class="doc-open" data-open="${esc(d.id)}"><b>${esc(d.name)}</b><small>${d.source === "upload" ? "上传" : "内置"} · ${d.chunks} chunks · ${d.chars} 字符</small></button>${d.source === "upload" ? `<button class="button outline" data-delete="${esc(d.id)}">删除</button>` : '<span class="pill">只读</span>'}</div>`,
      )
      .join("");
  } catch (err) {
    $("kbStatus").textContent = err.message;
  }
}
async function openDoc(id) {
  try {
    const data = await api(`/api/knowledge/${encodeURIComponent(id)}/chunks`);
    $("chunkCount").textContent = data.chunks.length + " chunks";
    $("chunks").innerHTML = data.chunks
      .map(
        (c) =>
          `<div class="source-card"><b>${esc(c.title)}</b><span class="tag">${esc(c.chunk_id)}${c.page ? " · 页 " + c.page : ""} · offset ${c.start}–${c.end}</span><p>${esc(c.content)}</p></div>`,
      )
      .join("");
  } catch (err) {
    toast(err.message);
  }
}
$("refreshKb").addEventListener("click", loadKB);
$("documents").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-open]"),
    d = e.target.closest("[data-delete]");
  if (b) openDoc(b.dataset.open);
  if (d && confirm("删除该上传文档及其知识库切片？")) {
    try {
      await api(`/api/knowledge/${encodeURIComponent(d.dataset.delete)}`, {
        method: "DELETE",
      });
      $("chunks").textContent = "文档已删除";
      $("chunkCount").textContent = "—";
      await loadKB();
      toast("文档已删除");
    } catch (err) {
      toast(err.message);
    }
  }
});
$("fileUpload").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  $("kbStatus").textContent = `正在解析 ${file.name}…`;
  try {
    const d = await api("/api/knowledge/upload", {
      method: "POST",
      body: form,
    });
    $("kbStatus").textContent = d.duplicate
      ? "内容已存在，已去重。"
      : `已入库 ${d.chunks} 个切片`;
    await loadKB();
    await openDoc(d.id);
  } catch (err) {
    $("kbStatus").textContent = err.message;
  } finally {
    e.target.value = "";
  }
});
$("compareForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector("button");
  btn.disabled = true;
  $("comparison").textContent = "正在计算索引排名…";
  try {
    const data = await post("/api/retrieval/compare", {
      query: $("compareQuery").value,
      top_k: +$("compareK").value,
    });
    $("compareMeta").textContent =
      `${data.chunk_count} chunks · ${data.elapsed_ms} ms`;
    $("comparison").innerHTML = Object.entries(data.results)
      .map(
        ([mode, items]) =>
          `<section><h3>${labels[mode]}</h3>${items.length ? items.map((d, i) => sourceCard(d, i + 1)).join("") : '<p class="muted small">无结果</p>'}</section>`,
      )
      .join("");
  } catch (err) {
    $("comparison").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
});
function table(headers, rows) {
  return `<table><thead><tr>${headers.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((x) => `<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
function metric(value, isPercent = true) {
  return `${isPercent ? pct(value) : fmt(value, 3)}<div class="bar"><i style="width:${Math.max(0, Math.min(100, (value || 0) * 100))}%"></i></div>`;
}
function renderEval() {
  if (!evalReport) return;
  const report = evalReport,
    k = report.top_k,
    mode = $("evalMode").value,
    challenge = $("evalScope").value === "challenge",
    results = challenge ? report.challenge_results : report.results,
    r = results.find((x) => x.mode === mode);
  $("evalMetrics").innerHTML = [
    [`Recall@${k}`, pct(r.recall_at_k), labels[mode]],
    [`MRR@${k}`, fmt(r.mrr_at_k, 3), "首个相关排名"],
    [
      "路由准确率",
      pct(report.route_accuracy),
      `${report.route_details.length} 条路由用例`,
    ],
    ["关键词覆盖率", pct(r.keyword_hit_rate), "确定性回答（非 LLM）"],
  ]
    .map(
      ([title, value, sub]) =>
        `<div class="metric-card"><small>${title}</small><b>${value}</b><small>${sub}</small></div>`,
    )
    .join("");
  $("evalTime").textContent =
    `${challenge ? "挑战集" : "基线"} ${r.total} 题 · 全部评测 ${report.elapsed_ms} ms`;
  $("evalComparison").innerHTML = table(
    [
      "检索策略",
      `Recall@${k}`,
      `MRR@${k}`,
      `Hit@${k}`,
      "关键词覆盖",
      "标准引用命中",
      "引用有效率",
      "平均检索 ms",
    ],
    results.map((x) => [
      labels[x.mode],
      metric(x.recall_at_k),
      metric(x.mrr_at_k, false),
      pct(x.hit_at_k),
      pct(x.keyword_hit_rate),
      pct(x.citation_hit_rate),
      pct(x.citation_valid_rate),
      fmt(x.mean_retrieval_ms),
    ]),
  );
  const rows = r.details.filter(
    (x) =>
      !$("failOnly").checked ||
      x.recall < 1 ||
      !x.keyword_ok ||
      !x.citation_hit,
  );
  $("evalDetails").innerHTML = rows.length
    ? table(
        [
          "用例 / 问题",
          "标准文档",
          "实际召回",
          "Recall",
          "RR",
          "关键词",
          "回答证据",
        ],
        rows.map((x) => [
          `<b>${esc(x.id)}</b><span>${esc(x.query)}</span>`,
          esc(x.expected.join(", ")),
          x.retrieved.map((d) => `<span>${esc(d)}</span>`).join(""),
          pct(x.recall),
          fmt(x.rr, 3),
          x.keyword_ok
            ? '<b class="good">✓ PASS</b>'
            : `<span class="bad">${esc(x.missing_keywords.join(", "))}</span>`,
          `<details><summary>展开回答</summary><p>${esc(x.answer)}</p></details>`,
        ]),
      )
    : '<p class="padded muted">当前筛选无失败项。</p>';
  $("routeDetails").innerHTML = table(
    ["问题", "标准路由", "实际路由", "判定"],
    report.route_details.map((x) => [
      esc(x.query),
      esc(x.expected),
      esc(x.actual),
      x.correct ? '<b class="good">✓ PASS</b>' : '<b class="bad">× FAIL</b>',
    ]),
  );
}
$("runEval").addEventListener("click", async () => {
  const b = $("runEval");
  b.disabled = true;
  b.textContent = "运行中…";
  $("evalStatus").classList.remove("hidden");
  $("evalStatus").textContent = "正在真实执行基线评测…";
  $("evalResults").classList.add("hidden");
  try {
    evalReport = await post("/api/eval/run", { top_k: +$("evalK").value });
    renderEval();
    $("evalStatus").classList.add("hidden");
    $("evalResults").classList.remove("hidden");
    $("exportEval").disabled = false;
  } catch (err) {
    $("evalStatus").textContent = err.message;
  } finally {
    b.disabled = false;
    b.textContent = "▶ 运行评测";
  }
});
$("evalScope").addEventListener("change", renderEval);
$("evalMode").addEventListener("change", renderEval);
$("failOnly").addEventListener("change", renderEval);
$("exportEval").addEventListener("click", () => {
  if (!evalReport) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(evalReport, null, 2)], {
      type: "application/json",
    }),
  );
  a.download = `rag-eval-top${evalReport.top_k}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
(async () => {
  try {
    bootstrap = await api("/api/bootstrap");
    $("health").textContent = "● 服务在线";
    $("provider").innerHTML = bootstrap.providers
      .map((p) => `<option value="${esc(p.id)}">${esc(p.label)}</option>`)
      .join("");
    $("modelName").value = bootstrap.providers[0]?.models[0] || "";
    $("modelMode").querySelector("[value=byok]").disabled =
      !bootstrap.allow_byok;
    config.mode =
      bootstrap.server_mode === "openai" && bootstrap.server_configured
        ? "server"
        : "mock";
    $("modelMode").value = config.mode;
    $("modelLabel").textContent = config.mode === "server" ? "Server" : "Mock";
    renderThreads(bootstrap.threads);
    if (bootstrap.threads.length) await selectThread(bootstrap.threads[0].id);
    else await newThread();
  } catch (err) {
    $("health").textContent = "● 连接失败";
    toast(err.message);
  }
})();

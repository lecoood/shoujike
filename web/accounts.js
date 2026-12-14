let accountInfo = null;
let accountMode = false;
let editingMember = null;

const accountStatuses = {
  active: "使用中", retrieval: "资料取回期", expired: "已到期", disabled: "已停用", invited: "待激活",
};

function beijingTime(timestamp) {
  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai", dateStyle: "short", timeStyle: "short",
  }).format(timestamp * 1000);
}

function retrievalOnly() {
  return accountInfo?.status === "retrieval";
}

async function initializeAccount() {
  const session = await api("/api/auth/session");
  accountInfo = session.account;
  accountMode = session.enabled;
  $("temporary-http-note").classList.toggle("hidden", !session.temporary_http);
  const hash = new URLSearchParams(location.hash.slice(1));
  const kind = hash.has("activate") ? "activate" : hash.has("reset") ? "reset" : "";
  if (accountMode && (kind || !accountInfo)) {
    showAccountEntry(kind, hash.get(kind));
    return false;
  }
  $("workspace").classList.remove("hidden");
  if (!accountInfo) return true;
  $("account-summary").classList.remove("hidden");
  $("sign-out").classList.remove("hidden");
  $("admin-nav").classList.toggle("hidden", accountInfo.role !== "admin");
  if (accountInfo.role === "member" && accountInfo.billing === "shared" || retrievalOnly()) {
    document.querySelector('[data-screen="models"]').classList.add("hidden");
  }
  if (accountInfo.role === "member" && accountInfo.billing === "own") {
    $("generation-pricing").classList.add("hidden");
    $("model-service-list").replaceChildren(...session.service_urls.map((url) => new Option(url, url)));
    $("base-url").setAttribute("list", "model-service-list");
    $("repair-base-url").setAttribute("list", "model-service-list");
  }
  updateAccountSummary(accountInfo);
  if (retrievalOnly()) {
    $("prompt").closest(".prompt-panel").classList.add("hidden");
    $("new-work").classList.add("hidden");
    $("new-work-from-list").classList.add("hidden");
    $("empty-create").classList.add("hidden");
    setScreen("artworks");
  }
  return true;
}

function updateAccountSummary(account) {
  const summary = [account.email, accountStatuses[account.status]];
  if (account.expires_at) {
    summary.push(`到期 ${beijingTime(account.expires_at)}（北京时间）`);
    if (account.status === "active") summary.push(`剩余 ${Math.ceil((account.expires_at - Date.now() / 1000) / 86400)} 天`);
  }
  if (account.status === "retrieval") summary.push(`可下载至 ${beijingTime(account.expires_at + 7 * 86400)}`);
  if (account.role === "member") {
    summary.push(`今日 ${account.daily_used}/${account.daily_limit} 条`);
    if (account.billing === "shared") {
      const remaining = Math.max(0, account.budget_rmb - account.spent_rmb - account.reserved_rmb);
      summary.push(`可用 ¥${remaining.toFixed(2)}`);
    }
  }
  $("account-summary").textContent = summary.join(" · ");
}

async function refreshAccountUsage() {
  if (!accountInfo) return;
  const current = await api("/api/account/usage");
  if (current.status !== accountInfo.status || current.billing !== accountInfo.billing) {
    location.reload();
    return;
  }
  accountInfo = current;
  updateAccountSummary(current);
}

function showAccountEntry(kind, token) {
  $("workspace").classList.add("hidden");
  $("account-entry").classList.remove("hidden");
  $("account-entry-title").textContent = { activate: "激活工作台账号", reset: "重设账号密码" }[kind] || "登录印物工作台";
  $("login-email-field").classList.toggle("hidden", Boolean(kind));
  $("login-email").required = !kind;
  $("login-password").autocomplete = kind ? "new-password" : "current-password";
  $("login-submit").textContent = kind ? "保存密码" : "登录";
  $("account-login").onsubmit = async (event) => {
    event.preventDefault();
    $("login-submit").disabled = true;
    try {
      const password = $("login-password").value;
      const data = kind ? { token, password, kind } : { email: $("login-email").value, password };
      await api(kind ? "/api/auth/redeem" : "/api/auth/login", { method: "POST", body: JSON.stringify(data) });
      if (kind) {
        history.replaceState(null, "", location.pathname);
        $("login-password").value = "";
        showAccountEntry("", "");
        setMessage("login-message", "密码已保存，请登录。", "success");
      } else location.reload();
    } catch (error) {
      setMessage("login-message", error.message, "error");
    } finally {
      $("login-submit").disabled = false;
    }
  };
}

function renderMemberModels(allowed) {
  $("member-models").innerHTML = state.profiles.map((profile) =>
    `<label class="check-field"><input type="checkbox" value="${escapeHtml(profile.profile_id)}" ${allowed.includes(profile.profile_id) ? "checked" : ""}> ${escapeHtml(profile.name)}${profile.estimated_cost_rmb ? "" : "（待配置费用）"}</label>`
  ).join("") || "<p>请先保存共享生图模型。</p>";
}

function memberFormVisibility() {
  $("member-shared").classList.toggle("hidden", $("member-billing").value !== "shared");
  const cutoff = (!editingMember && $("member-duration").value === "") ||
    (editingMember && $("member-duration").value === "" && !editingMember.disabled);
  $("member-cutoff-field").classList.toggle("hidden", !cutoff);
  $("member-cutoff").required = cutoff && !editingMember;
}

function editMember(member = null) {
  editingMember = member;
  $("member-form").reset();
  $("member-form-title").textContent = member ? member.email : "邀请使用者";
  $("member-save").textContent = member ? "保存权限与额度" : "生成邀请";
  ["member-email-field", "member-new", "member-actions"].forEach((id) => {
    $(id).classList.toggle("hidden", id === "member-new" || id === "member-actions" ? !member : Boolean(member));
  });
  $("member-email").required = !member;
  $("member-duration-field").classList.toggle("hidden", Boolean(member?.disabled));
  $("member-duration").querySelectorAll("option:not([value=''])").forEach((option) => {
    option.disabled = Boolean(member && member.status !== "invited");
  });
  $("member-duration").value = member ? member.duration_days && member.status === "invited" ? String(member.duration_days) : "" : "7";
  $("member-billing").value = member?.billing || "shared";
  $("member-daily").value = member?.daily_limit ?? 10;
  $("member-budget").value = member?.budget_rmb ?? 10;
  $("member-repair").checked = Boolean(member?.shared_repair);
  renderMemberModels(member?.allowed_models || []);
  memberFormVisibility();
  if (!member) return;
  const buttons = [];
  if (!member.disabled) {
    buttons.push(["deadline", "更新有效期"]);
    if (member.status === "invited") buttons.push(["invite", "重发邀请"]);
    else buttons.push(["renew", "续期"], ["reset", "生成密码重置链接"]);
    buttons.push(["disable", "停用"]);
  } else buttons.push(["enable", "恢复账号"]);
  $("member-renew-days").closest(".field").classList.toggle("hidden", !buttons.some(([action]) => action === "renew"));
  $("member-action-buttons").replaceChildren(...buttons.map(([action, label]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "button-secondary";
    button.textContent = label;
    button.addEventListener("click", () => memberAction(action, button));
    return button;
  }));
  const labels = { actual: "实际费用", estimated: "估算费用", unknown: "待确认，按预留记账", reserved: "已预留", in_flight: "请求中", released: "已释放" };
  $("member-ledger").innerHTML = (member.charges || []).map((charge) =>
    `<div class="charge-line"><span>${labels[charge.state] || "费用"} · 第 ${charge.round} 次</span><span>¥${((["reserved", "in_flight"].includes(charge.state) ? charge.reserved : charge.amount) / 1000000).toFixed(4)}</span></div>`
  ).join("") || "<p>暂无费用记录。</p>";
}

async function loadMembers() {
  try {
    const members = await api("/api/admin/accounts");
    $("member-list").replaceChildren(...members.map((member) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "profile-item account-row";
      const name = document.createElement("strong");
      name.textContent = member.email;
      const details = document.createElement("span");
      const expiry = member.expires_at ? ` · ${beijingTime(member.expires_at)} 到期` : "";
      const remaining = Math.ceil(Math.max(0, (member.expires_at || 0) - Date.now() / 1000) / 86400);
      details.textContent = `${accountStatuses[member.status]}${expiry} · 今日 ${member.daily_used}/${member.daily_limit}${remaining ? ` · 剩余 ${remaining} 天` : ""}`;
      button.append(name, details);
      button.addEventListener("click", async () => {
        try {
          $("member-link-field").classList.add("hidden");
          editMember(await api(`/api/admin/accounts/${member.id}/usage`));
        } catch (error) { setMessage("member-message", error.message, "error"); }
      });
      return button;
    }));
    if (!members.length) $("member-list").textContent = "暂无使用者。";
    if (!editingMember) renderMemberModels([]);
  } catch (error) { setMessage("member-message", error.message, "error"); }
}

function showMemberLink(result) {
  $("member-link").value = result.url || "";
  $("member-link-field").classList.toggle("hidden", !result.url);
}

async function memberAction(action, button) {
  if (action === "disable" && !confirm(`停用 ${editingMember.email} 并立即撤销访问？`)) return;
  const id = editingMember.id;
  button.disabled = true;
  try {
    const result = await api(`/api/admin/accounts/${id}/${action}`, {
      method: "POST", body: JSON.stringify({
        days: Number($("member-renew-days").value),
        duration_days: $("member-duration").value ? Number($("member-duration").value) : null,
        cutoff_beijing: $("member-cutoff").value,
      }),
    });
    showMemberLink(result);
    editMember(await api(`/api/admin/accounts/${id}/usage`));
    await loadMembers();
    setMessage("member-message", "已更新。", "success");
  } catch (error) { setMessage("member-message", error.message, "error"); }
  finally { button.disabled = false; }
}

$account("sign-out").addEventListener("click", async () => {
  try { await api("/api/auth/logout", { method: "POST" }); location.reload(); }
  catch (error) { showToast(error.message); }
});
$account("member-duration").addEventListener("change", memberFormVisibility);
$account("member-billing").addEventListener("change", memberFormVisibility);
$account("member-new").addEventListener("click", () => { showMemberLink({}); editMember(); });
$account("copy-member-link").addEventListener("click", async () => {
  $("member-link").select();
  try { await navigator.clipboard.writeText($("member-link").value); showToast("链接已复制"); }
  catch { showToast("链接已选中，请按 Ctrl+C 复制。"); }
});
$account("member-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("member-save").disabled = true;
  try {
    const duration = $("member-duration").value;
    const data = {
      email: $("member-email").value, duration_days: duration ? Number(duration) : null,
      cutoff_beijing: $("member-cutoff").value, daily_limit: Number($("member-daily").value),
      budget_rmb: Number($("member-budget").value), billing: $("member-billing").value,
      allowed_models: [...$("member-models").querySelectorAll("input:checked")].map((input) => input.value),
      shared_repair: $("member-repair").checked,
    };
    const suffix = editingMember ? `/${editingMember.id}/settings` : "";
    const result = await api(`/api/admin/accounts${suffix}`, { method: "POST", body: JSON.stringify(data) });
    showMemberLink(result);
    if (editingMember) editMember(await api(`/api/admin/accounts/${editingMember.id}/usage`));
    else editMember();
    await loadMembers();
    setMessage("member-message", result.url ? "邀请已生成，可复制链接发给使用者。" : "权限与额度已保存。", "success");
  } catch (error) { setMessage("member-message", error.message, "error"); }
  finally { $("member-save").disabled = false; }
});

function $account(id) {
  return document.getElementById(id);
}

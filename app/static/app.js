const form = document.querySelector("#chat-form");
const input = document.querySelector("#question");
const chat = document.querySelector("#chat");
const send = document.querySelector(".send");
const history = [];

function escapeHtml(value) {
  const node = document.createElement("div");
  node.textContent = value;
  return node.innerHTML;
}

function inlineMarkdown(value) {
  return escapeHtml(value)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[S(\d+)\]/g, '<span class="citation">S$1</span>');
}

function renderMarkdown(value) {
  const lines = String(value).replace(/\r\n/g, "\n").split("\n");
  const output = [];
  let listType = null;

  function closeList() {
    if (listType) output.push(`</${listType}>`);
    listType = null;
  }

  for (const rawLine of lines) {
    const line = rawLine.trim();
    const unordered = line.match(/^[-*]\s+(.+)$/);
    const ordered = line.match(/^\d+[.)]\s+(.+)$/);
    const heading = line.match(/^(#{1,3})\s+(.+)$/);

    if (unordered || ordered) {
      const wantedType = unordered ? "ul" : "ol";
      if (listType !== wantedType) {
        closeList();
        output.push(`<${wantedType}>`);
        listType = wantedType;
      }
      output.push(`<li>${inlineMarkdown((unordered || ordered)[1])}</li>`);
    } else {
      closeList();
      if (!line) continue;
      if (heading) {
        const level = Math.min(heading[1].length + 2, 5);
        output.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
      } else {
        output.push(`<p>${inlineMarkdown(line)}</p>`);
      }
    }
  }
  closeList();
  return output.join("");
}

function addMessage(role, content, data = null) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const sources = data?.sources?.map(source =>
    `<div class="source">[${escapeHtml(source.label)}] ${escapeHtml(source.act)} ·
      Section ${escapeHtml(source.section_number || "—")} — ${escapeHtml(source.section_title || "")}</div>`
  ).join("") || "";
  const renderedContent = role === "assistant"
    ? renderMarkdown(content)
    : `<p>${escapeHtml(content)}</p>`;
  article.innerHTML = `${role === "assistant" ? '<div class="avatar">N</div>' : ""}
    <div class="bubble">${renderedContent}
    ${sources ? `<div class="sources">${sources}</div>` : ""}
    ${data ? `<p class="meta">Retrieved in ${data.retrieval_ms} ms · Generated in ${data.generation_ms} ms</p>` : ""}
    </div>`;
  chat.append(article);
  chat.scrollTop = chat.scrollHeight;
  return article;
}

async function ask(question) {
  addMessage("user", question);
  const loading = addMessage("assistant", "Searching the legal corpus…");
  send.disabled = true;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question, history})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Request failed");
    loading.remove();
    addMessage("assistant", data.answer, data);
    history.push({role: "user", content: question}, {role: "assistant", content: data.answer});
    if (history.length > 12) history.splice(0, history.length - 12);
  } catch (error) {
    loading.remove();
    addMessage("assistant", `I couldn’t complete that request. ${error.message}`);
  } finally {
    send.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  input.style.height = "auto";
  ask(question);
});
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
});
document.querySelectorAll(".suggestions button").forEach(button =>
  button.addEventListener("click", () => ask(button.textContent))
);
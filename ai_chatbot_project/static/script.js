const chatWindow = document.getElementById("chat-window");
const chatForm = document.getElementById("chat-form");
const userInput = document.getElementById("user-input");

// Persist a session id per browser tab so chat history can be grouped server-side.
function getSessionId() {
  let sessionId = sessionStorage.getItem("chatbot_session_id");
  if (!sessionId) {
    sessionId = "sess_" + Math.random().toString(36).substring(2, 12);
    sessionStorage.setItem("chatbot_session_id", sessionId);
  }
  return sessionId;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function formatInline(text) {
  let safe = escapeHtml(text);
  // Inline code
  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Bold
  safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Italic
  safe = safe.replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>");
  return safe;
}

function renderMarkdown(markdown) {
  const src = String(markdown || "").replace(/\r\n/g, "\n");
  const codeBlocks = [];

  // Extract fenced code blocks first so their contents are not altered
  const withPlaceholders = src.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const langLabel = lang ? `<span class="code-lang">${escapeHtml(lang)}</span>` : "";
    codeBlocks.push(
      `<pre class="code-block">${langLabel}<code>${escapeHtml(code.trimEnd())}</code></pre>`
    );
    return `@@CODEBLOCK_${idx}@@`;
  });

  const lines = withPlaceholders.split("\n");
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Standalone code block placeholder
    const cbMatch = line.trim().match(/^@@CODEBLOCK_(\d+)@@$/);
    if (cbMatch) {
      html.push(codeBlocks[Number(cbMatch[1])]);
      i += 1;
      continue;
    }

    // Markdown table: header row followed by separator row
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]+\|?\s*$/.test(lines[i + 1])
    ) {
      const parseRow = (row) =>
        row
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((cell) => cell.trim());

      const headers = parseRow(line);
      i += 2; // skip header & separator
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
        rows.push(parseRow(lines[i]));
        i += 1;
      }

      let tableHtml = '<div class="table-wrap"><table class="md-table"><thead><tr>';
      headers.forEach((h) => {
        tableHtml += `<th>${formatInline(h)}</th>`;
      });
      tableHtml += "</tr></thead><tbody>";
      rows.forEach((r) => {
        tableHtml += "<tr>";
        headers.forEach((_, idx) => {
          tableHtml += `<td>${formatInline(r[idx] || "")}</td>`;
        });
        tableHtml += "</tr>";
      });
      tableHtml += "</tbody></table></div>";
      html.push(tableHtml);
      continue;
    }

    // Unordered list
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
        i += 1;
      }
      html.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i += 1;
      }
      html.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // Headings
    const headingMatch = line.match(/^(#{1,3})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length + 2; // h3-h5 inside chat bubble
      html.push(`<h${level}>${formatInline(headingMatch[2])}</h${level}>`);
      i += 1;
      continue;
    }

    if (line.trim() === "") {
      html.push('<div class="spacer"></div>');
      i += 1;
      continue;
    }

    html.push(`<p>${formatInline(line)}</p>`);
    i += 1;
  }

  return html
    .join("")
    .replace(/@@CODEBLOCK_(\d+)@@/g, (_, idx) => codeBlocks[Number(idx)]);
}

function appendMessage(text, sender, metaText = "") {
  const messageDiv = document.createElement("div");
  messageDiv.className = `message ${sender}`;

  const wrap = document.createElement("div");
  wrap.className = "bubble-wrap";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (sender === "bot") {
    bubble.innerHTML = renderMarkdown(text);
  } else {
    bubble.textContent = text;
  }

  wrap.appendChild(bubble);

  if (metaText) {
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = metaText;
    wrap.appendChild(meta);
  }

  messageDiv.appendChild(wrap);
  chatWindow.appendChild(messageDiv);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

async function sendMessage(message) {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: getSessionId(), message }),
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errData = await response.json();
      if (errData && errData.detail) {
        detail = typeof errData.detail === "string"
          ? errData.detail
          : JSON.stringify(errData.detail);
      }
    } catch (_) {
      // keep default detail
    }
    throw new Error(detail);
  }
  return response.json();
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = userInput.value.trim();
  if (!text) return;

  appendMessage(text, "user");
  userInput.value = "";

  try {
    const data = await sendMessage(text);
    appendMessage(data.response, "bot");
  } catch (err) {
    appendMessage(`Error: ${err.message}`, "bot");
  }
});

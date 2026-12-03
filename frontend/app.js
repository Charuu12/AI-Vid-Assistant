const $ = (id) => document.getElementById(id);


// ==========================================
// PIPELINE STEPS
// ==========================================

const STEPS = [
    ["audio", "🔊", "Audio processing"],
    ["transcript", "📝", "Transcription"],
    ["title", "🏷️", "Title generation"],
    ["summary", "📋", "Summarisation"],
    ["extract", "🔍", "Extraction"],
    ["rag", "🧠", "RAG engine"],
];

let jobId = null;
let timer = null;
let history = [];
let chatInProgress = false;
let pollErrors = 0;

const MAX_POLL_ERRORS = 3;


// ==========================================
// HTML ESCAPING
// ==========================================

const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    }[c]));


// ==========================================
// TEXT FORMATTING
// ==========================================

function inline(s) {

    return s
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/(^|[^*])\*(?!\s)([^*]+?)\*(?!\*)/g, "$1<em>$2</em>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*/g, "");
}


function render(text) {

    if (Array.isArray(text)) {
        text = text.map((t) => "- " + t).join("\n");
    }

    let html = "";
    let inList = false;

    for (const raw of esc(text).split("\n")) {

        const line = raw.trim();

        const h = line.match(/^#{1,6}\s+(.*)/);

        const li = line.match(/^(?:[-*•]|\d+[.)])\s+(.*)/);

        if (li) {

            if (!inList) {
                html += "<ul>";
                inList = true;
            }

            html += `<li>${inline(li[1])}</li>`;

            continue;
        }

        if (inList) {
            html += "</ul>";
            inList = false;
        }

        if (h) {
            html += `<h4>${inline(h[1])}</h4>`;
        }

        else if (line) {
            html += `<p>${inline(line)}</p>`;
        }
    }

    return html + (inList ? "</ul>" : "");
}


// ==========================================
// API RESPONSE HANDLING
// ==========================================

async function getResponseData(response) {

    const text = await response.text();

    try {
        return JSON.parse(text);
    }

    catch {
        throw new Error(
            "The server returned an invalid response. Please try again."
        );
    }
}


// ==========================================
// MESSAGE DISPLAY
// ==========================================

function showMsg(text, isError = false) {

    const el = $("msg");

    el.textContent = text;

    el.hidden = !text;

    el.className = "msg" + (isError ? " error" : "");
}


// ==========================================
// PIPELINE DISPLAY
// ==========================================

function renderSteps(steps = {}) {

    $("pipeline").hidden = false;

    $("steps").innerHTML = STEPS.map(([k, icon, label]) => {

        const state = steps[k] || "pending";

        return `
            <div class="step">
                <span class="dot ${state}"></span>
                <span>${icon} ${label}</span>
            </div>
        `;

    }).join("");
}


// ==========================================
// DISPLAY ANALYSIS RESULTS
// ==========================================

function renderResult(r) {

    $("title").textContent = r.title || "Untitled";

    $("summary").innerHTML = render(r.summary || "");

    $("transcript").textContent = r.transcript || "";

    $("actions").innerHTML = render(r.action_items || []);

    $("decisions").innerHTML = render(r.key_decisions || []);

    $("questions").innerHTML = render(r.open_questions || []);

    $("empty").hidden = true;

    $("results").hidden = false;

    history = [];

    renderChat();
}


// ==========================================
// ANALYZE BUTTON
// ==========================================

$("analyzeBtn").onclick = async () => {

    const source = $("source").value.trim();

    const file = $("file").files[0];

    const language = $("language").value;

    const mode = $("mode").value;


    // Validate input

    if (!source && !file) {

        showMsg(
            "Enter a YouTube URL or choose a file.",
            true
        );

        return;
    }


    if (source && file) {

        showMsg(
            "Please provide either a YouTube URL or a file, not both.",
            true
        );

        return;
    }


    // Clear previous polling

    clearTimeout(timer);

    jobId = null;

    pollErrors = 0;

    history = [];

    chatInProgress = false;


    // Create form data

    const fd = new FormData();

    fd.append("source", source);

    fd.append("language", language);

    fd.append("mode", mode);

    if (file) {
        fd.append("file", file);
    }


    // Update interface

    $("analyzeBtn").disabled = true;

    $("results").hidden = true;

    $("empty").hidden = true;

    $("pipeline").hidden = false;

    showMsg("");

    renderSteps({});


    try {

        const res = await fetch("/api/analyze", {
            method: "POST",
            body: fd
        });


        const data = await getResponseData(res);


        if (!res.ok) {

            throw new Error(
                data.detail || "Could not start analysis."
            );
        }


        jobId = data.job_id;

        if (!jobId) {
            throw new Error("The server did not return a job ID.");
        }

        poll();

    }

    catch (e) {

        $("analyzeBtn").disabled = false;

        $("pipeline").hidden = true;

        $("empty").hidden = false;

        showMsg(e.message, true);

    }

};


// ==========================================
// JOB STATUS POLLING
// ==========================================

async function poll() {

    if (!jobId) return;

    try {

        const res = await fetch(`/api/jobs/${jobId}`);

        const job = await getResponseData(res);


        if (!res.ok) {

            throw new Error(
                job.detail || "Could not retrieve job status."
            );
        }


        pollErrors = 0;

        renderSteps(job.steps);


        // Continue polling while job is running

        if (
            ["running", "processing", "queued", "pending"].includes(job.status)
        ) {

            timer = setTimeout(poll, 1500);

            return;
        }


        // Job completed

        $("analyzeBtn").disabled = false;


        if (job.status === "done") {

            showMsg("");

            $("pipeline").hidden = true;

            renderResult(job.result);

        }


        // Job failed

        else if (job.status === "error" || job.status === "failed") {

            $("pipeline").hidden = true;

            $("empty").hidden = false;

            showMsg(
                "Analysis failed: " + (job.error || "Unknown error"),
                true
            );

        }


        else {

            throw new Error(
                "Unexpected job status: " + job.status
            );

        }

    }

    catch (e) {

        pollErrors++;

        if (pollErrors <= MAX_POLL_ERRORS && jobId) {

            showMsg(
                "Connection interrupted. Retrying..."
            );

            timer = setTimeout(poll, 2000);

            return;
        }


        $("analyzeBtn").disabled = false;

        $("pipeline").hidden = true;

        $("empty").hidden = false;

        showMsg(
            "Error: " + e.message,
            true
        );

    }

}


// ==========================================
// CHAT DISPLAY
// ==========================================

function renderChat() {

    $("chat").innerHTML = history.length

        ? history.map((m) => `
            <div class="bubble ${m.role}">
                ${esc(m.text)}
            </div>
        `).join("")

        : `
            <div class="hint">
                Ask anything about your transcript.
            </div>
        `;

    $("chat").scrollTop = $("chat").scrollHeight;

}


// ==========================================
// CHAT WITH RAG
// ==========================================

async function send() {

    const q = $("question").value.trim();

    if (!q || !jobId || chatInProgress) {
        return;
    }


    chatInProgress = true;

    $("question").value = "";

    $("sendBtn").disabled = true;


    history.push(
        {
            role: "user",
            text: q
        },
        {
            role: "bot",
            text: "Thinking…"
        }
    );

    renderChat();


    try {

        const res = await fetch("/api/chat", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                job_id: jobId,
                question: q
            })

        });


        const data = await getResponseData(res);


        history[history.length - 1].text = res.ok

            ? data.answer

            : "Error: " + (data.detail || "Something went wrong.");

    }

    catch (e) {

        history[history.length - 1].text =
            "Error: " + e.message;

    }


    chatInProgress = false;

    $("sendBtn").disabled = false;

    renderChat();

}


// ==========================================
// CHAT BUTTON EVENTS
// ==========================================

$("sendBtn").onclick = send;


$("question").addEventListener("keydown", (e) => {

    if (e.key === "Enter") {
        send();
    }

});


$("clearBtn").onclick = () => {

    history = [];

    renderChat();

};
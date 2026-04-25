/* PyMentor frontend - Vue 3 */

const API_BASE = window.location.origin.includes("8000")
  ? ""
  : "http://localhost:8000";

const { createApp, ref, computed, nextTick, onMounted, watch } = Vue;

const app = createApp({
  setup() {
    // ---------- Auth state ----------
    const token = ref(localStorage.getItem("pm_token") || "");
    const email = ref(localStorage.getItem("pm_email") || "");
    const mode = ref("login");
    const password = ref("");
    const authError = ref("");
    const busy = ref(false);

    // ---------- App state ----------
    const view = ref("chat");

    // Chat
    const messages = ref([]);
    const chatInput = ref("");
    const chatBusy = ref(false);
    const messagesBox = ref(null);

  
    const tutorCode = ref("");
    const tutorStdin = ref("");
    const tutorBusy = ref(false);
    const execution = ref(null);
    const misconception = ref(null);
    const hint = ref("");
    const hintLevel = ref("");
    const hintBusy = ref(false);
    const hintProvider = ref(null);
    const hintLevelLabel = computed(() => {
      if (hintLevel.value === "nudge") return "think first";
      if (hintLevel.value === "hint") return "hint";
      if (hintLevel.value === "explanation") return "explanation";
      return hintLevel.value;
    });
    const practice = ref(null);
    const practiceBusy = ref(false);
    let codeMirror = null;

    // Profile
    const profile = ref({ items: [] });

    // ---------- Helpers ----------

    async function api(path, opts = {}) {
      const headers = opts.headers || {};
      headers["Content-Type"] = "application/json";
      if (token.value) headers["Authorization"] = "Bearer " + token.value;
      const resp = await fetch(API_BASE + path, {
        method: opts.method || "GET",
        headers,
        body: opts.body ? JSON.stringify(opts.body) : undefined,
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const msg = data.detail || "Request failed";
        throw new Error(msg);
      }
      return data;
    }

    function renderMarkdown(text) {
      if (!text) return "";
      // Very minimal markdown: ```code```, `inline`, **bold**, line breaks
      let html = text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");

      // Code blocks
      html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => {
        return `<pre>${code}</pre>`;
      });
      // Inline code
      html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
      // Bold
      html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      // Paragraph breaks
      html = html.replace(/\n\n/g, "</p><p>");
      html = "<p>" + html + "</p>";
      // Single line breaks inside paragraphs
      html = html.replace(/<p>(.*?)<\/p>/gs, (_, body) => {
        return "<p>" + body.replace(/\n/g, "<br>") + "</p>";
      });
      return html;
    }

    function scrollMessages() {
      nextTick(() => {
        const el = messagesBox.value;
        if (el) el.scrollTop = el.scrollHeight;
      });
    }

    // ---------- Auth ----------

    async function submitAuth() {
      authError.value = "";
      busy.value = true;
      try {
        const path = mode.value === "login" ? "/api/login" : "/api/register";
        const data = await api(path, {
          method: "POST",
          body: { email: email.value.trim(), password: password.value },
        });
        token.value = data.token;
        email.value = data.email;
        localStorage.setItem("pm_token", token.value);
        localStorage.setItem("pm_email", email.value);
        password.value = "";
        await loadHistory();
      } catch (e) {
        authError.value = e.message;
      } finally {
        busy.value = false;
      }
    }

    function logout() {
      token.value = "";
      email.value = "";
      localStorage.removeItem("pm_token");
      localStorage.removeItem("pm_email");
      messages.value = [];
      resetTutor();
    }

    async function loadHistory() {
      try {
        const data = await api("/api/history");
        messages.value = (data.messages || []).map(m => ({
          id: m.id || null,
          role: m.role,
          content: m.content,
          provider: m.provider || null,
          sources: m.sources || [],
          feedback: m.feedback || null,
          _showRefs: false,
        }));
        scrollMessages();
      } catch (e) {
        console.warn("history load failed", e);
      }
    }

    // ---------- Chat ----------

    async function sendChat() {
      const text = chatInput.value.trim();
      if (!text || chatBusy.value) return;
      messages.value.push({ role: "user", content: text });
      chatInput.value = "";
      chatBusy.value = true;
      scrollMessages();
      try {
        const data = await api("/api/chat", { method: "POST", body: { message: text } });
        messages.value.push({
          id: data.id || null,
          role: "assistant",
          content: data.answer,
          sources: data.sources || [],
          provider: data.provider || null,
          feedback: null,
          _showRefs: false,
        });
      } catch (e) {
        messages.value.push({ role: "assistant", content: "Error: " + e.message });
      } finally {
        chatBusy.value = false;
        scrollMessages();
      }
    }

    async function toggleFeedback(msg, value) {
      // Clicking the already-active button clears it; otherwise set new value
      if (!msg.id) return;
      const newVal = msg.feedback === value ? "" : value;
      // Optimistic UI: update immediately, roll back on error
      const prev = msg.feedback;
      msg.feedback = newVal || null;
      try {
        await api("/api/feedback", {
          method: "POST",
          body: { message_id: msg.id, value: newVal },
        });
      } catch (e) {
        msg.feedback = prev;
        alert("Could not save feedback: " + e.message);
      }
    }

    function toggleRefs(msg) {
      // Close any other open popovers so we only show one at a time
      messages.value.forEach(m => {
        if (m !== msg) m._showRefs = false;
      });
      msg._showRefs = !msg._showRefs;
    }

    async function clearChat() {
      if (!messages.value.length) return;
      if (!confirm("Clear all chat messages? This cannot be undone.")) return;
      try {
        await api("/api/history", { method: "DELETE" });
        messages.value = [];
      } catch (e) {
        alert("Could not clear chat: " + e.message);
      }
    }

    // ---------- Tutor ----------

    function resetTutor() {
      execution.value = null;
      misconception.value = null;
      hint.value = "";
      hintLevel.value = "";
      hintProvider.value = null;
      practice.value = null;
    }

    
    function getCurrentCode() {
      let code = "";
      if (codeMirror) {
        try {
          code = codeMirror.getValue() || "";
        } catch (e) {
          console.warn("CodeMirror.getValue failed:", e);
        }
      }
      if (!code) {
        // Fallback 1: read from the underlying textarea (CodeMirror writes back to it)
        const el = document.getElementById("code-editor");
        if (el && el.value) code = el.value;
      }
      if (!code) {
        // Fallback 2: the visible CodeMirror DOM lines (last resort)
        const lines = document.querySelectorAll(".CodeMirror-line");
        if (lines && lines.length) {
          code = Array.from(lines).map(l => l.textContent).join("\n");
        }
      }
      if (!code) {
        // Fallback 3: the Vue ref
        code = tutorCode.value || "";
      }
      console.log("[runCode] code length:", code.length, "first 60:", code.slice(0, 60));
      return code;
    }

    async function runCode() {
      resetTutor();
      tutorBusy.value = true;
      try {
        const code = getCurrentCode();
        const data = await api("/api/tutor/submit-code", {
          method: "POST",
          body: { code, stdin: tutorStdin.value },
        });
        execution.value = data.execution;
        misconception.value = data.misconception;
        hint.value = data.hint || "";
        hintLevel.value = data.hint_level || "";
        hintProvider.value = data.provider || null;
      } catch (e) {
        execution.value = {
          stdout: "", stderr: "Error: " + e.message, compile_output: "",
          status: "Error", time: "", success: false,
        };
      } finally {
        tutorBusy.value = false;
      }
    }

    async function nextHint() {
      if (!misconception.value || hintBusy.value) return;
      hintBusy.value = true;
      try {
        const data = await api("/api/tutor/next-hint", {
          method: "POST",
          body: {
            misconception_key: misconception.value.key,
            code: getCurrentCode(),
            error_text: (execution.value && (execution.value.stderr || execution.value.compile_output)) || "",
            current_level: hintLevel.value || "nudge",
          },
        });
        hint.value = data.hint;
        hintLevel.value = data.hint_level;
        hintProvider.value = data.provider || null;
      } catch (e) {
        hint.value = "Error: " + e.message;
      } finally {
        hintBusy.value = false;
      }
    }

    async function requestPractice() {
      if (!misconception.value || practiceBusy.value) return;
      practiceBusy.value = true;
      try {
        const data = await api("/api/tutor/practice", {
          method: "POST",
          body: { misconception_key: misconception.value.key },
        });
        practice.value = data;
      } catch (e) {
        alert("Could not generate practice: " + e.message);
      } finally {
        practiceBusy.value = false;
      }
    }

    function loadPracticeIntoEditor() {
      if (!practice.value) return;
      tutorCode.value = practice.value.starter_code;
      if (codeMirror) {
        codeMirror.setValue(tutorCode.value);
        codeMirror.focus();
        // Place cursor at the end so the student can type
        const lastLine = codeMirror.lineCount() - 1;
        codeMirror.setCursor(lastLine, codeMirror.getLine(lastLine).length);
        // Scroll the editor into view on smaller screens
        const editorEl = codeMirror.getWrapperElement();
        if (editorEl && editorEl.scrollIntoView) {
          editorEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      }
    }

    // ---------- Profile ----------

    async function loadProfile() {
      view.value = "profile";
      try {
        const data = await api("/api/misconceptions");
        profile.value = data;
      } catch (e) {
        profile.value = { items: [] };
      }
    }

    // ---------- Mounts ----------

    onMounted(async () => {
      if (token.value) {
        await loadHistory();
      }
    });

  
    watch(view, async (v) => {
      if (v !== "tutor") return;
      await nextTick();
      const el = document.getElementById("code-editor");
      if (!el) {
        console.warn("[tutor] textarea not found in DOM");
        return;
      }

      const isOrphan = codeMirror && (
        !codeMirror.getWrapperElement() ||
        !document.body.contains(codeMirror.getWrapperElement())
      );
      if (isOrphan) {
        console.log("[tutor] previous editor was orphaned, rebuilding");
        try { codeMirror.toTextArea(); } catch (e) { /* ignore */ }
        codeMirror = null;
      }
      if (codeMirror) return;  // already mounted on this textarea

      const initialValue = tutorCode.value || "";
      codeMirror = CodeMirror.fromTextArea(el, {
        mode: "python",
        theme: "neat",
        lineNumbers: true,
        indentUnit: 4,
        tabSize: 4,
        indentWithTabs: false,
      });
      if (initialValue) codeMirror.setValue(initialValue);
    
      codeMirror.on("change", () => {
        try { codeMirror.save(); } catch (e) { /* ignore */ }
      });
    }, { immediate: true });

    return {
      token, email, mode, password, busy, authError, submitAuth, logout,
      view, messages, chatInput, chatBusy, messagesBox, sendChat, clearChat, renderMarkdown,
      toggleFeedback, toggleRefs,
      tutorCode, tutorStdin, tutorBusy, execution, misconception, hint, hintLevel, hintLevelLabel, hintProvider,
      hintBusy, practice, practiceBusy,
      runCode, nextHint, requestPractice, resetTutor, loadPracticeIntoEditor,
      profile, loadProfile,
    };
  },
});

app.mount("#app");
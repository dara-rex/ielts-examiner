(() => {
  const SAMPLE_WRITING_ESSAY =
    "Nowadays many doctors, engineers and nurses are leaving developing countries to go abroad for better life. " +
    "This essay will discuss about the effects of this movement and how government can encourage talent to stay.\n\n" +
    "Firstly, when skilled workers leave, hospitals and companies suffer because there are not enough experienced staffs to do the work. " +
    "For example, many public hospitals face long queues because trained doctors have travelled out. " +
    "On the long run, the nation loses the substantial public investment it spent training graduates in university.\n\n" +
    "To solve this big problem, governments should modernise hospital infrastructure, provide reliable electricity, and offer competitive remuneration packages. " +
    "Furthermore, creating merit-based promotion systems and targeted research grants can convince young professionals that they can build global careers at home.\n\n" +
    "In conclusion, although diaspora remittances bring foreign exchange, skilled emigration weakens essential domestic services. " +
    "Only deliberate investment in better working conditions and transparent governance will retain national talent.";

  const SAMPLE_SPEAKING_TRANSCRIPT =
    "One practical skill I taught myself outside formal schooling is Python data analysis, which I picked up during the lockdown. " +
    "Um, I started by following structured online courses and recreating real dashboards using public Nigerian economic datasets. " +
    "Honestly, the toughest hurdle wasn't the syntax itself—it was debugging messy real-world spreadsheets while dealing with erratic power supply. " +
    "Over time, I built a small portfolio of forecasting scripts that landed me my first freelance analytics contract. " +
    "Looking back, learning to troubleshoot independently gave me far more confidence than any classroom exam ever did.";

  const state = {
    prompts: { writing_task2: [], speaking_part2: [] },
    writingPromptIdx: 0,
    speakingPromptIdx: 0,
    taskType: "task2",
    writingSecondsLeft: 40 * 60,
    writingTimerId: null,
    speakingTimerId: null,
    speakingSecondsLeft: 120,
    isRecording: false,
    recordedWavBlob: null,
    audioCtx: null,
    mediaStream: null,
    scriptNode: null,
    analyser: null,
    pcmChunks: [],
    sampleRate: 16000,
    waveAnimId: null,
    recognition: null,
    history: [],
  };

  const $ = (id) => document.getElementById(id);

  // Mode Tabs
  document.querySelectorAll(".mode-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const mode = tab.dataset.mode;
      document.querySelectorAll(".mode-tab").forEach((t) => {
        const active = t.dataset.mode === mode;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      $("panel-writing").classList.toggle("hidden", mode !== "writing");
      $("panel-speaking").classList.toggle("hidden", mode !== "speaking");
    });
  });

  // Load prompts from backend
  async function loadPrompts() {
    try {
      const res = await fetch("/v1/prompts");
      if (!res.ok) return;
      state.prompts = await res.json();
      if (state.prompts.writing_task2?.length) {
        $("writing-prompt-input").value = state.prompts.writing_task2[0].prompt;
      }
      if (state.prompts.speaking_part2?.length) {
        $("speaking-prompt-input").value = state.prompts.speaking_part2[0].prompt;
      }
    } catch (_) {
      // Fallback prompts remain editable
    }
  }

  // Writing Task Toggle & Timer
  function updateWritingCounters() {
    const text = $("writing-essay-input").value.trim();
    const words = text ? text.split(/\s+/).filter(Boolean).length : 0;
    const paras = text
      ? text.split(/\n\s*\n+/).filter((p) => p.trim().length > 0).length
      : 0;
    const target = state.taskType === "task1" ? 150 : 250;
    const wcEl = $("writing-word-count");
    wcEl.textContent = `${words} / ${target} words`;
    wcEl.classList.toggle("ok", words >= target);
    wcEl.classList.toggle("warn", words > 0 && words < target);
    $("writing-para-count").textContent = `${paras} ${paras === 1 ? "paragraph" : "paragraphs"}`;
  }

  function formatMMSS(sec) {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function resetWritingTimer() {
    if (state.writingTimerId) {
      clearInterval(state.writingTimerId);
      state.writingTimerId = null;
    }
    state.writingSecondsLeft = state.taskType === "task1" ? 20 * 60 : 40 * 60;
    $("writing-timer-display").textContent = formatMMSS(state.writingSecondsLeft);
    $("btn-writing-timer-toggle").textContent = "Start timer";
  }

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.taskType = btn.dataset.task;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      resetWritingTimer();
      updateWritingCounters();
    });
  });

  $("btn-writing-timer-toggle").addEventListener("click", () => {
    if (state.writingTimerId) {
      clearInterval(state.writingTimerId);
      state.writingTimerId = null;
      $("btn-writing-timer-toggle").textContent = "Resume";
    } else {
      $("btn-writing-timer-toggle").textContent = "Pause";
      state.writingTimerId = setInterval(() => {
        state.writingSecondsLeft -= 1;
        $("writing-timer-display").textContent = formatMMSS(state.writingSecondsLeft);
        if (state.writingSecondsLeft <= 0) {
          clearInterval(state.writingTimerId);
          state.writingTimerId = null;
          $("btn-writing-timer-toggle").textContent = "Time up";
        }
      }, 1000);
    }
  });

  $("btn-writing-timer-reset").addEventListener("click", resetWritingTimer);
  $("writing-essay-input").addEventListener("input", updateWritingCounters);

  $("btn-next-writing-prompt").addEventListener("click", () => {
    const list = state.prompts.writing_task2 || [];
    if (!list.length) return;
    state.writingPromptIdx = (state.writingPromptIdx + 1) % list.length;
    $("writing-prompt-input").value = list[state.writingPromptIdx].prompt;
  });

  $("btn-load-sample-essay").addEventListener("click", () => {
    $("writing-prompt-input").value =
      "An increasing number of skilled professionals are emigrating from developing countries to wealthier nations. " +
      "What are the effects of this trend on their home countries, and how can governments encourage talent to stay?";
    $("writing-essay-input").value = SAMPLE_WRITING_ESSAY;
    updateWritingCounters();
  });

  // Grade Writing
  $("btn-score-writing").addEventListener("click", async () => {
    const essay = $("writing-essay-input").value.trim();
    const prompt = $("writing-prompt-input").value.trim();
    const status = $("writing-status");

    if (essay.split(/\s+/).filter(Boolean).length < 20) {
      status.textContent = "Please write at least 20 words before grading.";
      status.classList.add("error");
      return;
    }

    status.classList.remove("error");
    status.textContent = "Evaluating essay against IELTS rubric...";
    $("btn-score-writing").disabled = true;

    try {
      const res = await fetch("/v1/writing/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, essay, task_type: state.taskType }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Scoring failed.");

      renderReport("writing", data);
      recordHistory("Writing", data.overall_band, prompt || essay.slice(0, 70));
      status.textContent = "Evaluation complete.";
    } catch (err) {
      status.textContent = err.message || "Unable to score essay right now.";
      status.classList.add("error");
    } finally {
      $("btn-score-writing").disabled = false;
    }
  });

  // Speaking Prompts & Sample
  $("btn-next-speaking-prompt").addEventListener("click", () => {
    const list = state.prompts.speaking_part2 || [];
    if (!list.length) return;
    state.speakingPromptIdx = (state.speakingPromptIdx + 1) % list.length;
    $("speaking-prompt-input").value = list[state.speakingPromptIdx].prompt;
  });

  $("btn-load-sample-speaking").addEventListener("click", () => {
    $("speaking-prompt-input").value =
      "Describe a practical skill you learned outside of school. You should say: what the skill is, how you learned it, why it was challenging, and explain how this skill has helped you.";
    $("speaking-transcript-input").value = SAMPLE_SPEAKING_TRANSCRIPT;
    state.recordedWavBlob = null;
    $("wav-filename").textContent = "Sample transcript loaded (or record WAV for live acoustic DSP)";
  });

  // 1-Minute Prep Timer
  $("btn-prep-timer").addEventListener("click", () => {
    if (state.speakingTimerId) clearInterval(state.speakingTimerId);
    state.speakingSecondsLeft = 60;
    $("speaking-phase-label").textContent = "Prep Time";
    $("speaking-timer-display").textContent = formatMMSS(state.speakingSecondsLeft);
    state.speakingTimerId = setInterval(() => {
      state.speakingSecondsLeft -= 1;
      $("speaking-timer-display").textContent = formatMMSS(state.speakingSecondsLeft);
      if (state.speakingSecondsLeft <= 0) {
        clearInterval(state.speakingTimerId);
        state.speakingTimerId = null;
        $("speaking-phase-label").textContent = "Speak Now";
      }
    }, 1000);
  });

  // PCM 16-bit WAV Encoder (ensures direct compatibility with /v1/speaking/score-wav)
  function encodeWav16Bit(chunks, sampleRate) {
    const totalLength = chunks.reduce((acc, c) => acc + c.length, 0);
    const buffer = new ArrayBuffer(44 + totalLength * 2);
    const view = new DataView(buffer);
    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i += 1) view.setUint8(offset + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + totalLength * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, totalLength * 2, true);

    let offset = 44;
    for (const chunk of chunks) {
      for (let i = 0; i < chunk.length; i += 1) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        offset += 2;
      }
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function drawIdleWaveform() {
    const canvas = $("audio-waveform");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#c4bdb0";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, canvas.height / 2);
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }

  function startWaveformDraw() {
    const canvas = $("audio-waveform");
    const ctx = canvas.getContext("2d");
    const data = new Uint8Array(state.analyser.fftSize);
    const render = () => {
      if (!state.isRecording) return;
      state.analyser.getByteTimeDomainData(data);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "#0d5c46";
      ctx.lineWidth = 2;
      ctx.beginPath();
      const slice = canvas.width / data.length;
      for (let i = 0; i < data.length; i += 1) {
        const v = data[i] / 128.0;
        const y = (v * canvas.height) / 2;
        if (i === 0) ctx.moveTo(0, y);
        else ctx.lineTo(i * slice, y);
      }
      ctx.stroke();
      state.waveAnimId = requestAnimationFrame(render);
    };
    render();
  }

  async function startRecording() {
    const status = $("speaking-status");
    status.classList.remove("error");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioCtx();
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 512;
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);

      state.pcmChunks = [];
      state.sampleRate = audioCtx.sampleRate;
      processor.onaudioprocess = (ev) => {
        if (!state.isRecording) return;
        const input = ev.inputBuffer.getChannelData(0);
        state.pcmChunks.push(new Float32Array(input));
      };

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(audioCtx.destination);

      state.mediaStream = stream;
      state.audioCtx = audioCtx;
      state.analyser = analyser;
      state.scriptNode = processor;
      state.isRecording = true;
      state.recordedWavBlob = null;

      $("btn-record-toggle").textContent = "Stop Recording";
      $("btn-record-toggle").classList.add("recording");
      $("speaking-phase-label").textContent = "Recording";

      if (state.speakingTimerId) clearInterval(state.speakingTimerId);
      state.speakingSecondsLeft = 120;
      $("speaking-timer-display").textContent = formatMMSS(state.speakingSecondsLeft);
      state.speakingTimerId = setInterval(() => {
        state.speakingSecondsLeft -= 1;
        $("speaking-timer-display").textContent = formatMMSS(state.speakingSecondsLeft);
        if (state.speakingSecondsLeft <= 0) stopRecording();
      }, 1000);

      startWaveformDraw();

      // Optional browser live speech recognition for instant transcript capture
      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRec) {
        const rec = new SpeechRec();
        rec.continuous = true;
        rec.interimResults = true;
        rec.lang = "en-NG";
        let finalText = "";
        rec.onresult = (event) => {
          let interim = "";
          for (let i = event.resultIndex; i < event.results.length; i += 1) {
            const seg = event.results[i][0].transcript;
            if (event.results[i].isFinal) finalText += `${seg} `;
            else interim += seg;
          }
          $("speaking-transcript-input").value = (finalText + interim).trim();
        };
        rec.onerror = () => {};
        rec.start();
        state.recognition = rec;
      }
    } catch (err) {
      status.textContent = "Microphone access denied or unavailable. You can still upload a .WAV file or paste a transcript.";
      status.classList.add("error");
    }
  }

  function stopRecording() {
    if (!state.isRecording) return;
    state.isRecording = false;
    if (state.speakingTimerId) {
      clearInterval(state.speakingTimerId);
      state.speakingTimerId = null;
    }
    if (state.waveAnimId) cancelAnimationFrame(state.waveAnimId);
    if (state.recognition) {
      try { state.recognition.stop(); } catch (_) {}
      state.recognition = null;
    }
    if (state.scriptNode) state.scriptNode.disconnect();
    if (state.mediaStream) state.mediaStream.getTracks().forEach((t) => t.stop());
    if (state.audioCtx) state.audioCtx.close();

    state.recordedWavBlob = encodeWav16Bit(state.pcmChunks, state.sampleRate);
    const durSec = Math.max(1, 120 - state.speakingSecondsLeft);
    $("btn-record-toggle").textContent = "Record Again";
    $("btn-record-toggle").classList.remove("recording");
    $("speaking-phase-label").textContent = "Recorded";
    $("wav-filename").textContent = `Captured WAV audio (~${durSec}s) ready for acoustic DSP`;
    drawIdleWaveform();
  }

  $("btn-record-toggle").addEventListener("click", () => {
    if (state.isRecording) stopRecording();
    else startRecording();
  });

  $("wav-file-input").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    state.recordedWavBlob = file;
    $("wav-filename").textContent = `Selected: ${file.name} (${Math.round(file.size / 1024)} KB)`;
  });

  // Grade Speaking
  $("btn-score-speaking").addEventListener("click", async () => {
    const transcript = $("speaking-transcript-input").value.trim();
    const prompt = $("speaking-prompt-input").value.trim();
    const status = $("speaking-status");

    if (!state.recordedWavBlob && transcript.split(/\s+/).filter(Boolean).length < 10) {
      status.textContent = "Record audio, upload a .WAV file, or enter at least 10 words of transcript.";
      status.classList.add("error");
      return;
    }

    status.classList.remove("error");
    status.textContent = "Analyzing acoustic fluency and IELTS Speaking criteria...";
    $("btn-score-speaking").disabled = true;

    try {
      let res;
      if (state.recordedWavBlob && transcript.length >= 10) {
        const fd = new FormData();
        fd.append("prompt", prompt);
        fd.append("transcript", transcript);
        fd.append("audio", state.recordedWavBlob, "recording.wav");
        res = await fetch("/v1/speaking/score-wav", { method: "POST", body: fd });
      } else if (state.recordedWavBlob) {
        const fd = new FormData();
        fd.append("prompt", prompt);
        fd.append("audio", state.recordedWavBlob, "recording.wav");
        res = await fetch("/v1/speaking/score-audio", { method: "POST", body: fd });
      } else {
        res = await fetch("/v1/speaking/score", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, transcript }),
        });
      }

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Speaking evaluation failed.");

      if (data.transcript && !$("speaking-transcript-input").value.trim()) {
        $("speaking-transcript-input").value = data.transcript;
      }
      renderReport("speaking", data);
      recordHistory("Speaking", data.overall_band, prompt || transcript.slice(0, 70));
      status.textContent = "Evaluation complete.";
    } catch (err) {
      status.textContent = err.message || "Unable to score speaking right now.";
      status.classList.add("error");
    } finally {
      $("btn-score-speaking").disabled = false;
    }
  });

  // Render Examiner Report
  const CRITERION_LABELS = {
    task_response: "Task Response / Achievement",
    coherence_cohesion: "Coherence & Cohesion",
    lexical_resource: "Lexical Resource",
    grammatical_range_accuracy: "Grammatical Range & Accuracy",
    fluency_coherence: "Fluency & Coherence",
    pronunciation: "Pronunciation & Intelligibility",
  };

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function barClass(score) {
    if (score >= 7.0) return "";
    if (score >= 5.5) return "mid";
    return "low";
  }

  function renderReport(module, data) {
    const emptyEl = $(`${module}-empty-state`);
    const container = $(`${module}-report`);
    emptyEl.classList.add("hidden");
    container.classList.remove("hidden");

    const criteriaHtml = Object.entries(data.criteria || {})
      .map(([k, val]) => {
        const pct = Math.round((Number(val) / 9) * 100);
        return `
          <div class="criterion-row">
            <div class="criterion-head">
              <span>${esc(CRITERION_LABELS[k] || k)}</span>
              <span class="criterion-score">Band ${Number(val).toFixed(1)}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${barClass(val)}" style="width: ${pct}%"></div>
            </div>
          </div>`;
      })
      .join("");

    const metricsHtml =
      module === "writing"
        ? `
          <div class="metric-grid">
            <div class="metric-box"><span class="metric-box-label">Word Count</span><span class="metric-box-val">${Math.round(data.features.word_count)}</span></div>
            <div class="metric-box"><span class="metric-box-label">Academic Vocab (AWL)</span><span class="metric-box-val">${(data.features.awl_ratio * 100).toFixed(1)}%</span></div>
            <div class="metric-box"><span class="metric-box-label">Lexical Diversity (R)</span><span class="metric-box-val">${Number(data.features.guiraud_r).toFixed(2)}</span></div>
            <div class="metric-box"><span class="metric-box-label">Prompt Relevance</span><span class="metric-box-val">${Math.round(data.features.prompt_relevance * 100)}%</span></div>
          </div>`
        : `
          <div class="metric-grid">
            <div class="metric-box"><span class="metric-box-label">Speech Pace</span><span class="metric-box-val">${Math.round(data.features.speech_rate_wpm)} WPM</span></div>
            <div class="metric-box"><span class="metric-box-label">Pause Ratio</span><span class="metric-box-val">${Math.round(data.features.pause_ratio * 100)}%</span></div>
            <div class="metric-box"><span class="metric-box-label">Long Pauses / min</span><span class="metric-box-val">${Number(data.features.long_hesitation_per_min).toFixed(1)}</span></div>
            <div class="metric-box"><span class="metric-box-label">Fillers / 100w</span><span class="metric-box-val">${Number(data.features.filler_per_100w).toFixed(1)}</span></div>
          </div>`;

    const planHtml = (data.next_band_plan || [])
      .map((item) => `<li>${esc(item)}</li>`)
      .join("");

    const strengthsHtml = (data.strengths || [])
      .map((item) => `<li>${esc(item)}</li>`)
      .join("");

    const issuesHtml = (data.issues || []).length
      ? `<div class="surface">
           <h4 class="report-section-title">Diagnostics &amp; Register Checks</h4>
           ${data.issues
             .map(
               (iss) => `
               <div class="issue-item">
                 <span class="issue-tag">${esc(iss.category)}</span>
                 <p class="issue-excerpt">“${esc(iss.excerpt)}” → ${esc(iss.suggestion)}</p>
                 <p class="issue-note">${esc(iss.explanation)}</p>
               </div>`
             )
             .join("")}
         </div>`
      : "";

    const upgradesHtml = (data.upgrades || []).length
      ? `<div class="surface">
           <h4 class="report-section-title">Band 8+ Sentence Upgrades</h4>
           ${data.upgrades
             .map(
               (up) => `
               <div class="upgrade-item">
                 <p class="upgrade-orig">${esc(up.original)}</p>
                 <p class="upgrade-new">${esc(up.upgraded)}</p>
                 <p class="upgrade-reason">${esc(up.reason)}</p>
               </div>`
             )
             .join("")}
         </div>`
      : "";

    container.innerHTML = `
      <div class="surface">
        <div class="band-hero">
          <div class="band-meta">
            <p class="empty-kicker">Estimated Overall Band</p>
            <h3>${esc(data.descriptor)}</h3>
            <p>Official IELTS half-band rounding across 4 criteria</p>
          </div>
          <div class="band-number">${Number(data.overall_band).toFixed(1)}</div>
        </div>
        <div class="criteria-list">${criteriaHtml}</div>
      </div>

      <div class="surface">
        <h4 class="report-section-title">${module === "writing" ? "Linguistic Signals" : "Acoustic & Fluency Signals"}</h4>
        ${metricsHtml}
      </div>

      <div class="surface">
        <h4 class="report-section-title">How to Jump +0.5 Band</h4>
        <ul class="bullet-list">${planHtml}</ul>
        ${strengthsHtml ? `<h4 class="report-section-title" style="margin-top:16px;">What Worked Well</h4><ul class="bullet-list">${strengthsHtml}</ul>` : ""}
      </div>

      ${issuesHtml}
      ${upgradesHtml}
    `;
  }

  // Session History
  function recordHistory(moduleLabel, band, snippet) {
    state.history.unshift({
      moduleLabel,
      band,
      snippet: snippet.length > 88 ? `${snippet.slice(0, 88)}...` : snippet,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    });
    state.history = state.history.slice(0, 6);
    renderHistory();
  }

  function renderHistory() {
    const sec = $("history-section");
    const list = $("history-list");
    if (!state.history.length) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");
    list.innerHTML = state.history
      .map(
        (h) => `
        <div class="history-card">
          <div class="history-card-top">
            <span class="kicker-label">${esc(h.moduleLabel)} · ${esc(h.time)}</span>
            <span class="history-band">${Number(h.band).toFixed(1)}</span>
          </div>
          <p class="history-snippet">${esc(h.snippet)}</p>
        </div>`
      )
      .join("");
  }

  $("btn-clear-history").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  // Init
  loadPrompts();
  updateWritingCounters();
  drawIdleWaveform();
})();

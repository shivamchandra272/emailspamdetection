(function () {
  const { classifyEmail, highlightEmailText } = window.SpamClassifier;

  // Sample presets
  const PRESETS = {
    prize: {
      title: 'Urgent Prize Notification',
      sender: 'rewards@claim-now-bonus.xyz',
      body:
        'URGENT: Congratulations! You have been selected to win a prize worth $5,000 cash bonus! ' +
        'This is a limited time offer. Click here to verify your account and claim now before your reward expires!'
    },
    phishing: {
      title: 'Action Required: Account Suspended',
      sender: 'security-alert@bank-verify-portal.ru',
      body:
        'URGENT NOTICE: Your online banking password expired and your account suspended due to unusual activity. ' +
        'Click here immediately to confirm your bank details and avoid permanent lock.'
    },
    meeting: {
      title: 'Q4 Product Sprint & Standup Notes',
      sender: 'alex.morgan@company.io',
      body:
        'Hi team, attached please find the meeting agenda for tomorrow morning team standup. ' +
        'We will cover the pull request review schedule and upcoming deployment milestones. Best regards, Alex.'
    },
    receipt: {
      title: 'Your Order Receipt #48291',
      sender: 'orders@cloudstore.com',
      body:
        'Thanks for your purchase! Your order confirmed and shipped via standard delivery. ' +
        'Your invoice and tracking details are attached for your records.'
    }
  };

  // Simulated stream pool
  const STREAM_POOL = [
    {
      title: 'Win a brand new iPhone 17 today!',
      sender: 'promo@lucky-draw-win.net',
      body: 'Congratulations! You are our lucky winner! Click here to claim now your 100% free prize!'
    },
    {
      title: 'Weekly Engineering Sync',
      sender: 'sarah@acme.dev',
      body: 'Hey team, quick reminder about our sprint review meeting tomorrow. Agenda is attached.'
    },
    {
      title: 'URGENT: Crypto Giveaway 2x BTC',
      sender: 'elon-bonus@crypto-airdrop.biz',
      body: 'Limited time crypto giveaway! Send wire transfer or click here to win a prize immediately!'
    },
    {
      title: 'Pull Request #312 Merged',
      sender: 'notifications@github.com',
      body: 'Your pull request for documentation updates has been merged into main. Thanks for the review!'
    },
    {
      title: 'Verify Your Account Immediately',
      sender: 'support@pay-security-check.com',
      body: 'Urgent: Your account will be suspended unless you click here to verify your account and bank details.'
    },
    {
      title: 'Quarterly Budget Spreadsheet',
      sender: 'finance@acme.dev',
      body: 'Hi all, please find the quarterly invoice and project budget notes attached. Best regards.'
    }
  ];

  // App State
  const state = {
    feed: [],
    filter: 'all',
    streamActive: true,
    spamCount: 0,
    hamCount: 0,
    signalCounts: {
      'Win a prize': 12,
      'Click here': 19,
      'Urgent': 15,
      'Verify your account': 8,
      'Limited time': 9
    },
    volumeSeries: [
      { spam: 3, ham: 6 },
      { spam: 5, ham: 7 },
      { spam: 4, ham: 9 },
      { spam: 8, ham: 5 },
      { spam: 6, ham: 8 },
      { spam: 9, ham: 6 },
      { spam: 5, ham: 10 },
      { spam: 7, ham: 7 }
    ]
  };

  // DOM Elements
  const feedEl = document.getElementById('classificationFeed');
  const signalsEl = document.getElementById('signalsList');
  const gaugeArcEl = document.getElementById('gaugeArc');
  const gaugeValueEl = document.getElementById('gaugeValue');
  const gaugeSublabelEl = document.getElementById('gaugeSublabel');
  const sessionTotalsEl = document.getElementById('sessionTotals');
  const throughputEl = document.getElementById('throughputLabel');
  const modelSubtitleEl = document.getElementById('modelSubtitle');
  const metricAccuracyEl = document.getElementById('metricAccuracy');
  const metricPrecisionEl = document.getElementById('metricPrecision');
  const metricRecallEl = document.getElementById('metricRecall');
  const overallStatusTextEl = document.getElementById('overallStatusText');

  const previewTitleEl = document.getElementById('previewTitle');
  const previewSenderEl = document.getElementById('previewSender');
  const highlightedBodyEl = document.getElementById('highlightedBody');
  const verdictBadgeEl = document.getElementById('verdictBadge');
  const confidenceTextEl = document.getElementById('confidenceText');
  const confidenceVerdictEl = document.getElementById('confidenceVerdict');
  const confidenceBarEl = document.getElementById('confidenceBar');

  const emailInputEl = document.getElementById('emailInput');
  const customFormEl = document.getElementById('customEmailForm');
  const clearBtnEl = document.getElementById('clearInputBtn');
  const streamToggleBtn = document.getElementById('streamToggleBtn');
  const streamToggleLabel = document.getElementById('streamToggleLabel');
  const resetStatsBtn = document.getElementById('resetStatsBtn');

  let backendAvailable = window.location.protocol.startsWith('http');

  async function classifySmart(emailObj) {
    const fullText = `${emailObj.title || ''} ${emailObj.body || ''}`;
    if (backendAvailable) {
      try {
        const res = await fetch('/api/classify', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            subject: emailObj.title || '',
            sender: emailObj.sender || '',
            body: emailObj.body || ''
          })
        });
        if (res.ok) {
          const data = await res.json();
          return {
            label: data.label,
            probability: data.probability,
            matchedSpamPhrases: data.matched_spam_phrases || [],
            matchedHamPhrases: data.matched_ham_phrases || []
          };
        }
      } catch (err) {
        backendAvailable = false;
      }
    }
    return classifyEmail(fullText);
  }

  async function loadBackendMetrics() {
    if (!backendAvailable) return;
    try {
      const res = await fetch('/api/metrics');
      if (!res.ok) return;
      const m = await res.json();
      if (metricAccuracyEl && m.accuracy !== undefined) metricAccuracyEl.textContent = `${m.accuracy}%`;
      if (metricPrecisionEl && m.precision !== undefined) metricPrecisionEl.textContent = `${m.precision}%`;
      if (metricRecallEl && m.recall !== undefined) metricRecallEl.textContent = `${m.recall}%`;
      if (overallStatusTextEl) overallStatusTextEl.textContent = 'ML Ensemble';
      if (modelSubtitleEl && m.model_name) {
        modelSubtitleEl.textContent = `${m.model_name} · ${m.dataset_size} training emails (${m.cv_folds}-fold CV)`;
      }
    } catch (err) {
      backendAvailable = false;
    }
  }

  // --- 1. Analysis & UI Updating ---
  async function analyzeAndDisplay(emailObj, addToFeed = true) {
    const result = await classifySmart(emailObj);

    // Update Sample Analysis panel
    previewTitleEl.textContent = emailObj.title || 'Custom Email Analysis';
    previewSenderEl.textContent = emailObj.sender ? `from: ${emailObj.sender}` : 'from: custom-input@local';
    highlightedBodyEl.innerHTML = highlightEmailText(
      emailObj.body,
      result.matchedSpamPhrases,
      result.matchedHamPhrases
    );

    const isSpam = result.label === 'Spam';
    verdictBadgeEl.textContent = isSpam ? 'SPAM' : 'HAM';
    verdictBadgeEl.className = `verdict-badge ${isSpam ? 'spam' : 'ham'}`;

    confidenceTextEl.textContent = `${result.probability}%`;
    confidenceBarEl.style.width = `${result.probability}%`;

    if (result.probability >= 75) {
      confidenceVerdictEl.textContent = 'High Risk — Blocked';
      confidenceVerdictEl.className = 'confidence-verdict';
    } else if (result.probability >= 50) {
      confidenceVerdictEl.textContent = 'Suspicious — Flagged';
      confidenceVerdictEl.className = 'confidence-verdict';
    } else {
      confidenceVerdictEl.textContent = 'Safe — Delivered';
      confidenceVerdictEl.className = 'confidence-verdict safe';
    }

    // Update Gauge
    updateGauge(result.probability, isSpam);

    if (addToFeed) {
      recordClassification(emailObj, result);
    }
  }

  function recordClassification(emailObj, result) {
    const isSpam = result.label === 'Spam';
    if (isSpam) state.spamCount += 1;
    else state.hamCount += 1;

    // Update signal counts
    for (const key of Object.keys(state.signalCounts)) {
      if (result.matchedSpamPhrases.some((p) => p.toLowerCase() === key.toLowerCase())) {
        state.signalCounts[key] += 1;
      }
    }

    state.feed.unshift({
      id: Date.now() + Math.random(),
      title: emailObj.title,
      sender: emailObj.sender,
      body: emailObj.body,
      label: result.label,
      probability: result.probability
    });
    if (state.feed.length > 18) state.feed.pop();

    // Shift volume series
    const last = state.volumeSeries[state.volumeSeries.length - 1];
    if (Math.random() > 0.55) {
      state.volumeSeries.push({
        spam: isSpam ? 1 : 0,
        ham: isSpam ? 0 : 1
      });
      if (state.volumeSeries.length > 10) state.volumeSeries.shift();
    } else {
      if (isSpam) last.spam += 1;
      else last.ham += 1;
    }

    renderFeed();
    renderSignals();
    drawVolumeChart();
    sessionTotalsEl.textContent = `${state.spamCount} Spam · ${state.hamCount} Ham`;
  }

  function updateGauge(percent, isSpam) {
    // 260 is the max arc length in our SVG circle
    const arcLen = Math.round((percent / 100) * 260);
    gaugeArcEl.style.strokeDasharray = `${arcLen} 360`;
    gaugeValueEl.textContent = `${percent}%`;
    gaugeSublabelEl.textContent = isSpam ? 'Spam Risk' : 'Safe Score';
  }

  function renderFeed() {
    const filtered = state.feed.filter((item) => {
      if (state.filter === 'all') return true;
      return item.label.toLowerCase() === state.filter;
    });

    feedEl.innerHTML = '';
    filtered.slice(0, 6).forEach((item) => {
      const li = document.createElement('li');
      li.className = 'feed-item';
      const cls = item.label.toLowerCase();
      li.innerHTML = `
        <div class="feed-item-left">
          <div class="mail-icon ${cls}">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="2" y="4" width="20" height="16" rx="2"></rect>
              <path d="m22 7-10 6L2 7"></path>
            </svg>
          </div>
          <div class="feed-meta">
            <span class="feed-label">${item.label}</span>
            <span class="feed-subject">${item.title}</span>
          </div>
        </div>
        <span class="feed-score ${cls}">${item.probability}%</span>
      `;
      li.addEventListener('click', () => {
        analyzeAndDisplay(item, false);
      });
      feedEl.appendChild(li);
    });
  }

  function renderSignals() {
    signalsEl.innerHTML = '';
    const entries = Object.entries(state.signalCounts).sort((a, b) => b[1] - a[1]);
    entries.forEach(([phrase, count], idx) => {
      const li = document.createElement('li');
      li.className = 'signal-row';
      li.innerHTML = `
        <span class="signal-left">
          <span class="signal-dot ${idx < 2 ? 'hot' : ''}"></span>
          <span>${phrase}</span>
        </span>
        <span class="signal-count">${count} hits</span>
      `;
      signalsEl.appendChild(li);
    });
  }

  // --- 2. Volume Area + Bar Chart ---
  const volumeCanvas = document.getElementById('volumeChart');
  const vCtx = volumeCanvas.getContext('2d');

  function drawVolumeChart() {
    const dpr = window.devicePixelRatio || 1;
    const rect = volumeCanvas.getBoundingClientRect();
    const w = Math.max(240, rect.width);
    const h = 112;
    volumeCanvas.width = w * dpr;
    volumeCanvas.height = h * dpr;
    vCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    vCtx.clearRect(0, 0, w, h);

    const padX = 14;
    const padY = 12;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const data = state.volumeSeries;
    const maxVal = Math.max(10, ...data.map((d) => d.spam + d.ham));

    // Subtle horizontal grid lines
    vCtx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    vCtx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const y = padY + (plotH / 3) * i;
      vCtx.beginPath();
      vCtx.moveTo(padX, y);
      vCtx.lineTo(w - padX, y);
      vCtx.stroke();
    }

    const stepX = plotW / Math.max(1, data.length - 1);

    // Draw Ham smooth area curve
    const grad = vCtx.createLinearGradient(0, padY, 0, h - padY);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.48)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');

    vCtx.beginPath();
    data.forEach((d, i) => {
      const x = padX + i * stepX;
      const y = padY + plotH - (d.ham / maxVal) * plotH;
      if (i === 0) vCtx.moveTo(x, y);
      else {
        const prevX = padX + (i - 1) * stepX;
        const prevY = padY + plotH - (data[i - 1].ham / maxVal) * plotH;
        const cx = (prevX + x) / 2;
        vCtx.bezierCurveTo(cx, prevY, cx, y, x, y);
      }
    });
    vCtx.lineTo(padX + (data.length - 1) * stepX, h - padY);
    vCtx.lineTo(padX, h - padY);
    vCtx.closePath();
    vCtx.fillStyle = grad;
    vCtx.fill();

    // Draw Spam bars on right/overlay
    const barW = Math.max(6, stepX * 0.34);
    data.forEach((d, i) => {
      const x = padX + i * stepX - barW / 2;
      const barH = (d.spam / maxVal) * plotH;
      const y = h - padY - barH;
      vCtx.fillStyle = i >= data.length - 2 ? 'rgba(239, 68, 68, 0.78)' : 'rgba(96, 165, 250, 0.55)';
      vCtx.beginPath();
      vCtx.roundRect(x, y, barW, barH, [3, 3, 0, 0]);
      vCtx.fill();
    });
  }

  // --- 3. Left Panel Neural Envelope Stream Animation ---
  const streamCanvas = document.getElementById('streamCanvas');
  const sCtx = streamCanvas.getContext('2d');
  const envelopes = [];
  const neuralNodes = [];

  function initStreamScene() {
    const rect = streamCanvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, rect.width);
    const h = Math.max(240, rect.height);
    streamCanvas.width = w * dpr;
    streamCanvas.height = h * dpr;
    sCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    neuralNodes.length = 0;
    for (let i = 0; i < 34; i++) {
      const angle = Math.random() * Math.PI * 2;
      const radius = 16 + Math.random() * 68;
      neuralNodes.push({
        baseX: w / 2 + Math.cos(angle) * radius * 0.85,
        baseY: h / 2 + Math.sin(angle) * radius * 0.75,
        phase: Math.random() * Math.PI * 2,
        speed: 0.015 + Math.random() * 0.02
      });
    }

    if (envelopes.length === 0) {
      for (let i = 0; i < 16; i++) {
        envelopes.push(createEnvelope(w, h, Math.random() * h));
      }
    }
  }

  function createEnvelope(w, h, startY = -30) {
    const isSpam = Math.random() < 0.36;
    return {
      x: 24 + Math.random() * (w - 48),
      y: startY,
      vy: 0.7 + Math.random() * 1.1,
      vx: (Math.random() - 0.5) * 0.35,
      rot: (Math.random() - 0.5) * 0.5,
      vRot: (Math.random() - 0.5) * 0.012,
      size: 16 + Math.random() * 8,
      isSpam
    };
  }

  function drawEnvelope(ctx, env, h) {
    ctx.save();
    ctx.translate(env.x, env.y);
    ctx.rotate(env.rot);

    const w = env.size * 1.35;
    const eh = env.size;
    const inScanner = Math.abs(env.y - h / 2) < 42;

    let fill = '#38bdf8';
    let stroke = '#bae6fd';
    if (inScanner) {
      fill = '#f8fafc';
      stroke = '#ffffff';
    } else if (env.y > h / 2) {
      fill = env.isSpam ? '#ef4444' : '#2563eb';
      stroke = env.isSpam ? '#fecaca' : '#93c5fd';
    }

    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.2;
    ctx.shadowColor = fill;
    ctx.shadowBlur = inScanner ? 14 : 6;

    ctx.beginPath();
    ctx.roundRect(-w / 2, -eh / 2, w, eh, 3);
    ctx.fill();
    ctx.stroke();

    // Envelope flap
    ctx.beginPath();
    ctx.moveTo(-w / 2, -eh / 2);
    ctx.lineTo(0, 2);
    ctx.lineTo(w / 2, -eh / 2);
    ctx.stroke();

    ctx.restore();
  }

  function animateStream() {
    const rect = streamCanvas.parentElement.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height;

    sCtx.clearRect(0, 0, w, h);

    // Central horizontal scanner beam
    const beamGrad = sCtx.createLinearGradient(0, h / 2, w, h / 2);
    beamGrad.addColorStop(0, 'rgba(56, 189, 248, 0.05)');
    beamGrad.addColorStop(0.5, 'rgba(56, 189, 248, 0.45)');
    beamGrad.addColorStop(1, 'rgba(56, 189, 248, 0.05)');
    sCtx.fillStyle = beamGrad;
    sCtx.fillRect(0, h / 2 - 2, w, 4);

    // Draw neural mesh connections
    for (let i = 0; i < neuralNodes.length; i++) {
      const n1 = neuralNodes[i];
      n1.phase += n1.speed;
      const x1 = n1.baseX + Math.sin(n1.phase) * 6;
      const y1 = n1.baseY + Math.cos(n1.phase) * 6;

      for (let j = i + 1; j < neuralNodes.length; j++) {
        const n2 = neuralNodes[j];
        const x2 = n2.baseX + Math.sin(n2.phase) * 6;
        const y2 = n2.baseY + Math.cos(n2.phase) * 6;
        const dist = Math.hypot(x1 - x2, y1 - y2);
        if (dist < 52) {
          sCtx.strokeStyle = `rgba(56, 189, 248, ${(1 - dist / 52) * 0.35})`;
          sCtx.lineWidth = 1;
          sCtx.beginPath();
          sCtx.moveTo(x1, y1);
          sCtx.lineTo(x2, y2);
          sCtx.stroke();
        }
      }

      sCtx.fillStyle = '#7dd3fc';
      sCtx.beginPath();
      sCtx.arc(x1, y1, 2, 0, Math.PI * 2);
      sCtx.fill();
    }

    // Update & draw envelopes
    for (let i = 0; i < envelopes.length; i++) {
      const env = envelopes[i];
      if (state.streamActive) {
        env.y += env.vy;
        env.x += env.vx;
        env.rot += env.vRot;
      }
      if (env.y > h + 30) {
        envelopes[i] = createEnvelope(w, h, -25);
      }
      drawEnvelope(sCtx, env, h);
    }

    requestAnimationFrame(animateStream);
  }

  // --- 4. Event Listeners ---
  document.querySelectorAll('.preset-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.preset-chip').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const preset = PRESETS[btn.dataset.preset];
      if (preset) {
        emailInputEl.value = `${preset.title}\n${preset.body}`;
        analyzeAndDisplay(preset, false);
      }
    });
  });

  document.querySelectorAll('.filter-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.filter-tab').forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      state.filter = tab.dataset.filter;
      renderFeed();
    });
  });

  customFormEl.addEventListener('submit', (e) => {
    e.preventDefault();
    const raw = emailInputEl.value.trim();
    if (!raw) return;

    const lines = raw.split('\n');
    const title = lines[0].slice(0, 60);
    const body = lines.length > 1 ? lines.slice(1).join('\n') : raw;

    document.querySelectorAll('.preset-chip').forEach((b) => b.classList.remove('active'));
    analyzeAndDisplay({ title, sender: 'user-test@local', body }, true);
  });

  clearBtnEl.addEventListener('click', () => {
    emailInputEl.value = '';
    emailInputEl.focus();
  });

  streamToggleBtn.addEventListener('click', () => {
    state.streamActive = !state.streamActive;
    streamToggleBtn.classList.toggle('active', state.streamActive);
    streamToggleLabel.textContent = state.streamActive ? 'Live Stream: ON' : 'Live Stream: PAUSED';
    throughputEl.textContent = state.streamActive ? '14.2 msg/s' : '0.0 msg/s';
  });

  resetStatsBtn.addEventListener('click', () => {
    state.feed = [];
    state.spamCount = 0;
    state.hamCount = 0;
    seedInitialFeed();
  });

  async function seedInitialFeed() {
    const initial = [PRESETS.meeting, PRESETS.phishing, PRESETS.prize];
    for (const item of initial) {
      const res = await classifySmart(item);
      recordClassification(item, res);
    }
    await analyzeAndDisplay(PRESETS.prize, false);
  }

  // Periodic simulated incoming email
  setInterval(async () => {
    if (!state.streamActive) return;
    const pick = STREAM_POOL[Math.floor(Math.random() * STREAM_POOL.length)];
    const res = await classifySmart(pick);
    recordClassification(pick, res);
  }, 3600);

  window.addEventListener('resize', () => {
    initStreamScene();
    drawVolumeChart();
  });

  // Boot
  initStreamScene();
  loadBackendMetrics();
  seedInitialFeed();
  drawVolumeChart();
  animateStream();
})();

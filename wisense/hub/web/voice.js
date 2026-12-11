// Spoken coach instructions + beeps, used by the dashboard and the camera page.
// - The choice is remembered. Browsers only allow sound after a tap, so a remembered "on" starts at the first tap or
//   key press anywhere on the page (pressing Start recording counts).
// - Only ONE open page speaks: the last one where voice was switched on (no double voices from two tabs).
// - While a step runs it keeps talking: time left every 10 s, the instruction again every 20 s, a heads-up about the
//   next step near the end, and a spoken 3-2-1.
const Voice = {
  on: false, want: false, key: null, ctx: null, said: null, lastTalk: 0, chan: null, tabId: Math.random().toString(36).slice(2),
  init(box) {
    this.box = box;
    // A visible status line + "Test voice" button next to the checkbox, so problems are seen on screen.
    try {
      const lab = box?.closest('label') || box;
      const t = document.createElement('button'); t.type = 'button'; t.textContent = 'Test voice'; t.style.marginLeft = '8px';
      t.onclick = () => { if (!this.on) this.enable(true); this.speak('This is the WiSense voice. If you hear me, the voice works.'); };
      this.st = document.createElement('span'); this.st.className = 'hint'; this.st.style.marginLeft = '8px';
      lab.after(t, this.st);
    } catch (e) {}
    try { this.want = localStorage.getItem('wisense-voice') === '1'; } catch (e) {}
    if (box) box.checked = this.want;
    try {
      this.chan = new BroadcastChannel('wisense-voice');
      this.chan.onmessage = e => { if (e.data?.owner && e.data.owner !== this.tabId && this.on) this.enable(false, true); };
    } catch (e) {}
    const unlock = () => { if (this.want && !this.on) this.enable(true); };
    // after the page's own click handlers (bubble phase), so e.g. the camera's folder dialog opens first
    addEventListener('click', () => setTimeout(unlock, 0));
    addEventListener('keydown', () => setTimeout(unlock, 0));
  },
  enable(v, quiet) {
    this.on = v;
    if (!quiet) { this.want = v; try { localStorage.setItem('wisense-voice', v ? '1' : '0'); } catch (e) {} }
    if (this.box) this.box.checked = v || (quiet ? false : this.want);
    if (v) {
      try { this.ctx = this.ctx || new (window.AudioContext || window.webkitAudioContext)(); this.ctx.resume(); } catch (e) {}
      try { this.chan?.postMessage({owner: this.tabId}); } catch (e) {}
      try { fetch('/api/tts/warm', {method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify({protocol: this.last?.protocol || 'classroom'})}); } catch (e) {}
      if (this.last) { this.key = null; this.said = null; this.handle(this.last); }   // say the current instruction now
      else this.speak('Voice is on.');
    } else { try { this.audio?.pause(); } catch (e) {} if ('speechSynthesis' in window) speechSynthesis.cancel(); }
  },
  // urgent = cut off whatever is being said (a new instruction); otherwise skip if still talking.
  // Plays real MP3 audio made by the hub (/api/tts), because speechSynthesis is silent in some browsers (Opera).
  speak(text, urgent = true) {
    if (!this.on || !text) return;
    const a = this.audio || (this.audio = new Audio());
    if (!urgent && !a.paused && !a.ended) return;
    this.lastTalk = Date.now();
    const url = '/api/tts?t=' + encodeURIComponent(text);
    a.onerror = async () => {
      let why = 'audio error';
      try { const r = await fetch(url); why = r.status === 401 ? 'not logged in: reload the page and log in' : 'server answered ' + r.status; } catch (e) { why = 'no connection'; }
      this.status('Voice error: ' + why, true); this.fallback(text);
    };
    a.onplaying = () => this.status('🔊 ' + text);
    a.onended = () => this.status('Voice on');
    a.src = url;
    a.play().catch(err => {
      if (err?.name === 'AbortError') return;
      this.status(err?.name === 'NotAllowedError' ? 'Voice blocked by the browser: click anywhere on this page once' : 'Voice error: ' + (err?.name || err), true);
      this.fallback(text);
    });
  },
  status(msg, bad) { if (this.st) { this.st.textContent = msg.length > 90 ? msg.slice(0, 88) + '…' : msg; this.st.style.color = bad ? '#e5484d' : ''; } },
  fallback(text) {
    if (!this.on || !('speechSynthesis' in window)) return;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'en-US'; u.rate = 0.95;
    speechSynthesis.cancel(); speechSynthesis.speak(u);
  },
  beep(freq = 880, ms = 140) {
    if (!this.on || !this.ctx) return;
    try {
      const o = this.ctx.createOscillator(), g = this.ctx.createGain();
      o.frequency.value = freq; g.gain.value = 0.15;
      o.connect(g); g.connect(this.ctx.destination);
      o.start(); o.stop(this.ctx.currentTime + ms / 1000);
    } catch (e) {}
  },
  secs(n) { return n >= 60 && n % 60 === 0 ? (n / 60) + (n === 60 ? ' minute' : ' minutes') : n + ' seconds'; },
  // Call with the "session" part of every state message.
  handle(s) {
    this.last = s;
    if (!s) { this.key = null; return; }
    if (!this.on) return;
    const key = s.id + ':' + s.say_id;
    if (key !== this.key) {
      this.key = key; this.said = null;
      if (s.say === 'Start.') { this.beep(1040, 300); this.speak('Start. ' + (s.step?.say || '')); }
      else this.speak(s.say);
      return;
    }
    if (s.phase === 'done') return;
    const sec = Math.ceil(s.remaining);
    const mark = m => { const k = key + ':' + m; if (this.said === k) return false; this.said = k; return true; };
    if (s.paused) {
      if (Date.now() - this.lastTalk > 15000) this.speak('Paused. Press resume when you are ready.', false);
      return;
    }
    if (sec >= 1 && sec <= 3) {                                        // 3, 2, 1
      if (mark(sec)) { this.beep(s.phase === 'run' ? 660 : 880, 110); this.speak(String(sec)); }
      return;
    }
    const total = s.phase === 'run' ? (s.step?.secs || 0) : 0;
    const gone = total ? total - sec : 999;
    if (s.phase === 'run' && sec === 8 && s.next && mark('next')) {   // heads-up before the step changes
      this.speak('8 seconds left. Next: ' + s.next.replace(/^Next\.\s*/, ''), false);
    } else if (sec % 10 === 0 && sec >= 10 && gone >= 5 && mark(sec)) {
      const again = s.phase === 'run' && sec % 20 === 0 && s.step?.say ? ' ' + s.step.say : '';
      this.speak(s.phase === 'run' ? this.secs(sec) + ' left.' + again : 'Get ready. Starting in ' + this.secs(sec) + '.', false);
    } else if (sec > 3 && Date.now() - this.lastTalk > 12000 && mark('k' + Math.floor(sec / 5))) {
      this.speak(s.phase === 'run' ? sec + ' seconds left.' : 'Starting in ' + sec + ' seconds.', false);                       // never silent for more than ~12 s
    }
  },
};

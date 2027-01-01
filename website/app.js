/* ==========================================================================
   OcuCycle — Unified Multi-Page Interactive Script
   Shared Theme · Blended Cycle Diagram · Real Model Lab · Starlight Docs
   ========================================================================== */

(function () {
  'use strict';

  const reducedMotion =
    window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ------------------------------------------------------------------------
     0. Toast Utility
     ------------------------------------------------------------------------ */
  const toastEl = document.getElementById('toast');
  let toastTimer = null;
  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2200);
  }

  async function copyText(text, successMsg = 'Copied to clipboard') {
    try {
      await navigator.clipboard.writeText(text);
      showToast(successMsg);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      showToast(successMsg);
    }
  }

  /* ------------------------------------------------------------------------
     1. Light / Dark Theme Switcher (Persisted across all 4 pages)
     ------------------------------------------------------------------------ */
  const htmlEl = document.documentElement;
  const metaTheme = document.getElementById('meta-theme-color');
  const themeBtnDesktop = document.getElementById('theme-toggle');
  const themeBtnMobile = document.getElementById('theme-toggle-mobile');

  function getTheme() {
    return htmlEl.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  }

  function applyTheme(theme, persist = false) {
    htmlEl.setAttribute('data-theme', theme);
    if (metaTheme) metaTheme.setAttribute('content', theme === 'dark' ? '#07080c' : '#f8f9fb');
    if (persist) {
      try {
        localStorage.setItem('ocucycle-theme', theme);
      } catch {}
    }
    if (typeof window.__redrawBg3D === 'function') {
      window.__redrawBg3D();
    }
  }

  applyTheme(getTheme(), false);

  function toggleTheme() {
    const next = getTheme() === 'light' ? 'dark' : 'light';
    applyTheme(next, true);
    showToast(next === 'dark' ? 'Switched to Dark Mode' : 'Switched to Light Mode');
  }

  if (themeBtnDesktop) themeBtnDesktop.addEventListener('click', toggleTheme);
  if (themeBtnMobile) themeBtnMobile.addEventListener('click', toggleTheme);

  /* ------------------------------------------------------------------------
     2. Mobile Navigation Drawer & Gentle Scroll Reveals
     ------------------------------------------------------------------------ */
  const mobileToggle = document.getElementById('mobile-toggle');
  const mobileDrawer = document.getElementById('mobile-drawer');
  if (mobileToggle && mobileDrawer) {
    const setDrawer = (open) => {
      mobileDrawer.classList.toggle('open', open);
      mobileToggle.setAttribute('aria-expanded', String(open));
    };
    mobileToggle.addEventListener('click', () => setDrawer(!mobileDrawer.classList.contains('open')));
    mobileDrawer.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', () => setDrawer(false));
    });
    window.addEventListener('resize', () => {
      if (window.innerWidth > 960) setDrawer(false);
    });
  }

  const revealEls = document.querySelectorAll('.reveal');
  if (revealEls.length) {
    const revealObs = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add('visible');
            revealObs.unobserve(e.target);
          }
        });
      },
      { threshold: 0.08 }
    );
    revealEls.forEach((el) => revealObs.observe(el));
  }

  /* ------------------------------------------------------------------------
     3. Full-Viewport Parametric 3D Spatial Background Engine (#bg-3d-canvas)
        - Sculptural 3D Twisted OcuCycle Optical Torus Ribbons (scroll-orbiting)
        - Flowing 3D Undulating Vision Depth-Field Mesh (scroll-streaming)
        - Volumetric 3D Parallax Constellation + Scroll Velocity Depth Warp
     ------------------------------------------------------------------------ */
  const bgCanvas = document.getElementById('bg-3d-canvas');
  if (bgCanvas) {
    const ctx = bgCanvas.getContext('2d');
    let w = window.innerWidth;
    let h = window.innerHeight;
    let ptrX = 0.5;
    let ptrY = 0.45;
    let sPtrX = 0.5;
    let sPtrY = 0.45;
    let sScroll = 0;
    let lastScrollY = window.scrollY;
    let scrollVel = 0;
    let time = 0;

    const resizeBg = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = window.innerWidth;
      h = window.innerHeight;
      bgCanvas.width = Math.floor(w * dpr);
      bgCanvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resizeBg();
    window.addEventListener('resize', resizeBg);

    window.addEventListener('pointermove', (e) => {
      ptrX = e.clientX / Math.max(1, w);
      ptrY = e.clientY / Math.max(1, h);
    }, { passive: true });

    // Seed 3D Volumetric Parallax Constellation
    const NODE_COUNT = w < 640 ? 36 : 64;
    const nodes = [];
    for (let i = 0; i < NODE_COUNT; i++) {
      nodes.push({
        x: (Math.random() - 0.5) * 1650,
        y: (Math.random() - 0.5) * 1050,
        z: Math.random() * 1150 + 80,
        vz: 0.35 + Math.random() * 0.5,
        r: 1.4 + Math.random() * 2.2,
        cIdx: i % 4,
        phase: Math.random() * Math.PI * 2,
      });
    }

    function rot3(x, y, z, rx, ry, rz) {
      let c = Math.cos(rx), s = Math.sin(rx);
      const y1 = y * c - z * s;
      const z1 = y * s + z * c;
      c = Math.cos(ry); s = Math.sin(ry);
      const x2 = x * c + z1 * s;
      const z2 = -x * s + z1 * c;
      c = Math.cos(rz); s = Math.sin(rz);
      return [x2 * c - y1 * s, x2 * s + y1 * c, z2];
    }

    function proj3(x, y, z, fov, ox, oy) {
      const d = fov + z;
      if (d <= 35) return null;
      const sc = fov / d;
      return { x: ox + x * sc, y: oy + y * sc, sc, z };
    }

    function renderBg3D() {
      const dark = getTheme() === 'dark';
      const curY = window.scrollY;
      const maxScroll = Math.max(1, document.documentElement.scrollHeight - h);
      const targetScroll = Math.max(0, Math.min(1, curY / maxScroll));
      const rawVel = curY - lastScrollY;
      lastScrollY = curY;

      scrollVel += (rawVel - scrollVel) * 0.12;
      sScroll += (targetScroll - sScroll) * 0.065;
      sPtrX += (ptrX - sPtrX) * 0.055;
      sPtrY += (ptrY - sPtrY) * 0.055;
      if (!reducedMotion) time += 0.012;

      const fov = Math.min(w, h) * 0.92 + 340;
      const baseCx = w * 0.5 + (sPtrX - 0.5) * 36;
      const baseCy = h * 0.5 + (sPtrY - 0.5) * 28;

      const pal = dark
        ? ['#5bb7e8', '#4cc38a', '#818cf8', '#e879f9']
        : ['#1a84ae', '#268259', '#4f46e5', '#9d4edd'];

      ctx.clearRect(0, 0, w, h);

      // ------------------------------------------------------------------
      // Layer A: Flowing 3D Undulating Depth-Field Horizon Wave Mesh
      // ------------------------------------------------------------------
      const cols = w < 640 ? 12 : 20;
      const rows = w < 640 ? 8 : 12;
      const spacingX = w < 640 ? 120 : 128;
      const spacingZ = 95;
      const floorBaseY = 305 + (sPtrY - 0.5) * 32;
      const zTravel = (sScroll * 1100 + time * 42) % spacingZ;
      const wavePts = [];

      for (let r = 0; r < rows; r++) {
        const rowArr = [];
        const gz = 140 + r * spacingZ - zTravel;
        for (let c = -cols / 2; c <= cols / 2; c++) {
          const gx = c * spacingX;
          const wave =
            Math.sin(c * 0.45 + time * 1.15 + sScroll * 6.0) * 26 +
            Math.cos(r * 0.55 - time * 0.9 + sScroll * 8.0) * 22;
          const [x3, y3, z3] = rot3(
            gx,
            floorBaseY + wave,
            gz - 260,
            0.08 + (sPtrY - 0.5) * 0.08,
            (sPtrX - 0.5) * 0.12,
            0
          );
          rowArr.push(proj3(x3, y3, z3 + 320, fov, baseCx, baseCy));
        }
        wavePts.push(rowArr);
      }

      ctx.lineWidth = 1;
      for (let r = 0; r < rows; r++) {
        const depthAlpha = Math.max(0.02, (1 - r / rows) * (dark ? 0.16 : 0.12));
        ctx.strokeStyle = pal[r % 2 === 0 ? 0 : 1];
        ctx.globalAlpha = depthAlpha;
        ctx.beginPath();
        let started = false;
        for (let c = 0; c < wavePts[r].length; c++) {
          const pt = wavePts[r][c];
          if (!pt) continue;
          if (!started) { ctx.moveTo(pt.x, pt.y); started = true; }
          else ctx.lineTo(pt.x, pt.y);
        }
        ctx.stroke();

        if (r < rows - 1) {
          ctx.globalAlpha = depthAlpha * 0.65;
          for (let c = 0; c < wavePts[r].length; c += 2) {
            const a = wavePts[r][c];
            const b = wavePts[r + 1][c];
            if (!a || !b) continue;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }
      }

      // ------------------------------------------------------------------
      // Layer B: Sculptural 3D OcuCycle Twisted Optical Torus Ribbons
      // Glides across the canvas & morphs pitch/twist continuously with scroll!
      // ------------------------------------------------------------------
      const isCompact = w < 820;
      const heroBiasX = isCompact ? 0.5 : 0.73;
      const scrollSweepX = isCompact
        ? 0.5 + Math.sin(sScroll * Math.PI * 2.2) * 0.14
        : heroBiasX - Math.sin(sScroll * Math.PI * 1.45) * 0.44;
      const scrollSweepY = 0.46 + Math.cos(sScroll * Math.PI * 1.8) * 0.08;

      const torusOx = w * scrollSweepX + (sPtrX - 0.5) * 52;
      const torusOy = h * scrollSweepY + (sPtrY - 0.5) * 40;
      const tScale = (isCompact ? 0.58 : Math.min(1.12, Math.max(0.78, w / 1280))) * (1 + Math.sin(sScroll * Math.PI) * 0.16);

      const R = 215 * tScale;
      const minorR = (68 + Math.sin(sScroll * Math.PI * 2 + time * 0.7) * 14) * tScale;
      const rx = 0.58 + sScroll * Math.PI * 1.85 + (sPtrY - 0.5) * 0.65 + time * 0.18;
      const ry = 0.35 + sScroll * Math.PI * 2.4 + (sPtrX - 0.5) * 0.85 + time * 0.28;
      const rz = -0.22 + sScroll * 1.2 + time * 0.12;

      const ribbonCount = 6;
      const segs = isCompact ? 64 : 96;
      const twistFreq = 2.0 + sScroll * 1.5;

      // 1. Braided 3D Twisted Torus Ribbons
      for (let rb = 0; rb < ribbonCount; rb++) {
        const offsetV = (rb / ribbonCount) * Math.PI * 2;
        const ribbonColor = pal[rb % pal.length];
        let prev = null;

        for (let s = 0; s <= segs; s++) {
          const u = (s / segs) * Math.PI * 2;
          const v = u * twistFreq + offsetV + time * 0.6;
          const x0 = (R + minorR * Math.cos(v)) * Math.cos(u);
          const y0 = (R + minorR * Math.cos(v)) * Math.sin(u);
          const z0 = minorR * Math.sin(v);

          const [x3, y3, z3] = rot3(x0, y0, z0, rx, ry, rz);
          const p = proj3(x3, y3, z3 + 280, fov, torusOx, torusOy);

          if (prev && p) {
            const depthNorm = Math.max(0.08, Math.min(1, 1 - (p.z - 20) / 560));
            ctx.strokeStyle = ribbonColor;
            ctx.globalAlpha = depthNorm * (dark ? 0.52 : 0.38);
            ctx.lineWidth = (1.1 + depthNorm * 1.35) * p.sc;
            ctx.beginPath();
            ctx.moveTo(prev.x, prev.y);
            ctx.lineTo(p.x, p.y);
            ctx.stroke();
          }
          prev = p;
        }

        // Orbiting optical pulse beacon along each braided ribbon
        const pulseU = (time * (0.45 + rb * 0.08) + sScroll * 5.0 + rb * 1.05) % (Math.PI * 2);
        const pulseV = pulseU * twistFreq + offsetV + time * 0.6;
        const px0 = (R + minorR * Math.cos(pulseV)) * Math.cos(pulseU);
        const py0 = (R + minorR * Math.cos(pulseV)) * Math.sin(pulseU);
        const pz0 = minorR * Math.sin(pulseV);
        const [px3, py3, pz3] = rot3(px0, py0, pz0, rx, ry, rz);
        const pp = proj3(px3, py3, pz3 + 280, fov, torusOx, torusOy);
        if (pp) {
          ctx.globalAlpha = dark ? 0.88 : 0.72;
          ctx.fillStyle = ribbonColor;
          ctx.beginPath();
          ctx.arc(pp.x, pp.y, 3.2 * pp.sc, 0, Math.PI * 2);
          ctx.fill();
          ctx.globalAlpha = dark ? 0.24 : 0.16;
          ctx.beginPath();
          ctx.arc(pp.x, pp.y, 10 * pp.sc, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // 2. Subtle Cross-Section Meridians (sculptural depth cues)
      const meridians = 18;
      ctx.lineWidth = 0.8;
      for (let m = 0; m < meridians; m++) {
        const u = (m / meridians) * Math.PI * 2;
        ctx.strokeStyle = pal[m % 2 === 0 ? 0 : 2];
        ctx.globalAlpha = dark ? 0.13 : 0.09;
        ctx.beginPath();
        let started = false;
        for (let k = 0; k <= 16; k++) {
          const v = (k / 16) * Math.PI * 2;
          const x0 = (R + minorR * Math.cos(v)) * Math.cos(u);
          const y0 = (R + minorR * Math.cos(v)) * Math.sin(u);
          const z0 = minorR * Math.sin(v);
          const [x3, y3, z3] = rot3(x0, y0, z0, rx, ry, rz);
          const p = proj3(x3, y3, z3 + 280, fov, torusOx, torusOy);
          if (!p) continue;
          if (!started) { ctx.moveTo(p.x, p.y); started = true; }
          else ctx.lineTo(p.x, p.y);
        }
        ctx.stroke();
      }

      // ------------------------------------------------------------------
      // Layer C: 3D Volumetric Parallax Constellation + Scroll Velocity Warp
      // ------------------------------------------------------------------
      const velDrift = 0.4 + Math.min(18, Math.abs(scrollVel) * 0.45);
      const velDir = scrollVel >= 0 ? 1 : -1;
      const projNodes = [];

      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        if (!reducedMotion) {
          n.z -= (n.vz + velDrift * 0.35) * velDir;
          if (n.z < 50) n.z = 1180;
          if (n.z > 1200) n.z = 60;
        }
        const [x3, y3, z3] = rot3(
          n.x,
          n.y,
          n.z - 520,
          (sPtrY - 0.5) * 0.2,
          (sPtrX - 0.5) * 0.25 + sScroll * 0.75,
          0
        );
        const p = proj3(x3, y3, z3 + 560, fov, baseCx, baseCy);
        if (!p || p.x < -30 || p.x > w + 30 || p.y < -30 || p.y > h + 30) continue;

        const dNorm = Math.max(0, Math.min(1, 1 - p.z / 1200));
        const pulse = 0.62 + 0.38 * Math.sin(time * 2.1 + n.phase);
        const alpha = dNorm * pulse * (dark ? 0.5 : 0.34);
        const rad = Math.max(0.8, n.r * p.sc * 1.25);

        ctx.globalAlpha = alpha;
        ctx.fillStyle = pal[n.cIdx];
        ctx.beginPath();
        ctx.arc(p.x, p.y, rad, 0, Math.PI * 2);
        ctx.fill();

        if (Math.abs(scrollVel) > 5) {
          const streak = Math.min(20, Math.abs(scrollVel) * 0.5) * dNorm;
          ctx.strokeStyle = pal[n.cIdx];
          ctx.lineWidth = Math.max(0.6, rad * 0.65);
          ctx.globalAlpha = alpha * 0.5;
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(p.x + (p.x - baseCx) * 0.012 * streak, p.y + (p.y - baseCy) * 0.012 * streak);
          ctx.stroke();
        }
        projNodes.push({ x: p.x, y: p.y, alpha, cIdx: n.cIdx });
      }

      // Gentle nearest-neighbor spatial filaments
      const maxD2 = w < 640 ? 6000 : 10500;
      ctx.lineWidth = 0.7;
      for (let i = 0; i < projNodes.length; i++) {
        const a = projNodes[i];
        let links = 0;
        for (let j = i + 1; j < projNodes.length && links < 2; j++) {
          const b = projNodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy;
          if (d2 < maxD2) {
            ctx.globalAlpha = (1 - d2 / maxD2) * Math.min(a.alpha, b.alpha) * 0.42;
            ctx.strokeStyle = pal[a.cIdx];
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
            links++;
          }
        }
      }

      ctx.globalAlpha = 1;
    }

    window.__redrawBg3D = renderBg3D;
    if (reducedMotion) {
      renderBg3D();
    } else {
      const loopBg = () => {
        renderBg3D();
        requestAnimationFrame(loopBg);
      };
      requestAnimationFrame(loopBg);
    }
  }

  /* ------------------------------------------------------------------------
     3.5 Continuous Scroll Choreography (Progress Bar, Parallax, 3D Staging)
     ------------------------------------------------------------------------ */
  const progressBar = document.getElementById('scroll-progress');
  const parallaxEls = Array.from(document.querySelectorAll('[data-parallax]')).map((el) => ({
    el,
    speed: parseFloat(el.dataset.parallax || '0.1'),
    curY: 0,
  }));
  const depthStages = Array.from(document.querySelectorAll('.scroll-depth-stage')).map((el) => ({
    el,
    curRx: 0,
    curY: 0,
    curScale: 1,
  }));

  function updateProgress() {
    if (!progressBar) return;
    const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    progressBar.style.transform = `scaleX(${Math.min(1, Math.max(0, window.scrollY / maxS))})`;
  }
  window.addEventListener('scroll', updateProgress, { passive: true });
  updateProgress();

  if (!reducedMotion && (parallaxEls.length || depthStages.length)) {
    const tickChoreography = () => {
      const sy = window.scrollY;
      const vh = window.innerHeight || 900;

      // Subtle staggered hero parallax lift as you scroll away
      for (let i = 0; i < parallaxEls.length; i++) {
        const item = parallaxEls[i];
        const targetY = -Math.min(vh * 0.75, sy) * item.speed;
        item.curY += (targetY - item.curY) * 0.1;
        item.el.style.transform = `translate3d(0, ${item.curY.toFixed(2)}px, 0)`;
      }

      // Smooth 3D scroll-scrubbed depth staging on floating frosted layers
      for (let i = 0; i < depthStages.length; i++) {
        const st = depthStages[i];
        const rect = st.el.getBoundingClientRect();
        if (rect.bottom < -160 || rect.top > vh + 160) continue;
        const centerY = rect.top + rect.height * 0.5;
        const norm = Math.max(-1, Math.min(1, (vh * 0.52 - centerY) / (vh * 0.78)));
        const targetRx = -norm * 4.8;
        const targetY = -norm * 14;
        const targetScale = 1 - Math.abs(norm) * 0.024;

        st.curRx += (targetRx - st.curRx) * 0.095;
        st.curY += (targetY - st.curY) * 0.095;
        st.curScale += (targetScale - st.curScale) * 0.095;

        st.el.style.transform =
          `perspective(1350px) translate3d(0, ${st.curY.toFixed(2)}px, 0) rotateX(${st.curRx.toFixed(2)}deg) scale(${st.curScale.toFixed(4)})`;
      }

      requestAnimationFrame(tickChoreography);
    };
    requestAnimationFrame(tickChoreography);
  }

  /* ------------------------------------------------------------------------
     4. Real-Inference Interactive Model Lab (#sandbox on index.html)
     ------------------------------------------------------------------------ */
  const DATA = window.OCUCYCLE_SANDBOX_DATA;
  const svgEl = document.getElementById('viewport-svg');

  if (DATA && svgEl) {
    const SEG_COLORS = {
      autonomous_vehicle: '#38BDF8',
      researcher: '#A78BFA',
      robot_arm: '#F59E0B',
      tablet: '#34D399',
      bollard_left: '#F472B6',
      bollard_right: '#FB7185',
    };

    const state = {
      mode: 'segment',
      segDetail: 'medium',
      segOpacity: 0.32,
      segEnabled: Object.fromEntries(Object.keys(DATA.sam2).map((k) => [k, true])),
      depthCmap: 'inferno',
      depthSplit: 52,
      detConf: 0.30,
      detClasses: { vehicle: true, person: true, tablet: true, 'robot arm': true },
      tideStep: 0,
      tideRunning: false,
      oneshotJudged: false,
      oneshotNegBank: true,
    };

    const ONESHOT_CANDIDATES = [
      { id: 1, label: 'autonomous_van', score: 0.94, box: [17.17, 48.44, 20.71, 30.45], valid: true, negMatch: false, reason: 'Canonical visual match (sim 0.96)' },
      { id: 2, label: 'robot_arm', score: 0.86, box: [77.75, 44.39, 6.21, 11.98], valid: true, negMatch: false, reason: 'Verified articulated arm inside glass bay' },
      { id: 3, label: 'bollard_lookalike', score: 0.61, box: [77.80, 44.48, 6.14, 11.88], valid: false, negMatch: true, reason: 'Matches negative lookalike bank (do not label)' },
      { id: 4, label: 'window_reflection', score: 0.44, box: [91.38, 23.52, 1.80, 3.20], valid: false, negMatch: true, reason: 'Background glass reflection — rejected' },
      { id: 5, label: 'partial_arm_crop', score: 0.41, box: [81.61, 44.62, 2.35, 7.08], valid: false, negMatch: false, reason: 'Severely clipped sub-part crop — rejected' },
      { id: 6, label: 'researcher_tablet', score: 0.89, box: [57.22, 59.74, 3.00, 2.82], valid: true, negMatch: false, reason: 'Matched secondary angle exemplar' },
    ];

    const TIDE_STEPS = [
      {
        iter: 0, conf: 0.18, label: 'Iteration 0 · Baseline', verdict: 'Baseline', verdictClass: 'neutral', f1: 61.5,
        explanation: 'Baseline threshold (0.18) admits 5 false positives (Bkg reflection, Cls mislabel, Dupe, Loc). TIDE computes dominant dFP = +0.385 → proposes raising conf to 0.30.',
      },
      {
        iter: 1, conf: 0.30, label: 'Iteration 1 · TIDE Candidate', verdict: 'Kept (+27.4%)', verdictClass: 'kept', f1: 88.9,
        explanation: 'Pruned Bkg reflection, partial Loc crop, and Dupe proposals. 1 Cls error ("bollard" on robot arm at 0.356) remains. TIDE proposes tightening conf to 0.42.',
      },
      {
        iter: 2, conf: 0.42, label: 'Iteration 2 · Converged', verdict: 'Kept · Saved v2', verdictClass: 'kept', f1: 100.0,
        explanation: 'All 4 ground-truth targets preserved (Vehicle, Researcher, Tablet, Robot Arm) with 0 false positives. Saved as immutable preset snapshot v2 with one-click rollback.',
      },
    ];

    const labelsEl = document.getElementById('viewport-labels');
    const depthLayer = document.getElementById('depth-layer');
    const depthImg = document.getElementById('viewport-depth-img');
    const depthDivider = document.getElementById('depth-divider');
    const depthCmapPill = document.getElementById('depth-cmap-pill');
    const depthProbe = document.getElementById('depth-probe');
    const depthProbeVal = document.getElementById('depth-probe-val');
    const stageModelLabel = document.getElementById('stage-model-label');
    const hudEl = document.getElementById('sandbox-hud');
    const scanSweepEl = document.getElementById('scan-sweep');

    const MODEL_LABELS = {
      segment: 'sam2-hiera-large · model.safetensors · Polygon Export',
      depth: 'depth-anything-v2-metric-vkitti-vitl · Metric Depth (m)',
      detect: 'grounding-dino-tiny · Text-Prompted Zero-Shot Detector',
      tide: 'tide-self-optimizer · Deterministic Refinement Loop',
      oneshot: 'v3-oneshot-proposer + byom-vlm-judge → rf-detr coco export',
    };

    function triggerScanSweep() {
      if (!scanSweepEl || reducedMotion) return;
      scanSweepEl.classList.remove('sweeping');
      void scanSweepEl.offsetWidth;
      scanSweepEl.classList.add('sweeping');
    }

    function clearOverlay() {
      svgEl.innerHTML = '';
      labelsEl.innerHTML = '';
    }

    function hexToRgba(hex, alpha) {
      const clean = hex.replace('#', '');
      const num = parseInt(clean, 16);
      return `rgba(${(num >> 16) & 255}, ${(num >> 8) & 255}, ${num & 255}, ${alpha})`;
    }

    function renderSegmentMode() {
      depthLayer.hidden = true;
      clearOverlay();
      let totalVerts = 0;
      let activeCount = 0;
      const lsResults = [];

      Object.entries(DATA.sam2).forEach(([key, obj]) => {
        if (!state.segEnabled[key]) return;
        activeCount++;
        const pts = obj.levels[state.segDetail];
        totalVerts += pts.length;
        const color = SEG_COLORS[key] || '#38BDF8';

        const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
        poly.setAttribute('points', pts.map(([x, y]) => `${x},${y}`).join(' '));
        poly.setAttribute('fill', hexToRgba(color, state.segOpacity));
        poly.setAttribute('stroke', color);
        poly.setAttribute('stroke-width', '0.32');
        poly.setAttribute('vector-effect', 'non-scaling-stroke');
        svgEl.appendChild(poly);

        if (state.segDetail !== 'fine') {
          pts.forEach(([x, y]) => {
            const c = document.createElementNS('http://www.w3.org/2000/svg', 'ellipse');
            c.setAttribute('cx', x);
            c.setAttribute('cy', y);
            c.setAttribute('rx', '0.26');
            c.setAttribute('ry', '0.46');
            c.setAttribute('fill', '#ffffff');
            c.setAttribute('stroke', color);
            c.setAttribute('stroke-width', '0.14');
            svgEl.appendChild(c);
          });
        }

        const [bx, by] = obj.box_pct;
        const tag = document.createElement('div');
        tag.className = 'overlay-tag';
        tag.style.left = `${Math.min(76, Math.max(1, bx))}%`;
        tag.style.top = `${Math.max(7, by - 0.6)}%`;
        tag.style.color = color;
        tag.textContent = `${obj.label} · IoU ${obj.iou.toFixed(2)}`;
        labelsEl.appendChild(tag);

        lsResults.push({
          type: 'polygonlabels',
          score: obj.iou,
          value: { polygonlabels: [obj.label], points: pts.slice(0, 4), total_points: pts.length },
        });
      });

      const vCountEl = document.getElementById('seg-vertex-count');
      if (vCountEl) vCountEl.textContent = `${totalVerts} vertices`;
      const drawer = document.getElementById('ls-json-drawer');
      if (drawer) {
        drawer.textContent = JSON.stringify(
          { data: { image: 'output/frames/robotics_campus_0001.png' }, predictions: [{ model_version: 'sam2-hiera-large', result: lsResults }] },
          null,
          2
        );
      }

      hudEl.innerHTML = `
        <div class="hud-stat"><span class="hud-k">Masks</span><span class="hud-v">${activeCount} / 6</span></div>
        <div class="hud-stat"><span class="hud-k">Detail</span><span class="hud-v">${state.segDetail} (${totalVerts} pts)</span></div>
        <div class="hud-stat"><span class="hud-k">Mean IoU</span><span class="hud-v emerald-text">0.955</span></div>
        <div class="hud-stat"><span class="hud-k">Export</span><span class="hud-v">Label Studio + MP4</span></div>
      `;
    }

    function renderDepthMode() {
      clearOverlay();
      depthLayer.hidden = false;
      const src = DATA.depth.colormaps[state.depthCmap];
      if (depthImg.getAttribute('src') !== src) depthImg.setAttribute('src', src);
      const pct = state.depthSplit;
      depthImg.style.clipPath = `inset(0 0 0 ${pct}%)`;
      depthDivider.style.left = `${pct}%`;

      const pretty = state.depthCmap.charAt(0).toUpperCase() + state.depthCmap.slice(1);
      depthCmapPill.textContent = `Depth Anything V2 · ${pretty}`;
      const labelEl = document.getElementById('depth-cmap-label');
      if (labelEl) labelEl.textContent = state.depthCmap.toUpperCase();
      const valEl = document.getElementById('depth-split-val');
      if (valEl) valEl.textContent = `${Math.round(pct)}%`;
      const slider = document.getElementById('depth-split-range');
      if (slider) slider.value = String(Math.round(pct));

      hudEl.innerHTML = `
        <div class="hud-stat"><span class="hud-k">Min Depth</span><span class="hud-v">${DATA.depth.min_m} m</span></div>
        <div class="hud-stat"><span class="hud-k">Median</span><span class="hud-v">${DATA.depth.median_m} m</span></div>
        <div class="hud-stat"><span class="hud-k">Max Range</span><span class="hud-v">${DATA.depth.max_m} m</span></div>
        <div class="hud-stat"><span class="hud-k">Probe</span><span class="hud-v accent-text">Hover for meters</span></div>
      `;
    }

    function computeMetrics(conf, enabledMap) {
      const active = DATA.detections.filter((d) => d.score >= conf && (!enabledMap || enabledMap[d.category]));
      const totalGT = enabledMap ? DATA.detections.filter((d) => d.tide === 'TP' && enabledMap[d.category]).length : 4;
      const tp = active.filter((d) => d.tide === 'TP').length;
      const fp = active.filter((d) => d.tide !== 'TP').length;
      const prec = active.length ? (tp / active.length) * 100 : 100;
      const rec = totalGT ? (tp / totalGT) * 100 : 100;
      const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
      return { active, tp, fp, prec, rec, f1 };
    }

    function drawBoxes(dets, highlightRejected = false, confThreshold = 0) {
      clearOverlay();
      const placedTags = [];
      dets.forEach((d) => {
        const [x, y, w, h] = d.box;
        const isRejected = highlightRejected && d.score < confThreshold;
        const isTP = d.tide === 'TP';
        const stroke = isRejected ? '#FB7185' : highlightRejected && isTP ? '#34D399' : d.color;

        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', x);
        rect.setAttribute('y', y);
        rect.setAttribute('width', w);
        rect.setAttribute('height', h);
        rect.setAttribute('rx', '0.5');
        rect.setAttribute('fill', hexToRgba(stroke, isRejected ? 0.08 : 0.14));
        rect.setAttribute('stroke', stroke);
        rect.setAttribute('stroke-width', isRejected ? '0.24' : '0.35');
        if (isRejected) rect.setAttribute('stroke-dasharray', '0.8 0.6');
        svgEl.appendChild(rect);

        const tagX = Math.min(70, Math.max(1, x));
        let tagY = Math.max(6, y - 0.6);
        let guard = 0;
        while (guard < 6 && placedTags.some((p) => Math.abs(p.x - tagX) < 19 && Math.abs(p.y - tagY) < 4.8)) {
          tagY -= 5.0;
          if (tagY < 6) tagY = y + h + 4.4 + guard * 4.8;
          guard++;
        }
        placedTags.push({ x: tagX, y: tagY });

        const tag = document.createElement('div');
        tag.className = `overlay-tag ${isRejected ? 'tag-rejected' : highlightRejected && isTP ? 'tag-kept' : ''}`;
        tag.style.left = `${tagX}%`;
        tag.style.top = `${Math.min(96, tagY)}%`;
        if (!isRejected && !highlightRejected) tag.style.color = stroke;
        tag.textContent = `${d.label} ${d.score.toFixed(2)}${d.tide === 'TP' ? '' : ` [${d.tide}]`}`;
        labelsEl.appendChild(tag);
      });
    }

    function renderDetectMode() {
      depthLayer.hidden = true;
      const { active, tp, fp, prec, rec, f1 } = computeMetrics(state.detConf, state.detClasses);
      drawBoxes(active, false, state.detConf);
      document.getElementById('det-conf-val').textContent = state.detConf.toFixed(2);
      document.getElementById('det-prec').textContent = `${prec.toFixed(1)}%`;
      document.getElementById('det-rec').textContent = `${rec.toFixed(1)}%`;
      document.getElementById('det-f1').textContent = `${f1.toFixed(1)}%`;
      document.getElementById('det-noise').textContent = `${fp} FP`;
      hudEl.innerHTML = `
        <div class="hud-stat"><span class="hud-k">Boxes</span><span class="hud-v">${active.length} (${tp} TP · ${fp} FP)</span></div>
        <div class="hud-stat"><span class="hud-k">Conf</span><span class="hud-v">${state.detConf.toFixed(2)}</span></div>
        <div class="hud-stat"><span class="hud-k">F1 Score</span><span class="hud-v emerald-text">${f1.toFixed(1)}%</span></div>
        <div class="hud-stat"><span class="hud-k">Formats</span><span class="hud-v">COCO · YOLO · LS</span></div>
      `;
    }

    function renderTideMode() {
      depthLayer.hidden = true;
      const step = TIDE_STEPS[state.tideStep];
      const visibleDets =
        state.tideStep === 0
          ? DATA.detections
          : DATA.detections.filter((d) => d.score >= step.conf || (state.tideStep === 1 && d.score >= 0.23));
      drawBoxes(visibleDets, true, step.conf);

      document.getElementById('tide-iter-badge').textContent = step.label;
      const verdict = document.getElementById('tide-verdict');
      verdict.textContent = state.tideRunning ? 'Evaluating...' : step.verdict;
      verdict.className = `tide-verdict ${state.tideRunning ? 'running' : step.verdictClass}`;
      document.getElementById('tide-explanation').textContent = step.explanation;

      document.getElementById('tide-table-body').innerHTML = TIDE_STEPS.slice(0, state.tideStep + 1)
        .map(
          (s, idx) => `<tr class="${idx === state.tideStep ? 'active-row' : ''}">
            <td>#${s.iter}</td><td>${s.conf.toFixed(2)}</td>
            <td class="${s.f1 >= 85 ? 'emerald-text' : ''}">${s.f1.toFixed(1)}%</td><td>${s.verdict}</td>
          </tr>`
        )
        .join('');

      const { tp, fp } = computeMetrics(step.conf, null);
      hudEl.innerHTML = `
        <div class="hud-stat"><span class="hud-k">Iteration</span><span class="hud-v">#${step.iter} / 2</span></div>
        <div class="hud-stat"><span class="hud-k">Threshold</span><span class="hud-v">${step.conf.toFixed(2)}</span></div>
        <div class="hud-stat"><span class="hud-k">Kept / Noise</span><span class="hud-v emerald-text">${tp} TP · ${fp} FP</span></div>
        <div class="hud-stat"><span class="hud-k">F1 Score</span><span class="hud-v emerald-text">${step.f1.toFixed(1)}%</span></div>
      `;
    }

    function renderOneShotMode() {
      depthLayer.hidden = true;
      clearOverlay();
      const placedTags = [];
      let acceptedCount = 0;
      let rejectedCount = 0;
      const validIds = [];
      const rejectedList = [];

      ONESHOT_CANDIDATES.forEach((c) => {
        const [x, y, w, h] = c.box;
        const isValid = state.oneshotJudged ? c.valid || (!state.oneshotNegBank && c.negMatch && c.id === 3) : true;
        const isRejected = state.oneshotJudged && !isValid;

        if (state.oneshotJudged) {
          if (isValid) {
            acceptedCount++;
            validIds.push(c.id);
          } else {
            rejectedCount++;
            rejectedList.push({ id: c.id, reason: c.reason });
          }
        }

        const stroke = !state.oneshotJudged ? '#38BDF8' : isValid ? '#34D399' : '#FB7185';
        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', x);
        rect.setAttribute('y', y);
        rect.setAttribute('width', w);
        rect.setAttribute('height', h);
        rect.setAttribute('rx', '0.5');
        rect.setAttribute('fill', hexToRgba(stroke, isRejected ? 0.08 : 0.16));
        rect.setAttribute('stroke', stroke);
        rect.setAttribute('stroke-width', isRejected ? '0.24' : '0.38');
        if (isRejected) rect.setAttribute('stroke-dasharray', '0.8 0.6');
        svgEl.appendChild(rect);

        const tagX = Math.min(70, Math.max(1, x));
        let tagY = Math.max(6, y - 0.6);
        let guard = 0;
        while (guard < 6 && placedTags.some((p) => Math.abs(p.x - tagX) < 19 && Math.abs(p.y - tagY) < 4.8)) {
          tagY -= 5.0;
          if (tagY < 6) tagY = y + h + 4.4 + guard * 4.8;
          guard++;
        }
        placedTags.push({ x: tagX, y: tagY });

        const tag = document.createElement('div');
        tag.className = `overlay-tag ${state.oneshotJudged ? (isValid ? 'tag-kept' : 'tag-rejected') : ''}`;
        tag.style.left = `${tagX}%`;
        tag.style.top = `${Math.min(96, tagY)}%`;
        if (!state.oneshotJudged) tag.style.color = stroke;
        tag.textContent = state.oneshotJudged
          ? `#${c.id} ${isValid ? 'ACCEPTED' : 'REJECTED'} · ${c.label}`
          : `#${c.id} ${c.label} (${c.score.toFixed(2)})`;
        labelsEl.appendChild(tag);
      });

      const negStatus = document.getElementById('os-neg-status');
      const negPill = document.getElementById('os-neg-pill');
      if (negStatus) negStatus.textContent = state.oneshotNegBank ? 'Enabled' : 'Disabled';
      if (negPill) {
        negPill.textContent = state.oneshotNegBank ? 'ON' : 'OFF';
        negPill.className = `mono ${state.oneshotNegBank ? 'emerald-text' : 'rose-text'}`;
      }

      const stageBadge = document.getElementById('os-stage-badge');
      const verdictPill = document.getElementById('os-verdict-pill');
      const expl = document.getElementById('os-explanation');
      const jsonDrawer = document.getElementById('os-json-drawer');

      if (!state.oneshotJudged) {
        stageBadge.textContent = 'Stage 1 · Loose Proposer';
        verdictPill.textContent = '6 Proposals';
        verdictPill.className = 'tide-verdict neutral';
        expl.textContent = 'Loose visual exemplar recall proposes 6 numbered boxes (#1–#6), including lookalike glass reflections and partial crops. Click Run to audit with the BYOM VLM Judge.';
        jsonDrawer.textContent = JSON.stringify({ stage: 'proposer_recall_first', numbered_candidates: [1, 2, 3, 4, 5, 6], negative_bank: state.oneshotNegBank }, null, 2);
      } else {
        stageBadge.textContent = 'Stage 2 → 3 · VLM Verified';
        verdictPill.textContent = `${acceptedCount} Kept · ${rejectedCount} Pruned`;
        verdictPill.className = 'tide-verdict kept';
        expl.textContent = state.oneshotNegBank
          ? 'BYOM VLM Judge verified 3 canonical targets and rejected all 3 lookalike/reflection/partial false positives. Exported RF-DETR train/ + valid/ + test/ COCO splits.'
          : 'With Negative Lookalike Bank disabled, #3 slipped through — re-enable the Negative Bank to see strict lookalike suppression.';
        jsonDrawer.textContent = JSON.stringify(
          { judge: 'byom-vlm (Qwen-VL / Ollama / Gemini)', valid_ids: validIds, rejected: rejectedList, rfdetr_export: 'train/_annotations.coco.json + valid/ + test/' },
          null,
          2
        );
      }

      hudEl.innerHTML = `
        <div class="hud-stat"><span class="hud-k">Proposals</span><span class="hud-v">6 numbered</span></div>
        <div class="hud-stat"><span class="hud-k">VLM Verdict</span><span class="hud-v emerald-text">${state.oneshotJudged ? `${acceptedCount} kept · ${rejectedCount} pruned` : 'Awaiting Judge'}</span></div>
        <div class="hud-stat"><span class="hud-k">Negative Bank</span><span class="hud-v">${state.oneshotNegBank ? 'Active' : 'Off'}</span></div>
        <div class="hud-stat"><span class="hud-k">Student Export</span><span class="hud-v">RF-DETR · YOLO · LS</span></div>
      `;
    }

    function renderActiveMode(animateScan = false) {
      stageModelLabel.textContent = MODEL_LABELS[state.mode];
      document.querySelectorAll('.sandbox-tab').forEach((btn) => {
        const isAct = btn.dataset.mode === state.mode;
        btn.classList.toggle('active', isAct);
        btn.setAttribute('aria-selected', String(isAct));
      });
      document.querySelectorAll('.control-pane').forEach((pane) => {
        const isAct = pane.dataset.pane === state.mode;
        pane.hidden = !isAct;
        pane.classList.toggle('active', isAct);
      });
      if (animateScan) triggerScanSweep();
      if (state.mode === 'segment') renderSegmentMode();
      else if (state.mode === 'depth') renderDepthMode();
      else if (state.mode === 'detect') renderDetectMode();
      else if (state.mode === 'tide') renderTideMode();
      else if (state.mode === 'oneshot') renderOneShotMode();
    }

    const segChipsEl = document.getElementById('seg-object-chips');
    Object.entries(DATA.sam2).forEach(([key, obj]) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'obj-chip';
      btn.innerHTML = `<span class="chip-dot" style="background:${SEG_COLORS[key]}"></span><span>${obj.label}</span>`;
      btn.addEventListener('click', () => {
        state.segEnabled[key] = !state.segEnabled[key];
        btn.classList.toggle('off', !state.segEnabled[key]);
        renderSegmentMode();
      });
      segChipsEl.appendChild(btn);
    });

    const detChipsEl = document.getElementById('det-class-chips');
    const classColors = { vehicle: '#38BDF8', person: '#A78BFA', tablet: '#34D399', 'robot arm': '#F59E0B' };
    Object.keys(state.detClasses).forEach((cat) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'obj-chip';
      btn.innerHTML = `<span class="chip-dot" style="background:${classColors[cat]}"></span><span>"${cat}"</span>`;
      btn.addEventListener('click', () => {
        state.detClasses[cat] = !state.detClasses[cat];
        btn.classList.toggle('off', !state.detClasses[cat]);
        renderDetectMode();
      });
      detChipsEl.appendChild(btn);
    });

    document.querySelectorAll('.sandbox-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (state.mode === btn.dataset.mode) return;
        state.mode = btn.dataset.mode;
        renderActiveMode(true);
      });
    });

    document.querySelectorAll('#seg-detail-control .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#seg-detail-control .seg-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.segDetail = btn.dataset.detail;
        renderSegmentMode();
      });
    });

    const segOpacityInput = document.getElementById('seg-opacity');
    segOpacityInput.addEventListener('input', () => {
      state.segOpacity = Number(segOpacityInput.value) / 100;
      document.getElementById('seg-opacity-val').textContent = `${segOpacityInput.value}%`;
      renderSegmentMode();
    });

    document.getElementById('toggle-ls-json').addEventListener('click', () => {
      const drawer = document.getElementById('ls-json-drawer');
      drawer.hidden = !drawer.hidden;
    });

    document.querySelectorAll('#depth-cmap-grid .cmap-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#depth-cmap-grid .cmap-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.depthCmap = btn.dataset.cmap;
        triggerScanSweep();
        renderDepthMode();
      });
    });

    document.getElementById('depth-split-range').addEventListener('input', (e) => {
      state.depthSplit = Number(e.target.value);
      renderDepthMode();
    });

    let isDraggingDepth = false;
    const updateDepthFromPointer = (clientX) => {
      const rect = depthLayer.getBoundingClientRect();
      state.depthSplit = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
      renderDepthMode();
    };
    depthLayer.addEventListener('pointerdown', (e) => {
      isDraggingDepth = true;
      depthLayer.setPointerCapture(e.pointerId);
      updateDepthFromPointer(e.clientX);
    });
    depthLayer.addEventListener('pointermove', (e) => {
      const rect = depthLayer.getBoundingClientRect();
      const rx = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
      const ry = Math.max(0, Math.min(0.999, (e.clientY - rect.top) / rect.height));
      const meters = DATA.depth.grid_m[Math.floor(ry * DATA.depth.grid_rows)]?.[Math.floor(rx * DATA.depth.grid_cols)];
      if (typeof meters === 'number') {
        depthProbe.hidden = false;
        depthProbe.style.left = `${Math.min(82, Math.max(4, rx * 100))}%`;
        depthProbe.style.top = `${Math.min(92, Math.max(16, ry * 100))}%`;
        depthProbeVal.textContent = `${meters.toFixed(1)} m`;
      }
      if (isDraggingDepth) updateDepthFromPointer(e.clientX);
    });
    depthLayer.addEventListener('pointerup', () => { isDraggingDepth = false; });
    depthLayer.addEventListener('pointerleave', () => { depthProbe.hidden = true; isDraggingDepth = false; });

    document.getElementById('det-conf').addEventListener('input', (e) => {
      state.detConf = Number(e.target.value) / 100;
      renderDetectMode();
    });

    let tideTimers = [];
    const clearTideTimers = () => { tideTimers.forEach(clearTimeout); tideTimers = []; };
    document.getElementById('run-tide-btn').addEventListener('click', () => {
      clearTideTimers();
      state.tideRunning = true;
      state.tideStep = 0;
      triggerScanSweep();
      renderTideMode();
      tideTimers.push(setTimeout(() => { state.tideStep = 1; triggerScanSweep(); renderTideMode(); }, 900));
      tideTimers.push(setTimeout(() => {
        state.tideStep = 2;
        state.tideRunning = false;
        triggerScanSweep();
        renderTideMode();
        showToast('TIDE converged: F1 100.0% · Preset v2 saved');
      }, 1900));
    });
    document.getElementById('reset-tide-btn').addEventListener('click', () => {
      clearTideTimers();
      state.tideRunning = false;
      state.tideStep = 0;
      renderTideMode();
    });

    document.getElementById('run-os-judge-btn').addEventListener('click', () => {
      state.oneshotJudged = true;
      triggerScanSweep();
      renderOneShotMode();
      showToast('VLM Judge verified boxes & exported RF-DETR COCO splits');
    });
    document.getElementById('reset-os-btn').addEventListener('click', () => {
      state.oneshotJudged = false;
      renderOneShotMode();
    });
    document.getElementById('toggle-os-neg').addEventListener('click', () => {
      state.oneshotNegBank = !state.oneshotNegBank;
      renderOneShotMode();
    });

    renderActiveMode(false);
  }

  /* ------------------------------------------------------------------------
     5. Deploy Locally Tabs & 1-Click Copy (#deploy on index.html)
     ------------------------------------------------------------------------ */
  const deployTitle = document.getElementById('deploy-title');
  const deployCode = document.getElementById('deploy-code');
  const copyDeployBtn = document.getElementById('copy-deploy-btn');

  if (deployTitle && deployCode) {
    const DEPLOY_SNIPPETS = {
      docker: {
        title: 'OcuCycle Zero-Config Solo Docker · Cross-OS Local Folder Browsing (macOS, Windows & Linux)',
        code: `git clone https://github.com/nikhilgiji/OcuCycle.git
cd OcuCycle

# Solo CPU (127.0.0.1:8080, 0 HIGH/CRITICAL CVE Chainguard Wolfi, auto-mounts Downloads/Documents/Desktop zero-copy)
docker compose -f docker/compose.solo.yml up --build

# Optional: mount an extra drive / dataset folder as the "Local" tab
OCUCYCLE_EXTRA_HOST=/Volumes/MySSD docker compose -f docker/compose.solo.yml up

# Or Solo NVIDIA CUDA GPU (Linux / Windows WSL2 with NVIDIA Container Toolkit)
docker compose -f docker/compose.solo.yml --profile gpu up --build`,
      },
      team: {
        title: 'OcuCycle Self-Hosted Team Server · PostgreSQL 16 + Built-In Accounts & RBAC',
        code: `git clone https://github.com/nikhilgiji/OcuCycle.git
cd OcuCycle
cp .env.example .env   # Set strong POSTGRES_PASSWORD & OCUCYCLE_JWT_SECRET

# Multi-engineer Team Server (PostgreSQL + Local Accounts + Admin/Editor/Viewer RBAC)
docker compose -f docker/docker-compose.yml --profile team-gpu up --build

# Or CPU-only Team Server (mount shared NAS volumes via OCUCYCLE_*_HOST env vars)
docker compose -f docker/docker-compose.yml --profile team-cpu up --build`,
      },
      source: {
        title: 'Build from Source + 60-Second Instant Demo · macOS Apple Silicon (MPS), Linux & WSL2',
        code: `# 1. Clone & install with AI + Scale extras (or \`pip install -e .\` for lightweight core)
git clone https://github.com/nikhilgiji/OcuCycle.git && cd OcuCycle
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ai,scale]"            # Use ".[gpu,scale]" on Linux with NVIDIA CUDA
npm --prefix frontend ci && npm --prefix frontend run build

# 2. Optional: seed the 60-second sandbox (Catalog, 2 VisionVCS branches, Model A vs. B)
ocucycle demo

# 3. Verify GPU (CUDA / Apple Metal MPS) & launch OcuCycle Studio + Docs Portal
ocucycle doctor --verify-gpu
OCUCYCLE_OPEN_IN_BROWSER=1 python -m ocucycle.desktop`,
      },
      models: {
        title: 'OcuCycle Models, Real Hardware Benchmarks & 6 Runnable Jupyter Cookbooks',
        code: `# Download default open weights into ./models/ (Apache-2.0 / MIT / BSD only)
ocucycle-download-models --only all

# Reproduce all 12 Production CV Blueprint CPU benchmarks on your machine:
python scripts/benchmark_production_blueprint.py

# Run standard data-plane & 1M-row soak benchmarks:
vision benchmark --profile standard --markdown var/state/benchmarks/latest.md

# Launch all 6 self-contained end-to-end Jupyter Cookbooks:
pip install jupyterlab && jupyter lab notebooks/`,
      },
    };

    let activeDeploy = 'docker';
    const renderDeploy = () => {
      const item = DEPLOY_SNIPPETS[activeDeploy] || DEPLOY_SNIPPETS.docker;
      deployTitle.textContent = item.title;
      deployCode.textContent = item.code;
    };
    renderDeploy();

    document.querySelectorAll('.deploy-tab').forEach((tab) => {
      tab.addEventListener('click', () => {
        document.querySelectorAll('.deploy-tab').forEach((t) => t.classList.remove('active'));
        tab.classList.add('active');
        activeDeploy = tab.dataset.deploy;
        renderDeploy();
      });
    });

    if (copyDeployBtn) {
      copyDeployBtn.addEventListener('click', () => {
        copyText(DEPLOY_SNIPPETS[activeDeploy].code, 'Copied command to clipboard');
      });
    }
  }

  /* ------------------------------------------------------------------------
     6. Starlight-Style Documentation Portal (docs.html + window.OCUCYCLE_DOCS)
     ------------------------------------------------------------------------ */
  const DOCS = window.OCUCYCLE_DOCS;
  const docsSidebarNav = document.getElementById('docs-sidebar-nav');
  const docsTitle = document.getElementById('docs-title');
  const docsLead = document.getElementById('docs-lead');
  const docsBreadcrumb = document.getElementById('docs-breadcrumb');
  const docsArticle = document.getElementById('docs-article');
  const docsPager = document.getElementById('docs-pager');
  const docsTocList = document.getElementById('docs-toc-list');
  const docsSearchInput = document.getElementById('docs-search-input');
  const docsMobilePicker = document.getElementById('docs-mobile-picker');

  if (Array.isArray(DOCS) && docsSidebarNav && docsArticle) {
    let activeDocId = DOCS[0].id;

    function buildSidebar(filter = '') {
      const q = filter.trim().toLowerCase();
      const groups = [];
      const groupMap = new Map();

      DOCS.forEach((doc) => {
        if (q) {
          const plainBody = (doc.html || '').replace(/<[^>]+>/g, ' ');
          const hay = `${doc.group} ${doc.title} ${doc.lead} ${doc.keywords || ''} ${plainBody}`.toLowerCase();
          if (!hay.includes(q)) return;
        }
        if (!groupMap.has(doc.group)) {
          const arr = [];
          groupMap.set(doc.group, arr);
          groups.push([doc.group, arr]);
        }
        groupMap.get(doc.group).push(doc);
      });

      docsSidebarNav.innerHTML = groups
        .map(
          ([gName, items]) => `
            <div class="docs-group">
              <div class="docs-group-title">${gName}</div>
              ${items
                .map(
                  (item) =>
                    `<button type="button" class="docs-nav-btn ${item.id === activeDocId ? 'active' : ''}" data-doc-id="${item.id}">${item.title}</button>`
                )
                .join('')}
            </div>
          `
        )
        .join('') || '<p style="font-size:0.84rem; color:var(--ink-muted); padding:0 10px;">No matching topics.</p>';

      docsSidebarNav.querySelectorAll('.docs-nav-btn').forEach((btn) => {
        btn.addEventListener('click', () => selectDoc(btn.dataset.docId, true));
      });
    }

    if (docsMobilePicker) {
      docsMobilePicker.innerHTML = DOCS.map((d) => `<option value="${d.id}">${d.group} — ${d.title}</option>`).join('');
      docsMobilePicker.addEventListener('change', () => selectDoc(docsMobilePicker.value, true));
    }

    const DOC_ALIASES = {
      'scale-ingest': 'dataset-catalog',
      'vision-vcs': 'git-vision-vcs',
      'oneshot-judge': 'oneshot-vlm',
      'sft-rlhf': 'post-training-sft-rlhf',
      'tide-optimizer': 'model-evaluation',
      'cli-reference': 'sdk-cli-reference',
      'api-sdk': 'api-reference',
      'frontier-lab': 'curation-post-training',
      'post-training': 'post-training-sft-rlhf',
      'embeddings-search': 'embeddings-oneshot',
      'curation-shards': 'curation-post-training',
      'duckdb': 'duckdb-analytics-overlays',
      'nl-to-sql': 'duckdb-analytics-overlays',
      'overlays': 'duckdb-analytics-overlays',
      'lance': 'formats-lance-httpfs',
      'interop': 'formats-lance-httpfs',
      'httpfs': 'formats-lance-httpfs',
      'review': 'team-review-training-plugins',
      'plugins': 'team-review-training-plugins',
      'training-dispatch': 'team-review-training-plugins',
      'demo': 'onboarding-sdk-jupyter',
      'migrators': 'onboarding-sdk-jupyter',
      'jupyter': 'onboarding-sdk-jupyter',
      '3d': 'spatial-3d-ray',
      'lidar': 'spatial-3d-ray',
      'mcap': 'spatial-3d-ray',
      'ray': 'spatial-3d-ray',
      'security': 'security-supply-chain',
      'audit-log': 'security-supply-chain',
      'cosign': 'security-supply-chain',
    };

    function resolveDocId(rawId) {
      if (!rawId) return DOCS[0].id;
      const mapped = DOC_ALIASES[rawId] || rawId;
      return DOCS.some((d) => d.id === mapped) ? mapped : DOCS[0].id;
    }

    const GH_BLOB = 'https://github.com/nikhilgiji/OcuCycle/blob/main/';
    const DOC_WALKTHROUGH_MAP = {
      overview: {
        uiPath: 'Studio Sidebar → Overview → + New Project → Complete 9-Step Object Detection Loop',
        uiGuide: { label: 'Flagship UI Walkthrough: End-to-End Object Detection', file: 'examples/gui_walkthroughs/01_end_to_end_object_detection_ui.md' },
        pyExample: { label: 'Example 01 (Workspaces & Pipelines)', file: 'examples/01_workspaces_video_image_pipelines.py' },
      },
      quickstart: {
        uiPath: 'Launch Studio → Overview → + New Project → Select Folder or Demo',
        uiGuide: { label: 'UI Guide 01: End-to-End Object Detection in the Studio', file: 'examples/gui_walkthroughs/01_end_to_end_object_detection_ui.md' },
        pyExample: { label: 'Example 01 (Workspaces, Doctor & Pipelines)', file: 'examples/01_workspaces_video_image_pipelines.py' },
      },
      'docker-install': {
        uiPath: 'Solo Docker (compose.solo.yml) or Team Server (team-gpu) → http://127.0.0.1:8080',
        uiGuide: { label: 'UI Guide 01: First Project in the Studio UI', file: 'examples/gui_walkthroughs/01_end_to_end_object_detection_ui.md' },
        pyExample: { label: 'Example 01 (Workspace & Doctor Probe)', file: 'examples/01_workspaces_video_image_pipelines.py' },
      },
      'gpu-storage-mounts': {
        uiPath: 'Overview → + New Project → Browse (My Computer / Local / Network Drives)',
        uiGuide: { label: 'UI Guide 02: Workspace, Video, Image & Pipelines', file: 'examples/gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md' },
        pyExample: { label: 'Example 01 (Live GPU & Drive Doctor)', file: 'examples/01_workspaces_video_image_pipelines.py' },
      },
      'workspaces-projects': {
        uiPath: 'Sidebar → Overview → + New Project (Private / Team Shared)',
        uiGuide: { label: 'UI Guide 02: Workspace & Data Engine Studio', file: 'examples/gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md' },
        pyExample: { label: 'Example 01 (Isolated Projects)', file: 'examples/01_workspaces_video_image_pipelines.py' },
      },
      'onboarding-sdk-jupyter': {
        uiPath: 'Terminal (ocucycle demo / import-from) → Studio Overview → Dataset Catalog',
        uiGuide: { label: 'UI Guide 01: End-to-End Object Detection', file: 'examples/gui_walkthroughs/01_end_to_end_object_detection_ui.md' },
        pyExample: { label: 'Example 09 (Migrators & Integrations)', file: 'examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py' },
      },
      'video-studio': {
        uiPath: 'Sidebar → Data Engine → Video Studio → Upload/Browse → Extract Frames',
        uiGuide: { label: 'UI Guide 02: Video, Image, Dataset QC & Pipelines', file: 'examples/gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md' },
        pyExample: { label: 'Example 01 (Data Engine Pipelines)', file: 'examples/01_workspaces_video_image_pipelines.py' },
      },
      'image-studio': {
        uiPath: 'Sidebar → Data Engine → Image Studio → Select Folder → Batch Transform',
        uiGuide: { label: 'UI Guide 02: Image Studio Click-by-Click', file: 'examples/gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md' },
        pyExample: { label: 'Example 01 (EXIF & Coordinate Transforms)', file: 'examples/01_workspaces_video_image_pipelines.py' },
      },
      'dataset-qc': {
        uiPath: 'Sidebar → Data Engine → Dataset & QC → Quality Audit → Source-Grouped Split',
        uiGuide: { label: 'UI Guide 02: Dataset QC & Leakage-Free Splits', file: 'examples/gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md' },
        pyExample: { label: 'Example 01 (QC & Split Builder)', file: 'examples/01_workspaces_video_image_pipelines.py' },
        notebook: { label: 'Notebook 01 (Smart Split & Long-Tail)', file: 'notebooks/01_classification_long_tail_calibration_sla.ipynb' },
      },
      'pipelines-files': {
        uiPath: 'Sidebar → Data Engine → Pipelines & Files → 4-Stage DAG / Atomic Rename Preview',
        uiGuide: { label: 'UI Guide 02: Pipelines & Safe File Manager', file: 'examples/gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md' },
        pyExample: { label: 'Example 01 (Safe Atomic Rename)', file: 'examples/01_workspaces_video_image_pipelines.py' },
      },
      'dataset-catalog': {
        uiPath: 'Sidebar → Scale → Dataset Catalog → Scan Folder → Filter & Score Quality',
        uiGuide: { label: 'UI Guide 03: Dataset Catalog, VisionVCS, Embeddings & Curation', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 02 (1M+ Catalog & DuckDB)', file: 'examples/02_catalog_duckdb_clip_embeddings.py' },
      },
      'duckdb-analytics-overlays': {
        uiPath: 'Sidebar → Scale → Dataset Catalog → NL-to-SQL Bar & Model A/B Overlay Toggle',
        uiGuide: { label: 'UI Guide 03: DuckDB Cross-Filtering & Overlays', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 02 (DuckDB Facets & NL-to-SQL)', file: 'examples/02_catalog_duckdb_clip_embeddings.py' },
      },
      'formats-lance-httpfs': {
        uiPath: 'Sidebar → Scale → Dataset Catalog → Export Format (VOC/CVAT/TFRecord/OBB/Lance)',
        uiGuide: { label: 'UI Guide 03: Scale Catalog & Lossless Exports', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 04 (8-Format Interop & Lance)', file: 'examples/04_auto_labeling_formats_and_pytorch.py' },
      },
      'dataset-versioning': {
        uiPath: 'Sidebar → Scale → Versioning & VCS → Commit Snapshot / Freeze Release Tag',
        uiGuide: { label: 'UI Guide 03: Versioning & VisionVCS Walkthrough', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 03 (VisionVCS Branch, Diff & Tag)', file: 'examples/03_visionvcs_branching_diff_merge.py' },
      },
      'pipeline-versioning': {
        uiPath: 'Sidebar → Scale → Versioning & VCS → Pipeline DAG Snapshots & Rollback',
        uiGuide: { label: 'UI Guide 03: Dataset & Pipeline Versioning', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 03 (VisionVCS Snapshots)', file: 'examples/03_visionvcs_branching_diff_merge.py' },
      },
      'git-vision-vcs': {
        uiPath: 'Sidebar → Scale → Versioning & VCS → Create Branch → Semantic IoU Diff → 3-Way Merge',
        uiGuide: { label: 'UI Guide 03: Git-Style VisionVCS Walkthrough', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 03 (VisionVCS Branch/Diff/Merge)', file: 'examples/03_visionvcs_branching_diff_merge.py' },
      },
      'embeddings-oneshot': {
        uiPath: 'Sidebar → Scale → Embeddings & 1-Shot → Compute Embeddings → 2D Scatter & Dedup',
        uiGuide: { label: 'UI Guide 03: Embeddings Map & Visual Search', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 02 (Embeddings & Text Search)', file: 'examples/02_catalog_duckdb_clip_embeddings.py' },
      },
      'oneshot-vlm': {
        uiPath: 'Sidebar → Scale → Embeddings & 1-Shot → Draw Exemplar Box → VLM Judge Verify',
        uiGuide: { label: 'UI Guide 03: 1-Shot Exemplar Canvas + VLM Judge', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 04 (Auto-Labeling Registry)', file: 'examples/04_auto_labeling_formats_and_pytorch.py' },
      },
      'curation-post-training': {
        uiPath: 'Sidebar → Scale → Data Curation & SFT → PII Redact → WebDataset Shards',
        uiGuide: { label: 'UI Guide 03: PII Redaction, Shards & SFT', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 06 (PII Redaction & SFT/GRPO/DPO)', file: 'examples/06_sft_rlvr_grpo_dpo_pii_redaction.py' },
      },
      'post-training-sft-rlhf': {
        uiPath: 'Sidebar → Scale → Data Curation & SFT → SFT Hygiene Gate / Blind RLHF Elo Arena / RLVR',
        uiGuide: { label: 'UI Guide 03: SFT, Blind Elo Arena & RLVR', file: 'examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md' },
        pyExample: { label: 'Example 06 (SFT, RLVR/GRPO & DPO)', file: 'examples/06_sft_rlvr_grpo_dpo_pii_redaction.py' },
        notebook: { label: 'Notebook 05 (VLM Schema Audit & PTQ)', file: 'notebooks/05_vlm_sft_schema_audit_ptq_calibration.ipynb' },
      },
      'auto-segment': {
        uiPath: 'Sidebar → AI Studios → Auto Segment → Pick SAM 2 → Click/Box Prompt → Export Polygons',
        uiGuide: { label: 'UI Guide 04: Auto Segment, Auto Depth & Auto Detect', file: 'examples/gui_walkthroughs/04_ai_studios_segment_depth_detect_ui.md' },
        pyExample: { label: 'Example 04 (Foundation Registry & Formats)', file: 'examples/04_auto_labeling_formats_and_pytorch.py' },
        notebook: { label: 'Notebook 03 (Mask Cleanup & Panoptic)', file: 'notebooks/03_segmentation_feather_stitch_morphology_panoptic.ipynb' },
      },
      'auto-depth': {
        uiPath: 'Sidebar → AI Studios → Auto Depth → Depth Anything V2 → 16-bit PNG + Colormap Overlay',
        uiGuide: { label: 'UI Guide 04: Auto Depth Click-by-Click', file: 'examples/gui_walkthroughs/04_ai_studios_segment_depth_detect_ui.md' },
        pyExample: { label: 'Example 04 (Model Registry & Exports)', file: 'examples/04_auto_labeling_formats_and_pytorch.py' },
      },
      'auto-detect': {
        uiPath: 'Sidebar → AI Studios → Auto Detect → Grounding DINO / RT-DETR → Enter Classes → Run',
        uiGuide: { label: 'UI Guide 04: Auto Detect + Guide 01 (End-to-End Detection)', file: 'examples/gui_walkthroughs/04_ai_studios_segment_depth_detect_ui.md' },
        pyExample: { label: 'Example 04 (Auto-Labeling & Exports)', file: 'examples/04_auto_labeling_formats_and_pytorch.py' },
        notebook: { label: 'Notebook 02 (SAHI+WBF, OBB & INT8 PTQ)', file: 'notebooks/02_object_detection_sahi_obb_static_ptq.ipynb' },
      },
      'live-inference': {
        uiPath: 'Sidebar → Operations & Inference → Live Inference & Metrics → Upload ONNX → Run Video',
        uiGuide: { label: 'UI Guide 05: Live Inference, Evaluation & Conversion', file: 'examples/gui_walkthroughs/05_inference_evaluation_conversion_ui.md' },
        pyExample: { label: 'Example 05 (TIDE, Flicker & Parity)', file: 'examples/05_model_evaluation_tide_parity_flicker.py' },
      },
      'model-evaluation': {
        uiPath: 'Sidebar → Operations & Inference → Model Evaluation → Select Model A vs B → Run TIDE & Safe RSI',
        uiGuide: { label: 'UI Guide 05: Model Evaluation & Safe RSI Walkthrough', file: 'examples/gui_walkthroughs/05_inference_evaluation_conversion_ui.md' },
        pyExample: { label: 'Example 05 (TIDE, Slice Regression & Parity)', file: 'examples/05_model_evaluation_tide_parity_flicker.py' },
        notebook: { label: 'Notebook 01 (Calibration & Shadow Mode)', file: 'notebooks/01_classification_long_tail_calibration_sla.ipynb' },
      },
      'conversion-studio': {
        uiPath: 'Sidebar → Operations & Inference → Conversion Studio → Export ONNX / Static INT8 PTQ → Verify Parity',
        uiGuide: { label: 'UI Guide 05: Conversion Studio & Parity Gate', file: 'examples/gui_walkthroughs/05_inference_evaluation_conversion_ui.md' },
        pyExample: { label: 'Example 05 (FP32 vs INT8 Parity Gate)', file: 'examples/05_model_evaluation_tide_parity_flicker.py' },
        notebook: { label: 'Notebook 02 (Static INT8 PTQ)', file: 'notebooks/02_object_detection_sahi_obb_static_ptq.ipynb' },
      },
      'production-blueprint': {
        uiPath: 'Sidebar → Operations & Inference → Model Evaluation & Blueprint Lab (12 Inference Engines)',
        uiGuide: { label: 'UI Guide 01: Full End-to-End Object Detection Loop', file: 'examples/gui_walkthroughs/01_end_to_end_object_detection_ui.md' },
        notebook: { label: 'All 6 Production Blueprint Notebooks', file: 'notebooks/README.md' },
      },
      'team-review-training-plugins': {
        uiPath: 'Sidebar → Operations → Review, Train & Plugins → Approve Queue / Dispatch Trainer / Run Plugin',
        uiGuide: { label: 'UI Guide 06: Team Review, Plugins, Agent & Integrations', file: 'examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md' },
        pyExample: { label: 'Example 07 (Review, Multi-Cam & Plugins)', file: 'examples/07_team_review_multicam_training_plugins.py' },
      },
      'agent-mcp': {
        uiPath: 'Sidebar → Operations → Agent & MCP → Pick Ollama/vLLM/OpenAI/Gemini → Plan → Approve',
        uiGuide: { label: 'UI Guide 06: BYOM Agent & Approval Gate Walkthrough', file: 'examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md' },
        pyExample: { label: 'Example 10 (Agent, MCP & Python SDK)', file: 'examples/10_agent_mcp_byom_and_sdk_parity.py' },
      },
      'integrations-jobs': {
        uiPath: 'Sidebar → Operations → Integrations Hub (S3/Label Studio/MLflow/HF/SQL) & Jobs Gallery',
        uiGuide: { label: 'UI Guide 06: Integrations Hub & Jobs Gallery', file: 'examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md' },
        pyExample: { label: 'Example 09 (All External Integrations)', file: 'examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py' },
      },
      'api-reference': {
        uiPath: 'Live OpenAPI Swagger at /docs · Python SDK (from ocucycle import ...)',
        uiGuide: { label: 'UI Guide 06: Automation, Agent & Integrations', file: 'examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md' },
        pyExample: { label: 'Example 10 (SDK & AsyncOcuCycle)', file: 'examples/10_agent_mcp_byom_and_sdk_parity.py' },
      },
      'sdk-cli-reference': {
        uiPath: 'Terminal (ocucycle / vision) + Python (from ocucycle import OcuCycle, OcuCycleView)',
        uiGuide: { label: 'All 7 Studio UI Walkthroughs', file: 'examples/README.md' },
        pyExample: { label: 'Example 10 (Python SDK & Lazy Views)', file: 'examples/10_agent_mcp_byom_and_sdk_parity.py' },
      },
      'spatial-3d-ray': {
        uiPath: 'Sidebar → 3D Spatial & Ray Cluster → Load .pcd/.mcap → WebGL2 Orbit / Calibration / Ray Dispatch',
        uiGuide: { label: 'UI Guide 07: 3D Spatial LiDAR Lab & Ray Cluster', file: 'examples/gui_walkthroughs/07_3d_spatial_lidar_and_ray_ui.md' },
        pyExample: { label: 'Example 08 (3D LiDAR, MCAP & Ray)', file: 'examples/08_spatial3d_lidar_mcap_and_ray_scale.py' },
        notebook: { label: 'Notebook 06 (LiDAR Calibration & Kalman)', file: 'notebooks/06_3d_lidar_calibration_kalman_shadow_rollout.ipynb' },
      },
      'security-supply-chain': {
        uiPath: 'Studio Header → Team & RBAC · CLI (ocucycle security verify-audit)',
        uiGuide: { label: 'UI Guide 06: Team RBAC & Operations', file: 'examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md' },
        pyExample: { label: 'Example 07 (Team Review & RBAC)', file: 'examples/07_team_review_multicam_training_plugins.py' },
      },
    };

    function buildWalkthroughBanner(docId) {
      const info = DOC_WALKTHROUGH_MAP[docId];
      if (!info) return null;
      const box = document.createElement('div');
      box.className = 'docs-callout note';
      box.style.marginTop = '4px';

      const title = document.createElement('div');
      title.style.fontWeight = '600';
      title.style.marginBottom = '6px';
      title.textContent = 'Hands-On Guide — How to Use This Section in OcuCycle Studio';
      box.appendChild(title);

      if (info.uiPath) {
        const pathLine = document.createElement('div');
        pathLine.style.fontSize = '0.84rem';
        pathLine.style.marginBottom = '8px';
        const strong = document.createElement('strong');
        strong.textContent = 'Where to click in UI: ';
        pathLine.appendChild(strong);
        const code = document.createElement('code');
        code.textContent = info.uiPath;
        pathLine.appendChild(code);
        box.appendChild(pathLine);
      }

      const linksRow = document.createElement('div');
      linksRow.style.display = 'flex';
      linksRow.style.flexWrap = 'wrap';
      linksRow.style.gap = '12px';
      linksRow.style.fontSize = '0.84rem';
      linksRow.style.fontWeight = '600';

      const addLink = (label, href, external) => {
        const a = document.createElement('a');
        a.setAttribute('href', href);
        if (external) {
          a.setAttribute('target', '_blank');
          a.setAttribute('rel', 'noopener noreferrer');
        }
        a.textContent = label;
        linksRow.appendChild(a);
      };

      if (info.uiGuide) {
        addLink(`${info.uiGuide.label} ↗`, `${GH_BLOB}${info.uiGuide.file}`, true);
      }
      if (info.pyExample) {
        addLink(`${info.pyExample.label} ↗`, `${GH_BLOB}${info.pyExample.file}`, true);
      }
      if (info.notebook) {
        addLink(`${info.notebook.label} ↗`, `${GH_BLOB}${info.notebook.file}`, true);
      }
      addLink('All UI Guides & Workflow Picker →', 'resources.html#ui-walkthroughs', false);

      box.appendChild(linksRow);
      return box;
    }

    function selectDoc(id, pushHash = false) {
      const targetId = resolveDocId(id);
      const idx = DOCS.findIndex((d) => d.id === targetId);
      const doc = idx >= 0 ? DOCS[idx] : DOCS[0];
      const realIdx = idx >= 0 ? idx : 0;
      activeDocId = doc.id;

      if (pushHash && window.location.hash !== `#${doc.id}`) {
        history.replaceState(null, '', `#${doc.id}`);
      }
      if (docsMobilePicker) docsMobilePicker.value = doc.id;

      docsBreadcrumb.textContent = `${doc.group} / ${doc.title}`;
      docsTitle.textContent = doc.title;
      docsLead.textContent = doc.lead;
      docsArticle.innerHTML = doc.html;

      const walkthroughBanner = buildWalkthroughBanner(doc.id);
      if (walkthroughBanner) {
        docsArticle.prepend(walkthroughBanner);
      }

      // Wire quick-jump cards inside article
      docsArticle.querySelectorAll('[data-doc-jump]').forEach((el) => {
        el.addEventListener('click', () => selectDoc(el.dataset.docJump, true));
      });

      // Wire 1-click Copy buttons inside article code blocks
      docsArticle.querySelectorAll('[data-copy-code]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const codeEl = btn.closest('.code-card')?.querySelector('code');
          if (codeEl) copyText(codeEl.textContent, 'Copied snippet');
        });
      });

      // Populate right-hand sticky "On this page" TOC using safe DOM nodes (no innerHTML)
      const h2s = Array.from(docsArticle.querySelectorAll('h2[id]'));
      if (docsTocList) {
        docsTocList.textContent = '';
        if (h2s.length) {
          h2s.forEach((h) => {
            const link = document.createElement('a');
            link.setAttribute('href', `#${h.id}`);
            link.textContent = h.textContent || '';
            docsTocList.appendChild(link);
          });
        } else {
          const emptySpan = document.createElement('span');
          emptySpan.style.fontSize = '0.8rem';
          emptySpan.style.color = 'var(--ink-muted)';
          emptySpan.textContent = 'Overview';
          docsTocList.appendChild(emptySpan);
        }
      }

      // Prev / Next pager
      const prevDoc = realIdx > 0 ? DOCS[realIdx - 1] : null;
      const nextDoc = realIdx < DOCS.length - 1 ? DOCS[realIdx + 1] : null;
      docsPager.innerHTML = `
        ${
          prevDoc
            ? `<button type="button" class="docs-pager-btn" data-pager="${prevDoc.id}"><span>← Previous</span><strong>${prevDoc.title}</strong></button>`
            : '<div></div>'
        }
        ${
          nextDoc
            ? `<button type="button" class="docs-pager-btn next" data-pager="${nextDoc.id}"><span>Next →</span><strong>${nextDoc.title}</strong></button>`
            : '<div></div>'
        }
      `;
      docsPager.querySelectorAll('[data-pager]').forEach((b) => {
        b.addEventListener('click', () => selectDoc(b.dataset.pager, true));
      });

      buildSidebar(docsSearchInput ? docsSearchInput.value : '');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    if (docsSearchInput) {
      docsSearchInput.addEventListener('input', () => buildSidebar(docsSearchInput.value));
      document.addEventListener('keydown', (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
          e.preventDefault();
          docsSearchInput.focus();
        }
      });
    }

    const initialHash = window.location.hash.replace('#', '');
    selectDoc(initialHash || DOCS[0].id, false);
    window.addEventListener('hashchange', () => {
      const h = window.location.hash.replace('#', '');
      const resolved = DOC_ALIASES[h] || h;
      if (resolved && DOCS.some((d) => d.id === resolved) && resolved !== activeDocId) {
        selectDoc(resolved, false);
      }
    });
  }
})();

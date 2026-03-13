/* ───────────────────────────────────────────────────────────────
   Globe animation (canvas)
──────────────────────────────────────────────────────────────── */
(function initGlobe() {
  const canvas = document.getElementById('globe');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2, R = 78;
  let angle = 0;

  const MERIDIANS = 10;
  const PARALLELS = 6;
  const DOTS = 60;

  // Fixed random dots on sphere surface
  const dots = Array.from({ length: DOTS }, () => {
    const lat = Math.acos(2 * Math.random() - 1) - Math.PI / 2;
    const lon = Math.random() * Math.PI * 2;
    return { lat, lon };
  });

  function project(lat, lon) {
    const rotLon = lon + angle;
    const x = cx + R * Math.cos(lat) * Math.sin(rotLon);
    const y = cy - R * Math.sin(lat);
    const z = Math.cos(lat) * Math.cos(rotLon); // depth
    return { x, y, z };
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);

    // Glow background
    const grad = ctx.createRadialGradient(cx, cy, R * 0.3, cx, cy, R * 1.1);
    grad.addColorStop(0, 'rgba(14,165,233,0.18)');
    grad.addColorStop(1, 'rgba(14,165,233,0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.2, 0, Math.PI * 2);
    ctx.fill();

    // Outer circle
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(2,132,199,0.85)';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Meridians
    for (let i = 0; i < MERIDIANS; i++) {
      const lon = (i / MERIDIANS) * Math.PI * 2;
      ctx.beginPath();
      let first = true;
      for (let step = 0; step <= 36; step++) {
        const lat = -Math.PI / 2 + (step / 36) * Math.PI;
        const { x, y, z } = project(lat, lon);
        if (first) { ctx.moveTo(x, y); first = false; }
        else ctx.lineTo(x, y);
      }
      // Front-facing lines darker, back-facing lighter
      ctx.strokeStyle = `rgba(2,132,199,0.55)`;
      ctx.lineWidth = 0.9;
      ctx.stroke();
    }

    // Parallels
    for (let i = 1; i < PARALLELS; i++) {
      const lat = -Math.PI / 2 + (i / PARALLELS) * Math.PI;
      ctx.beginPath();
      let first = true;
      for (let step = 0; step <= 48; step++) {
        const lon = (step / 48) * Math.PI * 2;
        const { x, y, z } = project(lat, lon);
        if (first) { ctx.moveTo(x, y); first = false; }
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = 'rgba(2,132,199,0.45)';
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }

    // Dots
    for (const dot of dots) {
      const { x, y, z } = project(dot.lat, dot.lon);
      if (z < 0) continue;
      const alpha = z * 0.9 + 0.25;
      const size = z * 2.2 + 0.8;
      ctx.beginPath();
      ctx.arc(x, y, size, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(2,132,199,${Math.min(alpha, 1)})`;
      ctx.fill();
    }

    angle += 0.008;
    requestAnimationFrame(draw);
  }

  draw();
})();

/* ───────────────────────────────────────────────────────────────
   Cartes flottantes dynamiques
──────────────────────────────────────────────────────────────── */
(function initFloatingCards() {
  const NAMES = [
    { name: 'Martin',    origin: 'Du latin <em>Martinus</em>, dieu de la guerre',        tag: 'Nom de famille' },
    { name: 'Marie',     origin: 'De l\'hébreu <em>Myriam</em>, bien-aimée',             tag: 'Prénom'         },
    { name: 'Dupont',    origin: 'Habitant <em>du pont</em>, origine toponymique',       tag: 'Toponymie'      },
    { name: 'Jean',      origin: 'Du grec <em>Iōannēs</em>, Dieu est miséricordieux',   tag: 'Prénom'         },
    { name: 'Bernard',   origin: 'Du germanique <em>bern</em> (ours) + <em>hard</em>',  tag: 'Nom de famille' },
    { name: 'Sophie',    origin: 'Du grec <em>sophía</em>, sagesse',                     tag: 'Prénom'         },
    { name: 'Leblanc',   origin: 'Sobriquet : teint clair ou cheveux blonds',            tag: 'Surnom'         },
    { name: 'Pierre',    origin: 'Du grec <em>Pétros</em>, la pierre',                  tag: 'Prénom'         },
    { name: 'Moreau',    origin: 'Du latin <em>maurus</em>, teint brun',                tag: 'Nom de famille' },
    { name: 'Isabelle',  origin: 'Forme ibérique d\'<em>Élisabeth</em>, serment de Dieu', tag: 'Prénom'       },
    { name: 'Laurent',   origin: 'Du latin <em>Laurentius</em>, laurier',               tag: 'Nom de famille' },
    { name: 'Claire',    origin: 'Du latin <em>clara</em>, illustre, lumineuse',        tag: 'Prénom'         },
    { name: 'Petit',     origin: 'Sobriquet désignant une personne de petite taille',   tag: 'Surnom'         },
    { name: 'Antoine',   origin: 'Du latin <em>Antonius</em>, famille romaine',         tag: 'Prénom'         },
    { name: 'Lefebvre',  origin: 'Du latin <em>faber</em>, artisan forgeron',           tag: 'Métier'         },
    { name: 'Camille',   origin: 'Du latin <em>camillus</em>, servant du culte',        tag: 'Prénom'         },
    { name: 'Rousseau',  origin: 'Sobriquet : personne rousse ou aux cheveux roux',     tag: 'Surnom'         },
    { name: 'Thomas',    origin: 'De l\'araméen <em>tôm</em>, jumeau',                  tag: 'Prénom'         },
    { name: 'Garnier',   origin: 'Du germanique <em>warin</em>, protéger + hari, armée', tag: 'Nom de famille'},
    { name: 'Élise',     origin: 'Contraction d\'<em>Élisabeth</em>, serment de Dieu',  tag: 'Prénom'         },
  ];

  // 4 slots de cartes
  const slots = [
    document.querySelector('.fc-1'),
    document.querySelector('.fc-2'),
    document.querySelector('.fc-3'),
    document.querySelector('.fc-4'),
  ].filter(Boolean);

  if (!slots.length) return;

  // Initialiser chaque slot avec un index différent
  const state = slots.map((_, i) => i % NAMES.length);

  function setCard(slot, idx) {
    const d = NAMES[idx];
    slot.querySelector('.fc-name').textContent    = d.name;
    slot.querySelector('.fc-origin').innerHTML    = d.origin;
    slot.querySelector('.fc-tag').textContent     = d.tag;
  }

  // Affichage initial
  slots.forEach((slot, i) => setCard(slot, state[i]));

  // Rotation aléatoire : chaque carte change après un délai aléatoire entre 2.5s et 5s
  function scheduleNext(slot, i) {
    const delay = 2500 + Math.random() * 2500; // entre 2.5s et 5s

    setTimeout(() => {
      // Fade out
      slot.classList.add('card-exit');

      setTimeout(() => {
        // Choisir un nom aléatoire non déjà affiché
        const used = state.map((s, j) => j !== i ? NAMES[s].name : null).filter(Boolean);
        let next;
        do {
          next = Math.floor(Math.random() * NAMES.length);
        } while (used.includes(NAMES[next].name) || next === state[i]);
        state[i] = next;
        setCard(slot, state[i]);

        // Fade in
        slot.classList.remove('card-exit');
        slot.classList.add('card-enter');
        setTimeout(() => slot.classList.remove('card-enter'), 500);

        // Planifier le prochain changement
        scheduleNext(slot, i);
      }, 400);
    }, delay);
  }

  slots.forEach((slot, i) => scheduleNext(slot, i));
})();

/* ───────────────────────────────────────────────────────────────
   CTA hero → focus automatique sur le champ nom
──────────────────────────────────────────────────────────────── */
document.querySelector('.hero-cta')?.addEventListener('click', (e) => {
  e.preventDefault();
  document.getElementById('search').scrollIntoView({ behavior: 'smooth', block: 'center' });
  setTimeout(() => document.getElementById('nom').focus(), 600);
});

/* ───────────────────────────────────────────────────────────────
   Enter key shortcut
──────────────────────────────────────────────────────────────── */
document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (document.activeElement.id === 'nom' || document.activeElement.id === 'prenom')) {
    search();
  }
});

/* ───────────────────────────────────────────────────────────────
   UI helpers
──────────────────────────────────────────────────────────────── */
function show(id) { document.getElementById(id).classList.remove('hidden'); }
function hide(id) { document.getElementById(id).classList.add('hidden'); }
function setText(id, text) { document.getElementById(id).textContent = text; }
function setHtml(id, html) { document.getElementById(id).innerHTML = html; }

function showError(msg) {
  setText('error-msg', msg);
  show('error-msg');
}

function clearError() { hide('error-msg'); }

function setBtnLoading(loading) {
  const btn = document.getElementById('search-btn');
  btn.disabled = loading;
  btn.querySelector('.btn-text').textContent = loading ? 'Recherche…' : 'Rechercher';
  btn.querySelector('.btn-icon').textContent = loading ? '' : '→';
}

/* ───────────────────────────────────────────────────────────────
   Card rendering
──────────────────────────────────────────────────────────────── */
function createCard(data, type) {
  const card = document.createElement('div');
  card.className = 'card';

  const variantsHtml = data.variants && data.variants.length > 0
    ? `<div class="card-variants">${data.variants.map(v => `<span class="variant-tag">${escHtml(v)}</span>`).join('')}</div>`
    : '';

  card.innerHTML = `
    <div class="card-header">
      <div class="card-query">${escHtml(toTitleCase(data.query))}</div>
    </div>
    <div class="card-description">${escHtml(data.description)}</div>
    ${variantsHtml}
  `;

  return card;
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function toTitleCase(str) {
  return str.replace(/\w\S*/g, w => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase());
}

/* ───────────────────────────────────────────────────────────────
   SSE streaming
──────────────────────────────────────────────────────────────── */
async function startStream(prompt) {
  const synthWrap = document.getElementById('synthesis-wrap');
  const synthText = document.getElementById('synthesis');
  const cursor = document.getElementById('cursor');

  synthText.textContent = '';
  synthWrap.classList.remove('hidden');
  cursor.classList.remove('hidden');

  try {
    const res = await fetch('/api/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt }),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split('\n');
      buffer = lines.pop(); // keep incomplete last line

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const data = line.slice(6).trim();
        if (data === '[DONE]') {
          cursor.classList.add('hidden');
          return;
        }
        try {
          const obj = JSON.parse(data);
          if (obj.text) synthText.textContent += obj.text;
        } catch {}
      }
    }
  } catch (err) {
    cursor.classList.add('hidden');
    synthText.textContent += '\n[Erreur de streaming]';
    console.error(err);
  }
  cursor.classList.add('hidden');
}

/* ───────────────────────────────────────────────────────────────
   Main search
──────────────────────────────────────────────────────────────── */
async function search() {
  const nom    = document.getElementById('nom').value.trim();
  const prenom = document.getElementById('prenom').value.trim();

  if (!nom && !prenom) {
    showError('Veuillez saisir au moins un nom de famille ou un prénom.');
    return;
  }

  clearError();
  hide('results');
  setBtnLoading(true);
  show('loading');

  try {
    const res = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ nom, prenom }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Erreur serveur (${res.status})`);
    }

    const data = await res.json();

    // Render cards
    const cardsEl = document.getElementById('cards');
    cardsEl.innerHTML = '';

    if (data.nom) {
      const card = createCard(data.nom, 'nom');
      const label = document.createElement('div');
      label.style.cssText = 'font-size:0.7rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--text-muted);margin-bottom:0.5rem;font-weight:500;';
      label.textContent = 'Nom de famille';
      const wrap = document.createElement('div');
      wrap.appendChild(label);
      wrap.appendChild(card);
      cardsEl.appendChild(wrap);
    }

    if (data.prenom) {
      const card = createCard(data.prenom, 'prenom');
      const label = document.createElement('div');
      label.style.cssText = 'font-size:0.7rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--text-muted);margin-bottom:0.5rem;font-weight:500;';
      label.textContent = 'Prénom';
      const wrap = document.createElement('div');
      wrap.appendChild(label);
      wrap.appendChild(card);
      cardsEl.appendChild(wrap);
    }

    show('results');

    // Scroll automatique vers les résultats
    document.getElementById('results').scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Start streaming synthesis
    if (data.prompt) {
      await startStream(data.prompt);
      // Scroll vers la synthèse une fois qu'elle commence à apparaître
      document.getElementById('synthesis-wrap').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

  } catch (err) {
    showError(err.message || 'Une erreur est survenue.');
  } finally {
    hide('loading');
    setBtnLoading(false);
  }
}

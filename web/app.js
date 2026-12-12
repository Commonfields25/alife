// Client web d'A-Life : affiche les images envoyées par le serveur et lui transmet les actions du joueur.
const $ = id => document.getElementById(id);
const cv = $('view'), ctx = cv.getContext('2d');
const TOOLS = [['FOOD', 'Nourriture', 10, 'F'], ['RAIN', 'Pluie', 10, '1'], ['PREDATOR', 'Renards', 15, 'P'],
               ['DROUGHT', 'Sécheresse', 15, '2'], ['FIRE', 'Incendie', 20, '3'], ['DINO', 'Dinos', 25, 'D'],
               ['PLAGUE', 'Épidémie', 25, '4'], ['METEOR', 'Météore', 30, 'M']];
const KEYS = {f: 'FOOD', m: 'METEOR', p: 'PREDATOR', d: 'DINO', '1': 'RAIN', '2': 'DROUGHT', '3': 'FIRE', '4': 'PLAGUE'};
const GLOBAL = {' ': 'PAUSE', '+': 'FASTER', '-': 'SLOWER', t: 'WARP', s: 'SAVE', l: 'LOAD', r: 'RESET', n: 'SCENARIO', o: 'NEXTMAP', v: 'TIMELAPSE',
                i: 'POSSESS', b: 'SPONSOR', c: 'MAP', Tab: 'SWITCH', e: 'GATHER', g: 'STASH', h: 'EAT', u: 'MATE', k: 'PARTIE', x: 'TUTO SKIP',
                '5': 'CRAFT lance', '6': 'CRAFT manteau', '7': 'CRAFT gourde', '8': 'CRAFT sac', '9': 'CRAFT baume', a: 'FLY', y: 'HEAL'};
const CLS = ['Lapins', 'Renards', 'Dinos'], CLSRGB = ['#96c8ff', '#ff9650', '#c878ff'];
const pops = c => [c[0] + c[3], c[1], c[2]];        // trois types affichés : les omnivores comptent avec les lapins
const INPUTS = ['Manger', '', '', 'Herbiv.', '', '', 'Carniv.', '', '', 'Dinos', '', '', 'Eau', '', '', 'Én.', 'Sf', 'Alt', 'Br', '1'];
let ws, hdr = null, img = null, mouse = null, drag = null, held = {};
let lastStep = 0, lastDeath = '', lastHover = 0;
const seenFloats = new Set();
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const send = s => { if (ws && ws.readyState === 1) ws.send(s); };
const isChar = () => hdr && hdr.possess;
const hungry = () => (hdr.sensors || []).includes('faim');   // seuil unique, côté serveur (HUNGRY_E)

// ── Barre des pouvoirs (mode dieu) et boutons à commande fixe
$('tools').innerHTML = TOOLS.map(t => `<button data-t="${t[0]}" data-cost="${t[2]}" title="Clic, puis clic sur la carte (clic droit annule) · touche ${t[3]} : sous la souris">` +
  `${t[1]}<small>${t[2]}</small></button>`).join('');
document.querySelectorAll('[data-t]').forEach(b => b.onclick = () => arm(b.dataset.t));
// Nouveau monde, Charger, Scénario demandent un second clic (le serveur l'annonce) : le menu reste ouvert pour le faire
const CONFIRM = ['RESET', 'LOAD', 'SCENARIO', 'NEXTMAP'];
document.querySelectorAll('[data-c]').forEach(b => b.onclick = () => { send(b.dataset.c); if (!CONFIRM.includes(b.dataset.c)) closeMenus(); });

// ── Menu Partie, aide, pseudo
const closeMenus = () => { $('menu').classList.remove('open'); $('help').style.display = 'none'; };
$('menu-btn').onclick = ev => { ev.stopPropagation(); $('menu').classList.toggle('open'); };
$('help-btn').onclick = () => { $('help').style.display = 'block'; $('menu').classList.remove('open'); };
$('help').textContent = `J affiche ou masque les panneaux (espèces, populations, cerveau, fabrication) ; ? cette aide.

Tu arrives incarné dans un membre de ta lignée (8 lapins). Gros boutons en bas : Incarner/Dieu, S'accoupler, Cri, Manne, Pluie (en dieu).
Souris : clic au sol = y aller (l'herbe se broute toute seule) · clic sur une créature compatible = s'accoupler à l'arrivée,
  sur une autre = la poursuivre (l'infobulle dit ce que fera le clic) · clic droit = annuler, rien d'autre · Tab = membre suivant
  clic gauche maintenu = elle suit la souris · glisser au clic droit = regarder autour (la vue revient au relâcher) · molette = zoom · X masque le guide.
Arrivée, sans clic ni touche pendant 2 s, ta créature se débrouille seule (elle broute et fuit) : inutile de la nourrir à la main ; un clic te rend la main.
À ta mort, tu continues aussitôt dans le membre de ta lignée le plus proche. Récolter est toujours là ; la fabrication apparaît au camp.

Deux modes : en DIEU, tu observes et lances des pouvoirs ; en PERSONNAGE, tu incarnes une créature.
Touche I (ou le bouton en bas) pour passer de l'un à l'autre.

Dieu : clic sur un membre de ta lignée = l'incarner · clic sur une autre créature = la suivre
  glisser (clic droit ou gauche) = déplacer la vue · molette = zoom vers la souris
  Pouvoirs : clic sur un bouton en bas, puis sur la carte (cercle = zone d'effet ; clic droit ou Échap annule)
  ou F M P D 1 2 3 4 = pouvoir directement sous la souris (ils coûtent du mana) · Échap lâcher
Personnage : clic sur la carte = y aller (repère au sol) · flèches = aller vers le nord, le sud, l'est, l'ouest
  Espace = cri d'alerte : les membres de ta lignée proches fuient dans ta direction (recharge 5 s)
  Flèche autour de ta créature : verte = herbe, rouge = par où fuir le prédateur, bleu glacé = sortie du blizzard. Renard entouré de rouge = il a flairé une proie. Trois exceptions aux règles : ta créature vire 50 % plus vite qu'une sauvage (pour qu'elle réponde à la souris) ; une morsure lui retire au plus 40 % de ses PV, puis elle a 3 s de répit pour fuir (une sauvage peut mourir d'un coup) ; en partie, à l'annonce d'une crise, les membres de ta lignée se replient vers ton camp pendant les 10 s de préavis.
  U choisir un partenaire, puis clic dessus (ou 1 2 3) : ta créature le rejoint et s'accouple à l'arrivée
  Les pouvoirs se lancent en dieu ; seule la Manne se lance aussi incarné, à tes pieds. Ta lignée a un halo à ta couleur.
  E récolter · G établir le camp, puis y déposer le sac
  Butin : chaque mort laisse un objet qui scintille (30 s) ; ta créature le ramasse en passant dessus, sans clic ;
  déposé au camp, il compte comme pierre (crâne, dentier, minerai, glaçon), bois (braise), peau (coquille) ou herbe médicinale (glande, œil)
  H manger de la viande · 5 6 7 8 fabriquer lance, manteau, gourde, sac (au camp)
  9 fabriquer un baume (au camp : 2 herbes médicinales, récoltées en forêt ou en prairie, et 1 fibre) · Y soigner (+50 PV)
  A décoller / atterrir, si ta créature a des ailes. En vol : on passe l'eau et la montagne, mais on ne mange, ne boit
  ni ne s'accouple ; seul un volant peut attaquer un volant. Énergie basse : atterrissage forcé.
Partout : Espace pause · + / − vitesse · T warp · S sauver · L charger · N scénario · V timelapse · C carte · R nouveau monde
Quête « L'Odyssée de la Lignée » : 4 actes, suis la balise dorée ; K nouvelle partie (bilan et Rejouer à la fin). Survie libre : serveur lancé avec --libre.`;
addEventListener('click', ev => { if (!$('menu').contains(ev.target) && ev.target !== $('menu-btn')) $('menu').classList.remove('open'); });
let saved = ''; try { saved = localStorage.getItem('alife-name') || ''; } catch (e) {}
$('name').value = saved;
$('name').onchange = () => { const n = $('name').value.trim(); if (n) { send('NAME ' + n); try { localStorage.setItem('alife-name', n); } catch (e) {} } };

// ── Connexion
let scale = 3;
function hello() {
  // Agrandissement entier : chaque pixel du serveur devient un carré net de scale x scale pixels à l'écran
  scale = Math.max(2, Math.ceil(innerWidth / 640));
  const hudH = document.body.classList.contains('panels') ? 0 : 44;
  send(`HELLO WEB ${Math.floor(innerWidth / scale)} ${Math.floor((innerHeight - hudH) / scale)}`);
}
function connect() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { hello(); if ($('name').value.trim()) send('NAME ' + $('name').value.trim()); };
  ws.onclose = () => { $('top').textContent = 'Connexion perdue, nouvelle tentative…'; setTimeout(connect, 2000); };
  ws.onmessage = ev => {
    if (typeof ev.data === 'string') return;
    const n = new DataView(ev.data).getUint32(0, true);
    hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(ev.data, 4, n)));
    draw(new Uint8Array(ev.data, 4 + n)); panels();
  };
}
function draw(rgb) {
  const w = hdr.w, h = hdr.h;
  if (rgb.length !== w * h * 3) return;
  if (cv.width !== w || cv.height !== h) {
    cv.width = w; cv.height = h; img = null;
    cv.style.width = w * scale + 'px'; cv.style.height = h * scale + 'px';
    cv.style.top = document.body.classList.contains('panels') ? '50%' : `calc(50% - 22px)`;
  }
  if (!img) img = ctx.createImageData(w, h);
  const out = img.data;
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) { out[j] = rgb[i]; out[j + 1] = rgb[i + 1]; out[j + 2] = rgb[i + 2]; out[j + 3] = 255; }
  ctx.putImageData(img, 0, 0);
}

// ── Panneaux
function panels() {
  const t = hdr.t;
  document.body.classList.toggle('is-char', !!hdr.possess);
  $('top').textContent = `Gén. ${t.gen} · ${CLS.map((c, i) => c + ' ' + pops(t.counts)[i]).join(' · ')} · ${t.eggs} œufs · ${t.when} · ${hdr.where}` +
    ` · ${hdr.map ? hdr.map.name + ' · ' : ''}${hdr.scenario} · ${t.sps} pas/s${t.gpu ? ' · ' + t.gpu : ''}`;
  hover(); mapCard(hdr.map); mode(); phud(); guide(); others(); character(); floats(); marks(); tooltip(); death(); hud();
}
// Carte en cours, dans le menu : miniature nette (ou dé pour la genèse au hasard), nom, description, modificateurs
function mapCard(m) {
  if (!m || mapCard.id === m.id) return;
  mapCard.id = m.id;
  $('map-thumb').style.display = m.thumb ? '' : 'none';
  if (m.thumb) $('map-thumb').src = m.thumb + '?v=' + Date.now();
  $('map-dice').style.display = m.thumb ? 'none' : '';
  $('map-name').textContent = m.name;
  $('map-desc').textContent = m.description;
  const mods = Object.entries(m.mods).map(([k, v]) => `${k} ×${v}`).join(' · ');
  $('map-mods').textContent = mods || 'règles standard';
}
// Partenaires proposés (ou la cible) : étiquette « numéro · trait apporté », à la couleur du trait, collée à la créature
function marks() {
  document.querySelectorAll('#floats .mark').forEach(el => el.remove());
  const sx = hdr.w / hdr.vw, lod = sx < 2.2 ? 1 : sx < 4.4 ? 2 : 4;      // même niveau de détail que le serveur
  if (sx < 2.2) return;                                                     // vue d'ensemble : pas de sprites, pas d'étiquettes
  for (const m of hdr.marks || []) {
    const [x, y] = toScreen(m.x, m.y), el = document.createElement('div');
    el.className = 'mark'; el.textContent = m.t; el.style.color = `rgb(${m.c})`;
    el.style.left = (x + 3 * lod * scale) + 'px'; el.style.top = (y - 10 * lod * scale) + 'px';   // à droite du chiffre dessiné
    $('floats').appendChild(el);
  }
}
// Ligne d'état et touches du mode en cours, façon terminal
const bar = (v, max, n = 8) => '█'.repeat(Math.round(Math.max(0, Math.min(1, v / max)) * n)).padEnd(n, '░');
const key = (k, label) => `<span class="k">${k}</span> ${label}`;
function hud() {
  if (document.body.classList.contains('panels')) return;
  const t = hdr.t, name = hdr.follow ? esc(hdr.follow.split('  ')[0].replace(/ \(.*\)$/, '')) : '';
  const pop = CLS.map((c, i) => c + ' ' + pops(t.counts)[i]).join(' · ');
  let l1, l2;
  if (hdr.partie) {                         // en partie : une seule ligne courte, le dernier message ; le reste est dans le HUD
    const felt = (hdr.sensors || []).length ? '<span class="low">' + esc(hdr.sensors.join('  ')) + '</span>   ' : '';
    $('hud-1').innerHTML = felt + esc(hdr.mating || hdr.msg); $('hud-2').innerHTML = '';
    return;
  }
  if (hdr.possess) {
    const c = hdr.char, v = c.vit || {energy: 0, energy_max: 1, water: 0, hp: 0, hp_max: 1, z: 0};
    const used = Object.values(c.carry).reduce((a, b) => a + b, 0), lowE = hungry(), lowW = v.water < 25;
    l1 = `<b>PERSONNAGE</b> ${name}   ${hdr.mating ? '<span class="ok">' + esc(hdr.mating) + '</span>' : esc(hdr.msg)}` +
      `   ${(hdr.sensors || []).length ? '<span class="low">' + esc(hdr.sensors.join('  ')) + '</span>   ' : ''}<span class="${lowE ? 'low' : ''}">énergie ${bar(v.energy, v.energy_max)} ${v.energy}</span>` +
      `   <span class="${lowW ? 'low' : ''}">eau ${bar(v.water, 100)} ${v.water} %</span>` +
      `   <span class="${v.hp < 0.3 * v.hp_max ? 'low' : ''}">PV ${bar(v.hp, v.hp_max)} ${v.hp}</span>` +
      `${v.z ? '   en vol, altitude ' + v.z + ' %' : ''}   sac ${used}/${c.cap}`;
    l2 = [key('clic', 'aller / rejoindre'), key('clic maintenu', 'marcher vers la souris'), key('clic droit', 'annuler · glisser : regarder'), key('molette', 'zoom'),
          ...(hdr.choosing ? [key('1 2 3', 'choisir')] : []), key('Tab', 'membre suivant'), key('J', 'panneaux'), key('?', 'aide')].join('  ');
  } else {
    l1 = `<b>DIEU</b> ${name ? 'suit ' + name : ''}   ${esc(hdr.msg)}   mana ${bar(hdr.mana, 100)} ${hdr.mana}   ${pop}   ${esc(t.when)}`;
    l2 = [key('clic', 'incarner (ta lignée) / suivre'), key('clic droit', 'annuler'), key('glisser', 'vue'), key('molette', 'zoom'), key('Tab', 'membre suivant'),
          key('2 3 4 P D M', 'autres pouvoirs, sous la souris'), key('Espace', 'pause'), key('+−', 'vitesse'), key('J', 'panneaux'), key('?', 'aide')].join('  ');
  }
  $('hud-1').innerHTML = l1; $('hud-2').innerHTML = l2;
}
function mode() {
  const name = hdr.follow ? hdr.follow.split('  ')[0].replace(/ \(.*\)$/, '') : '';
  $('mode-name').textContent = hdr.possess ? 'PERSONNAGE' : 'DIEU';
  $('mode-who').textContent = hdr.possess ? name : (name ? 'suit ' + name : 'observe le monde');
  $('mode-switch').textContent = hdr.possess ? 'Redevenir dieu' : 'Incarner';
  $('mode-switch').title = hdr.possess ? 'Touche I : rendre la main à son cerveau' :
    'Touche I : incarner la créature suivie, ou la plus proche du centre';
}
// ── Barre d'actions à la souris (vue épurée) ; en partie, chiffres et bandeau d'alerte en plus
//    commande, touche, nom, mana, icône, rayon d'effet (unités du monde) pour l'aperçu au sol
const POWERS = [['FOOD', 'F', 'Manne', 10, '🌾', 10], ['RAIN', '1', 'Pluie', 10, '🌧', 14], ['METEOR', 'M', 'Météore', 30, '☄', 11],
                ['PLAGUE', '4', 'Épidémie', 25, '🦠', 12], ['DROUGHT', '2', 'Sécheresse', 15, '☀', 14], ['FIRE', '3', 'Incendie', 20, '🔥', 3],
                ['PREDATOR', 'P', 'Renards', 15, '🦊', 4], ['DINO', 'D', 'Dinos', 25, '🦖', 4]];
const PARTIE_POWERS = ['FOOD', 'RAIN', 'METEOR', 'PLAGUE'];
const RADIUS = Object.fromEntries(POWERS.map(p => [p[0], p[5]]));
let lastBar = '', armed = null;            // pouvoir choisi dans la barre, en attente d'un clic sur la carte
function arm(c) { armed = armed === c ? null : c; lastBar = ''; aim();
  document.querySelectorAll('[data-t]').forEach(b => b.classList.toggle('on', b.dataset.t === armed)); }
function phud() {
  const p = hdr.partie;
  document.body.classList.toggle('partie', !!p);
  if (p) {
    $('ph-stats').innerHTML = p.n === undefined ? '' :
      `<div><b>${p.n}</b><span>lignée</span></div>` + (p.left ? `<div><b>${p.left}</b><span>restant</span></div>` : '') +
      `<div><b>${hdr.mana}</b><span>mana</span></div>` +
      (p.fur !== undefined ? `<div><b>${p.fur} %</b><span>fourrure (départ ${p.fur0} %)</span></div>` : '');
    const a = p.alert;
    $('ph-alert').className = a ? 'on ' + a.kind : '';
    if (a) { $('ph-alert-text').textContent = a.text; $('ph-alert-bar').firstChild.style.width = (Math.max(0, Math.min(1, a.frac)) * 100) + '%'; }
  }
  const e = p && p.end, key = e ? e.title + e.lines.join() : '';
  if ($('ph-end').dataset.k !== key) {                 // écran de fin : redessiné seulement quand le bilan change
    $('ph-end').dataset.k = key;
    $('ph-end').className = 'panel' + (e ? ' on' + (e.won ? ' won' : '') : '');
    if (e) { $('ph-end').querySelector('h2').textContent = e.title;
      $('ph-end').querySelector('ul').replaceChildren(...e.lines.map(t => Object.assign(document.createElement('li'), {textContent: t}))); }
  }
  if (hdr.possess && armed) arm(null);
  // Boutons : le corps quand on est incarné, les pouvoirs en dieu (I passe de l'un à l'autre)
  const btn = (c, k, label, extra = '', cls = '', off = false) =>
    `<button data-a="${c}" class="${cls}" ${off ? 'disabled' : ''}><kbd>${k}</kbd>${label}${extra}</button>`;
  // Survie libre : 5 gros boutons, toujours les mêmes ; Récolter dès qu'on est incarné, la fabrication quand on est au camp
  const ch = hdr.char, food = POWERS.find(x => x[0] === 'FOOD'), rain = POWERS.find(x => x[0] === 'RAIN'), big = !p;
  // Le corps : Récolter, Camp, Manger, Soigner, et la fabrication au camp (en partie aussi : l'acte 1 les demande)
  const body = hdr.possess && ch ? btn('GATHER', 'E', 'Récolter', hdr.hint ? `<small>${esc(hdr.hint)}</small>` : '') +
                           (ch.camp ? btn('STASH', 'G', 'Déposer') + btn('EAT', 'H', 'Manger') + btn('HEAL', 'Y', '✚ Soigner')
                                    : btn('STASH', 'G', '⛺ Construire le camp')) +
                           (ch.near ? ch.items.map((it, k) => it[3] ? btn('CRAFT ' + it[0], 5 + k, esc(it[1])) : '').join('') : '') : '';
  const help = btn('HELP', '?', 'Aide');
  const bar = big
    ? btn('POSSESS', 'I', hdr.possess ? '✦ Dieu' : '🐇 Incarner', '', 'big') +
      btn('MATE', 'U', hdr.choosing ? 'Clique un partenaire' : '♥ S\'accoupler', '', 'big' + (hdr.choosing ? ' on' : ''), !hdr.possess) +
      btn('CRY', 'Espace', '📣 Cri', '', 'big', !hdr.possess) +
      btn('FOOD', 'F', `<span class="ico">${food[4]}</span>Manne`, `<small>${food[3]} mana</small>`, 'big' + (armed === 'FOOD' ? ' on' : ''), hdr.mana < food[3]) +
      btn('RAIN', '1', `<span class="ico">${rain[4]}</span>Pluie`, `<small>${rain[3]} mana · en dieu</small>`, 'big' + (armed === 'RAIN' ? ' on' : ''), hdr.possess || hdr.mana < rain[3]) +
      (hdr.possess && ch && ch.vit && ch.vit.wing ? btn('FLY', 'A', ch.vit.z ? '🪶 Atterrir' : '🪶 Décoller') : '') +
      body + (hdr.mating ? btn('UNFOLLOW', 'Échap', 'Annuler') : '') + help
    : hdr.possess
    ? btn('POSSESS', 'I', '✦ Mode Dieu') + btn('MATE', 'U', hdr.choosing ? 'Clique un partenaire' : '♥ S\'accoupler', '', hdr.choosing ? 'on' : '') +
      (hdr.mating ? btn('UNFOLLOW', 'Échap', 'Annuler') : '') + btn('CRY', 'Espace', '📣 Cri d\'alerte') +
      (hdr.char && hdr.char.vit && hdr.char.vit.wing ? btn('FLY', 'A', hdr.char.vit.z ? '🪶 Atterrir' : '🪶 Décoller') : '') +
      body + help
    : btn('POSSESS', 'I', '🐇 Créature') + POWERS.filter(x => !p || PARTIE_POWERS.includes(x[0])).map(([c, k, l, cost, icon]) =>
        btn(c, k, `<span class="ico">${icon}</span>${l}`, `<small>${cost} mana</small>`, armed === c ? 'on' : '', hdr.mana < cost)).join('') +
      help + `<div class="mana" title="Mana ${hdr.mana}"><i style="width:${hdr.mana}%"></i></div>`;
  if (bar !== lastBar) { $('ph-bar').innerHTML = bar; lastBar = bar; }
}
$('ph-bar').onclick = ev => {
  const b = ev.target.closest('button');
  if (!b || b.disabled) return;
  if (b.dataset.a === 'HELP') { const h = $('help'); h.style.display = h.style.display === 'block' ? 'none' : 'block'; return; }
  if (RADIUS[b.dataset.a] !== undefined && !isChar()) arm(b.dataset.a);   // dieu : on vise, puis clic ; incarné : à ses pieds
  else send(b.dataset.a);
};
$('ph-end').querySelector('button').onclick = () => send('PARTIE');
// Aperçu au sol du pouvoir armé : un cercle de la taille de sa zone d'effet, sous la souris
function aim() {
  const el = $('aim'), c = armed;
  if (!c || !mouse || !hdr || hdr.possess) { el.style.display = 'none'; return; }
  const r = cv.getBoundingClientRect(), d = 2 * RADIUS[c] * hdr.w / hdr.vw * r.width / hdr.w;
  Object.assign(el.style, {display: 'block', width: d + 'px', height: d + 'px', left: mouse.clientX + 'px', top: mouse.clientY + 'px'});
  el.className = c === 'METEOR' || c === 'FIRE' || c === 'PLAGUE' || c === 'DROUGHT' ? 'harm' : '';
}

function guide() {
  if (hdr.partie) { $('guide').style.display = 'none'; return; }
  const g = hdr.tuto;
  $('guide').style.display = g ? 'block' : 'none';
  if (!g) return;
  $('guide-step').textContent = `Étape ${g.step} sur ${g.total}`;
  $('guide-text').textContent = g.text;
  $('guide-bar').firstChild.style.width = ((g.step - 1) / g.total * 100) + '%';
  if (lastStep && g.step !== lastStep) { const el = $('guide'); el.classList.remove('done'); void el.offsetWidth; el.classList.add('done'); }
  lastStep = g.step;
}
function others() {
  $('players').innerHTML = hdr.players.map(p => `<div class="row"><span class="sw" style="background:rgb(${p[1]})"></span>` +
    `${esc(p[0])}${p[3] === hdr.me ? ' (toi)' : ''}<span class="num">lignée ${p[2]}</span></div>`).join('');
  const ids = new Set(hdr.species.map(s => s.id)), depth = s => { let d = 0, p = s.parent, g = 0;
    while (ids.has(p) && g++ < 8) { d++; p = hdr.species.find(x => x.id === p).parent; } return d; };
  const kids = id => hdr.species.filter(s => s.parent === id), order = [];
  const walk = s => { order.push(s); kids(s.id).forEach(walk); };
  hdr.species.filter(s => !ids.has(s.parent)).forEach(walk);
  $('nsp').textContent = '(' + hdr.n_species + ')';
  $('species').innerHTML = order.map(s => `<div class="row" style="padding-left:${depth(s) * 10}px" title="née il y a ${s.age} pas">` +
    `<span class="sw" style="background:rgb(${s.rgb})"></span>${esc(s.name)}<span class="num">${s.n}</span></div>`).join('');
  $('mana').firstChild.style.width = hdr.mana + '%';
  document.querySelectorAll('[data-cost]').forEach(b => b.disabled = hdr.mana < +b.dataset.cost);
  $('tag').textContent = hdr.tag + (hdr.timelapse ? ' ● timelapse' : '');
  $('chal').textContent = `${hdr.chal} (${hdr.chal_p[0]}/${hdr.chal_p[1]})`;
  $('msg').textContent = hdr.msg;
  $('follow').textContent = hdr.follow || 'Clique sur une créature pour la suivre.';
  $('follow').className = hdr.follow ? '' : 'dim';
  history(); brain();
}
function character() {
  if (!hdr.possess) return;
  const c = hdr.char, list = o => Object.entries(o).filter(e => e[1]).map(e => e[1] + ' ' + e[0]).join(', ');
  const used = Object.values(c.carry).reduce((a, b) => a + b, 0);
  if (c.vit) {
    const e = c.vit.energy / c.vit.energy_max * 100, w = c.vit.water;
    $('energy').firstChild.style.width = e + '%'; $('energy').classList.toggle('low', hungry());
    $('water').firstChild.style.width = w + '%'; $('water').classList.toggle('low', w < 25);
    $('vit-text').textContent = `énergie ${c.vit.energy} · eau ${w} % · PV ${c.vit.hp}/${c.vit.hp_max}` +
      (c.vit.z ? ` · en vol, altitude ${c.vit.z} %` : '') + (c.vit.sick ? ' · malade' : '') +
      (hungry() ? ' · affamée : mange (H) ou broute' : '') + (w < 25 ? ' · assoiffée : rejoins l\'eau' : '');
  }
  $('bag-bar').firstChild.style.width = Math.min(100, used / c.cap * 100) + '%';
  $('bag-bar').classList.toggle('full', used >= c.cap);
  $('bag-list').textContent = `${used} / ${c.cap}` + (used ? ' : ' + list(c.carry) : ' : vide');
  $('camp').innerHTML = c.camp ? (c.near ? '<span style="color:#78e6a0">Tu y es.</span> ' : `<span class="dim">à (${c.camp.map(Math.round).join(', ')})</span> `) +
    esc(list(c.stock) || 'réserve vide') : '<span class="dim">aucun : appuie sur G pour l\'établir ici</span>';
  const have = r => (c.stock[r] || 0) + (c.carry[r] || 0);
  const html = c.items.map(([key, name, lvl, cost, effect], k) => `<div class="item" title="${esc(effect)} par niveau">` +
    `<button data-k="${key}" ${!cost || !c.near ? 'disabled' : ''}>${esc(name)} ${lvl}${cost ? ' → ' + (lvl + 1) : ''}<kbd>${5 + k}</kbd></button>` +
    `<span class="cost">${cost ? Object.entries(cost).map(([r, n]) => `<span class="${have(r) >= n ? 'ok' : 'ko'}">${have(r)}/${n} ${r}</span>`).join(' · ') : 'niveau max'}</span></div>`).join('');
  if ($('items').dataset.h !== html) {
    $('items').dataset.h = html; $('items').innerHTML = html;
    document.querySelectorAll('[data-k]').forEach(b => b.onclick = () => send('CRAFT ' + b.dataset.k));
  }
  $('hint').textContent = hdr.hint ? '· ici : ' + hdr.hint : '· rien ici';
  $('gather').classList.toggle('ready', !!hdr.hint);
}

// ── Textes flottants : placés au point du monde où l'action a eu lieu
function toScreen(x, y) {
  const r = cv.getBoundingClientRect(), sx = hdr.w / hdr.vw, [W, H] = hdr.world;
  const dx = ((x - hdr.cam[0]) % W + W * 1.5) % W - W / 2, dy = ((y - hdr.cam[1]) % H + H * 1.5) % H - H / 2;
  return [r.left + (hdr.w / 2 + dx * sx) * r.width / hdr.w, r.top + (hdr.h / 2 + dy * sx) * r.height / hdr.h];
}
function floats() {
  for (const f of hdr.floats) {
    if (seenFloats.has(f.id)) continue;
    seenFloats.add(f.id);
    const [x, y] = toScreen(f.x, f.y), el = document.createElement('div');
    el.className = 'float'; el.textContent = f.t; el.style.color = `rgb(${f.c})`;
    el.style.left = x + 'px'; el.style.top = (y - 18 - (f.id % 3) * 16) + 'px';   // décalés pour ne pas s'empiler
    $('floats').appendChild(el); setTimeout(() => el.remove(), 1700);
  }
  if (seenFloats.size > 500) seenFloats.clear();
}

// ── Infobulle au survol d'une créature
// Ce que fera le clic gauche sur la créature survolée (le serveur vise la même créature pour l'infobulle et pour le clic)
function clickHint(h) {
  if (h[0].startsWith('Œuf')) return '';
  if (armed) return 'lancer ' + POWERS.find(p => p[0] === armed)[2] + ' ici';
  if (!hdr.possess) return h.includes('de ta lignée') ? 'l\'incarner' : 'la suivre';
  if (h[0].endsWith('(toi)')) return '';
  return hdr.choosing ? 'choisir ce partenaire' : 'la rejoindre : accouplement si compatible, sinon poursuite';
}
function tooltip() {
  const tip = $('tip');
  if (!hdr.hover || !mouse || drag) { tip.style.display = 'none'; return; }
  const h = hdr.hover, act = clickHint(h);
  tip.innerHTML = `<b>${esc(h[0])}</b><br>` + h.slice(1).map(esc).join('<br>') + (act ? `<br><kbd>clic</kbd> ${act}` : '');
  tip.style.display = 'block';
  tip.style.left = Math.min(mouse.clientX + 16, innerWidth - tip.offsetWidth - 8) + 'px';
  tip.style.top = Math.min(mouse.clientY + 16, innerHeight - tip.offsetHeight - 8) + 'px';
}

// ── Écran de mort du personnage
function death() {
  const d = hdr.death, key = d ? JSON.stringify(d) : '';
  $('death').classList.toggle('open', !!d);
  if (!d || key === lastDeath) { lastDeath = key; return; }
  lastDeath = key;
  const list = o => Object.entries(o).map(e => e[1] + ' ' + e[0]).join(', ');
  $('death-cause').textContent = d.cause;
  $('death-lost').textContent = Object.keys(d.lost).length ? 'Perdu : le contenu du sac (' + list(d.lost) + ').' : 'Ton sac était vide : rien de perdu.';
  const kept = [d.camp ? 'ton camp' : null, Object.keys(d.stock).length ? 'ta réserve (' + list(d.stock) + ')' : null,
                Object.keys(d.items).length ? 'tes objets (' + Object.entries(d.items).map(e => e[0] + ' ' + e[1]).join(', ') + ')' : null].filter(Boolean);
  $('death-kept').textContent = kept.length ? 'Conservé : ' + kept.join(', ') + '.' : 'Tu n\'avais encore rien construit.';
  $('death-options').innerHTML = d.options.length ? '<span class="dim">Continuer avec :</span>' + d.options.map(o =>
    `<button class="${o.mine ? 'mine' : ''}" data-r="${o.id}">${esc(o.label)} <span class="dim">· ${o.mine ? 'de ta lignée · ' : ''}à ${o.dist} m</span></button>`).join('')
    : '<span class="dim">Aucune créature disponible pour le moment.</span>';
  document.querySelectorAll('[data-r]').forEach(b => b.onclick = () => send('REINCARNATE ' + b.dataset.r));
}

function history() {
  const c = $('hist'), g = c.getContext('2d'), H = hdr.hist; g.clearRect(0, 0, c.width, c.height);
  if (!H.length) return;
  const H3 = H.map(pops);
  for (let k = 0; k < 3; k++) {
    const top = Math.max(1, ...H3.map(r => r[k])); g.strokeStyle = CLSRGB[k]; g.lineWidth = 1.5; g.beginPath();
    H3.forEach((r, i) => { const x = 2 + i * (c.width - 4) / Math.max(1, H.length - 1), y = c.height - 3 - r[k] / top * (c.height - 8);
      i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke();
  }
}
function brain() {
  const c = $('brain'), g = c.getContext('2d'), b = hdr.brain; g.clearRect(0, 0, c.width, c.height);
  c.style.display = b ? 'block' : 'none';
  if (!b) return;
  const col = v => v >= 0 ? `rgba(120,230,160,${Math.min(1, Math.abs(v))})` : `rgba(255,120,120,${Math.min(1, Math.abs(v))})`;
  g.font = '9px system-ui'; g.fillStyle = '#8a93a8'; g.fillText('Capteurs', 0, 9); g.fillText('Mémoire / couche cachée', 0, 79); g.fillText('Actions', 0, 127);
  const sx = c.width / b.x.length;          // 20 capteurs sur la largeur du cadre
  b.x.forEach((v, i) => { g.fillStyle = '#1c2230'; g.fillRect(i * sx, 14, sx - 2, 40); g.fillStyle = col(v);
    const h = Math.min(1, Math.abs(v)) * 20; g.fillRect(i * sx, v >= 0 ? 34 - h : 34, sx - 2, h);
    if (INPUTS[i]) { g.save(); g.translate(i * sx + 2, 64); g.fillStyle = '#8a93a8'; g.fillText(INPUTS[i].slice(0, 6), 0, 0); g.restore(); } });
  b.h.forEach((v, i) => { g.fillStyle = col(v); g.fillRect(i * 14, 84, 12, 28); });
  [['Rotation', b.o[0]], ['Poussée', b.o[1]], ['Altitude', b.o[2]]].forEach((o, i) => { g.fillStyle = '#1c2230'; g.fillRect(i * 78, 132, 74, 12);
    g.fillStyle = col(o[1]); const w = Math.abs(o[1]) * 37; g.fillRect(i * 78 + (o[1] >= 0 ? 37 : 37 - w), 132, w, 12);
    g.fillStyle = '#cdd6f4'; g.fillText(o[0], i * 78 + 3, 141); });
}

// ── Souris. Clic gauche : incarné, aller au point (ou choisir un partenaire) ; dieu, pouvoir armé, sinon incarner
//    un membre de sa lignée (ou suivre une autre créature). Glisser (droit ou gauche) : déplacer la vue, en dieu.
function world(ev) {
  const r = cv.getBoundingClientRect(), px = (ev.clientX - r.left) * hdr.w / r.width, py = (ev.clientY - r.top) * hdr.h / r.height, sx = hdr.w / hdr.vw;
  return [(hdr.cam[0] + (px - hdr.w / 2) / sx).toFixed(2), (hdr.cam[1] + (py - hdr.h / 2) / sx).toFixed(2)];
}
cv.oncontextmenu = ev => ev.preventDefault();
cv.onmousedown = ev => {
  if (ev.button !== 0 && ev.button !== 2) return;
  drag = {x: ev.clientX, y: ev.clientY, moved: false, button: ev.button, t: performance.now()};
  if (ev.button === 0 && isChar()) drag.timer = setInterval(() => {      // incarné, bouton gauche maintenu : elle suit la souris
    if (drag && mouse && hdr && performance.now() - drag.t > 200) { drag.walk = true; send('WALK ' + world(mouse).join(' ')); }
  }, 150);
};
function hover() { if (hdr && mouse && !drag && performance.now() - lastHover > 120) { lastHover = performance.now(); send('HOVER ' + world(mouse).join(' ')); } }
cv.onmousemove = ev => {
  mouse = ev; aim(); hover();
  if (!drag || !hdr || drag.timer) return;                        // marche à la souris : la vue reste sur la créature
  const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y; if (!drag.moved && Math.hypot(dx, dy) < 5) return;
  const k = hdr.vw / cv.getBoundingClientRect().width; send(`PAN ${(-dx * k).toFixed(2)} ${(-dy * k).toFixed(2)}`);
  Object.assign(drag, {x: ev.clientX, y: ev.clientY, moved: true});
};
cv.onmouseup = ev => {
  const d = drag; drag = null;
  if (d && d.timer) clearInterval(d.timer);
  if (d && d.walk) return;
  if (d && d.moved && isChar()) send('RECENTER');
  if (!d || d.moved || !hdr) return;
  const at = world(ev).join(' ');
  if (d.button === 2) { if (armed) arm(null); else send('CANCEL'); return; }   // clic droit : annule le pouvoir armé, sinon la
                                                                                // marche ou l'accouplement en cours ; jamais plus
  if (isChar()) send('CLICK ' + at);
  else if (armed) { send(`${armed} ${at}`); arm(null); }
  else send('CLICK ' + at);
};
cv.onmouseleave = () => { if (drag && drag.timer) clearInterval(drag.timer); if (drag && drag.moved && isChar()) send('RECENTER'); drag = null; mouse = null; send('HOVER nan nan'); $('tip').style.display = 'none'; aim(); };
cv.onwheel = ev => { ev.preventDefault(); if (hdr) send(`ZOOM ${ev.deltaY > 0 ? 1.15 : 0.87} ${world(ev).join(' ')}`); };

// ── Clavier
const ARROWS = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
// Incarné : direction absolue (haut = nord, diagonales comprises) ; la créature s'y tourne d'elle-même
function ctrl() {
  const dx = (held.ArrowRight ? 1 : 0) - (held.ArrowLeft ? 1 : 0), dy = (held.ArrowDown ? 1 : 0) - (held.ArrowUp ? 1 : 0);
  send(`STEER ${dx} ${dy}`);
}
addEventListener('blur', () => { if (Object.keys(held).length) { held = {}; if (isChar()) ctrl(); } });   // fenêtre quittée : on s'arrête
addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT') return;
  const k = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
  if (k === 'j') { document.body.classList.toggle('panels'); img = null; cv.width = 0; hello(); return; }
  if (k === '?') { const h = $('help'); h.style.display = h.style.display === 'block' ? 'none' : 'block'; return; }
  if (k === 'Escape' && armed) { arm(null); return; }
  if (k === ' ' && isChar()) { ev.preventDefault(); send('CRY'); return; }     // incarné : Espace = cri d'alerte (pause en dieu)
  if (k === 'Escape') { if ($('menu').classList.contains('open') || $('help').style.display === 'block') closeMenus(); else send('UNFOLLOW'); return; }
  if (ARROWS[k]) { ev.preventDefault(); if (isChar()) { if (!held[k]) { held[k] = 1; ctrl(); } } else send('MOVE ' + ARROWS[k].join(' ')); }
  else if (KEYS[k]) send(KEYS[k] + (mouse && hdr ? ' ' + world(mouse).join(' ') : ''));
  else if (GLOBAL[k]) { ev.preventDefault(); send(GLOBAL[k]); }
});
addEventListener('keyup', ev => { if (ARROWS[ev.key] && held[ev.key]) { delete held[ev.key]; if (isChar()) ctrl(); } });
addEventListener('resize', hello);
connect();

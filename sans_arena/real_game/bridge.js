// Frame-stepping bridge for the Bad Time Simulator C2 export, rev a1732fc ONLY.
// Minified runtime member names below were found by inspection of that build:
//   r.p[i].d          instance list of object type i      r.p[i].Am  instance-var sids (own + family)
//   inst.x/.y/.width/.height/.opacity/.visible             inst.m     angle (radians)
//   inst.Nb/.Ob       hotspot as fraction of width/height  inst.hb    instance-variable values
//   inst.Aa()         update bbox -> inst.Qa {left,top,right,bottom}
//   inst.xa.name / inst.C   current animation name / frame index (Sprites only)
//   inst.L            behaviour instances (CustomMovement: .xb/.yb = dx/dy px/s)                 r.Bb.Z     game clock (s)   r.Rg tick count
//   r.vp(name,null).of()/.he(v)  read / write a global variable
//   r.mb(true, tMs, true)  run exactly one engine tick at wall time tMs (we feed 1/60 s steps)
//   keyboard.qg[keyCode]   held-key table read by InputManagement -> VPad
(() => {
  const r = cr_getC2Runtime();
  const HP_BIG = 1000000;
  const REAL_HP = 92;  // LV19 max HP in the real fight
  const hpBase = () => (st.realHp ? REAL_HP : HP_BIG);
  // Hazard / arena types logged with full geometry every frame.
  const LOGGED = ['PlayerHeart', 'PlayerHitbox', 'CombatZone', 'CombatZoneBorder',
    'BoneH', 'BoneV', 'BoneStabH', 'BoneStabV', 'BoneStabWarn',
    'GasterBlaster', 'GasterBlast1', 'GasterBlast2', 'GasterBlast3', 'GasterBlastHit',
    'Platform1', 'Platform2', 'MenuBoneBottom', 'MenuBoneLeft', 'HeartShard'];
  const KEYS = [[], [38], [40], [37], [39], [37, 38], [39, 38], [37, 40], [39, 40]];
  const rnd = (v, q) => Math.round(v * q) / q;
  const sidKey = n => BigInt(Math.round(n)).toString();

  const st = {meta: null, tick: 0, enabled: false, rng: 1, events: [], endTick: null,
              keyboard: null, heart: null, varNames: {}, plainTypes: [], lastCounts: null, action: 0};

  const originalTrigger = r.trigger;
  r.trigger = function (condition, instance, name, ...rest) {
    if (st.enabled && condition === sc.prototype.c.Ui) {
      if (name === 'endattack' && st.endTick === null) {
        st.endTick = st.tick;
        st.events.push({tick: st.tick, kind: 'endattack'});
      }
      if (name === 'damageplayer') {
        const p0 = {value: 0, Kg(v) { this.value = v; }, H(v) { this.value = v; }};
        const p1 = {value: 0, Kg(v) { this.value = v; }, H(v) { this.value = v; }};
        sc.prototype.g.Gt.call(instance, p0, 0);
        sc.prototype.g.Gt.call(instance, p1, 1);
        // Real-game HP (92 at LV19) from the huge-HP run: KR drains only while HP > 1, so the real HP is
        // max(1, 92 - lost so far). A direct hit that takes it to 0 or below is where the real game ends.
        const realHp = st.realHp ? gv('HP') : Math.max(1, REAL_HP - (HP_BIG - gv('HP')));
        if (st.died === null && realHp - p0.value <= 0) st.died = st.tick;
        st.events.push({tick: st.tick, kind: 'damage', damage: p0.value, karma: p1.value});
      }
    }
    // syncRnd: the script's RND command draws from its own stream, so slam directions do not depend on how many
    // random numbers the screen shake used before (the simulator cannot model that). Off by default.
    if (st.enabled && st.syncRnd && condition === sc.prototype.c.Ui && name === 'rnd') {
      st.inRnd = true;
      try { return originalTrigger.call(this, condition, instance, name, ...rest); } finally { st.inRnd = false; }
    }
    return originalTrigger.call(this, condition, instance, name, ...rest);
  };

  // SansFont vars: Name, Voice, FullText, EndFunc, Interactive, CurrentChar, T, Timeout
  function waitingText() {
    for (const i of r.p[st.meta.types.SansFont].d) {
      const v = i.hb;
      if (i.visible && v[4] && v[2] && v[5] >= v[2].length) return true;
    }
    return false;
  }
  // Find an event variable anywhere (globals and static locals, e.g. WebGLSpeech).
  function findVar(name) {
    const g = r.vp(name, null);
    if (g) return g;
    const seen = new Set();
    const walk = list => {
      for (const ev of list || []) {
        if (!ev || seen.has(ev)) continue;
        seen.add(ev);
        if (ev.name === name && typeof ev.he === 'function' && typeof ev.of === 'function') return ev;
        const f = walk(ev.Uc);
        if (f) return f;
      }
      return null;
    };
    for (const sheet of r.Ud) { const f = walk(sheet.Ee); if (f) return f; }
    return null;
  }
  const gv = n => r.vp(n, null).of();
  const sv = (n, v) => r.vp(n, null).he(v);

  function columns(name) {
    return ['uid', 'x', 'y', 'w', 'h', 'angle', 'opacity', 'visible', 'hotx', 'hoty', 'anim', 'frame',
            ...st.varNames[name]];
  }

  function row(inst, name) {
    const anim = inst.xa ? inst.xa.name : null;
    const frame = inst.xa ? inst.C : null;
    let deg = inst.m * 180 / Math.PI;
    deg = ((deg % 360) + 360) % 360;
    const vars = (inst.hb || []).map(v => typeof v === 'number' ? rnd(v, 1000) : v);
    return [inst.uid, rnd(inst.x, 10), rnd(inst.y, 10), rnd(inst.width, 10), rnd(inst.height, 10),
            rnd(deg, 10), rnd(inst.opacity, 100), inst.visible ? 1 : 0, rnd(inst.Nb, 1000), rnd(inst.Ob, 1000),
            anim, frame, ...vars];
  }

  function snapshot() {
    const T = st.meta.types;
    const h = st.heart;
    const cz = r.p[T.CombatZone].d[0];
    const beh = h.L && h.L[0];
    const objs = {};
    for (const name of LOGGED) {
      if (name === 'PlayerHeart' || name === 'CombatZone') continue;
      const list = r.p[T[name]].d;
      if (list.length) objs[name] = list.map(i => row(i, name));
    }
    // Instance counts of every other plain object type; only changes are reported.
    const counts = {};
    for (const [name, idx] of st.plainTypes) counts[name] = r.p[idx].d.length;
    if (st.lastCounts) {
      const changed = {};
      for (const k in counts) if (counts[k] !== st.lastCounts[k]) changed[k] = counts[k];
      if (Object.keys(changed).length) st.events.push({tick: st.tick, kind: 'counts', counts: changed});
    }
    st.lastCounts = counts;
    let gdeg = ((h.m * 180 / Math.PI) % 360 + 360) % 360;
    return {
      tick: st.tick, clock: rnd(r.Bb.Z, 1e6), action: st.action,
      hp_lost: rnd(hpBase() - gv('HP'), 1000), kr: rnd(gv('KR'), 1000),
      heart: {x: rnd(h.x, 10), y: rnd(h.y, 10), mode: h.hb[0], angle: rnd(gdeg, 10),
              slammed: h.hb[1] ? 1 : 0, visible: h.visible ? 1 : 0,
              dx: beh ? rnd(beh.xb, 10) : null, dy: beh ? rnd(beh.yb, 10) : null},
      zone: cz ? [rnd(cz.x, 10), rnd(cz.y, 10), rnd(cz.x + cz.width, 10), rnd(cz.y + cz.height, 10)] : null,
      zone_target: cz ? cz.hb.slice(0, 4) : null,
      objs,
    };
  }

  window.realBridge = {
    init(meta) {
      st.meta = meta;
      const famNames = new Set(Object.keys(meta.families));
      for (const [name, idx] of Object.entries(meta.types)) {
        const ty = r.p[idx];
        st.varNames[name] = (ty.Am || []).map(s => meta.var_sids[sidKey(s)] || ('var_' + sidKey(s)));
        if (!famNames.has(name) && !LOGGED.includes(name) && ty.d) st.plainTypes.push([name, idx]);
      }
      return true;
    },
    // realHp: play with the real 92 HP (true HP bar, a death ends the run; for videos). Default: huge HP.
    begin(attack, seed, autoConfirm = true, realHp = false, syncRnd = false) {
      st.realHp = !!realHp; st.syncRnd = !!syncRnd; st.inRnd = false;
      st.autoConfirm = autoConfirm; st.zPrev = false;
      const T = st.meta.types;
      st.enabled = false; st.tick = 0; st.died = null; st.events = []; st.endTick = null; st.lastCounts = null; st.action = 0;
      st.rng = ((seed ^ 0x9e3779b9) >>> 0) || 1;
      const xs = k => { let s = st[k]; s ^= s << 13; s ^= s >>> 17; s ^= s << 5; st[k] = s >>> 0; return st[k] / 4294967296; };
      st.rng2 = (((seed + 0x51ed27) ^ 0x9e3779b9) >>> 0) || 1;   // other draws (shake, Sans's face) when syncRnd
      Math.random = () => xs(st.syncRnd && !st.inRnd ? 'rng2' : 'rng');
      cr_setSuspended(true);
      for (const name of ['Bb', 'oe']) { r[name].Il = 0; r[name].y = 0; r[name].Vk = 0; r[name].Z = 0; }
      r.dk = 10000; r.yf = 10000; r.Rg = 0; r.kf = 0; r.Mj = 0;
      sv('SimulatorMode', 2); sv('SingleAttack', attack);
      // Non-terminating damage: huge HP and MaxHP; the game's own logic still subtracts damage and KR.
      sv('MaxHP', hpBase()); sv('HP', hpBase()); sv('KR', 0); sv('KR_T', 0);
      // Headless Edge runs without WebGL, so on layout start the game would show Sans's
      // "your browser doesn't support webGL" speech (static local WebGLSpeech==0). Pretend it was
      // already shown; otherwise dismissing it restarts the battle flow mid-attack.
      const webgl = findVar('WebGLSpeech');
      if (!webgl) throw new Error('WebGLSpeech variable not found');
      webgl.he(1);
      // Static local in Battle: game clock of the last hit (drives the invincibility window). It survives
      // begin()'s clock reset, so a reused page would start the next fight invincible. Fresh value is 0.
      const ldt = findVar('LastDamageTime');
      if (!ldt) throw new Error('LastDamageTime variable not found');
      ldt.he(0);
      r.ep(r.Nm.BattleScreen);
      c2_callFunction('StartAttack', []);
      st.keyboard = r.p[T.Keyboard].d[0];
      st.heart = r.p[T.PlayerHeart].d[0];
      st.keyboard.qg.fill(false);
      r.p[T.VPad].d[0].hb.fill(0);
      r.mb(true, 10000, true);   // resolve zero-delay commands; no positive time elapses
      if (gv('HP') !== hpBase()) sv('HP', hpBase());
      st.enabled = true;
      const cols = {};
      for (const n of LOGGED) if (n !== 'PlayerHeart' && n !== 'CombatZone') cols[n] = columns(n);
      const first = snapshot();
      return {first, columns: cols, var_names: st.varNames, other_counts: st.lastCounts};
    },
    // Advance len(actions) engine frames (1/60 s each); action k is held during frame k.
    frames(actions, record = true) {
      const out = [];
      for (const a of actions) {
        if (!Number.isInteger(a) || a < 0 || a > 8) throw new Error('Illegal action ' + a);
        st.action = a;
        st.keyboard.qg.fill(false);
        for (const k of KEYS[a]) st.keyboard.qg[k] = true;
        // Auto-confirm: tap Z (one-frame press, edge-triggered in InputManagement) when Sans's
        // interactive speech bubble has finished typing. Policies have no confirm key.
        const pressZ = st.autoConfirm && !st.zPrev && waitingText();
        if (pressZ) { st.keyboard.qg[90] = true; st.events.push({tick: st.tick + 1, kind: 'confirm'}); }
        st.zPrev = pressZ;
        st.tick++;
        r.mb(true, 10000 + st.tick * 1000 / 60, true);
        if (record) out.push(snapshot());
        if (st.endTick !== null) break;
      }
      const ev = st.events; st.events = [];
      return {frames: out, events: ev, ended: st.endTick !== null, endTick: st.endTick, rng: st.rng};
    },
    // ---- lean interface for the engine farm (farm.py): no per-frame snapshot, only what the agent sees.
    // Same rounding and geometry as snapshot() + play.objects(), done here instead of in Python.
    initLean(kinds) {
      st.lean = [];
      for (const name of LOGGED) {
        if (!(name in kinds)) continue;
        const vn = st.varNames[name];
        st.lean.push([name, st.meta.types[name], kinds[name], vn.indexOf('Damage'), vn.indexOf('Color')]);
      }
      st.kBeam = kinds['GasterBlastHit'];
      return st.lean.length;
    },
    lean() {
      const T = st.meta.types, h = st.heart, cz = r.p[T.CombatZone].d[0], beh = h.L && h.L[0];
      const o = [];
      const D2R = Math.PI / 180;
      for (const [name, ti, kind, di, ci] of st.lean) {
        for (const i of r.p[ti].d) {
          const x = rnd(i.x, 10), y = rnd(i.y, 10), w = rnd(i.width, 10), hh = rnd(i.height, 10);
          let deg = i.m * 180 / Math.PI;
          deg = rnd(((deg % 360) + 360) % 360, 10);
          const a = deg * D2R, hx = rnd(i.Nb, 1000), hy = rnd(i.Ob, 1000);
          const lx = (0.5 - hx) * w, ly = (0.5 - hy) * hh;
          const v = i.hb || [];
          const num = k => (k >= 0 && typeof v[k] === 'number') ? rnd(v[k], 1000) : 0;
          const dmg = num(di), col = Math.trunc(num(ci));
          o.push(i.uid, kind, x + Math.cos(a) * lx - Math.sin(a) * ly, y + Math.sin(a) * lx + Math.cos(a) * ly,
                 Math.abs(w) / 2, Math.abs(hh) / 2, a, col, dmg > 0 ? 1 : 0, kind === st.kBeam ? (dmg > 0 ? 1 : 0) : 1);
        }
      }
      const gdeg = rnd(((h.m * 180 / Math.PI) % 360 + 360) % 360, 10);
      return {h: [rnd(h.x, 10), rnd(h.y, 10), beh ? rnd(beh.xb, 10) : 0, beh ? rnd(beh.yb, 10) : 0, h.hb[0], gdeg,
                  h.hb[1] ? 1 : 0],
              z: cz ? [rnd(cz.x, 10), rnd(cz.y, 10), rnd(cz.x + cz.width, 10), rnd(cz.y + cz.height, 10)] : [0, 0, 0, 0],
              o, tick: st.tick};
    },
    // One agent decision: hold action a for 2 frames, then read what is on screen.
    step(a) {
      const res = this.frames([a, a], false);
      const out = this.lean();
      out.hits = res.events.filter(e => e.kind === 'damage').length;
      out.ended = res.ended;
      out.died = st.died; out.hp_lost = rnd(hpBase() - gv('HP'), 1000); out.kr = rnd(gv('KR'), 1000);
      return out;
    },
    startLean(attack, seed, realHp = false, syncRnd = false) { this.begin(attack, seed, true, realHp, syncRnd); return this.lean(); },
    clock() { return {tick: st.tick, clock: r.Bb.Z, engineTicks: r.Rg}; },
    rawHeart() { const h = st.heart, b = h.L && h.L[0]; const T = st.meta.types, bt = T.CombatZoneBorder; return {x: h.x, y: h.y, w: h.width, hgt: h.height, ddt: r.dt, dt: r.Bb ? r.Bb.Z : null, border: bt !== undefined ? r.p[bt].d.map(i => [i.x, i.y, i.width, i.height]) : 'none', types: Object.keys(T).filter(n => /Zone|Border/.test(n)), beh: b ? Object.keys(b).filter(k => typeof b[k] === 'number').map(k => [k, b[k]]) : []}; },
    heartBehaviourKeys() { const b = st.heart.L[0]; return Object.keys(b).filter(k => typeof b[k] !== 'function')
      .map(k => [k, typeof b[k] === 'object' ? 'obj' : b[k]]); },
  };
})();

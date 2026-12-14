import h5wasm from 'https://cdn.jsdelivr.net/npm/h5wasm@0.10.1/dist/esm/hdf5_hl.js';
import { install_plugins } from 'https://cdn.jsdelivr.net/npm/h5wasm-plugins@0.3.0/index.mjs';

let mod, hitsF, sensorF, depoF, corrF, optF, maxTime, nEvents, nVolumes, nPlanes;
// The edep-sim step files of the run, in source_index order; an entry's steps
// are entry source_event_idx of stepFs[source_index], selected by step_deposit.
// Their track ids (truth) are in the mctruth files truthFs, per step in Geant4
// order with steps/step_row, the step's row in the step file.
let stepFs = [], truthFs = [];
let hasOptical = false;
let isPixel = false;     // pixel vs wire readout
let numPy = 0, numPz = 0; // pixel grid dimensions (config pixel_shape)
let velocityMmUs = 0;    // config velocity_cm_us
let volAnodes = [];      // x_anode per volume in mm
let volDriftDirs = [];   // drift direction per volume (config drift_direction)
const WIRE_LABELS = ['U', 'V', 'Y'];
const PIXEL_LABELS = ['Y-T', 'Z-T', 'Y-Z'];

function readAttr(grp, name) {
  const a = grp.attrs[name];
  if (!a) return undefined;
  const v = a.value;
  return typeof v === 'bigint' ? Number(v) : v;
}

// Entry group name of entry idx.
function entryKey(idx) {
  return 'entry_' + String(idx).padStart(6, '0');
}

// Per-entry cells of one hits plane, flattened: volume group id, charge and the
// coordinates in `coords` (e.g. ['wire', 'time']): cell = group_center_<c> of
// its block + offset_<c>; charge = integer charge times its scale_factor. The
// hits file numbers its blocks per plane; `corrPlane` (the corr file's plane)
// gives each block's volume group, as in step_deposit.
function decodeHitsPlane(g, corrPlane, coords) {
  const grpIds = Int32Array.from(corrPlane.get('group').value);
  const grpSz = new Uint16Array(g.get('group_sizes').value);
  const nG = grpSz.length;
  if (grpIds.length !== nG) throw new Error('corr and hits disagree on a plane\'s groups');
  let nEnt = 0; for (let i = 0; i < nG; i++) nEnt += grpSz[i];
  const centers = coords.map(c => new Int16Array(g.get('group_center_' + c).value));
  const offsets = coords.map(c => g.get('offset_' + c).value);
  const out = coords.map(() => new Int32Array(nEnt));
  const gid = new Int32Array(nEnt), ch = new Float32Array(nEnt);
  const qDs = g.get('charge');
  const q = qDs.value, scale = readAttr(qDs, 'scale_factor');
  let s = 0;
  for (let i = 0; i < nG; i++) {
    const sz = grpSz[i];
    for (let j = 0; j < sz; j++) {
      for (let c = 0; c < coords.length; c++) out[c][s + j] = centers[c][i] + offsets[c][s + j];
      gid[s + j] = grpIds[i];
      ch[s + j] = q[s + j] * scale;
    }
    s += sz;
  }
  return { coords: out, gid, ch, n: nEnt };
}

function mountUrl(url, wasmName) {
  const xhr = new XMLHttpRequest();
  xhr.open('HEAD', url, false);
  xhr.send();
  const fileSize = parseInt(xhr.getResponseHeader('Content-Length'));
  if (!fileSize || fileSize <= 0) throw new Error('Cannot get size for ' + url);
  const node = mod.FS.createFile('/', wasmName, {}, true, false);
  node.usedBytes = fileSize;
  Object.defineProperty(node, 'size', { get: () => fileSize });
  let cache = null, cacheStart = 0, cacheEnd = 0;
  const BLOCK = 1024 * 1024;
  node.stream_ops = {
    read(s, buf, off, len, pos) {
      if (cache && pos >= cacheStart && pos + len <= cacheEnd) {
        const co = pos - cacheStart;
        for (let i = 0; i < len; i++) buf[off + i] = cache[co + i];
        return len;
      }
      const fetchEnd = Math.min(pos + Math.max(len, BLOCK), fileSize) - 1;
      const r = new XMLHttpRequest();
      r.open('GET', url, false);
      r.responseType = 'arraybuffer';
      r.setRequestHeader('Range', 'bytes=' + pos + '-' + fetchEnd);
      r.send();
      cache = new Uint8Array(r.response);
      cacheStart = pos;
      cacheEnd = pos + cache.length;
      const n = Math.min(len, cache.length);
      for (let i = 0; i < n; i++) buf[off + i] = cache[i];
      return n;
    },
    llseek(s, off, w) { return w === 1 ? s.position + off : w === 2 ? fileSize + off : off; },
  };
}

function aggregateDisplay(pk, ch, mod2) {
  // mod2 = second dimension size (maxTime for wire/Y-T/Z-T, numPz for Y-Z)
  const n = pk.length, idx = Array.from({length: n}, (_, i) => i);
  idx.sort((a, b) => pk[a] - pk[b]);
  const uPk = [], uCh = [];
  let cur = -1, sum = 0;
  for (const i of idx) {
    if (pk[i] !== cur) { if (cur >= 0) { uPk.push(cur); uCh.push(sum); } cur = pk[i]; sum = 0; }
    sum += ch[i];
  }
  if (cur >= 0) { uPk.push(cur); uCh.push(sum); }
  const nd = uPk.length;
  const w = new Int32Array(nd), t = new Int32Array(nd), c = new Float32Array(nd);
  for (let i = 0; i < nd; i++) { w[i] = Math.floor(uPk[i] / mod2); t[i] = uPk[i] % mod2; c[i] = uCh[i]; }
  return { w, t, c, n: nd };
}

// One volume's steps, gathered from the edep-sim step columns by step_deposit's
// step_index; groups from its group column (1-based, as in corr).
function volumeFromStepDeposit(vg, step) {
  const di = new Uint32Array(vg.get('step_index').value);
  const n = di.length;
  const pos = new Float32Array(n * 3), de = new Float32Array(n);
  const tids = new Int32Array(n), t0 = new Float32Array(n), charge = new Float32Array(n);
  const q = vg.get('charge').value;
  let si = 0;
  for (let i = 0; i < n; i++) {
    si += di[i];
    pos[i * 3] = step.pos[si * 3]; pos[i * 3 + 1] = step.pos[si * 3 + 1]; pos[i * 3 + 2] = step.pos[si * 3 + 2];
    de[i] = step.de[si]; tids[i] = step.tid[si]; t0[i] = step.t[si] / 1000;  // ns -> us
    charge[i] = q[i];
  }
  const gids = Int32Array.from(vg.get('group').value);
  return { n, pos, de, tids, t0, charge, gids };
}

function decodeEvent(idx) {
  const key = entryKey(idx);
  const sEvt = depoF.get(key);
  const cEvt = hitsF.get(key);
  const srcIdx = readAttr(sEvt, 'source_event_idx');
  const nVol = readAttr(sEvt, 'n_volumes');
  const srcFile = readAttr(sEvt, 'source_index');
  const e = stepFs[srcFile].get(entryKey(srcIdx));
  // track id of each step-file row, from mctruth (Geant4 order + step_row)
  const ms = truthFs[srcFile].get(entryKey(srcIdx) + '/steps');
  const g4Tid = ms.get('track_id').value, stepRow = ms.get('step_row').value;
  const tid = new Int32Array(g4Tid.length);
  for (let i = 0; i < g4Tid.length; i++) tid[stepRow[i]] = g4Tid[i];
  const step = { pos: e.get('positions').value, de: e.get('de').value,
                 t: e.get('t').value, tid };
  const corrEvt = corrF.get(key);

  const volumes = [];
  for (let v = 0; v < nVol; v++) {
    const vKey = 'volume_' + v;
    const vol = volumeFromStepDeposit(sEvt.get(vKey), step);
    const n = vol.n;
    if (n === 0) { volumes.push({ n: 0, planes: {} }); continue; }
    const pos = vol.pos;

    // drift arrival time
    const arrivalTime = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      arrivalTime[i] = vol.t0[i] + Math.abs(pos[i * 3] - volAnodes[v]) / velocityMmUs;
    }

    // Per-group charge at the sensor cells (hits)
    const volPlanes = {};
    const iVol = cEvt.get(vKey);
    if (isPixel) {
      // Pixel mode: decode (py, pz, time) cells → 3 projected planes
      const g = iVol.get('Pixel');
      if (g) {
        const h = decodeHitsPlane(g, corrEvt.get(vKey + '/Pixel'), ['py', 'pz', 'time']);
        const [allPy, allPz, allT] = h.coords;
        const allGid = h.gid, allCh = h.ch, nEnt = h.n;

        // Y-T: pk = py * maxTime + time
        const pkYT = new Int32Array(nEnt);
        for (let i = 0; i < nEnt; i++) pkYT[i] = allPy[i] * maxTime + allT[i];
        const dispYT = aggregateDisplay(pkYT, allCh, maxTime);
        volPlanes['Y-T'] = { corrPK: pkYT, corrGID: allGid, corrCH: allCh, nCorr: nEnt,
          dispW: dispYT.w, dispT: dispYT.t, dispCH: dispYT.c, nDisp: dispYT.n };

        // Z-T: pk = pz * maxTime + time
        const pkZT = new Int32Array(nEnt);
        for (let i = 0; i < nEnt; i++) pkZT[i] = allPz[i] * maxTime + allT[i];
        const dispZT = aggregateDisplay(pkZT, allCh, maxTime);
        volPlanes['Z-T'] = { corrPK: pkZT, corrGID: allGid, corrCH: allCh, nCorr: nEnt,
          dispW: dispZT.w, dispT: dispZT.t, dispCH: dispZT.c, nDisp: dispZT.n };

        // Y-Z: pk = py * numPz + pz
        const pkYZ = new Int32Array(nEnt);
        for (let i = 0; i < nEnt; i++) pkYZ[i] = allPy[i] * numPz + allPz[i];
        const dispYZ = aggregateDisplay(pkYZ, allCh, numPz);
        volPlanes['Y-Z'] = { corrPK: pkYZ, corrGID: allGid, corrCH: allCh, nCorr: nEnt,
          dispW: dispYZ.w, dispT: dispYZ.t, dispCH: dispYZ.c, nDisp: dispYZ.n };
      }
    } else {
      // Wire mode: decode per-plane (wire, time) per-group entries
      for (let p = 0; p < nPlanes; p++) {
        const pl = WIRE_LABELS[p];
        const g = iVol.get(pl);
        if (!g) continue;
        const h = decodeHitsPlane(g, corrEvt.get(vKey + '/' + pl), ['wire', 'time']);
        const [hw, ht] = h.coords;
        const nEnt = h.n, gid = h.gid, ch = h.ch;
        const pk = new Int32Array(nEnt);
        for (let i = 0; i < nEnt; i++) pk[i] = hw[i] * maxTime + ht[i];
        const disp = aggregateDisplay(pk, ch, maxTime);
        volPlanes[pl] = { corrPK: pk, corrGID: gid, corrCH: ch, nCorr: nEnt,
          dispW: disp.w, dispT: disp.t, dispCH: disp.c, nDisp: disp.n };
      }
    }

    // tids: the step's track_id (mctruth particle row); no pdg, ancestor
    // or interaction labels in these files.
    volumes.push({ pos, de: vol.de, charge: vol.charge, tids: vol.tids, gids: vol.gids,
                   pdg: null, ancTids: null, intIds: null, t0: vol.t0, arrivalTime, n,
                   planes: volPlanes });
  }

  return { volumes, config: { event_idx: srcIdx, max_time: maxTime, n_volumes: nVol } };
}

function decodeSensor(idx) {
  const rEvt = sensorF.get(entryKey(idx));
  const nVol = readAttr(rEvt, 'n_volumes');
  const labels = isPixel ? PIXEL_LABELS : WIRE_LABELS;

  const sensorVols = [];
  const norms = {};
  for (let v = 0; v < nVol; v++) {
    const vKey = 'volume_' + v;
    const vg = rEvt.get(vKey);
    const volPlanes = {};
    if (vg) {
      if (isPixel) {
        // Pixel mode: read (py, pz, time, value) and project into 3 2D planes
        const g = vg.get('Pixel');
        if (g) {   // int32 pixel values (an empty plane has zero-length datasets)
          const dpy = new Int16Array(g.get('delta_py').value);
          const dpz = new Int16Array(g.get('delta_pz').value);
          const dt = new Int16Array(g.get('delta_time').value);
          const vals = new Float32Array(g.get('values').value);
          const nn = vals.length;
          const allPy = new Int32Array(nn), allPz = new Int32Array(nn), allT = new Int32Array(nn);
          let cpy = readAttr(g, 'py_start'), cpz = readAttr(g, 'pz_start'), ct = readAttr(g, 'time_start');
          for (let i = 0; i < nn; i++) { cpy += dpy[i]; cpz += dpz[i]; ct += dt[i]; allPy[i] = cpy; allPz[i] = cpz; allT[i] = ct; }

          // Y-T projection: aggregate over pz
          const ytMap = new Map();
          for (let i = 0; i < nn; i++) {
            const k = allPy[i] * maxTime + allT[i];
            ytMap.set(k, (ytMap.get(k) || 0) + vals[i]);
          }
          const ytN = ytMap.size;
          const ytW = new Int32Array(ytN), ytT = new Int32Array(ytN), ytV = new Float32Array(ytN);
          let yi = 0;
          for (const [k, val] of ytMap) { ytW[yi] = Math.floor(k / maxTime); ytT[yi] = k % maxTime; ytV[yi] = val; yi++; }
          volPlanes['Y-T'] = { wires: ytW, times: ytT, values: ytV, n: ytN };

          // Z-T projection: aggregate over py
          const ztMap = new Map();
          for (let i = 0; i < nn; i++) {
            const k = allPz[i] * maxTime + allT[i];
            ztMap.set(k, (ztMap.get(k) || 0) + vals[i]);
          }
          const ztN = ztMap.size;
          const ztW = new Int32Array(ztN), ztT = new Int32Array(ztN), ztV = new Float32Array(ztN);
          let zi = 0;
          for (const [k, val] of ztMap) { ztW[zi] = Math.floor(k / maxTime); ztT[zi] = k % maxTime; ztV[zi] = val; zi++; }
          volPlanes['Z-T'] = { wires: ztW, times: ztT, values: ztV, n: ztN };

          // Y-Z projection: aggregate over time
          const yzMap = new Map();
          for (let i = 0; i < nn; i++) {
            const k = allPy[i] * numPz + allPz[i];
            yzMap.set(k, (yzMap.get(k) || 0) + vals[i]);
          }
          const yzN = yzMap.size;
          const yzW = new Int32Array(yzN), yzT = new Int32Array(yzN), yzV = new Float32Array(yzN);
          let yzi = 0;
          for (const [k, val] of yzMap) { yzW[yzi] = Math.floor(k / numPz); yzT[yzi] = k % numPz; yzV[yzi] = val; yzi++; }
          volPlanes['Y-Z'] = { wires: yzW, times: yzT, values: yzV, n: yzN };
        }
      } else {
        // Wire mode
        for (let p = 0; p < nPlanes; p++) {
          const pl = WIRE_LABELS[p];
          const g = vg.get(pl);
          if (!g) continue;
          const dw = new Int16Array(g.get('delta_wire').value);
          const dt = new Int16Array(g.get('delta_time').value);
          const rawVals = g.get('values').value;
          const nn = rawVals.length;
          let vals;
          if (rawVals instanceof Uint16Array) {      // digitized: raw ADC = pedestal + signal
            const ped = readAttr(g, 'pedestal');
            vals = new Float32Array(nn);
            for (let i = 0; i < nn; i++) vals[i] = rawVals[i] - ped;
          } else {
            vals = new Float32Array(rawVals);
          }
          const wires = new Int32Array(nn), times = new Int32Array(nn);
          let cw2 = readAttr(g, 'wire_start'), ct2 = readAttr(g, 'time_start');
          for (let i = 0; i < nn; i++) { cw2 += dw[i]; ct2 += dt[i]; wires[i] = cw2; times[i] = ct2; }
          volPlanes[pl] = { wires, times, values: vals, n: nn };
        }
      }
    }
    sensorVols.push(volPlanes);
  }

  // Per-plane-type norms across all volumes
  for (let p = 0; p < labels.length; p++) {
    const pl = labels[p];
    let mn = Infinity, mx = -Infinity;
    for (let v = 0; v < nVol; v++) {
      const d = sensorVols[v][pl]; if (!d) continue;
      for (let i = 0; i < d.n; i++) { if (d.values[i] < mn) mn = d.values[i]; if (d.values[i] > mx) mx = d.values[i]; }
    }
    if (mn === Infinity) { mn = -25; mx = 25; }
    // Symmetric norms for Y collection plane (wire mode only)
    if (!isPixel && pl === 'Y') { const m = Math.max(Math.abs(mn), Math.abs(mx)); mn = -m; mx = m; }
    norms[pl] = [mn, mx];
  }

  return { sensorVols, sensorNorms: norms };
}

function decodeLight(idx, activityThresh, gapNs) {
  if (!optF) return { stitched: null };
  const key = entryKey(idx);
  const evt = optF.get(key);
  if (!evt) return { stitched: null };

  const oc = optF.get('config');
  const tickNs = readAttr(oc, 'tick_ns') || 1.0;
  const nCh = readAttr(oc, 'n_channels') || 162;
  const pedestal = readAttr(oc, 'pedestal') || 0;
  const ACTIVITY_THRESH = activityThresh || 100;
  const GAP_NS = gapNs || 5000;
  const PAD_NS = 0;

  // Discover labels
  const labelKeys = evt.keys().filter(k => k.startsWith('label_'));
  const labels = labelKeys.map(k => parseInt(k.split('_')[1])).sort((a, b) => a - b);

  // Load all label chunks + per-label true deposit t0 (from tpc_t_step)
  const allChunks = {}; // labelId -> [{chId, t0, wf}]
  const pePerLabel = {}; // labelId -> {total, perChannel}
  const labelT0Us = {}; // labelId -> min(tpc_t_step) in µs (true deposit time)
  for (const lid of labels) {
    const g = evt.get('label_' + lid);
    if (!g) continue;
    const adc = new Uint16Array(g.get('adc').value);
    const offsets = new BigInt64Array(g.get('offsets').value);
    const t0arr = new Float32Array(g.get('t0_ns').value);
    const pmtIds = new Int32Array(g.get('pmt_id').value);
    const pe = g.get('pe_counts') ? new Int32Array(g.get('pe_counts').value) : new Int32Array(nCh);

    const chunks = [];
    for (let i = 0; i < pmtIds.length; i++) {
      const s = Number(offsets[i]), e = Number(offsets[i + 1]);
      const wf = new Float32Array(e - s);
      for (let j = 0; j < wf.length; j++) wf[j] = adc[s + j] - pedestal;
      chunks.push({ chId: pmtIds[i], t0: t0arr[i], wf });
    }
    allChunks[lid] = chunks;
    pePerLabel[lid] = { total: 0, perChannel: Array.from(pe) };
    for (let i = 0; i < pe.length; i++) pePerLabel[lid].total += pe[i];

    // True deposit time from TPC data embedded in the optical file
    const tpcT = g.get('tpc_t_step');
    if (tpcT) {
      const arr = new Float32Array(tpcT.value);
      let mn = Infinity;
      for (let i = 0; i < arr.length; i++) if (arr[i] < mn) mn = arr[i];
      labelT0Us[lid] = mn / 1000; // ns -> µs
    }
  }

  // Find activity regions (skip label -1)
  const activeLabels = labels.filter(l => l !== -1);
  const actTimes = [];
  for (const lid of activeLabels) {
    for (const { t0, wf } of allChunks[lid]) {
      for (let i = 0; i < wf.length; i++) {
        if (Math.abs(wf[i]) > ACTIVITY_THRESH) actTimes.push(t0 + i * tickNs);
      }
    }
  }
  if (actTimes.length === 0) return { stitched: null };

  actTimes.sort((a, b) => a - b);
  // Split into regions by gap
  const regions = [];
  let rStart = actTimes[0];
  let rEnd = actTimes[0];
  for (let i = 1; i < actTimes.length; i++) {
    if (actTimes[i] - rEnd > GAP_NS) {
      regions.push([rStart - PAD_NS, rEnd + PAD_NS]);
      rStart = actTimes[i];
    }
    rEnd = actTimes[i];
  }
  regions.push([rStart - PAD_NS, rEnd + PAD_NS]);

  // Build stitched array + interaction map
  let totalBins = 0;
  const regionInfo = [];
  for (const [rs, re] of regions) {
    const nb = Math.ceil((re - rs) / tickNs);
    regionInfo.push({ tStart: rs, tEnd: re, nBins: nb });
    totalBins += nb;
  }

  const stitched = new Float32Array(nCh * totalBins);
  const intMap = new Int32Array(nCh * totalBins).fill(-1);
  // Track per-interaction absolute contribution per pixel for dominant detection
  // Use compact per-interaction arrays but only write non-zero pixels
  const intAbsMax = new Float32Array(nCh * totalBins); // best abs contribution seen

  let binOff = 0;
  for (let ri = 0; ri < regions.length; ri++) {
    const { tStart, tEnd, nBins } = regionInfo[ri];
    for (const lid of activeLabels) {
      for (const { chId, t0, wf } of allChunks[lid]) {
        const wfEnd = t0 + wf.length * tickNs;
        const ovStart = Math.max(tStart, t0);
        const ovEnd = Math.min(tEnd, wfEnd);
        if (ovStart >= ovEnd) continue;
        const wfI0 = Math.floor((ovStart - t0) / tickNs);
        const arrI0 = Math.floor((ovStart - tStart) / tickNs);
        const n = Math.min(Math.floor((ovEnd - ovStart) / tickNs), nBins - arrI0);
        for (let j = 0; j < n; j++) {
          const idx2 = chId * totalBins + binOff + arrI0 + j;
          stitched[idx2] += wf[wfI0 + j];
          const av = Math.abs(wf[wfI0 + j]);
          if (av > intAbsMax[idx2]) { intAbsMax[idx2] = av; intMap[idx2] = lid; }
        }
      }
    }
    binOff += nBins;
  }

  // For multi-int hover: store per-interaction chunk metadata (compact)
  // so the viewer can compute fractions on demand for a single pixel
  const chunkMeta = {}; // lid -> [{chId, t0, wfLen}]
  for (const lid of activeLabels) {
    chunkMeta[lid] = allChunks[lid].map(c => ({ chId: c.chId, t0: c.t0, wfLen: c.wf.length }));
  }
  // Multi-int breakdown computed on demand at hover time using chunkMeta + regionInfo

  // Region bounds (cumulative bin positions)
  const regionBounds = new Int32Array(regions.length + 1);
  let cum = 0;
  for (let i = 0; i < regionInfo.length; i++) {
    regionBounds[i] = cum;
    cum += regionInfo[i].nBins;
  }
  regionBounds[regions.length] = cum;

  // Which interactions are in each region
  const regionInteractions = regionInfo.map((ri, idx) => {
    const ids = new Set();
    for (const lid of activeLabels) {
      const info = allChunks[lid];
      for (const { t0, wf } of info) {
        const wfEnd = t0 + wf.length * tickNs;
        if (t0 < ri.tEnd && wfEnd > ri.tStart) { ids.add(lid); break; }
      }
    }
    return { tStartUs: ri.tStart / 1000, tEndUs: ri.tEnd / 1000, ids: [...ids] };
  });

  return {
    stitched, intMap, regionBounds,
    chunkMeta, regionInfo: regionInfo.map(r => ({ tStart: r.tStart, tEnd: r.tEnd, nBins: r.nBins })),
    nChannels: nCh, totalBins,
    regionInteractions,
    pePerLabel,
    activeLabels,
    labelT0Us,
  };
}

function collectTransfers(obj) {
  const t = [];
  (function walk(o) {
    if (o instanceof ArrayBuffer) t.push(o);
    else if (ArrayBuffer.isView(o) && !t.includes(o.buffer)) t.push(o.buffer);
    else if (typeof o === 'object' && o !== null) for (const v of Object.values(o)) walk(v);
  })(obj);
  return t;
}

self.onmessage = async function(e) {
  const { action } = e.data;
  if (action === 'init') {
    mod = await h5wasm.ready;
    // Filters of run_batch --codec (default blosc-zstd); gzip is built in.
    await install_plugins(mod, ['blosc', 'zstd', 'lz4', 'lzf']);
    const base = e.data.base;
    const manifest = e.data.manifest;
    mountUrl(base + '/' + manifest.hits, 'hits.h5');
    mountUrl(base + '/' + manifest.sensor, 'sensor.h5');
    mountUrl(base + '/' + manifest.step_deposit, 'step_deposit.h5');
    mountUrl(base + '/' + manifest.corr, 'corr.h5');
    hitsF = new h5wasm.File('/hits.h5', 'r');
    sensorF = new h5wasm.File('/sensor.h5', 'r');
    depoF = new h5wasm.File('/step_deposit.h5', 'r');
    corrF = new h5wasm.File('/corr.h5', 'r');
    stepFs = manifest.steps.map((u, i) => {
      mountUrl(base + '/' + u, 'step' + i + '.h5');
      return new h5wasm.File('/step' + i + '.h5', 'r');
    });
    truthFs = manifest.mctruth.map((u, i) => {
      mountUrl(base + '/' + u, 'mctruth' + i + '.h5');
      return new h5wasm.File('/mctruth' + i + '.h5', 'r');
    });

    // The four files of one run carry the same config
    const cfg = depoF.get('config');
    for (const f of [hitsF, sensorF, corrF]) {
      if (readAttr(f.get('config'), 'batch_timestamp') !== readAttr(cfg, 'batch_timestamp')) {
        throw new Error('the sensor, hits, step_deposit and corr files are not from one run');
      }
    }

    maxTime = readAttr(cfg, 'num_time_steps');
    nEvents = readAttr(cfg, 'n_events');
    nVolumes = readAttr(cfg, 'n_volumes');
    isPixel = readAttr(cfg, 'readout_type') === 'pixel';
    const nwRaw = cfg.get('num_wires').value;

    const numWires = [];
    if (isPixel) {
      nPlanes = 3; // 3 projections: Y-T, Z-T, Y-Z
      const shape = cfg.attrs['pixel_shape'].value;   // (n_volumes, 2): py, pz
      numPy = Number(shape[0]); numPz = Number(shape[1]);
      for (let v = 0; v < nVolumes; v++) numWires.push([numPy, numPz, numPy]);
    } else {
      nPlanes = nwRaw.length / nVolumes;
      for (let v = 0; v < nVolumes; v++) {
        const row = [];
        for (let p = 0; p < nPlanes; p++) row.push(nwRaw[v * nPlanes + p]);
        numWires.push(row);
      }
    }
    // Volume ranges (n_volumes, 3, 2) in mm
    const vr = new Float32Array(cfg.get('volume_ranges').value);
    const volRanges = [];
    for (let v = 0; v < nVolumes; v++) {
      const r = [];
      for (let ax = 0; ax < 3; ax++) r.push([vr[(v*3+ax)*2], vr[(v*3+ax)*2+1]]);
      volRanges.push(r);
    }
    velocityMmUs = readAttr(cfg, 'velocity_cm_us') * 10;
    const timeStepUs = readAttr(cfg, 'time_step_us');

    // Anode: x_local = drift_direction * (x_anode - x) >= 0 inside the volume,
    // so the anode is at x_max for drift_direction +1 and at x_min for -1.
    volDriftDirs = Array.from(cfg.attrs['drift_direction'].value, Number);
    volAnodes = volDriftDirs.map((d, v) => d > 0 ? volRanges[v][0][1] : volRanges[v][0][0]);

    // Mount optical file if present
    if (manifest.optical) {
      mountUrl(base + '/' + manifest.optical, 'opt.h5');
      optF = new h5wasm.File('/opt.h5', 'r');
      hasOptical = true;
    }

    let optConfig = null;
    if (hasOptical) {
      const oc = optF.get('config');
      const lkAttr = oc.attrs['label_key'];
      optConfig = {
        tickNs: readAttr(oc, 'tick_ns') || 1.0,
        nChannels: readAttr(oc, 'n_channels') || 162,
        pedestal: readAttr(oc, 'pedestal') || 0,
        nBits: readAttr(oc, 'n_bits') || 15,
        labelKey: lkAttr ? (typeof lkAttr === 'object' ? lkAttr.value : lkAttr) : 'interaction',
      };
    }

    const planeLabels = isPixel ? PIXEL_LABELS : WIRE_LABELS.slice(0, nPlanes);
    const readoutWindowUs = maxTime * timeStepUs;
    self.postMessage({ action: 'ready', nEvents, maxTime, nVolumes, numWires, planeLabels, volRanges,
      velocityMmUs, volAnodes, volDriftDirs, timeStepUs, readoutWindowUs,
      hasOptical, optConfig, isPixel, numPy, numPz });
  } else if (action === 'loadEvent') {
    const d = decodeEvent(e.data.idx);
    self.postMessage({ action: 'eventLoaded', ...d }, collectTransfers(d));
  } else if (action === 'loadSensor') {
    const d = decodeSensor(e.data.idx);
    self.postMessage({ action: 'sensorLoaded', ...d }, collectTransfers(d));
  } else if (action === 'loadLight') {
    const d = decodeLight(e.data.idx, e.data.activityThresh, e.data.gapNs);
    self.postMessage({ action: 'lightLoaded', ...d }, collectTransfers(d));
  }
};

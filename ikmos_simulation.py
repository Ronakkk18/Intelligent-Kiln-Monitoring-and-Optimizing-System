"""Synthetic rotary-kiln simulator + AI decision-support prototype (IKMOS).
All numbers produced here come from a physics-inspired synthetic plant, not a real kiln.
"""
import json, sys
import numpy as np

OUT = sys.argv[1]
import random as _r


class _Rng:  # numpy.random is blocked on this machine; use stdlib random
    def __init__(self, seed): self.g = _r.Random(seed)
    def normal(self, mu, sd, n=None):
        if n is None: return self.g.gauss(mu, sd)
        return np.array([self.g.gauss(mu, sd) for _ in range(int(n))])
    def uniform(self, a, b): return self.g.uniform(a, b)


rng = _Rng(42)
DT_MIN = 10                      # one sample = 10 minutes
NCV = 25.1                       # GJ per t coal (nominal, ~6000 kcal/kg)
FEED_NOM = 380.0                 # t/h raw meal
CLK_FACTOR = 1.55                # raw meal : clinker
P_NOM = FEED_NOM / CLK_FACTOR    # ~245 t/h clinker (~5,900 tpd)
QK_NOM, QC_NOM = 11.9, 17.9      # t/h coal, kiln burner / calciner
R_NOM = QK_NOM * 1000 / P_NOM    # kg kiln coal per t clinker


def calciner_fuel(feed, o2, d_ncv):
    # calciner temperature loop: more feed / more excess air / weaker coal -> more fuel
    return QC_NOM * (feed / FEED_NOM) * (1 + 0.03 * (o2 - 2.5)) / (1 + d_ncv)


def bzt_ss(qk, feed, o2, d_ncv, lsf):
    p = feed / CLK_FACTOR
    r = qk * (1 + d_ncv) * 1000 / p
    return 1450 + 900 * (r / R_NOM - 1) - 25 * (o2 - 2.5) - 300 * (lsf - 0.95)


def fcao_true(bzt, lsf):
    return 1.1 * np.exp(-(bzt - 1450) / 45.0) * (1 + 18 * (lsf - 0.95)) + 0.15


def co_pct(o2):
    return 0.02 + 0.6 * np.exp(-(o2 - 1.0) / 0.25)


def shc(qk, qc, feed):
    return (qk + qc) * NCV / (feed / CLK_FACTOR)   # GJ / t clinker


def ar1(n, sd, phi):
    x = np.zeros(n); e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def simulate(n, events=None):
    """Return dict of time series. Operators move setpoints slowly (random walks)."""
    events = events or {}
    lsf = 0.95 + ar1(n, 0.010, 0.995)
    d_ncv = ar1(n, 0.02, 0.99)
    feed = FEED_NOM * (1 + ar1(n, 0.015, 0.995))
    o2_sp = np.clip(2.7 + ar1(n, 0.25, 0.997), 1.6, 3.8)
    qk_sp = QK_NOM * (1 + 0.035 + ar1(n, 0.018, 0.997))  # operators run slightly hot
    if 'fuelstep' in events:
        qk_sp[events['fuelstep']:] *= 0.95
    o2 = o2_sp + rng.normal(0, 0.12, n)
    qc = calciner_fuel(feed, o2, d_ncv)
    bss = bzt_ss(qk_sp, feed, o2, d_ncv, lsf)
    bzt = np.zeros(n); bzt[0] = bss[0]
    for i in range(1, n):                       # 30-min first-order lag
        bzt[i] = bzt[i - 1] + (bss[i] - bzt[i - 1]) / 3.0
    bzt_meas = bzt + rng.normal(0, 6, n)
    # clinker leaves burning zone ~40 min later: fCaO driven by lagged BZT
    lag = 4
    bzt_l = np.concatenate([np.full(lag, bzt[0]), bzt[:-lag]])
    fcao = np.clip(fcao_true(bzt_l, lsf), 0.2, None)
    nox = 800 + 12 * (bzt - 1450) + 250 * (o2 - 2.5) + rng.normal(0, 40, n)
    drive = 520 + 2.5 * (bzt_l - 1450) + 400 * (feed / FEED_NOM - 1) + rng.normal(0, 10, n)
    sec_air = 1050 + 3 * (bzt - 1450) + rng.normal(0, 15, n)
    co = co_pct(o2) * np.exp(rng.normal(0, 0.1, n))
    ph_exit = 330 + 15 * (o2 - 2.5) + 60 * (feed / FEED_NOM - 1) + rng.normal(0, 4, n)
    cyc_draft = -9.0 + rng.normal(0, 0.3, n)
    inlet_draft = -3.5 + rng.normal(0, 0.15, n)
    shell = 290 + rng.normal(0, 10, n)
    lsf_meas = lsf + rng.normal(0, 0.005, n)    # hourly raw-meal analyser, assumed online
    # --- injected events -------------------------------------------------
    if 'ring' in events:                        # slow ring build-up over 12 h
        s = events['ring']; k = np.arange(n - s); ramp = np.clip(k / 72, 0, 1)
        inlet_draft[s:] += -2.5 * ramp; drive[s:] += 60 * ramp
    if 'hotspot' in events:
        s = events['hotspot']; k = np.arange(n - s)
        shell[s:] += np.clip(6 * k, 0, 140)
    if 'blockage' in events:
        s = events['blockage']; k = np.arange(n - s)
        cyc_draft[s:] += np.clip(2.8 * (k + 1), 0, 8.2); ph_exit[s:] -= np.clip(8 * (k + 1), 0, 30)
    if 'co' in events:
        s = events['co']; co[s:s + 6] = co_pct(1.15) * np.exp(rng.normal(0, 0.1, min(6, n - s)))
    return dict(lsf=lsf, d_ncv=d_ncv, feed=feed, o2=o2, qk=qk_sp, qc=qc, bzt=bzt_meas,
                fcao=fcao, nox=nox, drive=drive, sec_air=sec_air, co=co, ph_exit=ph_exit,
                cyc_draft=cyc_draft, inlet_draft=inlet_draft, shell=shell, lsf_meas=lsf_meas,
                bzt_true=bzt)


def roll(x, w):
    c = np.cumsum(np.insert(x, 0, 0)); out = np.empty_like(x)
    for i in range(len(x)):
        a = max(0, i - w + 1); out[i] = (c[i + 1] - c[a]) / (i + 1 - a)
    return out


def features(d, use_bzt=True):
    cols = [roll(d['nox'], 4), roll(d['drive'], 3), d['o2'], d['lsf_meas'],
            d['qk'] * 1000 / (d['feed'] / CLK_FACTOR), roll(d['sec_air'], 4)]
    if use_bzt:
        cols.insert(0, roll(d['bzt'], 6))
    return np.column_stack(cols)


class Ridge:
    def fit(self, X, y, lam=1.0):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        A = Z.T @ Z + lam * np.eye(Z.shape[1])
        self.w = np.linalg.solve(A, Z.T @ (y - y.mean())); self.b = y.mean(); return self
    def predict(self, X):
        return ((X - self.mu) / self.sd) @ self.w + self.b


R = {}
# ---------------------------------------------------------------- 1. soft sensor
N_TRAIN, N_TEST = 30 * 144, 10 * 144          # 30 days train, 10 days test (10-min samples)
tr, te = simulate(N_TRAIN), simulate(N_TEST)
LAB_EVERY = 12                                 # lab free-lime test every 2 h
lab_idx = np.arange(LAB_EVERY - 1, N_TRAIN, LAB_EVERY)
lab_tr = tr['fcao'][lab_idx] + rng.normal(0, 0.08, len(lab_idx))
# model target: log(fCaO) behaves ~linearly in temperature
Xtr = features(tr)[lab_idx]
soft = Ridge().fit(Xtr, np.log(np.clip(lab_tr, 0.15, None)), lam=2.0)
soft_nb = Ridge().fit(features(tr, False)[lab_idx], np.log(np.clip(lab_tr, 0.15, None)), lam=2.0)
pred = np.exp(soft.predict(features(te)))
# baseline: operator holds last lab value until next one arrives (+ result delay of 1 sample)
lab_te_idx = np.arange(LAB_EVERY - 1, N_TEST, LAB_EVERY)
lab_te = te['fcao'][lab_te_idx] + rng.normal(0, 0.08, len(lab_te_idx))
hold = np.full(N_TEST, np.nan)
for j, i in enumerate(lab_te_idx):
    hold[i + 1:] = lab_te[j]
m = ~np.isnan(hold)
y = te['fcao']
R['n_train_lab'] = int(len(lab_idx)); R['n_test'] = int(m.sum())
R['soft_mae'] = float(np.mean(np.abs(pred[m] - y[m])))
R['hold_mae'] = float(np.mean(np.abs(hold[m] - y[m])))
R['soft_within'] = float(np.mean(np.abs(pred[m] - y[m]) <= 0.25) * 100)
R['hold_within'] = float(np.mean(np.abs(hold[m] - y[m]) <= 0.25) * 100)
R['soft_r2'] = float(1 - np.sum((pred[m] - y[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))
R['fcao_test_range'] = [float(y.min()), float(y.max()), float(y.mean())]
# under-burn detection: true fCaO > 1.5
ub = (y > 1.5) & m
def detect_delay(flag):
    delays, starts = [], np.where(np.diff(np.concatenate([[0], ub.astype(int)])) == 1)[0]
    for s in starts:
        e = s
        while e < N_TEST and ub[e]: e += 1
        hit = np.where(flag[s:e])[0]
        delays.append(hit[0] * DT_MIN if len(hit) else None)
    return starts, delays
st, d_soft = detect_delay(pred > 1.5)
_, d_hold = detect_delay(hold > 1.5)
R['underburn_episodes'] = int(len(st))
R['underburn_pct_time'] = float(ub.sum() / m.sum() * 100)
cs = [x for x in d_soft if x is not None]; ch = [x for x in d_hold if x is not None]
R['soft_detected'] = len(cs); R['hold_detected'] = len(ch)
R['soft_delay_med'] = float(np.median(cs)) if cs else None
R['hold_delay_med'] = float(np.median(ch)) if ch else None
R['soft_false_flag_pct'] = float(np.mean((pred > 1.5) & (y <= 1.3) & m) / np.mean(m) * 100)
R['soft_weights'] = dict(zip(['BZT', 'NOx', 'Drive', 'O2', 'LSF', 'KilnFuel', 'SecAir'],
                             [round(float(w), 3) for w in soft.w]))
# trend for figure: 48 h window
w0, w1 = 300, 300 + 288
np.savetxt(OUT + '/trend.csv', np.column_stack([np.arange(w1 - w0) * DT_MIN / 60, y[w0:w1],
           pred[w0:w1], hold[w0:w1]]), delimiter=',', fmt='%.4f')

# ---------------------------------------------------------------- 2. anomaly detection
AV = ['drive', 'inlet_draft', 'cyc_draft', 'ph_exit', 'shell', 'nox', 'bzt', 'o2']
def amat(d): return np.column_stack([d[k] for k in AV])
A = amat(tr); amu, asd = A.mean(0), A.std(0)
Z = (A - amu) / asd; S_inv = np.linalg.inv(np.cov(Z.T))
def mscore(d):
    z = (amat(d) - amu) / asd
    return np.einsum('ij,jk,ik->i', z, S_inv, z), z
s_tr, _ = mscore(tr)
THR = float(np.percentile(s_tr, 99.5)); R['anom_thr'] = THR
def debounce(flag, k):
    c = 0; out = np.zeros_like(flag)
    for i, f in enumerate(flag):
        c = c + 1 if f else 0; out[i] = c >= k
    return out
s_te, _ = mscore(te)
R['anom_false_pct'] = float(np.mean(debounce(s_te > THR, 2)) * 100)
ev_res = {}
for name, ev in [('ring', 200), ('hotspot', 200), ('blockage', 200)]:
    d = simulate(400, {name: ev})
    sc, z = mscore(d)
    fl = debounce(sc > THR, 2)
    hit = np.where(fl[ev:])[0]
    top = None
    if len(hit):
        zz = (z[ev + hit[0]] @ S_inv) * z[ev + hit[0]]
        top = [AV[i] for i in np.argsort(-zz)[:2]]
    ev_res[name] = dict(delay_min=int(hit[0] * DT_MIN) if len(hit) else None, top=top)
R['anomaly_events'] = ev_res

# ---------------------------------------------------------------- 3. setpoint optimiser
# plant identification: incremental BZT model learnt from training data
Xb = np.column_stack([tr['qk'] * 1000 / (tr['feed'] / CLK_FACTOR), tr['o2'], tr['lsf_meas']])
bm = Ridge().fit(Xb, tr['bzt'], lam=1.0)
def bzt_model(qk, feed, o2, lsf):
    return bm.predict(np.column_stack([np.atleast_1d(qk * 1000 / (feed / CLK_FACTOR)),
                                       np.atleast_1d(o2), np.atleast_1d(lsf)]))
R['bzt_model_gain_per_pct_fuel'] = float(bm.w[0] / bm.sd[0] * R_NOM / 100)
FC_LO, FC_HI, FC_TGT, O2_MIN = 0.8, 1.2, 1.0, 2.2
def fcao_from_bzt(b, lsf):  # learnt relation: fit log fCaO vs BZT, LSF on lab samples
    return np.exp(fr.predict(np.column_stack([np.atleast_1d(b), np.atleast_1d(lsf)])))
fr = Ridge().fit(np.column_stack([roll(tr['bzt'], 6)[lab_idx], tr['lsf_meas'][lab_idx]]),
                 np.log(np.clip(lab_tr, 0.15, None)), lam=0.5)
def recommend(qk0, o2_0, feed, lsf, bzt_now):
    best = None
    b0 = bzt_model(qk0, feed, o2_0, lsf)[0]
    for o2 in np.arange(O2_MIN, 3.81, 0.1):
        for dq in np.arange(-0.06, 0.0601, 0.005):
            qk = qk0 * (1 + dq)
            b = bzt_now + bzt_model(qk, feed, o2, lsf)[0] - b0
            f = fcao_from_bzt(b, lsf)[0]
            if not (FC_LO <= f <= FC_HI) or co_model(o2) > 0.1:
                continue
            cost = qk + calc_model(feed, o2) + 2.0 * abs(f - FC_TGT)
            if best is None or cost < best[0]:
                best = (cost, qk, o2, f, b)
    return best
def co_model(o2): return 0.02 + 0.6 * np.exp(-(o2 - 1.0) / 0.25)   # fitted from analyser data
def calc_model(feed, o2): return QC_NOM * (feed / FEED_NOM) * (1 + 0.03 * (o2 - 2.5))
eps = []
for k in range(200):
    lsf = 0.95 + rng.normal(0, 0.01); dn = rng.normal(0, 0.02)
    feed = FEED_NOM * (1 + rng.normal(0, 0.015))
    o2_0 = rng.uniform(2.6, 3.6)
    target_f = rng.uniform(0.55, 0.85)               # operators run hot for safety
    # solve kiln fuel giving target fCaO in the true plant
    b_need = 1450 - 45 * np.log((target_f - 0.15) / (1.1 * (1 + 18 * (lsf - 0.95))))
    r = R_NOM * (1 + (b_need - 1450 + 25 * (o2_0 - 2.5) + 300 * (lsf - 0.95)) / 900)
    qk0 = r * (feed / CLK_FACTOR) / 1000 / (1 + dn)
    bzt_now = bzt_ss(qk0, feed, o2_0, dn, lsf) + rng.normal(0, 6)
    f0 = fcao_true(bzt_ss(qk0, feed, o2_0, dn, lsf), lsf)
    s0 = shc(qk0, calciner_fuel(feed, o2_0, dn), feed)
    rec = recommend(qk0, o2_0, feed, lsf + rng.normal(0, 0.005), bzt_now)
    if rec is None:
        eps.append(dict(ok=False)); continue
    _, qk1, o2_1, fpred, _ = rec
    b1 = bzt_ss(qk1, feed, o2_1, dn, lsf); f1 = fcao_true(b1, lsf)
    s1 = shc(qk1, calciner_fuel(feed, o2_1, dn), feed)
    eps.append(dict(ok=True, s0=s0, s1=s1, f0=float(f0), f1=float(f1), fpred=float(fpred),
                    o2_0=o2_0, o2_1=float(o2_1), co1=float(co_pct(o2_1))))
ok = [e for e in eps if e['ok']]
sav = np.array([(e['s0'] - e['s1']) / e['s0'] * 100 for e in ok])
f1 = np.array([e['f1'] for e in ok])
R['opt_n'] = len(eps); R['opt_feasible'] = len(ok)
R['opt_saving_mean'] = float(sav.mean()); R['opt_saving_min'] = float(sav.min())
R['opt_saving_max'] = float(sav.max())
R['opt_shc_before'] = float(np.mean([e['s0'] for e in ok]))
R['opt_shc_after'] = float(np.mean([e['s1'] for e in ok]))
R['opt_fcao_before'] = float(np.mean([e['f0'] for e in ok]))
R['opt_fcao_after'] = float(f1.mean())
R['opt_in_spec_pct'] = float(np.mean((f1 >= 0.5) & (f1 <= 1.5)) * 100)
R['opt_over_1_5'] = int(np.sum(f1 > 1.5)); R['opt_f1_max'] = float(f1.max())
R['opt_o2_before'] = float(np.mean([e['o2_0'] for e in ok]))
R['opt_o2_after'] = float(np.mean([e['o2_1'] for e in ok]))
R['opt_co_after_max'] = float(max(e['co1'] for e in ok))
R['opt_fpred_err'] = float(np.mean([abs(e['fpred'] - e['f1']) for e in ok]))
coal_saved_tph = float(np.mean([(e['s0'] - e['s1']) * P_NOM / NCV for e in ok]))
R['coal_saved_t_per_day'] = coal_saved_tph * 24
np.savetxt(OUT + '/opt.csv', np.array([[e['s0'], e['s1'], e['f0'], e['f1']] for e in ok]),
           delimiter=',', fmt='%.4f')

# ---------------------------------------------------------------- 4. decision rules + scenarios
def decide(x):
    """x: dict of current readings. Returns (status, reason)."""
    if x['co_streak'] >= 3:
        return 'CO safety alert', f"Kiln-inlet CO {x['co']:.2f}% for {x['co_streak']} readings"
    if x['shell'] >= 400:
        return 'Shell hot spot', f"Shell scanner max {x['shell']:.0f} °C (limit 400 °C)"
    if x['cyc_streak'] >= 2:
        return 'Cyclone blockage', f"Cyclone cone draft {x['cyc']:.1f} mbar (normal about -9)"
    if x['fpred'] > 1.5:
        return 'Quality risk (under-burn)', f"Predicted free lime {x['fpred']:.2f}% > 1.5%"
    if x['ascore'] > THR:
        return 'Process anomaly', f"Anomaly score {x['ascore']:.0f} > {THR:.0f}; top: {x['top']}"
    if x['fpred'] < 0.8 or (x['o2'] > 3.0 and x['co'] < 0.1):
        return 'Efficiency opportunity', f"Free lime {x['fpred']:.2f}%, O2 {x['o2']:.1f}%"
    return 'Normal', 'All indicators within band'
base = dict(co=0.03, co_streak=0, shell=295, cyc=-9.0, cyc_streak=0, fpred=1.10, ascore=8,
            top='-', o2=2.4)
scen = [
    ('1. Stable operation', {}),
    ('2. Over-burning, excess air', dict(fpred=0.62, o2=3.3)),
    ('3. Under-burn risk', dict(fpred=1.78)),
    ('4. Ring formation', dict(ascore=58, top='inlet draft, drive power')),
    ('5. Cyclone blockage', dict(cyc=-1.2, cyc_streak=2, ascore=95, top='cyclone draft')),
    ('6. Refractory hot spot', dict(shell=432, ascore=40)),
    ('7. CO excursion', dict(co=0.34, co_streak=3, o2=1.2)),
    ('8. Single CO spike', dict(co=0.80, co_streak=1, o2=2.3)),
]
R['scenarios'] = []
for nm, upd in scen:
    x = dict(base); x.update(upd); s, why = decide(x)
    R['scenarios'].append(dict(name=nm, inputs=x, status=s, reason=why))

# ---------------------------------------------------------------- 5. fault tests
# (a) pyrometer frozen for 1 hour -> stale detection + fallback model without BZT
d = simulate(300, {'fuelstep': 150})
b = d['bzt'].copy(); b[150:168] = b[149]; d['bzt'] = b
stale = np.zeros(300, bool)
for i in range(3, 300):
    stale[i] = np.ptp(b[i - 3:i + 1]) < 0.01
p_full = np.exp(soft.predict(features(d))); p_fb = np.exp(soft_nb.predict(features(d, False)))
p_used = np.where(stale, p_fb, p_full)
R['stale_flagged'] = [int(np.where(stale)[0][0]), int(np.where(stale)[0][-1])]
R['fallback_mae'] = float(np.mean(np.abs(p_used[150:168] - d['fcao'][150:168])))
R['frozen_mae'] = float(np.mean(np.abs(p_full[150:168] - d['fcao'][150:168])))
R['nobzt_mae_test'] = float(np.mean(np.abs(np.exp(soft_nb.predict(features(te, False)))[m] - y[m])))
# (b) CO debounce
co_seq = [0.03, 0.80, 0.04, 0.03, 0.32, 0.35, 0.38]
st = 0; out = []
for c in co_seq:
    st = st + 1 if c >= 0.3 else 0; out.append(st >= 3)
R['co_seq'] = co_seq; R['co_alarm'] = out

json.dump(R, open(OUT + '/results.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in R.items() if k not in ('scenarios',)}, indent=1, default=float))
for s in R['scenarios']: print(s['name'], '->', s['status'], '|', s['reason'])

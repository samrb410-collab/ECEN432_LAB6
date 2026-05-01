import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

np.random.seed(42)

VREF = 1.0
NUM_STAGES = 4
BITS_PER_STAGE = 2
N_CAL = 1024
N_EVAL = 4096
N_MC = 100
N_ITER = 200
AMPLITUDE = 0.9
N_CYCLES = 101

OFFSET_STD = 0.030
GAIN_STD = 0.030
OFFSET_STD_4X = 0.120
GAIN_STD_4X = 0.120

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))


class PipelineADC:

    def __init__(self, num_stages=4, bits_per_stage=2, vref=1.0,
                 redundancy=False):
        self.ns = num_stages
        self.bps = bits_per_stage
        self.vref = vref
        self.redundancy = redundancy

        if redundancy:
            self.nl = 2 ** bits_per_stage + 2
            self.G = 2.0
        else:
            self.nl = 2 ** bits_per_stage
            self.G = float(2 ** bits_per_stage)

        self.nc = self.nl - 1
        step = 2.0 * vref / self.nl
        self.th = np.array([-vref + step * (i + 1) for i in range(self.nc)])
        self.dac = np.array([-vref + step * (i + 0.5) for i in range(self.nl)])
        self.npar = num_stages * self.nc + num_stages

    def convert(self, vin, offsets, gerrs, oknobs, gknobs,
                nl3=None, nl3c=None):
        N = len(vin)
        codes = np.zeros((self.ns, N), dtype=int)
        res = vin.copy()

        for s in range(self.ns):
            res = np.clip(res, -self.vref, self.vref - 1e-15)

            eth = self.th + offsets[s] - oknobs[s]

            c = np.sum(res[:, None] > eth[None, :], axis=1).astype(int)
            c = np.clip(c, 0, self.nl - 1)
            codes[s] = c

            if s < self.ns - 1:
                dac_out = self.dac[c]
                eg = self.G * (1.0 + gerrs[s]) / (1.0 + gknobs[s])
                res = (res - dac_out) * eg

                if nl3 is not None:
                    res = res + nl3[s] * res ** 3
                if nl3c is not None:
                    res = res - nl3c[s] * res ** 3

        return self._reconstruct(codes)

    def _reconstruct(self, codes):
        N = codes.shape[1]
        d = np.zeros(N)
        for s in range(self.ns):
            d += self.dac[codes[s]] / (self.G ** s)
        return d


def gen_sin(N, amp=AMPLITUDE, ncyc=N_CYCLES):
    return amp * np.sin(2.0 * np.pi * ncyc * np.arange(N) / N)


def sndr_db(dout, vin):
    N = len(dout)
    win = np.hanning(N)
    spec = np.fft.rfft(dout * win)
    power = np.abs(spec) ** 2

    sig_bin = N_CYCLES
    lo = max(1, sig_bin - 2)
    hi = min(len(power), sig_bin + 3)
    sig_pow = np.sum(power[lo:hi])

    total_pow = np.sum(power[1:])

    nd_pow = total_pow - sig_pow
    if nd_pow < 1e-30:
        return 80.0
    return 10.0 * np.log10(sig_pow / nd_pow)


def enob(s):
    return (s - 1.76) / 6.02


def pack(oknobs, gknobs):
    return np.concatenate([o.copy() for o in oknobs] + [gknobs.copy()])


def unpack(v, ns, nc):
    oknobs = [v[s * nc:(s + 1) * nc].copy() for s in range(ns)]
    gknobs = v[ns * nc:ns * nc + ns].copy()
    return oknobs, gknobs


def eval_mse(params, adc, vin, offsets, gerrs, nl3=None, nl3c=None):
    ok, gk = unpack(params, adc.ns, adc.nc)
    dout = adc.convert(vin, offsets, gerrs, ok, gk, nl3, nl3c)
    return np.mean((dout - vin) ** 2)


def zero_knobs(adc):
    return [np.zeros(adc.nc) for _ in range(adc.ns)], np.zeros(adc.ns)


def calibrate_lms(adc, vin_c, vin_e, offs, ge, n_iter=N_ITER,
                  lr0=0.3, nl3=None, nl3c=None):
    K = adc.npar
    p = np.zeros(K)
    delta = 0.008
    hist = []

    for it in range(n_iter):
        ok, gk = unpack(p, adc.ns, adc.nc)
        dout = adc.convert(vin_e, offs, ge, ok, gk, nl3, nl3c)
        hist.append(sndr_db(dout, vin_e))

        lr = lr0 / (1.0 + it / 50.0)

        g = np.zeros(K)
        for i in range(K):
            pp = p.copy(); pp[i] += delta
            mse_p = eval_mse(pp, adc, vin_c, offs, ge, nl3, nl3c)
            pm = p.copy(); pm[i] -= delta
            mse_m = eval_mse(pm, adc, vin_c, offs, ge, nl3, nl3c)
            g[i] = (mse_p - mse_m) / (2.0 * delta)

        g = np.clip(g, -5, 5)
        p -= lr * g

    return hist, p


def calibrate_cps_ts(adc, vin_c, vin_e, offs, ge, n_iter=N_ITER,
                     M=9, Ns=3, nl3=None, nl3c=None):
    K = adc.npar
    p = np.zeros(K)

    c_range = 0.40
    centroids = np.linspace(-c_range, c_range, M)

    alpha = np.ones((K, M))
    beta_p = np.ones((K, M))

    I_trans = n_iter // 4
    gamma_decay = 0.3
    hist = []

    for it in range(n_iter):
        ok, gk = unpack(p, adc.ns, adc.nc)
        dout = adc.convert(vin_e, offs, ge, ok, gk, nl3, nl3c)
        hist.append(sndr_db(dout, vin_e))

        eta = 1.0 if it < I_trans else max(
            1.0 / (gamma_decay * (it - I_trans + 1)), 0.01)

        for k in range(K):
            samples = np.random.beta(alpha[k], beta_p[k])
            sel = np.argsort(samples)[-Ns:]

            best_mse, best_val, best_m = np.inf, p[k], sel[0]
            for m in sel:
                cand = p[k] + eta * (centroids[m] - p[k])
                pt = p.copy(); pt[k] = cand
                mse = eval_mse(pt, adc, vin_c, offs, ge, nl3, nl3c)
                if mse < best_mse:
                    best_mse, best_val, best_m = mse, cand, m

            p[k] = best_val
            for m in sel:
                if m == best_m:
                    alpha[k, m] += 1
                else:
                    beta_p[k, m] += 1

    return hist, p


def calibrate_rl(adc, vin_c, vin_e, offs, ge, n_iter=N_ITER,
                 nl3=None, nl3c=None):
    K = adc.npar
    p = np.zeros(K)

    actions = np.array([-0.015, -0.005, -0.001, 0.0, 0.001, 0.005, 0.015])
    nA = len(actions)
    Q = np.zeros((K, nA))

    eps = 0.6
    eps_decay = 0.985
    q_lr = 0.15
    hist = []

    for it in range(n_iter):
        ok, gk = unpack(p, adc.ns, adc.nc)
        dout = adc.convert(vin_e, offs, ge, ok, gk, nl3, nl3c)
        hist.append(sndr_db(dout, vin_e))

        mse_cur = eval_mse(p, adc, vin_c, offs, ge, nl3, nl3c)

        for k in range(K):
            if np.random.random() < eps:
                ai = np.random.randint(nA)
            else:
                ai = np.argmax(Q[k])

            pt = p.copy()
            pt[k] += actions[ai]
            mse_new = eval_mse(pt, adc, vin_c, offs, ge, nl3, nl3c)

            reward = (mse_cur - mse_new) * 5000.0
            Q[k, ai] += q_lr * (reward - Q[k, ai])

            if mse_new < mse_cur:
                p[k] += actions[ai]
                mse_cur = mse_new
            elif np.random.random() < eps * 0.05:
                p[k] += actions[ai]
                mse_cur = mse_new

        eps *= eps_decay

    return hist, p


def calibrate_agentic(adc, vin_c, vin_e, offs, ge, n_iter=N_ITER,
                      nl3=None, nl3c=None):
    K = adc.npar
    nc, ns = adc.nc, adc.ns
    p = np.zeros(K)
    delta = 0.008
    hist = []

    agents = []
    for s in range(ns):
        idx = list(range(s * nc, (s + 1) * nc))
        agents.append(dict(idx=idx, lr=0.15, mom=np.zeros(len(idx)),
                           v=np.zeros(len(idx)),
                           beta1=0.5, beta2=0.999, score=0.0, t=0))
    idx_g = list(range(ns * nc, ns * nc + ns))
    agents.append(dict(idx=idx_g, lr=0.15, mom=np.zeros(len(idx_g)),
                       v=np.zeros(len(idx_g)),
                       beta1=0.5, beta2=0.999, score=0.0, t=0))

    for it in range(n_iter):
        ok, gk = unpack(p, ns, nc)
        dout = adc.convert(vin_e, offs, ge, ok, gk, nl3, nl3c)
        hist.append(sndr_db(dout, vin_e))

        order = np.argsort([a['score'] for a in agents])

        for ai in order:
            ag = agents[ai]
            ag['t'] += 1
            mse0 = eval_mse(p, adc, vin_c, offs, ge, nl3, nl3c)

            for j, idx in enumerate(ag['idx']):
                pp = p.copy(); pp[idx] += delta
                mse_p = eval_mse(pp, adc, vin_c, offs, ge, nl3, nl3c)
                pm = p.copy(); pm[idx] -= delta
                mse_m = eval_mse(pm, adc, vin_c, offs, ge, nl3, nl3c)
                grad = (mse_p - mse_m) / (2.0 * delta)
                grad = np.clip(grad, -5, 5)

                ag['mom'][j] = ag['beta1'] * ag['mom'][j] + (1 - ag['beta1']) * grad
                ag['v'][j] = ag['beta2'] * ag['v'][j] + (1 - ag['beta2']) * grad ** 2
                m_hat = ag['mom'][j] / (1 - ag['beta1'] ** ag['t'])
                v_hat = ag['v'][j] / (1 - ag['beta2'] ** ag['t'])
                p[idx] -= ag['lr'] * m_hat / (np.sqrt(v_hat) + 1e-8)

            mse1 = eval_mse(p, adc, vin_c, offs, ge, nl3, nl3c)
            improvement = mse0 - mse1
            ag['score'] = 0.8 * ag['score'] + 0.2 * improvement

            if improvement > 0:
                ag['lr'] = min(ag['lr'] * 1.02, 0.50)
            else:
                ag['lr'] = max(ag['lr'] * 0.8, 0.005)

    return hist, p


def run_monte_carlo(adc, o_std, g_std, N=N_EVAL, nruns=N_MC):
    vin = gen_sin(N)
    ok0, gk0 = zero_knobs(adc)
    sndrs = np.zeros(nruns)
    for r in range(nruns):
        offs = [np.random.randn(adc.nc) * o_std for _ in range(adc.ns)]
        ge = np.random.randn(adc.ns) * g_std
        dout = adc.convert(vin, offs, ge, ok0, gk0)
        sndrs[r] = sndr_db(dout, vin)
    return sndrs


def run_calibration(adc, o_std, g_std, label, seed=123,
                    nl3=None, nl3c=None):
    np.random.seed(seed)
    offs = [np.random.randn(adc.nc) * o_std for _ in range(adc.ns)]
    ge = np.random.randn(adc.ns) * g_std

    vin_c = gen_sin(N_CAL)
    vin_e = gen_sin(N_EVAL)

    ok0, gk0 = zero_knobs(adc)
    dout0 = adc.convert(vin_e, offs, ge, ok0, gk0, nl3, nl3c)
    s_uncal = sndr_db(dout0, vin_e)

    print()
    print(f"  {label}")
    print()
    print(f"  Uncalibrated SNDR : {s_uncal:.2f} dB  (ENOB {enob(s_uncal):.2f})")

    h_lms, _ = calibrate_lms(adc, vin_c, vin_e, offs, ge, nl3=nl3, nl3c=nl3c)
    print(f"  LMS        final : {h_lms[-1]:.2f} dB   ")

    h_cps, _ = calibrate_cps_ts(adc, vin_c, vin_e, offs, ge, nl3=nl3, nl3c=nl3c)
    print(f"  CPS+TS     final : {h_cps[-1]:.2f} dB  ")

    h_rl, _ = calibrate_rl(adc, vin_c, vin_e, offs, ge, nl3=nl3, nl3c=nl3c)
    print(f"  RL         final : {h_rl[-1]:.2f} dB  ")

    h_ag, _ = calibrate_agentic(adc, vin_c, vin_e, offs, ge, nl3=nl3, nl3c=nl3c)
    print(f"  Agentic    final : {h_ag[-1]:.2f} dB   ")

    return dict(lms=h_lms, cps=h_cps, rl=h_rl, ag=h_ag, uncal=s_uncal)


def _save(name):
    path = os.path.join(SAVE_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f" Saved {name}")


def plot_spectrum(dout, vin, title, fname):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    n = np.arange(min(300, len(vin)))
    axes[0].plot(n, vin[n], 'b-', lw=1, label='Input')
    axes[0].plot(n, dout[n], 'r--', lw=1, label='ADC output')
    axes[0].set_xlabel('Sample'); axes[0].set_ylabel('Amplitude')
    axes[0].legend(); axes[0].grid(True, alpha=.3)
    axes[0].set_title(f'{title}  -  SNDR = {sndr_db(dout, vin):.1f} dB')

    spec = np.fft.rfft(dout * np.hanning(len(dout)))
    freq = np.fft.rfftfreq(len(dout))
    pdb = 20 * np.log10(np.abs(spec) / (np.max(np.abs(spec)) + 1e-15) + 1e-15)
    axes[1].plot(freq, pdb, 'b-', lw=.5)
    axes[1].set_xlabel('Normalised Frequency'); axes[1].set_ylabel('Power (dB)')
    axes[1].set_ylim([-100, 5]); axes[1].grid(True, alpha=.3)
    axes[1].set_title('Output Spectrum')
    plt.tight_layout(); _save(fname)


def plot_mc(sndrs, title, fname):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(sndrs, bins=20, edgecolor='k', alpha=.7, color='steelblue')
    ax.axvline(np.mean(sndrs), color='r', ls='--', lw=2,
               label=f'Mean = {np.mean(sndrs):.2f} dB\n'
                     f'ENOB = {enob(np.mean(sndrs)):.2f}')
    ax.set_xlabel('SNDR (dB)'); ax.set_ylabel('Count')
    ax.set_title(title); ax.legend(fontsize=11); ax.grid(True, alpha=.3)
    plt.tight_layout(); _save(fname)


def plot_convergence(res, title, fname, ideal=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(res['lms']))
    ax.plot(x, res['lms'], 'b-',  lw=2, label='LMS (Gradient Descent)')
    ax.plot(x, res['cps'], 'r-',  lw=2, label='CPS + Thompson Sampling')
    ax.plot(x, res['rl'],  'g-',  lw=2, label='Reinforcement Learning')
    ax.plot(x, res['ag'],  'm-',  lw=2, label='Agentic AI')
    ax.axhline(res['uncal'], color='k', ls='--', alpha=.5,
               label=f'Uncalibrated ({res["uncal"]:.1f} dB)')
    if ideal is not None:
        ax.axhline(ideal, color='gray', ls=':', alpha=.5,
                   label=f'Ideal ({ideal:.1f} dB)')
    ax.axvline(100, color='orange', ls='--', alpha=.3, label='100 iterations')
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('SNDR (dB)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=.3)
    plt.tight_layout(); _save(fname)


def plot_summary(res_nr, res_r30, res_r120, fname):
    fig, ax = plt.subplots(figsize=(13, 6))
    groups = ['No Redundancy\nsigma=30 mV', 'Redundancy\nsigma=30 mV',
              'Redundancy\nsigma=120 mV']
    all_res = [res_nr, res_r30, res_r120]
    x = np.arange(len(groups))
    w = 0.14
    names = ['Uncal', 'LMS', 'CPS+TS', 'RL', 'Agentic']
    colors = ['gray', 'royalblue', 'crimson', 'forestgreen', 'darkorchid']

    for gi, res in enumerate(all_res):
        vals = [res['uncal'], res['lms'][-1], res['cps'][-1],
                res['rl'][-1], res['ag'][-1]]
        for j, (v, c) in enumerate(zip(vals, colors)):
            lbl = names[j] if gi == 0 else None
            ax.bar(x[gi] + (j - 2) * w, v, w, color=c, alpha=.75,
                   label=lbl, edgecolor='k', lw=.5)

    ax.set_ylabel('SNDR (dB)', fontsize=12)
    ax.set_title('Final SNDR Comparison Across All Configurations', fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=11)
    ax.legend(fontsize=10); ax.grid(True, alpha=.3, axis='y')
    plt.tight_layout(); _save(fname)


def print_analysis(res_nr, res_r30, res_r120, ideal_nr, ideal_r):
    print()
    print(" QUESTION 1")
    print()

    print("\n SNDR at iteration 100 :")
    for n, k in [('LMS', 'lms'), ('CPS+TS', 'cps'),
                 ('RL', 'rl'), ('Agentic', 'ag')]:
        v = res_nr[k][99]
        print(f"   {n:12s}: {v:.2f} dB  (ENOB {enob(v):.2f})")

    tgt = ideal_nr - 3
    print(f"\n First iteration to reach {tgt:.1f} dB :")
    for n, k in [('LMS', 'lms'), ('CPS+TS', 'cps'),
                 ('RL', 'rl'), ('Agentic', 'ag')]:
        idx = [i for i, s in enumerate(res_nr[k]) if s >= tgt]
        if idx:
            print(f"   {n:12s}: iteration {idx[0]}")
        else:
            print(f"   {n:12s}: not reached in {len(res_nr[k])} iterations")



    print()
    print(" QUESTION 2")
    print()
    print(f"""
 With sigma=120 mV (4x):
   Redundancy uncalibrated : {res_r120['uncal']:.2f} dB
   Best calibrated         : {max(res_r120['lms'][-1], res_r120['cps'][-1], res_r120['rl'][-1], res_r120['ag'][-1]):.2f} dB
""")


def main():


    vin_e = gen_sin(N_EVAL)

    adc_nr = PipelineADC(redundancy=False)
    ok0, gk0 = zero_knobs(adc_nr)
    z_off = [np.zeros(adc_nr.nc) for _ in range(adc_nr.ns)]
    z_ge = np.zeros(adc_nr.ns)

    dout_ideal_nr = adc_nr.convert(vin_e, z_off, z_ge, ok0, gk0)
    ideal_nr = sndr_db(dout_ideal_nr, vin_e)
    print(f"\n Ideal 2b/stage ADC: SNDR = {ideal_nr:.2f} dB, "
          f"ENOB = {enob(ideal_nr):.2f}")

    plot_spectrum(dout_ideal_nr, vin_e,
                  'Ideal Pipeline ADC (2b/stage, no redundancy)',
                  'fig01_ideal_spectrum_nr.png')

    print("\n Monte Carlo (100 runs) - 2b/stage, sigma=30 mV")
    mc_nr = run_monte_carlo(adc_nr, OFFSET_STD, GAIN_STD)
    print(f"  Mean SNDR = {np.mean(mc_nr):.2f} +/- {np.std(mc_nr):.2f} dB, "
          f"ENOB = {enob(np.mean(mc_nr)):.2f}")
    plot_mc(mc_nr,
            'Monte Carlo SNDR - 2b/stage, No Redundancy (sigma=30 mV)',
            'fig02_mc_nr_30mV.png')

    res_nr = run_calibration(adc_nr, OFFSET_STD, GAIN_STD,
                             '2b/stage, No Redundancy, sigma=30 mV')
    plot_convergence(res_nr,
                     'Calibration Convergence - 2b/stage, No Redundancy (sigma=30 mV)',
                     'fig03_cal_nr_30mV.png', ideal_nr)

    adc_r = PipelineADC(redundancy=True)
    ok0r, gk0r = zero_knobs(adc_r)
    z_off_r = [np.zeros(adc_r.nc) for _ in range(adc_r.ns)]

    dout_ideal_r = adc_r.convert(vin_e, z_off_r, z_ge, ok0r, gk0r)
    ideal_r = sndr_db(dout_ideal_r, vin_e)
    print(f"\n Ideal 2.5b/stage ADC: SNDR = {ideal_r:.2f} dB, "
          f"ENOB = {enob(ideal_r):.2f}")

    plot_spectrum(dout_ideal_r, vin_e,
                  'Ideal Pipeline ADC (2.5b/stage, redundancy)',
                  'fig04_ideal_spectrum_r.png')

    print("\n Monte Carlo - 2.5b/stage, sigma=30 mV ")
    mc_r30 = run_monte_carlo(adc_r, OFFSET_STD, GAIN_STD)
    print(f"  Mean SNDR = {np.mean(mc_r30):.2f} +/- {np.std(mc_r30):.2f} dB")
    plot_mc(mc_r30,
            'Monte Carlo SNDR - 2.5b/stage, Redundancy (sigma=30 mV)',
            'fig05_mc_r_30mV.png')

    res_r30 = run_calibration(adc_r, OFFSET_STD, GAIN_STD,
                              '2.5b/stage, Redundancy, sigma=30 mV')
    plot_convergence(res_r30,
                     'Calibration Convergence - 2.5b/stage, Redundancy (sigma=30 mV)',
                     'fig06_cal_r_30mV.png', ideal_r)

    print("\n Monte Carlo - 2.5b/stage, sigma=120 mV ")
    mc_r120 = run_monte_carlo(adc_r, OFFSET_STD_4X, GAIN_STD_4X)
    print(f"  Mean SNDR = {np.mean(mc_r120):.2f} +/- {np.std(mc_r120):.2f} dB")
    plot_mc(mc_r120,
            'Monte Carlo SNDR - 2.5b/stage, Redundancy (sigma=120 mV, 4x)',
            'fig07_mc_r_120mV.png')

    res_r120 = run_calibration(adc_r, OFFSET_STD_4X, GAIN_STD_4X,
                               '2.5b/stage, Redundancy, sigma=120 mV (4x)')
    plot_convergence(res_r120,
                     'Calibration Convergence - 2.5b/stage, Redundancy (sigma=120 mV, 4x)',
                     'fig08_cal_r_120mV.png', ideal_r)

    plot_summary(res_nr, res_r30, res_r120, 'fig09_summary_comparison.png')

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
    configs = [
        (res_nr,   ideal_nr, 'No Red., sigma=30 mV'),
        (res_r30,  ideal_r,  'Red., sigma=30 mV'),
        (res_r120, ideal_r,  'Red., sigma=120 mV'),
    ]
    for ax, (res, idl, ttl) in zip(axes, configs):
        x = np.arange(len(res['lms']))
        ax.plot(x, res['lms'], 'b-',  lw=1.5, label='LMS')
        ax.plot(x, res['cps'], 'r-',  lw=1.5, label='CPS+TS')
        ax.plot(x, res['rl'],  'g-',  lw=1.5, label='RL')
        ax.plot(x, res['ag'],  'm-',  lw=1.5, label='Agentic')
        ax.axhline(res['uncal'], color='k', ls='--', alpha=.4)
        ax.axhline(idl, color='gray', ls=':', alpha=.4)
        ax.axvline(100, color='orange', ls='--', alpha=.3)
        ax.set_title(ttl, fontsize=11)
        ax.set_xlabel('Iteration'); ax.set_ylabel('SNDR (dB)')
        ax.legend(fontsize=8); ax.grid(True, alpha=.3)
    plt.suptitle('Calibration Convergence - All Configurations', fontsize=13)
    plt.tight_layout(); _save('fig10_all_convergence.png')

    print()
    print("  BONUS: 3rd-Order Nonlinearity")
    print()

    NL_STD = 0.030
    np.random.seed(789)
    nl3 = np.random.randn(NUM_STAGES) * NL_STD

    ok0, gk0 = zero_knobs(adc_nr)
    z_off = [np.zeros(adc_nr.nc) for _ in range(adc_nr.ns)]
    z_ge = np.zeros(adc_nr.ns)

    s_ideal_clean = sndr_db(adc_nr.convert(vin_e, z_off, z_ge, ok0, gk0), vin_e)
    s_ideal_nl    = sndr_db(adc_nr.convert(vin_e, z_off, z_ge, ok0, gk0,
                                           nl3=nl3), vin_e)
    s_ideal_nlc   = sndr_db(adc_nr.convert(vin_e, z_off, z_ge, ok0, gk0,
                                           nl3=nl3, nl3c=nl3), vin_e)

    print(f"\n  Pure NL impact on ideal ADC  ")
    print(f"  Ideal (no NL)                    : {s_ideal_clean:.2f} dB")
    print(f"  Ideal + 3rd-order NL             : {s_ideal_nl:.2f} dB")
    print(f"  Ideal + NL + canceller           : {s_ideal_nlc:.2f} dB")

    np.random.seed(123)
    offs_b = [np.random.randn(adc_nr.nc) * OFFSET_STD for _ in range(adc_nr.ns)]
    ge_b = np.random.randn(adc_nr.ns) * GAIN_STD

    s_ref = sndr_db(adc_nr.convert(vin_e, offs_b, ge_b, ok0, gk0), vin_e)
    s_nl  = sndr_db(adc_nr.convert(vin_e, offs_b, ge_b, ok0, gk0,
                                    nl3=nl3), vin_e)
    s_nlc = sndr_db(adc_nr.convert(vin_e, offs_b, ge_b, ok0, gk0,
                                    nl3=nl3, nl3c=nl3), vin_e)

    print(f"\n  NL impact on impaired ADC (offsets + gain errors) ")
    print(f"  Impaired (no NL)                 : {s_ref:.2f} dB")
    print(f"  Impaired + 3rd-order NL          : {s_nl:.2f} dB")
    print(f"  Impaired + NL + canceller        : {s_nlc:.2f} dB")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (v, title) in zip(axes, [
        ([s_ideal_clean, s_ideal_nl, s_ideal_nlc], 'Ideal ADC (no offsets/gains)'),
        ([s_ref, s_nl, s_nlc], 'Impaired ADC (sigma=30 mV offsets+gains)')
    ]):
        cats = ['No NL', '+ 3rd-Order NL\n(no cancel)', '+ 3rd-Order NL\n+ Canceller']
        bars = ax.bar(cats, v,
                      color=['steelblue', 'coral', 'mediumseagreen'],
                      edgecolor='k', lw=.5)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .3,
                    f'{val:.1f} dB', ha='center', fontsize=10, fontweight='bold')
        ax.set_ylabel('SNDR (dB)')
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=.3, axis='y')
    plt.suptitle('Impact of 3rd-Order Residue Amplifier Nonlinearity', fontsize=13)
    plt.tight_layout(); _save('fig11_bonus_nl_bar.png')

    print("\n  Running calibration with NL canceller active ")
    res_nl = run_calibration(adc_nr, OFFSET_STD, GAIN_STD,
                             'BONUS - 2b/stage + 3rd-Order NL + Canceller',
                             nl3=nl3, nl3c=nl3)
    plot_convergence(res_nl,
                     'Calibration with 3rd-Order NL Canceller Active',
                     'fig12_bonus_nl_cal.png', ideal_nr)

    print_analysis(res_nr, res_r30, res_r120, ideal_nr, ideal_r)

    print(f"  Figures saved to: {SAVE_DIR}")


if __name__ == '__main__':
    main()

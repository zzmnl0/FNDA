"""
GIRO hmF2/NmF2 Lat-Stratified Bias Script — A3 (MC5)

Computes hmF2 BIAS / MAE / RMSE for IRI-2020 and FSIA-INR
stratified by geomagnetic latitude band:
    Band 1: |lat_geo| <  20°   (equatorial / low-latitude)
    Band 2: 20° ≤ |lat_geo| < 60°  (mid-latitude)
    Band 3: |lat_geo| ≥  60°   (high-latitude)

FSIA hmF2 is derived from Ne-profile argmax (same method as
evaluate_giro_peak.py), but with no FY/COSMIC neighbor lookup
(consistent with the 0–3 % coverage finding from ISR evaluation).
IRI hmF2 is obtained via IRIPeakManager trilinear interpolation.

Outputs:
    <_OUT_DIR>/giro_hmf2_latband_raw.csv
    <_OUT_DIR>/giro_hmf2_latband_report.txt

Usage:
    cd FSIA_INR18
    python giro_lat_stratified.py
"""

import os
import sys
import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
sys.path.insert(0, os.path.join(current_dir, 'inr_modules'))

# ─────────────────────────────────────────────────────────────────────
_CKPT_PATH  = r'D:\code11\IRI01\IRI03\INR1-1\FSIA_INR18\checkpoints_fsia\run65\best_fsia_model0.pth'
_OUT_DIR    = r'D:\code11\IRI01\IRI03\INR1-1\FSIA_INR18\checkpoints_fsia\run65\giro_lat_stratified'

_ALT_LEVELS = np.arange(200.0, 510.0, 10.0, dtype=np.float32)   # 31 levels, ±5 km accuracy
_BATCH_PTS  = 512    # GIRO points per outer batch (31 alts × 512 = 15 872 model inputs)
# ─────────────────────────────────────────────────────────────────────

_LAT_BANDS = [
    ('|lat|<20',        lambda a: np.abs(a) < 20),
    ('20<=|lat|<60',    lambda a: (np.abs(a) >= 20) & (np.abs(a) < 60)),
    ('|lat|>=60',       lambda a: np.abs(a) >= 60),
    ('All',             lambda a: np.ones(len(a), dtype=bool)),
]


def _metrics(true, pred):
    diff = pred - true
    ok   = np.isfinite(diff)
    d    = diff[ok]
    if len(d) == 0:
        return 0, np.nan, np.nan, np.nan
    return int(ok.sum()), float(np.mean(d)), float(np.mean(np.abs(d))), float(np.sqrt(np.mean(d**2)))


def run():
    from inr_modules.config_mdia import get_config_mdia
    from inr_modules.mdia.fsia_model import FSIA_INR_Model
    from inr_modules.data_managers.iri_peak_manager import IRIPeakManager
    from inr_modules.data_managers.space_weather_manager import SpaceWeatherManager
    from inr_modules.data_managers.irinc_neural_proxy import IRINeuralProxy

    config = get_config_mdia()
    device = torch.device(config['device'])
    n_alt  = len(_ALT_LEVELS)

    # ── initialise components ─────────────────────────────────────────
    print('[A3] Initialising IRI proxy ...')
    iri_proxy = IRINeuralProxy(layers=[4, 128, 128, 128, 128, 1]).to(device)
    iri_proxy.load_state_dict(
        torch.load(config['iri_proxy_path'], map_location=device))
    iri_proxy.eval()

    print('[A3] Loading model checkpoint ...')
    model = FSIA_INR_Model(iri_proxy=iri_proxy, config=config).to(device)
    model.load_state_dict(torch.load(_CKPT_PATH, map_location=device), strict=False)
    model.eval()

    print('[A3] Initialising IRIPeakManager ...')
    iri_mgr = IRIPeakManager(
        config['iri_hmf2_path'], config['iri_nmf2_path'], device=str(device))

    print('[A3] Initialising SpaceWeatherManager ...')
    sw_mgr = SpaceWeatherManager(
        txt_path        = config['sw_path'],
        start_date_str  = config['start_date_str'],
        total_hours     = config['total_hours'],
        seq_len         = config['seq_len'],
        device          = device,
    )

    # ── load GIRO data ────────────────────────────────────────────────
    giro_h = np.load(config['giro_hmf2_path']).astype(np.float32)   # (N, 5)
    N          = len(giro_h)
    lats       = giro_h[:, 0]    # lat_geo
    lons       = giro_h[:, 1]    # lon_geo
    times      = giro_h[:, 2]    # rel_hour
    hmf2_true  = giro_h[:, 3]    # GIRO observed hmF2 (km)

    print(f'[A3] GIRO hmF2 points: {N:,}   lat range [{lats.min():.1f}, {lats.max():.1f}]°')

    # ── Step 1: IRI hmF2 (fast — pure grid interpolation) ─────────────
    print('\n[A3] Step 1/2 — IRI hmF2 interpolation ...')
    hmf2_iri   = np.full(N, np.nan, dtype=np.float32)
    nmf2_iri   = np.full(N, np.nan, dtype=np.float32)
    for i in range(0, N, _BATCH_PTS):
        j = min(i + _BATCH_PTS, N)
        coords_t = torch.from_numpy(np.column_stack([
            lats[i:j], lons[i:j],
            np.full(j - i, 300.0, dtype=np.float32),
            times[i:j],
        ])).to(device)
        with torch.no_grad():
            pk = iri_mgr.get_iri_peak(coords_t).cpu().numpy()   # [B, 2]
        hmf2_iri[i:j] = pk[:, 0]
        nmf2_iri[i:j] = pk[:, 1]
        if (i // _BATCH_PTS) % 50 == 0:
            print(f'  IRI interp: {j:>7}/{N}')
    print(f'  IRI done.  global BIAS={np.nanmean(hmf2_iri - hmf2_true):+.2f} km')

    # ── Step 2: FSIA hmF2 via Ne-profile argmax (no neighbors) ────────
    print(f'\n[A3] Step 2/2 — FSIA Ne-profile argmax '
          f'({n_alt} altitudes, batch={_BATCH_PTS}) ...')
    print('     (no FY/COSMIC neighbors — consistent with A2 coverage finding)\n')

    hmf2_fsia = np.full(N, np.nan, dtype=np.float32)
    n_batches = (N + _BATCH_PTS - 1) // _BATCH_PTS

    for bi, i in enumerate(range(0, N, _BATCH_PTS)):
        j   = min(i + _BATCH_PTS, N)
        B   = j - i

        lats_b  = lats [i:j]
        lons_b  = lons [i:j]
        times_b = times[i:j]

        # IRI peak for this batch (conditioning)
        iri_peak_np = np.column_stack([hmf2_iri[i:j], nmf2_iri[i:j]])  # [B, 2]
        iri_peak_t  = torch.from_numpy(iri_peak_np).to(device)

        # SW sequence
        rh_t   = torch.from_numpy(times_b).to(device)
        sw_seq = sw_mgr.get_drivers_sequence(rh_t)   # [B, seq, 2]

        # Ne profile: [B, n_alt]
        ne_prof = np.full((B, n_alt), np.nan, dtype=np.float32)

        for ai, alt in enumerate(_ALT_LEVELS):
            coords_np = np.column_stack([
                lats_b, lons_b,
                np.full(B, alt, dtype=np.float32),
                times_b,
            ])
            coords_t = torch.from_numpy(coords_np).to(device)
            with torch.no_grad():
                ne_fused, _, _, _, _ = model(
                    coords_t, sw_seq,
                    iri_peak              = iri_peak_t,
                    neighbors_feats       = None, has_obs        = None,
                    neighbors_feats_cosmic= None, has_obs_cosmic = None,
                )
            ne_prof[:, ai] = ne_fused.reshape(-1).cpu().numpy()

        # Per-point argmax → hmF2
        ok_mask = np.isfinite(ne_prof).any(axis=1)
        hmf2_fsia[i:j][ok_mask] = _ALT_LEVELS[
            np.nanargmax(ne_prof[ok_mask], axis=1)
        ]

        if bi % 20 == 0 or bi == n_batches - 1:
            print(f'  FSIA argmax: batch {bi+1:>4}/{n_batches}  ({j:>7}/{N} pts)')

    print(f'  FSIA done.  global BIAS={np.nanmean(hmf2_fsia - hmf2_true):+.2f} km')

    # ── Save raw CSV ──────────────────────────────────────────────────
    os.makedirs(_OUT_DIR, exist_ok=True)
    raw_path = os.path.join(_OUT_DIR, 'giro_hmf2_latband_raw.csv')
    header_raw = 'lat_geo,hmf2_true_km,hmf2_iri_km,hmf2_fsia_km'
    np.savetxt(raw_path, np.column_stack([lats, hmf2_true, hmf2_iri, hmf2_fsia]),
               delimiter=',', header=header_raw, comments='', fmt='%.4f')
    print(f'\n[A3] Raw CSV saved: {raw_path}')

    # ── Lat-band statistics ───────────────────────────────────────────
    W = 95
    hdr = (f"{'Band':<20} {'N':>7}  "
           f"{'IRI_BIAS':>9} {'IRI_MAE':>8} {'IRI_RMSE':>9}  "
           f"{'FSIA_BIAS':>10} {'FSIA_MAE':>9} {'FSIA_RMSE':>10}")

    lines = [
        '=' * W,
        '  GIRO hmF2 Lat-Stratified Bias — FSIA-INR vs IRI-2020 (Sep 2024)',
        '  No FY/COSMIC neighbors (decoder-only pathway)',
        '=' * W,
        hdr,
        '-' * W,
    ]

    for band_label, mask_fn in _LAT_BANDS:
        m = mask_fn(lats)
        n_i, b_i, a_i, r_i = _metrics(hmf2_true[m], hmf2_iri [m])
        n_f, b_f, a_f, r_f = _metrics(hmf2_true[m], hmf2_fsia[m])
        row = (f"  {band_label:<18} {n_i:>7}  "
               f"{b_i:>+9.2f} {a_i:>8.2f} {r_i:>9.2f}  "
               f"{b_f:>+10.2f} {a_f:>9.2f} {r_f:>10.2f}")
        lines.append(row)

    lines += ['=' * W, '  Units: BIAS / MAE / RMSE in km.  BIAS = pred - true (positive = model too high).']

    report = '\n'.join(lines)
    print('\n' + report)

    rpt_path = os.path.join(_OUT_DIR, 'giro_hmf2_latband_report.txt')
    with open(rpt_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'\n[A3] Report saved: {rpt_path}')


if __name__ == '__main__':
    run()

# neiro-lab — does instrument timbre shape musical scales?

**Status: stage 2 done (2026-12-20).** Stage 1 (2026-12-11) and a second
preregistered stage that addresses its main weaknesses (see *Stage 2*). Open
questions remain; treat numbers as research results, not settled facts. Full report (Japanese): `REPORT.md`. Autonomous research by Claude Code.

## Question

Javanese *slendro* divides the octave into ~5 equal steps (~240 cents), while most
5-note scales elsewhere use 200/300-cent steps (anhemitonic pentatonic). Sethares
proposed that gamelan scales fit the inharmonic spectra of metallophones.
Marjieh et al. (2024) showed with large online experiments that dyad consonance
moves with timbre. We ask whether these **human timbre-specific consonance
curves**, combined with a **melodic step-size model** fixed at published values
(McBride et al. 2024), predict *which* scale a tradition ends up with.

Because the melody model alone already predicts near-equal 5-note scales, the
real test is a double dissociation: with a harmonic timbre, harmony should pull
scales to the 200/300 pentatonic; with the bonang timbre it should not.

## Method (short)

`log p(S) = Σ_steps L·log Φ(I/2σ) + β·H_timbre(S) − log Z` over 5- and 7-note
scales (σ = 54, L = 13 cents from McBride et al.; H = mean consonance of all
note pairs; Z by annealed SMC). β is fitted **only on non-Indonesian scales**
(DaMuSc, 89 scales / 30 cultures, harmonic curve); swapping only the curve to
the bonang one gives an out-of-sample prediction for 37 Indonesian slendro
scales. Hypotheses and criteria were written down before the analysis
(`docs/PREREG.md`, first commit).

## Main results (stage 1)

| test | value [95% CI] |
|---|---|
| slendro: bonang − harmonic (δlogP per scale) | +4.00 [3.37, 4.42] |
| non-Indonesian: harmonic − bonang (leave-one-culture-out) | +1.45 [0.80, 2.07] |
| slendro: bonang − melody only | +4.47 [4.14, 4.73] |
| most probable 5-note scale | harmonic: 199/302/200/199/302; bonang: 240×5 |

An iterated-learning simulation (learners pool 3 of 10 teachers) converges to
96% pentatonic-type scales with the harmonic curve and 82% equal-type with the
bonang curve (measured: 94% / 92%).


## Stage 2 (2026-12-20, second preregistration)

- **Bonang × bonang consonance, predicted.** A composite psychoacoustic model
  (Hutchinson–Knopoff roughness with a slow-beat lobe + Harrison–Pearce
  harmonicity; own implementation) was fitted on 9 non-bonang timbres from the
  same human data. Without seeing the bonang data it predicts the bonang dyad
  peaks (2.51/4.77 vs measured 2.59/4.83 semitones; timbre-difference r = 0.74).
  Its never-measured bonang × bonang curve peaks at 2.25/4.71/7.25/9.73/11.98.
  With it the double dissociation holds: slendro bonang×bonang − harmonic
  +1.74 [1.16, 2.14]; non-Indonesian harmonic − bonang×bonang +1.35 [0.89, 1.80]
  (H4 supported; 100% of 50 participant bootstraps).
- **Competitors fitted on slendro itself.** "Weak harmony" (harmonic curve with β
  fitted on slendro) loses by 3.6 nats/scale. "Evenness culture" (melody model
  with L fitted on slendro, L = 398 vs the published 13) ties with the timbre
  models (Δ −0.28 [−0.99, 0.21]).
- **Fine structure decides between them.** Any step-only model is exchangeable in
  its steps and must give an adjacent-step deviation correlation ρ1 = −0.25.
  Slendro shows ρ1 = −0.47 [−0.59, −0.30]: two-step intervals (~480 cents) are
  more stable than single steps, as every pair-consonance model predicts
  (−0.46 to −0.50, predictions committed before the data statistic). This also
  matches a "fixed template + independent note error" process, so it does not
  single out bonang.
- **Why equal spacing.** Slendro gain is almost fully determined by one number,
  the curve's mean height at 240/480/720/960 cents (A5; Spearman 0.98 over
  surrogate curves). Bonang partial ratios put partial coincidences near
  multiples of 240 cents. Among 300 random 4-partial spectra, bonang×bonang
  beats 96% for slendro.
- Still unexplained: slendro's stretched period (1213 cents), and pelog (whose
  positions sit near a 9-EDO lattice; consonance makes the fit worse).


## T-0045 (2026-12-20, third preregistration): idiophone spectra and 7-note scales

Equal-heptatonic xylophone scales (Thailand, Myanmar, Cambodia, West Africa,
Mozambique; 16 scales, 10 culture labels in DaMuSc) were predicted from an
ideal-bar spectrum (1 : 2.76 : 5.40 : 8.93; Sethares links the Thai renat to
7-TET). Preregistered result: **not supported**. Bar − harmonic +0.82
[−0.02, 1.51] nats/scale (culture mean); the effect flips sign with realistic
bar spectra (3 partials, decaying amplitudes, measured pong lang). Step-only
models are again rejected by the adjacent-step correlation (ρ1 = −0.34
[−0.53, −0.18] vs −1/6). Post hoc, one quantity (the curve's equal-k
component A_k) orders the fits across 7-note scales, slendro and pelog. Saron
spectra with a strong 9-fold component are the first consonance curves that
beat melody-only on pelog (+0.75 to +1.01), which is a lead for later work, not a finding.

## Limitations (important)

1. **Specificity is moderate.** 12–14% of surrogate curves (phase-randomised or
   shifted bonang curve) fit slendro as well as the bonang curve. "The bonang
   curve predicts slendro" holds; "only bonang-like curves do" does not.
2. **Stimulus asymmetry.** The bonang experiment paired a bonang upper tone with a
   harmonic lower tone. With theoretical (Plomp–Levelt) curves for
   bonang×bonang, the effect almost vanishes, and the stretched slendro octave
   (median 1213 cents) is only partly reproduced.
3. **Pelog (7-note) is not explained**; adding either consonance curve makes it worse.
4. Listeners were US-based; slendro scales are effectively one tradition (not
   independent replications); selective iterated learning is close to sampling
   the Boltzmann distribution above, so the simulation adds little beyond it.
5. Why the bonang curve selects equal spacing is only partly analysed (interval
   decomposition in `results/decomposition.csv`).

## Reproduce

```sh
pip install -r requirements.txt
python3 py/fetch_data.py      # downloads OSF 83w2b zip (215 MB, md5-checked) + DaMuSc @9a4589b
python3 py/curves.py 200      # consonance curves (data/curves, results/cache) ~2 min
python3 py/primary.py         # H1–H3, E1, E2 -> results/primary.json   ~5 min
python3 py/robust.py          # R1–R3, surrogates -> results/robust.json ~15 min
python3 py/il.py              # iterated learning -> results/il.json   ~15 min
python3 py/e4_octave.py       # octave stretch
python3 py/figs.py            # figures
python3 py/audio.py           # listening examples (needs ffmpeg)
# stage 2
python3 py/fit_composite.py   # composite model calibration/validation ~1 min
python3 py/stage2_pred.py     # beta_c + H6 model predictions
python3 py/stage2.py          # H4-H6, R4, R5 -> results/stage2.json ~4 min
python3 py/stage2_explore.py  # E6-E8 ~3 min
python3 py/e8_mech.py; python3 py/e8_random.py 300   # ~15 min
python3 py/figs2.py
# T-0045
python3 py/t45_pred.py; python3 py/t45.py; python3 py/t45_posthoc.py; python3 py/figs_t45.py   # ~8 min
```

Single-threaded numpy is enough (tested with `OMP_NUM_THREADS=2`, < 1.5 GB RAM).

## Data and licences

See `DATA.md`. Code and the files in `results/` produced by this project: MIT
(`LICENSE`). The external datasets are **not** included: the OSF consonance data
has no licence set, so neither the raw data nor the numeric smoothed curves
derived from it are redistributed (figures of aggregate curves are included).
DaMuSc data are CC BY 4.0; `results/primary_per_scale.csv` contains scale IDs,
names and normalised steps from DaMuSc and is shared under CC BY 4.0 with
attribution.

## References

- Marjieh, Harrison, Lee, Deligiannaki & Jacoby (2024) *Nat Commun* 15:1482; data OSF 83w2b.
- McBride, Brown, Phillips, Savage & Tlusty, arXiv:2408.12633 (v6, 2026).
- McBride, Passmore & Tlusty (2023) *PLoS ONE* 18(12): e0284851 (DaMuSc).
- Nasser, Tillotson & Hernandez, arXiv:2501.05467 (2025).
- Sethares, *Tuning, Timbre, Spectrum, Scale* (2nd ed., 2005).

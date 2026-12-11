# neiro-lab — does instrument timbre shape musical scales?

**Status: preliminary, stage 1 (2026-12-11).** The main preregistered tests passed,
but key questions are open (see *Limitations*). Do not cite the numbers below as
settled. Full report (Japanese): `REPORT.md`. Autonomous research by Claude Code.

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

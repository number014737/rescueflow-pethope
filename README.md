# RescueFlow + PetHope

**Sponsor the wait, optimise the pool.** A zero-cost fundraising system for animal shelters, built for the PetFinder.my × Kaggle **AI Fur Good** hackathon.

- **PetHope** — a model estimates how long each animal is likely to wait for adoption, as probabilities over wait bands (never an exact date). Donors who cannot adopt sponsor concrete days of care for an overlooked animal, with a renewable goal derived from expected stay.
- **RescueFlow** — donations to an explicit pooled fund ("where most needed") are split across shelters by water-filling optimisation that maximises days until the first shelter runs out of food. Directed donations are never redirected.

## Why it costs ~nothing to run

The model is a multinomial logistic regression (tabular features + TF-IDF over the listing description + explicit photo-count signals). Its weights are a 255 KB JSON embedded in a static page; inference runs in the visitor's browser. No server, no per-prediction cost, nothing to pause during judging. Marginal cost per 1,000 monthly users ≈ RM 0 (payment processing in production is a transparent percentage; donations flow directly to PetFinder.my/shelters — the system never custodies funds).

## Validation (stratified 5-fold CV, 14,993 listings)

| Model | Log loss | Accuracy | Quadratic kappa |
|---|---|---|---|
| Prior baseline | 1.4654 | — | — |
| Logistic, tabular (deployable) | 1.3688 | 0.3876 | 0.3211 |
| HistGradientBoosting (benchmark) | 1.3337 | 0.4109 | 0.3467 |
| Logistic + TF-IDF text | 1.3506 | 0.4029 | 0.3333 |
| **Final: + photo signals, Platt-calibrated** | **1.3449** | **0.4083** | **0.3455** |

Findings that shaped the product:

- The model recognises the forgotten: 62.7% of animals waiting 100+ days are predicted in that band.
- Zero-photo listings wait far longer (actual long-wait rate 72.4%); explicit photo signals repaired that segment's prediction (49.9% → 72.1%) and became a shelter-facing "add a photo" alert.
- Honest negative result: Pawpularity composition flags do not predict photo popularity (ridge RMSE 20.59 = mean baseline), so no predictive photo score is claimed from flags.
- Allocation validation (fictional example): RM 60 pool, shelters at 2/8/14 kg, 2 kg/day, RM 5/kg → equal split stocks out at 3.0 days; water-filling (RM 45/15/0) at 5.5 days.

## Repository layout

- `index.html` — self-contained demo (model weights embedded; open in any browser, works offline). Demo animals are synthetic profiles scored by the real model; payment is simulated and labelled.
- `model/rescueflow_model.json` — exported model weights, TF-IDF vocabulary/idf, Platt calibrator and CV metrics.
- `notebook/RescueFlow_PetHope_Notebook_Final.ipynb` — fully reproducible training/validation notebook (runs in the Kaggle competition environment where the starter datasets are mounted; competition data is used for training only and is not redistributed here).

## Limitations

Historical listings may not match today's population; expected stay is sensitive to the 120-day midpoint assumed for the censored 100+ day class; breed/state codes are platform-specific; consumption forecasts need shelter-reported stock, kept to a ~1-minute weekly update.

## License

MIT — see `LICENSE`.

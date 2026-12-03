# QuantBot - Quantitative Analysis of the Stock Market (ECGR 4105 Final Project)

**Team:** Chetan Kodiganti (PM, model build, hosting) · Danny Perez Enriquez (data retrieval, pre-processing) ·
Rayed Nayab (train & validation testing) · Ryan Moy (LLM testing, prompt structuring, final cross-validation)

QuantBot uses an **XGBoost classifier and an XGBoost regressor together**. They score a universe of 44 large-cap
US stocks on **1-Day bars from Alpaca**. An optional **local quantized LLM** adds a structured sentiment check, and
the bot places the resulting trades on an **Alpaca paper-trading account** once per workday.

```
Alpaca 1-Day bars ──► features (42, no look-ahead) ──► XGB classifier  P(stock beats SPY in 5 days)
                                                   └─► XGB regressor   E[5-day excess return]
                                                              │
                          both agree? (P ≥ tuned threshold AND E[r] > 0)
                                                              │
                         local LLM sentiment on candidates/holdings (JSON, optional)
                                                              │
                         BUY top-5 / CLOSE positions whose signal turned negative (paper account)
```

---

## Quick start

```bash
bash setup_env.sh                 # one time: creates conda env "quantbot4105", copies .env.example -> .env
conda activate quantbot4105
# put your Alpaca PAPER keys in .env  (without keys, data comes from yfinance so the project still runs)
python train.py                   # ~1-2 min: data -> features -> baselines -> XGB grid -> test -> CV -> report
python run_daily.py               # dry run: today's scores and decisions, no orders (run after 4:15 pm ET)
python run_daily.py --execute     # same, and submit the orders to the Alpaca PAPER account
```

Optional LLM. Any OpenAI-compatible local server works. Example with Ollama:
```bash
ollama pull qwen3.8:27b && ollama serve     # set LLM_MODEL=qwen3.8:27b in .env
```
If the LLM is not running, the bot logs a warning and trades on the XGBoost signals alone.

**Safety:** `quantbot/broker.py` always creates the Alpaca client with `paper=True`. `run_daily.py` does nothing
unless `--execute` is passed. Shorting is off by default (`allow_shorts` in `quantbot/config.py`).

## Files

| Path | What it does | Owner (per proposal) |
|---|---|---|
| `quantbot/config.py` | universe, horizon, split fractions, decision rule, trading sizes: every setting lives here | Chetan |
| `quantbot/data.py` | Alpaca `StockHistoricalDataClient` daily bars (split/dividend adjusted), yfinance fallback, cleaning, cache | Danny |
| `quantbot/features.py` | 42 scale-free features + labels | Danny |
| `quantbot/models.py` | chronological split, baselines, XGB grid search + early stopping, threshold, seed ensemble, walk-forward CV | Chetan / Rayed |
| `quantbot/evaluate.py` | back-test and all figures | Rayed |
| `quantbot/sentiment.py` | Alpaca news → pre-structured prompt → local LLM → JSON sentiment score | Ryan |
| `quantbot/broker.py` | Alpaca paper-trading wrapper | Chetan |
| `train.py` | full training/evaluation pipeline → `models/`, `reports/results.md`, `reports/figures/` | all |
| `run_daily.py` | the workday market sweep | Chetan |
| `setup_env.sh`, `environment.yml`, `requirements.txt` | the "pre-dependency file" for a Conda environment | all |

---

## How the lecture material is used

| Course topic (lecture) | Where / how in QuantBot |
|---|---|
| **Supervised learning; classification vs. regression** (L1) | Two supervised tasks on the same features: **binary classification** (will the stock beat SPY over 5 days?) and **multiple non-linear regression** (by how much?). |
| **Cost functions, gradient descent, learning rate** (L2) | XGBoost is *gradient boosting*: each new tree fits the gradient of the loss and is added with step size `learning_rate` (η), the same role α plays in gradient descent. η ∈ {0.02, 0.05} chosen by **grid search**. |
| **Data pre-processing: missing values, feature scaling** (L3) | Rows with missing values/inf are dropped. Features are made scale-free (returns, ratios, z-scores, cross-sectional ranks) so one model fits every ticker. For the linear/SVM baselines, `StandardScaler` is **fitted on the training set only** and then applied to val/test ("do not compute mean/std on test data"). |
| **Training vs. validation set; loss curves; over/under-fitting** (L3, L9) | Train / validation / test split **by date** (70/15/15). A random `randperm`-style shuffle would leak the future into training. A 5-day embargo separates the sets because each label looks 5 days ahead. `figures/learning_curves.png` shows the "Rule 2" pattern (training loss keeps falling while validation flattens), and `figures/capacity_vs_depth.png` shows the generalization gap growing with tree depth. |
| **Regularization: L2 / L1 penalties** (L3, L4, L15) | `reg_lambda` (L2) and `reg_alpha` (L1) on leaf weights are searched. Capacity limits (`max_depth`, `min_child_weight=50`) and **row/column subsampling** (0.7) act like dropout for trees. **Early stopping** on validation logloss stops training where the curves diverge. |
| **Logistic regression, sigmoid, binary cross-entropy, threshold** (L4) | Baseline: L2-regularized logistic regression. The XGB classifier uses the same loss (`binary:logistic` = sigmoid + BCE). The decision threshold is **tuned on validation** (`figures/threshold_tuning_val.png`) rather than fixed at 0.5. |
| **Classifier evaluation: confusion matrix, precision, recall, F1, imbalance** (L5) | Every classifier reports accuracy, precision, recall, F1, AUC, and logloss, with confusion matrices at 0.5 and at the tuned threshold. **Precision** is the metric we care about, since a false positive is a losing buy. Class imbalance is handled with `scale_pos_weight = #neg/#pos`. The project also shows why accuracy alone misleads (lecture's 95/5 example): the raw "up/down" target has a 56% base rate, so always predicting "up" already scores 56%. |
| **SVM / SVR, soft-margin C** (L6) | Baselines: linear SVM (C=0.01) for classification, linear SVR for regression. |
| **Why not a neural network** (L10-L15; proposal §3) | The proposal rejected NNs for data-hunger and overfitting. The results support that choice: even XGBoost, with ~86k training rows, overfits after about 30 trees. |

---

## Results (from `reports/results.md`, Alpaca SIP data 2016-2026, test = May 2025 - Nov 2026)

**Read this section before quoting any numbers.** Short-horizon stock returns are mostly noise, so the honest
result is a small edge, not a money machine.

| Model (held-out test set) | AUC | Accuracy | Precision |
|---|---|---|---|
| Logistic regression (L2) | 0.509 | 0.501 | 0.496 |
| Linear SVM | 0.509 | 0.502 | 0.497 |
| **XGBoost classifier** (5-seed ensemble) | **0.524** | 0.515 | 0.511 |
| **XGBoost @ tuned threshold** | 0.524 | **0.520** | **0.535** |
| **Combined rule** (XGB clf AND XGB reg agree) | - | - | **0.534** vs. 0.495 base rate |

* The linear models find almost **nothing** (AUC ≈ 0.51). XGBoost finds a weak non-linear signal (AUC ≈ 0.52).
* Combined buy signals on the test set beat SPY by **+0.42% per 5 days** on average, against +0.11% for all
  stock-days. In walk-forward CV (5 expanding folds, Oct 2020 - Nov 2026) the combined rule's precision beat the
  base rate in **all 5 folds**, and its mean excess return was higher in 4 of 5 (fold 1 was about equal).
* The regressor alone is barely better than predicting 0 (rank IC ≈ 0.00-0.04). Its main use is as the
  *agreement filter*.
* **Back-test caveat:** the top-5 test-period portfolio returned +41%, vs. +37% for an equal-weight basket of the
  universe and +27% for SPY. On a **risk-adjusted** basis it was *worse* than the equal-weight basket: Sharpe 1.06
  vs. 2.05, max drawdown -19.6% vs. -7.4%, beta ≈ 1.3. Concentrating in 5 names adds a lot of variance that a
  ~53% hit rate doesn't pay for. The per-signal statistics above are the better evidence of skill; the back-test
  shows the edge is too small to beat simple diversification after risk.
* **Lesson from tuning:** with yfinance data, the best single grid configuration scored 0.513 validation AUC while
  the same settings averaged over 5 seeds scored 0.503. That gap is the "winner's curse" of picking the max over
  many noisy validation scores. It is why the final models are seed ensembles and why the threshold is set by
  coverage (top 20%) rather than by the argmax of a jagged precision curve.
* **Data source matters a little:** the same pipeline on yfinance data gave test AUC 0.513 and combined precision
  0.523. Alpaca SIP (consolidated) data gave slightly better results; the free IEX feed only starts in Nov 2018.

### Live sweep example (dry run, data as of 2026-12-02, Qwen 3.8 27B sentiment)
4 candidates passed both models: MS, GS, MSFT, HD. Qwen read each stock's recent Alpaca/Benzinga headlines and
scored them +0.04, +0.24, +0.18 and -0.17. None fell below the -0.2 veto, so all 4 would be bought. The whole sweep
took about 2.5 minutes, mostly LLM time.

### Design decisions worth explaining in the report
1. **Target = excess return over SPY (default).** The raw "will it go up" target is dominated by whole-market
   moves, and the first version of the model hovered at the base rate. Predicting *relative* performance removes
   that common noise, balances the classes (~50/50), and answers the question a stock picker actually has.
   `python train.py --target raw` reproduces the raw-target version.
2. **One pooled model for all tickers** with scale-free features, which gives ~45x more training rows than
   per-ticker models.
3. **No shuffling, embargo gaps, train-only scaling.** These prevent look-ahead leakage, the most common way stock
   ML projects report fake accuracy.
4. **Production models are refit on all labelled data** using the tree count found by early stopping. All reported
   metrics come from the train-only models.

### Limitations / future work
* No survivorship-bias control: today's large caps were chosen with hindsight.
* Back-test ignores slippage beyond a flat 5 bps and assumes fills at the close.
* Data comes from Alpaca's SIP (consolidated) feed. The free plan blocks the most recent 15 minutes, so requests
  stop 16 minutes before now. Volume levels differ between feeds, so the only volume-level feature is a
  cross-sectional rank. Train and trade on the same `QB_DATA_SOURCE`/`ALPACA_DATA_FEED` for best results.
* The LLM layer runs live (Qwen 3.8 27B via Ollama) but its value is unmeasured: historical headline-time
  alignment would be needed to back-test it.
* Retrain every month or so. `run_daily.py` warns when the model is more than 45 days old.

---

## Report figures (`reports/figures/`)
`learning_curves.png` · `capacity_vs_depth.png` · `threshold_tuning_val.png` · `confusion_test_050.png` ·
`confusion_test_tuned.png` · `importance_classifier.png` · `importance_regressor.png` ·
`regressor_deciles_test.png` · `backtest_equity_test.png` · `walk_forward_cv.png`

CSV outputs: `metrics_all_models.csv`, `grid_classifier.csv`, `grid_regressor.csv`, `walk_forward_cv.csv`,
`backtest_test_period.csv`, `decisions_<date>.csv` (one per daily sweep).

*Educational project. Not investment advice. Paper trading only.*

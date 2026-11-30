# Payoff Builder (NIFTY 50 Research Prototype)

Drag nodes on either side of the current NIFTY 50 spot strike to shape your target expiry payoff, and find integer-lot European option legs on listed strikes that approximate it.

> **Status**: Stages 0 through 4 complete (NIFTY 50 config, synthetic Black-Scholes option chain, analytical expiry payoff engine, continuous LP fitter, constrained integer MILP fitter, and interactive web app).
> **Disclaimer**: Analysis only. Not investment advice, not an executable order, no broker connection, no scraping, no margin calculation, and no claim of positive expected value.

## Running Locally

### Tests (Stages 0–4)

```bash
pytest
```

### Interactive Web App (Python HiGHS Backend)

```bash
cd web && npm install && npm run build && cd ..
PYTHONPATH=src python3 -m payoff_builder.server
# Opens at http://127.0.0.1:8765
```

### Static Build (Browser HiGHS WASM)

The `web/dist` bundle also runs completely client-side with HiGHS WebAssembly in a Web Worker — zero backend required, suitable for static hosting (GitHub Pages, Netlify, Cloudflare Pages).

## Project Layout

```text
payoff-builder/
├── config/nifty50.json                  # Contract params (lot_size=65 as of 2026-11-30, strike_step=50, tick_size=0.05) + defaults
├── data/sample_nifty50_chain.csv        # Generated 119-strike synthetic NIFTY 50 chain
├── src/payoff_builder/
│   ├── config.py                        # Config dataclasses, JSON loader, runtime overrides
│   ├── models.py                        # OptionChain, strict integer-lot legs, PricedBasket, analysis models
│   ├── validation.py                    # Chain validation, liquidity filtering, target-curve checks
│   ├── synthetic.py                     # Black-Scholes European generator + CSV reader/writer
│   ├── payoff.py                        # Stage 1 analytical payoff engine (kinks, tails, S=0, break-evens)
│   ├── fitter_lp.py                     # Stage 2 continuous LP relaxation (HiGHS)
│   ├── fitter_milp.py                   # Stage 3 constrained integer MILP fitter (HiGHS)
│   └── server.py                        # Stage 4 local HTTP API + static server
├── web/                                 # Stage 4 Vite + TypeScript + HiGHS WASM interactive UI
└── tests/                               # 46 automated pytest tests covering Stages 0–4
```

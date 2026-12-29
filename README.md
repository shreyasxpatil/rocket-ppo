# rocket-ppo

2D AI Rocket Lander — Offline PyTorch PPO Trainer & Interactive Telemetry HUD.

## Structure

- `trainer/` — Python 3.13 (`uv`) deterministic 2D rocket physics, Gymnasium-compatible environment, PyTorch PPO trainer, and JSON weight exporter.
- `web/` — React, TypeScript, Vite, Tailwind CSS, and Vitest frontend running the exact 2D physics simulation and `9 → 64 → 64 → 2` MLP policy in-browser.

## Development

### Trainer (`trainer/`)

```bash
cd trainer
uv sync
uv run pytest
uv run ruff check .
```

### Web (`web/`)

```bash
cd web
npm install
npm test -- --run
npm run build
```

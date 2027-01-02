# Actual reproducible commands (V17-WEB-C01)

All commands run from `<WORKSPACE_ROOT>/autorobot_v17` unless noted.
Python is the pre-existing `env_isaaclab` Python 3.12; no packages were installed.
No Node/npm exists; browser dependencies are pinned under `web/vendor/`.

## Launch the local demo

```bash
cd web
python3 -m http.server 8000 --bind 127.0.0.1
# human opens http://127.0.0.1:8000/index.html  (Chrome 157; visible foreground window)
```

Static production bundle (reproducible offline copy, 74 files, 56.74 MB):

```bash
python3 web/scripts/build_dist.py
cd web/dist
python3 -m http.server 8000 --bind 127.0.0.1
# open http://127.0.0.1:8000/index.html
# subpath compatibility tested via /so101-lab/demos/autorobot-v17/index.html
```

## Export / fixtures / freeze (offline CPU only; CUDA hidden by v17 bootstrap)

```bash
python3 web/scripts/export_assets.py
python3 web/scripts/export_visual_map.py
python3 web/scripts/export_scheduler_fixtures.py
python3 web/scripts/freeze_manifest.py
python3 web/scripts/build_dist.py
```

## Browser golden parity tests (serve `web/` on 127.0.0.1:8765)

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory web
# Chrome CDP URL examples:
#   http://127.0.0.1:8765/tests/test_core.html
#   http://127.0.0.1:8765/tests/test_scheduler_logic.html
#   http://127.0.0.1:8765/tests/test_sched.html
```

Automation wrapper used (stdlib HTTP + raw CDP WebSocket client, isolated profile
`web/.chrome-profile`):

```bash
python3 web/scripts/run_paced_panel.py \
  --cases back_171003,side_right_171022,side_left_171011 \
  --label-prefix paced_online --out-dir output/V17-WEB-C01/primary --port 9387
python3 web/scripts/run_paced_panel.py \
  --cases "" --offline-case side_right_171022 \
  --label-prefix paced_offline --out-dir output/V17-WEB-C01/primary --port 9388
```

Unpaced no-rendering benchmark: open `http://127.0.0.1:8765/benchmark.html` and click
"Run all 3 primary cases" (automation invokes `window.runBenchmark()` with the same
page; result saved to `output/V17-WEB-C01/benchmarks/unpaced_browser.json`).

UI control test (DOM clicks Start/Pause/Resume/Reset) and online network/console
evidence were recorded via headless CDP on `http://127.0.0.1:8765/index.html`:
results `evidence/ui_controls.json`, `network/online_load_network.json`.

## Key results/evidence paths

- `output/V17-WEB-C01/browser_manifest_frozen.json` (sha256 `52e0fd7d2f7707f18b2b782327d184fc214368a61d2972de04d7e261be118815`)
- `output/V17-WEB-C01/parity/` — actor/observation/initial/contact/scheduler golden tests
- `output/V17-WEB-C01/benchmarks/` — unpaced JSON + CSV timing samples/comparison
- `output/V17-WEB-C01/primary/` — foreground paced online/offline JSON + CSVs/segment results
- `output/V17-WEB-C01/screenshots/`, `network/`, `evidence/`, `audits/`
- `output/V17-WEB-C01/FINAL_REPORT.md`, `state.json`, `PROGRESS.md`, `EXPERIMENT_LOG.md`,
  `resource_ledger.jsonl`, `COMPONENT_PROVENANCE.md`, `REPRODUCIBILITY_AUDIT.md`,
  `deferred_issues.md`

## Leak/process check command used

```bash
ps -eo pid,ppid,cmd | grep -E 'http.server 87|remote-debugging-port=93|run_paced_panel' | grep -v grep
# no campaign server/browser jobs left running
```

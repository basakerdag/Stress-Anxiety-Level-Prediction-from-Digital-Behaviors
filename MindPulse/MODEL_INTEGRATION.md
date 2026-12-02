# Model integration contract (for ML teammate)

The app is currently in DEMO mode. Once the trained model is ready, deploy an inference service reachable from the phone. In `src/modelAdapter.js`, change `MODEL_MODE` to `api` and set `MODEL_API_URL` to the reachable server IP/HTTPS domain. A localhost URL on a phone points to the phone, not the development PC.

## POST /predict
Request (JSON):
```json
{"features":{"screen":8,"unlocks":110,"switches":25,"notifications":150,"work":60,"typing":7,"night":60,"sleep":6,"steps":4000,"social":3,"news":1.5,"calls":15,"hrv":45,"pulse":72}}
```

Response (JSON):
```json
{"stress":47,"anxiety":45,"factors":[{"key":"sleep","label":"Sleep duration","score":6.4},{"key":"steps","label":"Daily steps","score":-2.1}]}
```

`stress` and `anxiety` are required numbers in [0,100] for the current UI. If the dataset only supports stress, revise the app to hide anxiety instead of fabricating it. `factors` is optional and must be calculated by a genuine explanation method before calling it SHAP. A positive `score` means upward contribution to the modeled output; define the exact units and baseline in the research report. Never use target labels or test-set information as inference features.

Recommended backend: Python FastAPI, with preprocessing and trained pipeline serialized together. Only use features the dataset supports, keep feature ordering and units consistent, and ensure group-wise leakage-safe evaluation. Do not claim the phone app passively reads screen time, notifications or HRV: these inputs are manual in this prototype.

## Test
1. Keep `MODEL_MODE='demo'` to test UI without a server.
2. Start the model server on a LAN-reachable host (bind `0.0.0.0`, configure firewall).
3. Change URL and mode in adapter, restart Expo.
4. Submit sample features and verify outputs match the model's direct Python predictions.
5. Check disconnected-server error behavior; it should not silently fall back to demo predictions.

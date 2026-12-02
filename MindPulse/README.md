# MindPulse — Stress & Anxiety Prediction (Mobile UI)

A React Native + Expo **UI prototype** for the course project. The current scoring logic is a clearly labeled demo, **not a trained ML model or medical assessment**. The history is saved locally on the device.

## Run on Windows
1. Install Node.js LTS and Expo Go on your phone.
2. Extract this ZIP.
3. Double-click `START_WINDOWS.bat` (first launch installs dependencies, so internet is required).
4. Scan the QR code with Expo Go. Keep phone and computer on the same Wi-Fi.
5. If LAN fails, run `npx expo start --tunnel` in the project directory (requires internet).

## Model integration
Replace `src/modelAdapter.js` `predictStress()` with a call to the trained model API. Keep the output shape `{ stress, anxiety, factors, source }`. **Do not label demo results as actual SHAP explanations.**

## Screens
Home, Digital Behavior, AI Analysis, History, Settings (theme). No phone sensors are collected. No account or server required.

## Prepared model integration
See `MODEL_INTEGRATION.md` for the JSON API contract. The app is still a demo until a trained backend is connected.

## SDK 58 surumu
Bu paket iOS Expo Go SDK 58 icin guncellenmistir. Windows'ta START_WINDOWS.bat dosyasini calistirin. Ilk acilista Expo uyumlu paketleri indirir. Gercek cihazda henuz dogrulanmamistir. Hata olursa terminal ciktisini paylasin.

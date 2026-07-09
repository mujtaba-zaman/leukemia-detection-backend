# AI-Based Leukemia Detection System — Technical Documentation

> This document describes the complete system as actually implemented across three
> codebases: the Python model/API backend, the React web frontend, and the Expo
> mobile app. It is written so another AI assistant can understand the system
> without reading the source code.

---

## 1. Project Overview

- **Project title:** AI-Based Leukemia Detection System (internal brand: **LDS — Leukemia Detection System**).
- **Purpose:** Classify peripheral blood-smear microscopy images into leukemia
  categories using a deep-learning model, with visual explainability (Grad-CAM)
  and downloadable clinical-style PDF reports. It is an educational/research
  Final Year Project — **not** a medical device.
- **Main functionalities:**
  - Email/password authentication with **admin-approval** gating and role-based access (user / admin).
  - Upload a blood-smear image + patient demographics → run AI analysis.
  - Model returns predicted leukemia class, confidence score, per-class probabilities, and a Grad-CAM heatmap.
  - Pre-inference **image validation** to reject non-smear / low-quality images.
  - Per-user results history and detail view; PDF report generation.
  - Admin console: platform analytics, all reports, activity feed, user management (approve/reject/remove/role-change).
  - Two client apps (web + mobile) sharing the same Firebase backend and the same FastAPI model API.

---

## 2. Frontend (Website)

- **Framework/library:** React 19 (function components + hooks).
- **Build tool:** Vite 8.
- **Language:** TypeScript.
- **UI technologies:**
  - Tailwind CSS v4 (via `@tailwindcss/vite`), with a CSS-variable design-token system (`--ld-*`) for light/dark theming.
  - Framer Motion (animations).
  - Recharts (charts: line + pie + bar).
  - lucide-react (icons).
  - jsPDF (client-side PDF generation).
- **Routing:** react-router-dom v7.
- **Main pages/modules:**
  - Public: **Login**, **Register**.
  - User: **Dashboard**, **Upload**, **Results** (history list), **Result Detail** (`/result/:id`), **Settings**, **About**.
  - Admin: **Admin Dashboard** (analytics), **Users** (management), **Reports**, **Activity**, **Admin Settings** (`/admin/settings`), **About** (`/admin/about`).
- **Folder structure (web, `folesia-ai/`):**
  ```
  src/
    components/     GlassCard, Button, Logo, ThemeToggle, PatientInfoForm,
                    ChangePasswordCard, SidebarUserMenu, LoadingScreen, ...
    constants/      leukemia.ts (class labels/normalization), admins.ts (super-admins)
    context/        AuthContext, ThemeContext (+ defs)
    hooks/          useAuth, useTheme, useNotificationPref
    layouts/        AuthLayout, UserLayout, AdminLayout
    pages/          Login, Register, About, user/*, admin/*
    routes/         AppRoutes, ProtectedRoute, AdminRoute, PublicRoute
    services/       firebase, uploadImageApi, uploadService, userService, aboutTeamApi
    utils/          detectCancer, gradCamHeatmap, generateReportPdf, backendImage,
                    email, coerceDetectionResult, coercePatientInfo, patientForm,
                    firebaseAuthErrors, chartTheme, userDisplay
  types/            *.d.ts (auth, user, upload, leukemia, ...)
  public/brand/     lds-logo.png    public/report/ report-bg.png
  ```

---

## 3. Mobile Application

- **Framework:** Expo (SDK 54) + React Native 0.81, using **expo-router** (file-based routing).
- **Language:** TypeScript.
- **Main screens:**
  - Auth: **Login**, **Register** (both with theme toggle + password show/hide).
  - User (bottom tabs): **Dashboard (Home)**, **Analyze (Upload)**, **Results**, **Settings**; plus **Result Detail** (`result/[id]`, pushed over tabs).
  - Admin (bottom tabs): **Analytics (index)**, **Reports**, **Activity**, **Users**, **Settings**; plus **Result Detail** (`(admin)/result/[id]`).
- **Navigation architecture:**
  - Root `app/_layout.tsx` wraps everything in `GestureHandlerRootView → SafeAreaProvider → ThemeProvider → AuthProvider`, then an **AuthGate** that redirects by auth state + role using `expo-router` `Slot`/`useSegments`.
  - Route groups: `(auth)`, `(app)` (user tabs), `(admin)` (admin tabs). Admins may visit the user view; plain users are blocked from `(admin)`.
- **Folder structure (mobile, `folesia-mobile/`):**
  ```
  app/                       expo-router routes
    _layout.tsx              providers + AuthGate
    index.tsx                landing (redirects)
    (auth)/                  login, register
    (app)/                   dashboard, upload, results, settings, result/[id]
    (admin)/                 index, reports, activity, users, settings, result/[id]
  src/
    components/  GlassCard, Button, Screen, ui (Field/Banner/Pill/etc.),
                 SelectField, Logo, ThemeToggle, PatientForm, ProfileHeader,
                 ChangePasswordCard, BarChart, ResultDetailView
    config.ts    env-derived config + rewriteBackendHost()
    constants/   leukemia.ts, admins.ts
    context/     AuthContext
    hooks/       useNotificationPref
    services/    firebase, detectCancer, uploadImageApi, uploadService, userService
    theme/       colors.ts (ported --ld-* tokens), ThemeContext
    types/       index.ts
    utils/       patientForm, generateReportPdf, firebaseAuthErrors, email, userDisplay
  assets/brand/  lds-logo.png, lds-splash.png, report-bg.png
  ```

---

## 4. Backend

- **Framework:** **FastAPI** (NOT Flask), served by Uvicorn (ASGI).
- **Language:** Python 3.10+.
- **API architecture:** REST-style JSON endpoints + static file serving; multipart/form-data uploads. Model is loaded once at app startup via a FastAPI `lifespan` context; inference is synchronous per request. CORS enabled (configurable via `CORS_ORIGINS`).
- **Folder structure (backend, `FYP-Train Model/`):**
  ```
  api/
    main.py               FastAPI app: endpoints, model load, inference pipeline
    grad_cam.py           Grad-CAM overlay generation for EfficientNet-B0
    image_validation.py   Pre-inference heuristic + softmax validation gates
    requirements.txt      API dependencies
    uploaded_images/      saved uploads (served at /uploads) — gitignored
    outputs/              saved Grad-CAM heatmaps (served at /outputs) — gitignored
  train_leukemia_classifier.py   local training script
  train_kaggle.py                Kaggle training script
  leukemia_classifier.pth        trained model weights (state dict)
  class_names.txt                class order (must match training)
  ```
- **Main backend modules:**
  - `main.py` — endpoints, EfficientNet-B0 loading, preprocessing transform, softmax inference, Grad-CAM invocation, static mounts.
  - `grad_cam.py` — hooks the last block of `model.features`, computes gradient-weighted activation map, applies a jet colormap, and blends it as an overlay (alpha ≈ 0.48); saves JPEG.
  - `image_validation.py` — heuristic screening (min size, texture/flatness, near-white fraction) and softmax gates (min top-1 prob, min top1−top2 margin, max entropy); optional binary-model hook (not implemented).

---

## 5. API Endpoints (FastAPI)

The backend exposes **three** functional endpoints plus two static mounts. It does
**not** implement login/register/dashboard/history as APIs — those are handled by
**Firebase directly from the clients** (see §8/§9). Documented as implemented:

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/health` | Liveness check; returns `{ status: "ok", device: "cpu" \| "cuda" }`. |
| `POST` | `/upload` | Multipart `file` (image). Saves to `uploaded_images/`, returns `{ url, imageUrl }` (absolute URL under `/uploads/…`, built from `API_PUBLIC_URL`). |
| `POST` | `/predict` | Multipart `file` (PNG/JPG). Runs validation → inference → Grad-CAM. Returns the prediction payload (below) or **HTTP 422** with structured validation detail if the image is rejected. |
| `GET`  | `/uploads/{name}` | Static serving of uploaded images. |
| `GET`  | `/outputs/{name}` | Static serving of generated Grad-CAM heatmaps. |

**`/predict` success response (`PredictResponse`):**
```json
{
  "predicted_class": "AML",              // short label: ALL, AML, CLL, CML, Healthy
  "confidence_score": 100.0,             // top-1 softmax as percent (0–100)
  "heatmap_image_path": "/outputs/heatmap_<hex>.jpg",
  "prediction": "AML Train",             // raw training class name
  "class_index": 1,
  "confidence": 100.0,                   // backward-compatible duplicate
  "probabilities": { "ALL Train": 0.0, "AML Train": 100.0, "CLL Train": 0.0, "CML Train": 0.0, "H Train": 0.0 }
}
```

**Login / Register / Generate Report / Dashboard / History** are **not** FastAPI
endpoints:
- Login/Register/password reset/change → Firebase Authentication (client SDK).
- Generate Report (PDF) → generated **client-side** (jsPDF on web, expo-print on mobile).
- Dashboard/History → Firestore queries (client SDK), not a REST API.
- Grad-CAM → produced inside `/predict`, served as a static image at `/outputs/…`.

---

## 6. AI Model

- **Model:** EfficientNet-B0 (from `torchvision.models`).
- **Why EfficientNet-B0:** strong accuracy-to-compute ratio suitable for student
  hardware; compound-scaled architecture gives good accuracy with far fewer
  parameters than heavier CNNs — practical for transfer learning on a modest
  medical image dataset.
- **Transfer learning:**
  - Backbone initialized with **ImageNet** pretrained weights (`IMAGENET1K_V1` in the local script; `EfficientNet_B0_Weights.DEFAULT` on Kaggle).
  - The final classifier layer `model.classifier[1]` is replaced with `nn.Linear(in_features, num_classes)` sized to the dataset classes.
  - All parameters are optimized (no layer freezing in the scripts).
- **Input image size:** 224×224 RGB, normalized with ImageNet mean `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`.
- **Output classes (5):** training labels `ALL Train`, `AML Train`, `CLL Train`, `CML Train`, `H Train` → mapped to short labels **ALL, AML, CLL, CML, Healthy**.
- **Training configuration:**
  - Batch size: 16 · Epochs: 15 · Learning rate: 1e-4 · Optimizer: Adam · Loss: CrossEntropyLoss.
  - Device: CUDA if available, else CPU.
  - Evaluation: accuracy per epoch + `classification_report` + confusion matrix (matplotlib/seaborn).
- **Model export format:** PyTorch **state dict** saved as `leukemia_classifier.pth` (`torch.save(model.state_dict(), ...)`); reloaded by rebuilding the architecture and calling `load_state_dict`. (~16 MB.)

---

## 7. Dataset

Based on the training scripts:
- **Source:** a Kaggle Leukemia dataset (`mujtabaarif0323/leukeamia-dataset`, "Leukemia_Dataset"); also referenced locally at `Leukemia_Dataset/`.
- **Layout:** PyTorch **ImageFolder** format with `train/` and `test/` subfolders, one folder per class.
- **Class-wise distribution:** 5 classes — `ALL Train`, `AML Train`, `CLL Train`, `CML Train`, `H Train`.
- **Train/test split:** provided by the dataset's `train/` and `test/` directories (loaded via `datasets.ImageFolder`).
- **Image preprocessing:** resize to 224×224, `ToTensor`, ImageNet normalization.
- **Image augmentation (train only):** `RandomHorizontalFlip`, `RandomRotation(10)`. Test set uses resize + normalize only.
- **Total / exact per-class image counts:** determined by the dataset folders at
  training time; not hard-coded in the code (`train_dataset.classes`/`ImageFolder`
  discover them dynamically). Exact counts should be taken from the dataset itself.

---

## 8. Database

- **Backend platform:** Firebase (Google).
  - **Firebase Authentication:** YES — email/password sign-in.
  - **Cloud Firestore:** YES — primary datastore (NoSQL, document/collection).
  - **Realtime Database:** NO.
  - **Firebase Storage:** Configured (`storage.rules` present, used for About-page team photos); blood-smear images themselves are stored on the **FastAPI server's disk** (`uploaded_images/`), not Firebase Storage.
  - **SQL database:** NO.
- **Firestore collections:**
  - `users/{uid}` — `{ uid, name, email, role: 'user'|'admin', status: 'pending'|'approved'|'rejected'|'removed', createdAt }`.
  - `uploads/{id}` — `{ userId, userEmail, userName, imageUrl, patient{…}, result{…}, createdAt }`.
  - `activity/{id}` — `{ type: 'user_registered'|'image_uploaded', userId, userName, userEmail, imageUrl?, resultCategory?, uploadId?, createdAt }`.
  - `about/team` — team profile photo URLs (About page).
- **Security:** enforced by `firestore.rules` (role checks, self-vs-admin write rules, protected super-admins, status-transition constraints).

---

## 9. Authentication

- **Provider:** Firebase Authentication (email/password), with client SDK on both web and mobile. Mobile persists the session via AsyncStorage (`getReactNativePersistence`).
- **User roles:** `user` and `admin` (stored in `users/{uid}.role`). Two protected **super-admin** emails (`syedmujtabaarif@gmail.com`, `minhalzehra@gmail.com`) can never be demoted, rejected, or removed (enforced in UI **and** Firestore rules).
- **Registration process:**
  1. `createUserWithEmailAndPassword` → set `displayName`.
  2. Create `users/{uid}` with `role:'user'`, **`status:'pending'`**; log a `user_registered` activity.
  3. Immediately **sign out** — no session until an admin approves.
  4. UI shows an "awaiting administrator approval" confirmation.
- **Login process:** `signInWithEmailAndPassword` → read `users/{uid}` → gate on status:
  - `pending`/`rejected` → sign out + `AccountPendingError`.
  - `removed` or missing profile → sign out + `AccountRemovedError`.
  - `approved` (or legacy docs without a status field, treated as approved) → session granted; redirect by role.
- **Password handling:**
  - Passwords are managed entirely by Firebase (never stored in Firestore).
  - **Forgot password:** `sendPasswordResetEmail` from the login screen.
  - **Change password:** reauthenticate (`EmailAuthProvider.credential` + `reauthenticateWithCredential`) then `updatePassword` — in Settings (web admin + mobile).
  - Email inputs are normalized (lowercased, stripped of whitespace/invisible characters) to avoid spurious "invalid email" errors.
- **Session management:** `onAuthStateChanged` listener drives auth state; web uses default persistence, mobile uses AsyncStorage persistence. Route guards (`ProtectedRoute`/`AdminRoute` on web; `AuthGate` on mobile) enforce access.
- **Account removal:** admin "Remove" is a **soft-delete** — sets `status:'removed'` (Firestore doc kept, login blocked, restorable). The Firebase Auth record is **not** deleted from the client (that requires the server-side Admin SDK); a removed email therefore cannot be reused until manually deleted in the Firebase console.

---

## 10. Dashboard

**User Dashboard** (per-user KPI cards from that user's `uploads`):
- Total Uploads, Reports Generated, Last Result Score (%), Accuracy % (model benchmark constant), plus quick actions (Upload / View results).

**Admin Dashboard / Analytics** (platform-wide, from `uploads` + aggregate counts):
- **KPI stat cards:** Total Users, Total Uploads (via `getCountFromServer` aggregate counts), Leukemia Cases (+ detection-rate %), Average Confidence.
- **Upload trends graph:** uploads per day for the last 7 days (line chart on web, bar chart on mobile).
- **Detection distribution graph:** count per leukemia class (pie chart on web; colored horizontal bars on mobile), using fixed per-class colors.

---

## 11. Report Generation

Reports are generated **on the client** (no backend PDF endpoint):
- **Web:** jsPDF — renders an A4 report with the `report-bg.png` background, double border frame, header, and sections; embeds images by fetching them and converting to data URLs.
- **Mobile:** expo-print (HTML → PDF) + expo-sharing (share sheet); images (original, Grad-CAM, background) are fetched and embedded as **base64 data URIs** so they render reliably; layout is clamped to a single A4 page.
- **Report contents:**
  - Report metadata: report ID (`LDS-<year>-<suffix>`), date, time.
  - **Patient details:** full name, patient ID, age, gender, blood group, contact, hospital/lab, test date, doctor (optional), symptoms/notes (optional).
  - **Diagnosis result:** predicted class (short + full label) and **confidence score %** (styled in brand red).
  - **AI Visual Interpretation:** original blood-smear image + **Grad-CAM heatmap** side by side, with a low→high saliency legend.
  - **Prediction probabilities:** per-class scores (ALL, AML, CLL, CML, Healthy) — shown as a bar chart in the result screen.
  - Footer disclaimer ("educational/research; not a medical device").

---

## 12. Technologies Used

- **Languages:** Python (backend/model), TypeScript (web + mobile).
- **AI / ML:** PyTorch, torchvision (EfficientNet-B0), scikit-learn (metrics), NumPy; matplotlib + seaborn (training visualizations).
- **Image processing:** Pillow (PIL), NumPy (Grad-CAM math, validation heuristics), custom jet-colormap overlay.
- **Backend:** FastAPI, Uvicorn, python-multipart, Pydantic.
- **Web frontend:** React 19, Vite 8, TypeScript, Tailwind CSS v4, Framer Motion, Recharts, lucide-react, jsPDF, react-router-dom.
- **Mobile:** Expo SDK 54, React Native 0.81, expo-router, expo-image-picker, expo-image, expo-print, expo-sharing, expo-linear-gradient, react-native-reanimated, react-native-gesture-handler, react-native-safe-area-context, @react-native-async-storage/async-storage, @expo/vector-icons.
- **Backend-as-a-service / DB:** Firebase (Authentication, Cloud Firestore, Storage), firebase JS SDK v12.
- **Dev tools:** Git/GitHub, ESLint, TypeScript compiler, Kaggle (training), npm.

---

## 13. Project Architecture (data flow: upload → prediction)

1. **Auth:** user signs in (Firebase); route guards allow access based on role/status.
2. **Capture:** user selects/captures a blood-smear image and fills the patient form (client-side validation).
3. **Upload:** client POSTs the image (multipart) to FastAPI `/upload`; server saves it and returns a public URL.
4. **Predict:** client POSTs the image to FastAPI `/predict`:
   - Backend runs **heuristic validation** (size, texture, near-white) → 422 if it looks like a non-smear/logo/blank.
   - Preprocess (resize 224², normalize) → EfficientNet-B0 forward → **softmax**.
   - **Softmax gates** (min top-1, min margin, max entropy) → 422 if uncertain/out-of-distribution.
   - **Grad-CAM** overlay generated for the predicted class, saved to `/outputs/…`.
   - Returns predicted class, confidence, per-class probabilities, heatmap path.
5. **Persist:** client writes an `uploads/{id}` document to Firestore (image URL, patient info, full result) and an `activity` entry.
6. **View / Report:** client reads the upload from Firestore for the Result Detail screen and generates a PDF on demand.
- **Fallback:** if the prediction API is not configured/reachable, the clients fall back to a **local mock classifier** (random class + probabilities) so demos still run; the web mock also produces a client-side Grad-CAM-style heatmap.
- **Host resilience:** because saved image URLs embed the server's `API_PUBLIC_URL` (a LAN IP that can change on DHCP), clients rewrite backend image hosts at display/report time — mobile via `rewriteBackendHost`, web via `resolveBackendImage` (routes through the Vite `/api` proxy).

---

## 14. Folder Structure (overall)

Three sibling repositories:
- **`FYP-Train Model/`** (backend + model): `api/` (FastAPI service), training scripts, `leukemia_classifier.pth`, `class_names.txt`.
- **`folesia-ai/`** (web frontend): Vite + React app (see §2), plus `firestore.rules`, `storage.rules`, `firebase.json`, `vite.config.ts` (with `/api` → backend proxy).
- **`folesia-mobile/`** (mobile app): Expo + expo-router app (see §3), `app.json`, `babel.config.js`, `.npmrc`.

GitHub repositories:
- Backend → `leukemia-detection-backend`
- Frontend → `leukemia-detection-frontend`
- Mobile → `leukemia-detection-mobile`

---

## 15. Deployment / Connecting Model to Clients

- The AI model runs inside the **FastAPI** service (`uvicorn main:app --host 0.0.0.0 --port 8000`), loaded once at startup.
- **Web:** `vite.config.ts` proxies `/api` → `VITE_BACKEND_URL` (default `http://localhost:8000`). The web app calls `/api/upload` and `/api/predict`; images are served back through the same proxy.
- **Mobile:** configured via `EXPO_PUBLIC_BACKEND_URL` (the PC's **LAN IP**, e.g. `http://192.168.1.x:8000`, so a physical phone on the same Wi-Fi can reach it). `config.ts` derives `/upload` and `/predict` URLs; `API_PUBLIC_URL` on the server should match so returned image URLs are reachable.
- **Firebase** is shared by both clients (same project) for auth + Firestore.
- Environment variables are kept out of git (`.env` gitignored; `.env.example` templates committed). Firebase **web** config keys live in client `.env` files (`VITE_FIREBASE_*` / `EXPO_PUBLIC_FIREBASE_*`).

---

## 16. Testing

- **Automated test suites:** none are present in the codebase (no unit/integration/e2e test files).
- **Type checking:** TypeScript `tsc --noEmit` is used on web and mobile as a static-analysis gate; ESLint is configured.
- **Build verification:** web `vite build` and mobile `expo export` are used to confirm the apps compile/bundle.
- **Model testing / evaluation:** the training scripts evaluate the model on the held-out `test/` split each epoch (accuracy) and produce a **classification report** (precision/recall/F1 per class) and a **confusion matrix** at the end.
- **Runtime validation (defensive):** the `/predict` pipeline includes heuristic + softmax **input validation** to reject invalid/out-of-distribution images (not a test suite, but a correctness safeguard).
- **Manual/system testing:** performed by running the backend + clients end-to-end (upload → predict → report).

---

## 17. Additional Technical Details

- **Grad-CAM:** hooks `model.features[-1]`; forward hook captures activations, full backward hook captures gradients for the predicted class; CAM = ReLU(Σ channel-mean-gradient × activation), min-max normalized, bilinearly upsampled to the original size, jet-colored, and alpha-blended (~0.48) over the RGB image; saved as JPEG (quality 92).
- **Image validation thresholds (env-tunable):** `VALIDATION_MIN_CONFIDENCE` (0.78), `VALIDATION_MIN_MARGIN` (0.14), `VALIDATION_MAX_ENTROPY` (0.95 nats), `VALIDATION_MIN_IMAGE_SIDE` (160 px), `VALIDATION_MIN_TEXTURE_MEAN` (2.0), `VALIDATION_MAX_NEAR_WHITE` (0.42). A binary-classifier validation hook exists but is not implemented.
- **Backend env vars:** `API_PUBLIC_URL`, `CORS_ORIGINS`, `LEUKEMIA_TRAIN_DIR` (fallback class-name source), plus the validation thresholds above.
- **Class-name handling:** `class_names.txt` defines class order and must match training; the API maps raw training labels (`* Train`, `H Train`) to short UI labels (ALL/AML/CLL/CML/Healthy).
- **Response compatibility:** `/predict` returns both a "spec" shape (`predicted_class`, `confidence_score`, `heatmap_image_path`) and legacy fields (`prediction`, `class_index`, `confidence`, `probabilities`); the clients' `detectCancer` normalizer handles multiple shapes.
- **Theming:** a single design-token system (`--ld-*` CSS variables on web; a ported `colors.ts` palette on mobile) drives light (white + medical red) and dark (charcoal + cyan/violet) modes; theme choice persisted (localStorage on web, AsyncStorage on mobile).
- **Dependency note (mobile):** Expo SDK 54 with `.npmrc` `legacy-peer-deps=true`; reanimated v4 requires `react-native-worklets` (configured in `babel.config.js`).
- **Not implemented / clarifications:** no email-verification step (approval is via admin only); no Realtime Database; no server-side report API; blood-smear images stored on the API server's filesystem (not Firebase Storage); no automated test suite.

# ReCare AI v10 — Ollama connection repair

## What changed in v10
- The AI assistant now checks Ollama's installed models before sending a prompt.
- The model selector is populated from the models actually installed on this computer. It automatically selects `qwen2.5:3b` when available, instead of leaving unavailable Llama/Qwen options selected.
- If Ollama returns an HTTP error or the browser blocks the request, the chat now displays a more useful error message.
- The staff patient-message generator, patient messaging, portals, local demo records, and existing UI are retained from v9.

## 1. Start Ollama and confirm the model
Open PowerShell and run:

```powershell
ollama list
```

You should see `qwen2.5:3b`. If it is missing, run:

```powershell
ollama pull qwen2.5:3b
```

Check that the local Ollama API is running by opening this address in Chrome or Edge:

`http://127.0.0.1:11434/api/tags`

It should show JSON containing your installed model.

## 2. Allow the browser to call local Ollama
Because this app is opened directly as an HTML file (`file://`), the browser may block requests to Ollama unless its allowed origins include the file origin.

Run this once in PowerShell:

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_ORIGINS", "*", "User")
```

Then **fully quit Ollama** from its system-tray icon (not just close the window) and reopen the Ollama desktop app. This environment setting is broad; use it only on a trusted demo computer. Remove it after the demo if you no longer need browser access.

## 3. Open ReCare AI
1. Extract this ZIP.
2. Open the `ReCare_AI_v10` folder.
3. Double-click `index.html` in Chrome or Edge.
4. Sign in with a demo account below.
5. Patient → AI health assistant → press **Check connection**.
6. The model selector should show only models detected on your computer. With the current setup it should select `qwen2.5:3b`.

No Python, Node.js, Streamlit, or separate website server is required. Ollama itself must remain running in the background.

## 4. Demo accounts

| Portal | Username | Password |
|---|---|---|
| Patient | `patient1` | `Patient@123` |
| Patient 2 | `patient2` | `Patient@123` |
| Doctor | `doctor1` | `Doctor@123` |
| Doctor 2 | `doctor2` | `Doctor@123` |
| Doctor 3 | `doctor3` | `Doctor@123` |
| Hospital staff | `staff1` | `Staff@123` |

## 5. If the chat still fails
Run this direct API test in PowerShell. Copy only the commands, not the `PS C:\...>` prompt:

```powershell
$body = @{
    model = "qwen2.5:3b"
    messages = @(
        @{
            role = "user"
            content = "Explain diabetes in simple terms."
        }
    )
    stream = $false
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
    -Uri "http://127.0.0.1:11434/api/chat" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

- If this PowerShell test works but the browser says `Failed to fetch`, it is a browser-origin/Ollama restart configuration issue. Recheck step 2.
- If PowerShell returns `404 model not found`, run `ollama pull qwen2.5:3b` and retry.
- If `/api/tags` does not open, Ollama is not running. Reopen the Ollama desktop app.

If it still fails, send the complete PowerShell test output and the browser Console error (press `F12` → **Console**). Do not send real patient data.

## Existing demo capabilities
- Patient, doctor, and hospital-staff portals.
- Staff patient data entry and local demo patient records.
- Patient messaging workspace with editable generated drafts.
- Diabetes-focused curated keyword retrieval (small demo RAG knowledge base).
- English, Tamil, Hindi, Telugu, Kannada, and Malayalam response-language options.

## Safety and privacy
This is a local demonstration only. It is not secure hospital record software and must not be used to store real patient data. AI responses and translations may be inaccurate. The assistant does not diagnose, prescribe, or replace a clinician. Verify all generated patient-facing messages against authorised records before use. The prototype does not send SMS, WhatsApp, or email.

# ChemSafe AI - Chemical Plant Risk Intelligence

Bayesian Network risk assessment (pgmpy + Streamlit). Educational model with
illustrative probabilities - not validated industrial accident rates.

## Setup (Windows, VS Code terminal)

Requires Python 3.10-3.12. Open the project folder in VS Code, then in the terminal:

**PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Command Prompt (cmd)**
```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the app
```
streamlit run app.py
```
It opens at http://localhost:8501. Assessments are stored in `data/chemsafe.db` (created automatically).

## Run the tests
```
python -m pytest -v
```

## Troubleshooting
- **`Activate.ps1 cannot be loaded` (PowerShell):** run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. Or use cmd.
- **`python` not found:** try `py -m venv .venv`, or reinstall Python with "Add to PATH" ticked.
- **First install is large:** pgmpy depends on PyTorch, so the download can be several hundred MB.
- **Port in use:** `streamlit run app.py --server.port 8502`
- **Reset history:** stop the app and delete `data/chemsafe.db`.
- **PDF export missing:** `pip install reportlab` (CSV export always works).
- **Use the venv's Python in VS Code:** Ctrl+Shift+P -> "Python: Select Interpreter" -> `.venv`.

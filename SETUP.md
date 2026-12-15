# Setup Log (Linux and Windows)

Every installation done for this project is recorded here with the command for both systems.
When something new is installed, add it to this file.

The project folder lives on an NTFS drive that both Linux and Windows can open.
Because of that, each OS keeps its own virtual environment:

| OS | Venv folder | Python path |
|---|---|---|
| Linux | `.venv` | `.venv/bin/python` |
| Windows | `.venv-win` | `.venv-win\Scripts\python.exe` |

Never activate the Linux venv from Windows or the reverse. They contain OS specific binaries.

## 1. uv (Python package and version manager)

| | Command |
|---|---|
| Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |

Status: Linux done (uv 0.13.9). Windows done (uv 0.13.10).

## 2. Python 3.11 and the venv

Linux:
```bash
uv python install 3.11
UV_LINK_MODE=copy uv venv --python 3.11 .venv
source .venv/bin/activate
```

Windows (PowerShell, from the project folder):
```powershell
uv python install 3.11
$env:UV_LINK_MODE="copy"
uv venv --python 3.11 .venv-win
.venv-win\Scripts\activate
```

`UV_LINK_MODE=copy` is needed because the uv cache and the project sit on different drives, so uv cannot hardlink files.

Status: Linux done (Python 3.11.18). Windows done (Python 3.11.18).

## 3. PyTorch with CUDA (GTX 1650)

Same command on both systems (venv activated):
```
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Windows also needs a recent NVIDIA driver installed from nvidia.com. The CUDA toolkit itself is NOT needed, the wheel ships its own CUDA runtime.

Status: Linux done (torch 2.14.1+cu126, torchaudio 2.11.0+cu126). Windows done (same versions).

## 4. Project packages

Same command on both systems (venv activated):
```
uv pip install librosa numpy pandas scikit-learn matplotlib seaborn tqdm gradio soundfile ipykernel
```

Status: Linux done (librosa 0.11.0, gradio 6.32.0). Windows done (same versions, plus python-docx).

Notebook tools (to build and run notebooks from the terminal), same command on both systems:
```
uv pip install nbformat nbclient
```
Status: Windows done (nbformat 5.11.1). Linux pending.

## 4b. Report tools

Used to generate PDF progress reports. Same command on both systems (venv activated):
```
uv pip install reportlab
```

Status: Linux done (reportlab 5.1.0). Windows done.

## 5. Verify GPU

```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: `True NVIDIA GeForce GTX 1650 ...`

Status: Linux done (CUDA True, GPU matmul ok). Windows done (driver 621.24, CUDA True, matmul ok).

## 6. Git settings for a shared NTFS folder

Run once per OS inside the project folder:
```
git config core.fileMode false
```
NTFS reports file permissions differently on each OS. Without this, git marks every file as modified.
Line endings are handled by `.gitattributes` (all text files stored with LF).

Status: Linux done. Windows done.

## Notes and gotchas

- Dual boot: turn off Windows "Fast Startup" (Control Panel, Power Options). If Windows hibernates, Linux mounts the drive read only or risks corrupting files.
- Windows git: the folder is owned by SYSTEM, so git reports "dubious ownership". Fix once with `git config --global --add safe.directory 'C:/Users/Abdellrrahman/Deep Learning Project'`.
- Dataset: `data/raw/` already contains the unzipped RAVDESS files on this drive, so Windows does not need to download them again.
- cuDNN LSTM crash (Windows, torch 2.14.1+cu126, GTX 1650): any process that ran the BiLSTM through cuDNN exits with status C0000409 (Git Bash shows 127) after all work is done. It happens while the cuDNN DLL unloads, so `os._exit` does not help. Fix in `legacy/models.py`: the LSTM runs inside `torch.backends.cudnn.flags(enabled=False)`.

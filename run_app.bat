@echo off
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo The virtual environment was not found in the venv folder.
    echo Create it and install Streamlit, Pillow, NumPy, and OpenCV first.
    pause
    exit /b 1
)

"venv\Scripts\python.exe" -m streamlit run app.py

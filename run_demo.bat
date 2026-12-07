@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Tao moi truong ao Python 3.11...
  py -3.11 -m venv .venv || (echo Khong tim thay Python 3.11. Cai tu python.org roi chay lai. & pause & exit /b 1)
  echo [2/3] Cai dependency (lan dau mat vai phut)...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Cai dependency that bai. & pause & exit /b 1)
)
if not exist ".env" copy ".env.example" ".env" >nul
echo [3/3] Khoi dong ung dung tai http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app.py
pause

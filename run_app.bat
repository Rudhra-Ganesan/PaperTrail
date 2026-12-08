@echo off
cd /d "%~dp0"
.venv\python.exe -m streamlit run app.py

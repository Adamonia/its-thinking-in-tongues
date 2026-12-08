@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
where ollama >nul 2>&1 || (echo Ollama is not installed. Get it from https://ollama.com/download & pause & exit /b 1)
where python >nul 2>&1 || (echo Python is not installed. & pause & exit /b 1)
ollama list >nul 2>&1 || (echo Starting Ollama server... & start "Ollama" /min ollama serve & timeout /t 8 /nobreak >nul)
echo [1/3] Downloading Bielik model...
ollama pull SpeakLeash/bielik-11b-v3.0-instruct:Q6_K || (pause & exit /b 1)
echo [2/3] Installing Python packages...
python -m pip install -q datasets pandas requests || (pause & exit /b 1)
echo [3/3] Running post-editing...
python -u bielik_postedit.py --out out
echo Finished. Exit code %ERRORLEVEL%
pause

@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0experiment"
ollama list >nul 2>&1 || (start "Ollama" /min ollama serve & timeout /t 8 /nobreak >nul)
python -u run_methods.py --models qwen4
python -u analyze_methods.py > results\tables\T11_print.txt
echo Finished.

@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title Language token study - final analysis
cd /d "%~dp0experiment"
if not exist results\tables mkdir results\tables
ollama list >nul 2>&1 || (start "Ollama" /min ollama serve & timeout /t 8 /nobreak >nul)
echo [1/7] Filling missing and failed calls, about 5 min...
for %%m in (qwen4 nemotron gptoss phi4r) do python -u run.py --models %%m --items 200
echo [2/7] Final check...
python -u check_forced.py > results\tables\check_final.txt
echo [3/7] Scoring all calls, about 15-20 min...
python -u score.py
echo [4/7] Main tables T1-T10, about 10 min...
python -u analyze.py > results\tables\T1-T10_print.txt
echo [5/7] Method experiment T11...
python -u analyze_methods.py > results\tables\T11_print.txt
echo [6/7] Representation model T12 and mechanism T13, about 15 min...
python -u analyze_repr.py > results\tables\T12_print.txt
python -u analyze_mech.py > results\tables\T13_print.txt
echo [7/7] Interim views per model (CS split, condition contrasts)...
for %%m in (qwen4 nemotron gptoss phi4r) do (
  python -u peek.py %%m > results\tables\peek_%%m.txt
  python -u peek_cs.py %%m > results\tables\peek_cs_%%m.txt
)
echo.
echo Finished. All outputs are in experiment\results\tables
pause

@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title Language token study - full re-run check
cd /d "%~dp0experiment"
if exist results\tables_before rmdir /s /q results\tables_before
xcopy /e /i /q results\tables results\tables_before >nul
set LOG=logs\run_check.log
echo run_check %date% %time% > %LOG%
ollama list >nul 2>&1 || (start "Ollama" /min ollama serve & timeout /t 8 /nobreak >nul)
call :step "fill qwen4"    python -u run.py --models qwen4 --items 200
call :step "fill nemotron" python -u run.py --models nemotron --items 200
call :step "fill gptoss"   python -u run.py --models gptoss --items 200
call :step "fill phi4r"    python -u run.py --models phi4r --items 200
call :step "check_forced"  python -u check_forced.py
call :step "score"         python -u score.py
call :step "analyze"       python -u analyze.py
call :step "analyze_methods" python -u analyze_methods.py
call :step "analyze_repr"  python -u analyze_repr.py
call :step "analyze_mech"  python -u analyze_mech.py
call :step "analyze_loops" python -u analyze_loops.py
call :step "final_numbers"  python -u final_numbers.py
call :step "final_numbers2" python -u final_numbers2.py
call :step "final_numbers3" python -u final_numbers3.py
call :step "split_answer"  python -u split_answer.py qwen4 nemotron gptoss phi4r
call :step "predict_lolo"  python -u predict_lolo.py
echo done %date% %time% >> %LOG%
echo.
echo Finished. Summary: experiment\logs\run_check.log
pause
exit /b
:step
set NAME=%~1
shift
echo [%time%] %NAME% ...
set CMD=%1 %2 %3 %4 %5 %6 %7 %8 %9
%CMD% > "logs\out_%NAME: =_%.txt" 2>&1
echo %date% %time%  %NAME%: exit %errorlevel% >> %LOG%
echo    exit %errorlevel%
exit /b

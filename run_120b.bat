@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title gpt-oss 120b scale check - close this window to stop
cd /d "%~dp0experiment"
if not exist logs mkdir logs
ollama list >nul 2>&1 || (start "Ollama" /min ollama serve & timeout /t 8 /nobreak >nul)
rem Free the GPU and RAM: unload the models of the main study.
for %%m in (qwen4:35b-a3b nemotron-3-nano:30b phi4-reasoning:14b gpt-oss:20b) do ollama stop %%m >nul 2>&1
ollama list | findstr /c:"gpt-oss:120b" >nul || (
  echo Downloading gpt-oss:120b, about 65 GB. This runs once; it can take 15-60 min.
  ollama pull gpt-oss:120b || (echo Download failed. Check disk space and the network. & pause & exit /b)
)
echo Starting. 1,600 calls; the script skips calls that are done, so you can close this window and start it again.
echo Progress is printed every 50 calls. Log: experiment\logs\run_120b.log
python -u run.py --models gptoss120 --items 50 >> logs\run_120b.log 2>&1
echo Finished or stopped. See experiment\logs\run_120b.log
pause

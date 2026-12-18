@echo off
cd /d "%~dp0"
python main.py --research --profile fast --workers 2 --resume --output results/research_fast
pause

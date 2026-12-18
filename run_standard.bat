@echo off
cd /d "%~dp0"
python main.py --research --profile standard --workers 2 --resume --output results/research_standard
pause

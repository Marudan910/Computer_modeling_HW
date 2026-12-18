@echo off
cd /d "%~dp0"
echo FULL is the heavy V3.1 design. Press Ctrl+C to cancel.
pause
python main.py --research --profile full --workers 2 --resume --output results/research_full
pause

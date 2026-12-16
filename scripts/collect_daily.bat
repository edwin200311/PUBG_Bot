@echo off
REM Daily data collection - register in Windows Task Scheduler
cd /d "%~dp0.."
if not exist data mkdir data
python -m zonebot collect-ranked --region pc-as --platform steam --mode squad-fpp --top 100 >> data\collect.log 2>&1
python -m zonebot collect-tournaments --limit 5 >> data\collect.log 2>&1
python -m zonebot stats >> data\collect.log 2>&1

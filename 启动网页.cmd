@echo off
setlocal
chcp 65001 >nul
title Lens - 运行期间请保留此窗口
cd /d "%~dp0"
echo 正在启动 Lens，模型加载完成后会自动打开网页。
echo 使用期间可最小化此窗口。关闭窗口或按 Ctrl+C 会停止本次启动的服务。
echo 如果浏览器没有自动打开，请等下方显示 Open 后访问 http://127.0.0.1:8765/
echo.
python -B -m web.workbench --open
if errorlevel 1 (
  echo Lens 启动失败。请查看上方的错误信息。
  pause
)

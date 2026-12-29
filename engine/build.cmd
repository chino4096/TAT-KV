@echo off
rem Builds mini_engine.exe with Visual Studio 2022 Build Tools.
rem   set LLAMA_SOURCE=folder with the source code of llama.cpp (only headers are used, from include, ggml\include and src)
rem   set LLAMA_LIB=folder with llama.lib, ggml.lib, ggml-base.lib (made by tools\prepare_library.py)
rem Run it in an "x64 Native Tools Command Prompt for VS 2022".
setlocal
if not exist "%LLAMA_SOURCE%\include\llama.h" (
  echo LLAMA_SOURCE is not the source folder of llama.cpp: include\llama.h was not found in it
  exit /b 1
)
if not exist "%LLAMA_SOURCE%\src\llama-ext.h" (
  echo LLAMA_SOURCE is not the whole source folder of llama.cpp: src\llama-ext.h was not found in it
  exit /b 1
)
if not exist "%LLAMA_LIB%\llama.lib" (
  echo LLAMA_LIB is not the folder made by tools\prepare_library.py: llama.lib was not found in it
  exit /b 1
)
cd /d "%~dp0"
cl.exe /nologo /O2 /EHsc /std:c++17 /utf-8 /MD /W3 /arch:AVX2 /I"%LLAMA_SOURCE%\include" /I"%LLAMA_SOURCE%\ggml\include" /I. /I"%LLAMA_SOURCE%\src" mini_engine.cpp /Fe:mini_engine.exe /link /LIBPATH:"%LLAMA_LIB%" llama.lib ggml.lib ggml-base.lib bcrypt.lib psapi.lib
exit /b %errorlevel%

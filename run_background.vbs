Set WshShell = CreateObject("WScript.Shell")
' 현재 vbs 파일이 위치한 디렉토리 파악
currentDir = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)

' 1. 백그라운드에서 검은 창 없이(0: 숨김 모드) 서버 실행
WshShell.Run "cmd /c """ & currentDir & "\run_app.bat""", 0, False

' 2. 2.5초 대기 후 브라우저 자동 오픈
WScript.Sleep 2500
WshShell.Run "http://localhost:8501"

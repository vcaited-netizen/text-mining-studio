Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
strPath = fso.GetParentFolderName(WScript.ScriptFullName)

' 검은색 콘솔 창을 0% 전혀 띄우지 않고 앱 모드 창을 띄웁니다.
WshShell.Run """" & strPath & "\open_app_window.bat""", 0, False

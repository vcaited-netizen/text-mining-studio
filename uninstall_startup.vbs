Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

startupDir = WshShell.SpecialFolders("Startup")
desktopDir = WshShell.SpecialFolders("Desktop")

shortcutStartup = startupDir & "\TextMiningStudio_AutoStart.lnk"
shortcutDesktop = desktopDir & "\텍스트 마이닝 스튜디오.lnk"

If fso.FileExists(shortcutStartup) Then fso.DeleteFile(shortcutStartup)
If fso.FileExists(shortcutDesktop) Then fso.DeleteFile(shortcutDesktop)

MsgBox "자동 시작 및 바탕화면 바로가기가 깔끔하게 제거되었습니다.", 64, "Text Mining Studio"

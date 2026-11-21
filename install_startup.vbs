Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
strPath = fso.GetParentFolderName(WScript.ScriptFullName)

startupDir = WshShell.SpecialFolders("Startup")
desktopDir = WshShell.SpecialFolders("Desktop")

' 1. 윈도우 시작프로그램 등록 (부팅 시 무소음 백그라운드 대기)
Set shortcutStartup = WshShell.CreateShortcut(startupDir & "\TextMiningStudio_AutoStart.lnk")
shortcutStartup.TargetPath = "wscript.exe"
shortcutStartup.Arguments = """" & strPath & "\run_background.vbs"""
shortcutStartup.WorkingDirectory = strPath
shortcutStartup.Description = "Text Mining Studio Background Service"
shortcutStartup.Save

' 2. 바탕화면 바로가기 등록
Set shortcutDesktop = WshShell.CreateShortcut(desktopDir & "\텍스트 마이닝 스튜디오.lnk")
shortcutDesktop.TargetPath = "wscript.exe"
shortcutDesktop.Arguments = """" & strPath & "\텍스트마이닝스튜디오_실행.vbs"""
shortcutDesktop.WorkingDirectory = strPath
shortcutDesktop.Description = "Text Mining Studio 실행"
shortcutDesktop.Save

' 3. 지금 당장 서버도 즉시 1회 백그라운드로 실행
WshShell.Run """" & strPath & "\run_background.vbs""", 0, False

MsgBox "등록이 완료되었습니다!" & vbCrLf & vbCrLf & _
       "1. 바탕화면에 [텍스트 마이닝 스튜디오] 바로가기가 생성되었습니다." & vbCrLf & _
       "2. 컴퓨터 부팅 시 자동으로 백그라운드 대기합니다." & vbCrLf & _
       "3. 지금 바로 브라우저가 열립니다.", 64, "Text Mining Studio"

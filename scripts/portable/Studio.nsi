; Portable launcher. NSIS removes the private temporary directory after Studio exits.
Unicode true
Target amd64-unicode
!include "FileFunc.nsh"
Name "The Isle Map Studio"
OutFile "${DEST}"
RequestExecutionLevel user
SilentInstall silent
AutoCloseWindow true
SetCompressor /SOLID lzma
SetCompressorDictSize 16
Icon "${ICON}"

Section
  InitPluginsDir
  SetOutPath "$PLUGINSDIR\Studio"
  File /r "${PAYLOAD}/*"
  SetOutPath "$EXEDIR"
  System::Call 'kernel32::SetEnvironmentVariableW(w "ISLE_STUDIO_DATA", w "$EXEDIR\IsleMapStudio-data") i.r1'
  StrCmp $1 0 failed
  ${GetParameters} $0
  ClearErrors
  ExecWait '"$PLUGINSDIR\Studio\isle-map-studio.exe" $0' $1
  IfErrors failed
  SetErrorLevel $1
  Goto done
failed:
  MessageBox MB_ICONSTOP "Cannot start The Isle Map Studio. Check that your temporary folder is writable."
  SetErrorLevel 1
done:
SectionEnd

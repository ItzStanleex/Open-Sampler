; Tells the app which language was picked in the installer.
!macro NSIS_HOOK_POSTINSTALL
  StrCpy $R1 "en"
  ${If} $LANGUAGE == 1029
    StrCpy $R1 "cs"
  ${ElseIf} $LANGUAGE == 1051
    StrCpy $R1 "sk"
  ${ElseIf} $LANGUAGE == 1045
    StrCpy $R1 "pl"
  ${ElseIf} $LANGUAGE == 1031
    StrCpy $R1 "de"
  ${ElseIf} $LANGUAGE == 1036
    StrCpy $R1 "fr"
  ${ElseIf} $LANGUAGE == 1040
    StrCpy $R1 "it"
  ${EndIf}
  FileOpen $R2 "$INSTDIR\language" w
  FileWrite $R2 $R1
  FileClose $R2
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ${If} $UpdateMode <> 1
    Delete "$INSTDIR\language"
    RMDir "$INSTDIR"
  ${EndIf}
!macroend

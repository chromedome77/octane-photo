; Octane Photo installer (Inno Setup 6). Build it with build-installer.ps1, which passes the version from
; version_info.txt. Installs the 64-bit app from dist\Octane into Program Files. User data (the photo library, AI
; models, settings) lives in %LOCALAPPDATA%\Octane and is never touched by install or uninstall.

#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif

[Setup]
; Keep this AppId for every future version so upgrades replace the installed copy.
AppId={{6F2B8C4E-3A71-4D2E-9B5F-0C8E1A7D4B92}
AppName=Octane Photo
AppVersion={#AppVersion}
AppVerName=Octane Photo {#AppVersion}
AppPublisher=Octane
VersionInfoVersion={#AppVersion}.0
VersionInfoCompany=Octane
VersionInfoDescription=Octane Photo installer
VersionInfoProductName=Octane Photo
VersionInfoProductVersion={#AppVersion}.0
; 64-bit only, into C:\Program Files (not Program Files (x86)).
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
DefaultDirName={autopf}\Octane
DisableProgramGroupPage=yes
MinVersion=10.0.17763
SetupIconFile=..\assets\octane.ico
UninstallDisplayIcon={app}\Octane.exe
UninstallDisplayName=Octane Photo
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
; Close a running Octane before replacing its files (Restart Manager).
CloseApplications=yes
RestartApplications=no
OutputDir=Output
OutputBaseFilename=OctanePhoto-{#AppVersion}-Setup

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\Octane\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; An upgrade replaces the whole bundle, so files a newer build no longer ships don't linger.
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{autoprograms}\Octane Photo"; Filename: "{app}\Octane.exe"; Comment: "Local RAW photo editor"
Name: "{autodesktop}\Octane Photo"; Filename: "{app}\Octane.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Octane.exe"; Description: "{cm:LaunchProgram,Octane Photo}"; Flags: nowait postinstall skipifsilent

[Code]
// Octane's window is Microsoft Edge WebView2. It ships with Windows 11; on older systems point to the download.
function WebView2Installed(): Boolean;
var
  Version: String;
begin
  Result :=
    (RegQueryStringValue(HKLM, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Version) and (Version <> '') and (Version <> '0.0.0.0')) or
    (RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Version) and (Version <> '') and (Version <> '0.0.0.0'));
end;

function InitializeSetup(): Boolean;
begin
  Result := True;
  if not WebView2Installed() then
    Result := MsgBox('Octane needs the Microsoft Edge WebView2 Runtime, which was not found.' + #13#10#13#10 +
      'You can install it later from https://developer.microsoft.com/microsoft-edge/webview2/ ' +
      '(Octane will otherwise open in your web browser).' + #13#10#13#10 + 'Continue installing Octane?',
      mbConfirmation, MB_YESNO) = IDYES;
end;

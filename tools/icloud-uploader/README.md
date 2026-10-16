# Quick Windows 11 iCloud Uploader

This tool hands photos, usually Octane exports, to your own iCloud Photos through Apple's iCloud for Windows app or
the iCloud website.
- It sends nothing itself.
- It never asks for, stores or types an Apple ID, password or two-factor code.
- It doesn't use unofficial iCloud APIs, and it doesn't automate the sign-in or the website.

## Run

- **Window:** double-click `iCloud Upload.bat`, or drop photos or folders on it.
  - Drop more onto the window, or use *Add photos…* or *Add folder…*.
  - It uses Octane's `.venv`: Python's own tkinter, no extra packages.
- **Send to menu:** `.venv\Scripts\python tools\icloud-uploader\icloud_upload.py --install-sendto` adds
  **iCloud Photos (Octane uploader)** to Explorer's right-click *Send to* menu. `--uninstall-sendto` removes it.
- **Command line:** `.venv\Scripts\python tools\icloud-uploader\icloud_upload.py` followed by one of:

  | Option | What it does |
  | --- | --- |
  | `--send PHOTOS…` | Copy into iCloud for Windows' folder. Add `--folder DIR` to choose the folder for this run, `--wait 120` to keep checking that iCloud takes the files, or `--recursive` to include subfolders. |
  | `--web PHOTOS…` | Open icloud.com/photos and the photos in Explorer. |
  | `--status` | Show the upload folder and whether iCloud for Windows is running. |
  | `--log [N]` | Show the last N log entries. |

  `PHOTOS` can be files, folders or wildcards. The exit code is 1 when the copy is refused or a file fails.

## What it takes

- **Accepted:** HEIC/HEIF, JPEG and PNG. Each file is checked by its contents, not just its name.
- **Skipped with a warning:** anything else, such as RAW files, video, or a `.jpg` that is really a PNG.
- **Folders:** only the top level is read; use `--recursive` on the command line to include subfolders.
- **Your files:** they are only read, never changed.

## Path 1: iCloud for Windows

- **Finding the folder:** the tool looks first at folders iCloud for Windows registers with Explorer (Cloud Files
  sync roots and *iCloud Photos* navigation-pane entries), then at `Pictures\iCloud Photos`.
  - If that folder has an `Uploads` subfolder (iCloud for Windows 7), the tool copies into `Uploads`.
  - *Choose…* picks the folder yourself and is remembered. *Detect* goes back to automatic.
- **Copying:** each photo is hashed (SHA-256), copied to a staging folder, checked against the hash, then moved into
  the iCloud folder in one step, so iCloud never sees a half-written file.
  - Nothing is overwritten. An identical file already there is reported as *already there*; a different file with
    the same name is saved as `name (2).ext`.
  - File dates are kept.
- **Checking:**
  - In a Windows cloud-sync folder (current iCloud for Windows), the tool reads each file's sync state through the
    Cloud Files API, from attributes only, so it never downloads anything. The status goes *iCloud is uploading* →
    *Uploaded, iCloud in sync*.
  - In other folders, a file that leaves the folder counts as *taken by iCloud*.
  - The window keeps checking every 2 seconds for 10 minutes.
- **Refusal:** if the folder is missing, nothing is copied. The tool tells you to install iCloud for Windows from the
  Microsoft Store and sign in yourself, and offers to open the Store page.
- **If iCloud for Windows isn't running:** the photos wait in the folder until it starts.

## Path 2: iCloud website

*Open iCloud website* opens https://www.icloud.com/photos/ in your default browser and shows the photos in Explorer,
already selected. Sign in yourself, then drag them onto the page or use its upload button.

With Advanced Data Protection on, you approve the web sign-in on a trusted iPhone, iPad or Mac.

## Log and settings

Everything is stored in `%LOCALAPPDATA%\Octane iCloud Uploader\`:
- `upload-log.csv`: time, method, status, file, bytes, SHA-256, destination and note.
- `settings.json`: only the folder you chose.
- `staging\`: empty except during a copy.

Nothing else is kept. *Open log* opens the log in Notepad. Excel would lock the file.

## Tests

```
.venv\Scripts\python -m unittest discover -s tools\icloud-uploader -v
```

The tests use stand-in folders and real JPEG, PNG and HEIC files. If OneDrive is present, they also run a read-only
check of the Cloud Files calls on one of its files; nothing is created there.

Verified on 2026-10-16 on this PC, where iCloud for Windows isn't installed:
- Path 1 against a stand-in folder: byte-identical copies, the pick-up was detected, and the refusal works.
- Drag-and-drop through a real `WM_DROPFILES`, and the `.bat` launcher.
- Path 2 opened Edge at icloud.com/photos and Explorer with the three photos selected.

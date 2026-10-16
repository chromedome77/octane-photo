# Quick Windows 11 Instagram Carousel

This tool turns photos, usually Octane exports, into an Instagram carousel that's ready to post. There are two ways
to post it:
- **Open Instagram:** the tool opens instagram.com and you post the slides yourself. Nothing is uploaded by the tool.
- **Publish:** an opt-in path that posts the slides directly through **Meta's official Instagram API** (Instagram API
  with Instagram Login). It needs a Professional account and an access token you generate yourself; see
  [Publish with Instagram's API](#publish-with-instagrams-api).

The tool never asks for, stores or types your Instagram password. It never uses unofficial Instagram libraries, and
it never automates instagram.com or the Meta dashboard.

## Run

- **Window:** double-click `Instagram Carousel.bat`, or drop photos or folders on it, in carousel order.
  - Drop more onto the window, or use *Add photos…* or *Add folder…*. *Up* and *Down* set the order.
  - It uses Octane's `.venv`: Pillow, pillow-heif, NumPy and Python's own tkinter, nothing extra.
- **Send to menu:** `.venv\Scripts\python tools\instagram-carousel\instagram_carousel.py --install-sendto` adds
  **Instagram carousel (Octane)** to Explorer's right-click *Send to* menu. `--uninstall-sendto` removes it.
- **Command line:** `.venv\Scripts\python tools\instagram-carousel\instagram_carousel.py --make PHOTOS…` followed by
  any of:

  | Option | What it does |
  | --- | --- |
  | `--aspect 4:5\|3:4\|1:1\|1.91:1` | Slide shape. The default is 4:5. |
  | `--fit crop\|white\|black` | Fill and crop, or keep the whole photo inside a white or black border. |
  | `--margin PERCENT` | With a border: space around the photo, in percent of the slide width. |
  | `--panorama [N]` | Split one wide photo across N slides. Without N, the tool picks the number from the photo's width. |
  | `--out DIR` | Save into this new or empty folder. |
  | `--open` | Open instagram.com and the slides in Explorer afterwards. |
  | `--publish` | Post the slides with Instagram's API as the connected account. Needs `--yes`. |
  | `--caption TEXT`, `--caption-file FILE` | With `--publish`: the caption, typed or read from a UTF-8 text file. |
  | `--yes` | Confirms the post. Without it, `--publish` makes the slides, shows what would be posted, and stops. |

  `PHOTOS` can be files, folders or wildcards.

  Exit codes: 0 when it worked; 1 when nothing could be made or posted; 2 when `--yes` was missing, so nothing was
  posted.

  Account commands, used on their own:

  | Command | What it does |
  | --- | --- |
  | `--connect` | Paste an access token (hidden while you paste). The tool shows whose it is, then saves it encrypted if you say yes. |
  | `--account` | The connected account, and how many of its API posts in 24 hours are used. |
  | `--forget-token` | Delete the saved token from this PC. |
  | `--get-cloudflared [--yes]` | Show, then download, Cloudflare's `cloudflared.exe` for the tunnel. |

## What it takes

- **Accepted:** HEIC/HEIF, JPEG and PNG. Each file is checked by its contents, not just its name.
- **Skipped with a warning:** anything else, such as RAW files, video, or a `.jpg` that is really a PNG.
- **Folders:** only the top level is read, sorted by name.
- **Your files:** they are only read, never changed.

## What it makes

- **Shapes:** every slide has the same shape, because Instagram crops all slides to the first one's.

  | Shape | Size | Notes |
  | --- | --- | --- |
  | 4:5 | 1080 × 1350 | The default; works everywhere. |
  | 3:4 | 1080 × 1440 | Matches the profile grid. Website only: the API doesn't take it. |
  | 1:1 | 1080 × 1080 | |
  | 1.91:1 | 1080 × 566 | |

  A carousel holds up to 20 photos on the website, or 10 through the API. If you add more than 20, only the first 20
  are used, and the tool says so.
- **Fit:**
  - *Fill (crop)* crops from the centre.
  - *White border* and *Black border* keep the whole photo, with an optional 3% or 6% margin.
  - *Panorama* spreads one wide photo seamlessly across slides. The preview suggests it when a single photo is wide.
- **Colour:** slides are sRGB, which every screen and Instagram itself expect.
  - Photos with an embedded ICC profile are converted through LittleCMS (relative colorimetric).
  - Octane's Display P3 HEIC, which is tagged with an `nclx` colour box rather than a profile, is converted with the
    matrix built from its primaries.
  - Black-and-white exports, including 16-bit greyscale PNG, stay neutral.
- **Orientation:** a phone photo stored sideways is turned upright, following its EXIF orientation.
- **Enlarging:** a photo smaller than the slide is enlarged, and the tool says so.
- **Files:** `01.jpg`, `02.jpg`, … at JPEG quality 95 with 4:4:4 chroma and an embedded sRGB profile.
  - **No EXIF**, so location, camera and date data stay on your PC.
  - Each carousel goes into a new folder, `Pictures\Instagram carousels\<date and time>`. *Change…* picks another
    base folder.
  - Nothing is ever overwritten.

## Posting on instagram.com

1. Click *Open Instagram*. It opens https://www.instagram.com/ in your default browser and shows the slides in
   Explorer, already selected.
2. Sign in, click **Create** (+), and drag the selected slides in. Start the drag on `01.jpg` so the order holds.
3. Check the order (Instagram lets you reorder), then add the caption and post.

## Publish with Instagram's API

The **PUBLISH WITH INSTAGRAM API** panel, above *Make carousel*, holds the account status, *Connect…*, a caption box
and *Publish*. Publish posts the slides you last made:
1. Make the carousel.
2. Type the caption.
3. Click *Publish*.

Before anything is sent, a confirmation names the account, the number of slides, the shape and the caption. A post
is public, so it asks every time. The command-line equivalent needs `--yes` every time.

### One-time setup

You do these steps yourself in Meta's dashboard. The tool never signs in there for you. Checked against Meta's docs
on 2026-10-16; the tool calls API version **v25.0** on `graph.instagram.com`.

1. **The Instagram account:** it must be a **Professional** account (Business or Creator), and public. In the
   Instagram app: Settings → *Account type and tools* → *Switch to professional account*.
2. **Create a Meta app:** sign in at https://developers.facebook.com/apps with your Facebook account, then click
   **Create App**.
   - Pick the **Manage messaging & content on Instagram** use case. If you're asked for a use case and an app type
     instead, pick **Other**, then **Business**, then add the **Instagram** product with **Set up**.
   - The app can stay in **development mode**. Standard Access covers accounts that have a role on the app, so your
     own account needs no App Review.
3. **Open the API setup page:** in the app's dashboard, go to **Instagram → API setup with Instagram login** (in the
   left menu, under the use case).
4. **Permissions:** under *Permissions and features*, make sure the app has both of these:
   - `instagram_business_basic`, to read the account name and refresh the token;
   - `instagram_business_content_publish`, to post.

   *Add all required permissions* adds the first. Add the second if it isn't listed.
5. **Your account's role:** under **Generate access tokens**, click **Add account** and log in to Instagram in Meta's
   window. If the dashboard asks for a tester instead, add your Instagram username under **App roles → Roles →
   Instagram Tester**. Then accept the invite at instagram.com: Settings → *Website permissions* → *Apps and websites* →
   *Tester invites*.
6. **Generate the token:** still under *Generate access tokens*, click **Generate token** next to your account, log in
   if asked, and copy the token. Tokens from the dashboard are long-lived: 60 days.
7. **Connect the tool:** in the tool, click *Connect…*. Paste the token (the field is masked, and *Paste* works too),
   then click *Check*.
   - The tool asks Instagram whose token it is (`GET /me`, fields `user_id,username`) and shows the @username.
   - *Save* keeps the token.
   - On the command line, use `--connect`.

### What happens when you publish

1. **Limit check:** the tool checks `content_publishing_limit` and goes by the cap it reports. Meta's guide gives
   50 posts per account in 24 hours in one place and 100 in another; carousels count as one post.
2. **Slide server:** a small web server starts on `127.0.0.1` only, on a random port.
   - It serves the slides at `/<key>/01.jpg`, `/<key>/02.jpg`, …, where the key is 32 random bytes, new for every
     post.
   - Every other path and method gets a 404.
   - Every request is logged, with the key left out.
3. **Tunnel:** `cloudflared tunnel --url http://127.0.0.1:<port> --no-autoupdate` opens a Cloudflare **quick tunnel**.
   This is a temporary `https://<random words>.trycloudflare.com` address that needs no Cloudflare account.
   - Before each run, cloudflared must have a valid Authenticode signature from **Cloudflare, Inc.**
   - It runs in a Windows job object, so it also ends if the tool crashes.
4. **Self-check:** the tool fetches the first slide through the tunnel itself, as a check.
5. **Slide containers:** for each slide, `POST /{ig-user-id}/media` with `image_url` and `is_carousel_item=true`.
   Instagram downloads the slide at this point.
6. **Carousel container:** `POST /{ig-user-id}/media` with `media_type=CAROUSEL`, `children` (in slide order) and
   `caption`. A single slide is posted as a plain photo post instead.
7. **Processing:** the tool polls `status_code` until it's `FINISHED`, then calls
   `POST /{ig-user-id}/media_publish` with `creation_id`.
   - Photos are usually ready at once, so it polls quickly at first, then less often.
   - It stops after 5 minutes per container, as Meta recommends.
8. **Shutdown:** the tunnel and the server shut down as soon as that ends, whether it worked, failed or timed out
   (after 10 minutes at most). Then the tool shows the post's permalink.

### Limits

The window and the command line check these before anything is sent:

| | Open Instagram | Publish (API) |
| --- | --- | --- |
| Slides | up to 20 | 1 to 10 |
| Shapes | 4:5, 3:4, 1:1, 1.91:1 | 4:5, 1:1, 1.91:1 (from 4:5 to 1.91:1, so not 3:4) |
| Files | | JPEG only, 8 MB at most (slides are about 0.3–1.5 MB) |
| Caption | typed on instagram.com | 2,200 characters, 30 hashtags, 20 @ mentions |
| Posts | | the cap `content_publishing_limit` reports per 24 hours (50, or 100 in parts of Meta's guide) |

### Privacy trade-off

Octane's rule is that nothing leaves the PC unless you choose. Publish is that choice, and this is what it exposes:
- **The slides:** only the slides leave the PC, never your original photos. The slides carry no EXIF, so no location,
  camera or date.
  - They're reachable on the internet only while the tunnel is open, usually about a minute.
  - Their address combines a random tunnel name with 32 random bytes, so it can't be guessed.
  - The address is never shown or logged with its key. `publish-log.txt` records who fetched what.
- **Cloudflare:** Cloudflare relays the slides. Its edge decrypts and re-encrypts the traffic, so Cloudflare can see
  them in transit. Quick tunnels are meant for testing and come with no uptime guarantee.
- **Meta:** Meta downloads the slides and keeps them as your post. The post is public once it's published.
- **The access token:**
  - It's sent only to `https://graph.instagram.com` (the code refuses any other host).
  - It goes in the POST body, or in the query of a GET request.
  - It's stored only in `%LOCALAPPDATA%\Octane Instagram Carousel\instagram-token.dpapi`, encrypted with Windows DPAPI
    for your Windows account (`CryptProtectData`). Another Windows user, or another PC, can't read it.
  - It's never shown, printed or logged.
- **Token lifetime:**
  - Once the token is a day old, the tool refreshes it automatically when you use it
    (`grant_type=ig_refresh_token`). That gives it another 60 days.
  - If the tool isn't used for 60 days, the token expires. Generate a new one and Connect again.
- **Removing the token:**
  - *Forget token* (or `--forget-token`) deletes it from this PC.
  - To revoke it at Instagram too, remove the app in Instagram's settings under *Apps and websites*.

### cloudflared

`cloudflared.exe` isn't bundled. The first time you click *Publish* (or run `--get-cloudflared`), the tool shows
what it would download and asks first:
- the file name, version and size;
- the official release on Cloudflare's GitHub (https://github.com/cloudflare/cloudflared/releases);
- the destination folder.

It goes into its own folder, `%LOCALAPPDATA%\Octane Instagram Carousel\cloudflared\`. The download is kept only if
all three checks pass:
- its size matches GitHub's;
- its SHA-256 matches GitHub's;
- Windows reports a valid Authenticode signature from Cloudflare, Inc.

A `cloudflared` already on `PATH` is used if the tool's folder has none. It gets the same signature check.

### When publishing fails

The tool says what went wrong, and nothing is posted unless the last step succeeded.

| Message | What to do |
| --- | --- |
| The access token is no longer valid | Generate a new token in the Meta dashboard and Connect again. |
| The token doesn't allow publishing | Add `instagram_business_content_publish` to the app, generate a new token and Connect again. |
| Instagram's API limit is reached | Wait. `--account` shows the cap and how much is used. Or post on instagram.com. |
| Page Publishing Authorization (PPA) | If the Instagram account is linked to a Facebook Page that needs PPA, Instagram refuses API posts until PPA is done. Complete [PPA](https://www.facebook.com/business/m/one-sheeters/page-publishing-authorization) for that Page, then try again. |
| Instagram couldn't download the slides | Instagram couldn't reach the tunnel. A firewall may block cloudflared's outgoing connections (port 7844); try again, or use Open Instagram. |
| This PC's DNS doesn't resolve … trycloudflare.com | Only the tool's self-check failed. Instagram uses its own DNS and still tries. A DNS filter such as NextDNS, a VPN's blocker or Pi-hole may block `trycloudflare.com`; allowing that domain makes the self-check work. |

## Data folder

`%LOCALAPPDATA%\Octane Instagram Carousel\` holds:
- `settings.json`: the last shape, fit, margin and base folder;
- `instagram-token.dpapi`: the encrypted access token, only after you Connect;
- `publish-log.txt`: what each publish did, including every slide request the server answered. It never holds the
  token or the slide addresses' key;
- `cloudflared\`: `cloudflared.exe` and a note of where it came from, only after you agreed to download it.

The caption isn't stored.

## Tests

```
.venv\Scripts\python -m unittest discover -s tools\instagram-carousel -v
```

`test_carousel.py` uses real JPEG, PNG and HEIC files, including a P3-tagged HEIC and a PNG with Octane's own P3 ICC
profile. It checks:
- the colour conversion against the published P3→sRGB matrix;
- the output sizes for every shape;
- the crop, border and margin maths;
- that panorama slices join back into the exact strip;
- the 20-slide limit;
- that no EXIF is written and the sRGB profile is embedded;
- that sources are unchanged and nothing is overwritten;
- the command line and the Send to shortcut.

`test_instagram_api.py` runs against a mock Graph API on 127.0.0.1. The mock checks the token, downloads every
`image_url` the way Instagram does, and refuses `media_publish` until a container is `FINISHED`. It checks:
- container creation, polling, publishing and the permalink;
- single-photo posts;
- expired tokens, both rate limits, unreachable slides, processing errors and time-outs;
- the 10-slide, shape, JPEG and caption limits, all enforced before any request;
- the DPAPI round trip and the encrypted token file;
- the slide server: the right bytes, 404s for wrong keys, other paths, path tricks and other methods, the log, and
  shutdown, including after failures;
- cloudflared's signature check, which refuses a program signed by someone else;
- the command line: `--connect`, `--account`, `--publish` with and without `--yes`, the limits, and `--forget-token`;
- that the token never appears in any output, log, exception or file other than the encrypted one.

The real Cloudflare tunnel test only runs with `OCTANE_IG_TUNNEL_TEST=1` and cloudflared installed. It opens a quick
tunnel for one plain test slide, fetches it from this PC, and checks that a wrong key gets a 404 and that the
cloudflared process and the server are gone afterwards.

Verified on 2026-10-16 on this PC:
- In the window: a real `WM_DROPFILES` drop, reordering, the live preview for every option, Make, and the panorama
  split.
- The `.bat` launcher.
- `--make --open`: Edge opened instagram.com, and Explorer showed the new folder with 01–05.jpg selected.
- Against the mock Graph API, in the window: *Connect…* (masked field, `@username` shown, then saved encrypted), the
  confirmation, Publish, and the permalink. Publish was disabled for 3:4 and before connecting.
- `--get-cloudflared --yes` downloaded cloudflared 2026.10.1 (55,325,120 bytes). The SHA-256 matched GitHub's, and
  Windows reported a valid signature from Cloudflare, Inc.
- A real quick tunnel opened, registered with Cloudflare and shut down, leaving no cloudflared process and no
  server.
  - Fetching through it from this PC couldn't be checked: this PC's DNS filter (ProtonVPN and NextDNS) doesn't
    resolve `trycloudflare.com` tunnel names.
  - So the end-to-end check from this PC is still open.
- No real Instagram post has been made.

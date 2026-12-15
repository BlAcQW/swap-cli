# Changelog

All notable changes to swap-cli.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- **New voice changer.** Pick one of the voices set up for your licence, speak
  normally, and the call hears that voice. Each phrase is changed on our server
  and played into your virtual audio cable a moment after you finish speaking.
  No graphics card, no big download, no voice files to manage.
- **Voice library with free samples.** Every customer can pick from a library of
  ready-made voices and press ▶ Listen (or `swap voices listen NAME`) to hear a
  free sample first; a custom voice made just for you can still be requested.
- **Voice minutes.** Voice now has its own prepaid balance, separate from your
  video credit. Each phrase is charged for its real length; a phrase that fails is
  not charged. Voice minutes expire 30 days after your last voice voucher, and
  every new voice voucher moves that date for the whole balance. The app shows
  it as, for example, "Voice: 18 min left · expires 14 Jan".
- **Vouchers say what they added**, for example "Added 20 min of voice". Video
  credit and voice minutes are both shown in the main window, in ⚙ Settings,
  and with the new `swap balance` command.
- **The voice-only window (`swap gui --voice`) now checks your licence** like the
  main window, and needs voice minutes to start. It has its own voucher box.
- **Lips stay in sync with the changed voice.** When the voice changer runs
  with video, the video sent to the call is held back so it lines up with your
  changed voice: everyone on the call sees and hears you about 5 seconds late.
  Your own preview stays live. A slider under Voice fine-tunes it during a call;
  `swap gui --voice-sync-delay SECONDS` (2–10) changes the delay and
  `swap gui --no-voice-sync` turns it off. The app tells you if the voice keeps
  arriving late for the video.

### Removed

- Voice cloning on your own computer (the RVC voices, `swap voices install`,
  `add`, `remove`, `catalog`, `download`, `engine`, `fast`, `repair` and
  `test`). Voices are now set up for you by support — contact us to get one.
  `swap voices list` shows the voices on your licence.

### Notes

- While a phrase is being changed, the call hears silence — never your real
  voice. If a phrase can't be changed, it is skipped and you see a notice.
- If voice stops (minutes used up, the voice service busy), the video session
  keeps going. If your microphone or the virtual cable stops working (for
  example, it's unplugged), voice stops and tells you which one.
- A changed phrase that comes back too late to fit the conversation is skipped
  rather than played out of time, and you're told if this keeps happening.
  Skipped phrases may still use voice minutes.
- With lip sync on, the call's video eases into the delay over a few seconds
  when voice starts (and back out when it stops) instead of freezing or jumping.
- **Test voice** plays one sentence back through your speakers and uses voice
  minutes.
- You still need a virtual audio cable for calls: VB-Cable on Windows,
  BlackHole on macOS. On Linux, install `libportaudio2`.
- Older apps can't redeem voice vouchers; they are asked to update first.

## [0.1.13] — 2026-12-12

### Fixed

- **Settings no longer warns "DroidCam drivers not found" when they are
  installed.** The check missed drivers whose registry entry sits in the 32-bit
  view (or that have none). It now also accepts a camera named DroidCam in
  Windows' camera list. Live's DroidCam output itself was not affected.

## [0.1.12] — 2026-12-11 — Vidu S3 engine

### Added

- **Vidu S3 live editing engine for prepaid sessions.** Vidu replaces only the
  person with the one in your photo and keeps your room, at about 20 fps. It
  goes live in about 10 seconds, and changing the photo mid-session takes a few
  seconds without starting a new session. The backend decides which engine a
  session uses; until it switches to Vidu, prepaid sessions run on Eden as in
  0.1.11.
- If a Vidu session drops, it reconnects on its own. If your camera stops
  sending pictures, you're told to check it.
- If Vidu's safety check refuses the photo or stops a session, you see a clear
  message and the app does not retry.

### Notes

- Vidu needs Microsoft Edge or Google Chrome installed (every Windows 10/11 PC
  has Edge). The app runs it hidden in the background; it never opens your
  webcam itself. Without either browser, prepaid sessions stay on Eden.
- On Windows with Smart App Control, start the app with
  `python -m swap_cli gui` and update with
  `python -m pip install --upgrade swap-cli`.

## [0.1.11] — 2026-12-02 — Eden Live engine

### Changed

- **Prepaid sessions now run on Eden Live 14B.** Lucy on fal refuses new sessions
  and is being retired on 2026-12-27. Eden changes only the person: the face, hair
  and clothes from your photo are placed into your own camera picture, and your
  room stays as it is. Prepaid prices are unchanged.

### Added

- **Your room is checked before going live.** If the engine's first frame lost
  your room, it is made again (up to 3 tries). Works in front of a plain wall and
  in dim light.
- **A clear message for a black camera** (privacy shutter, Windows camera
  permission, another app using it), shown before anything is charged.
- **Safety-filter flags are retried with a new camera picture**, and the message
  says to check what the camera shows rather than to change your photo.

### Notes

- Eden streams 832×480 at 16 fps and refreshes itself every 10 minutes
  ("Refreshing the engine…").
- When every Eden runner is in use you'll see "The video engine is busy right
  now"; try again a minute later.

## [0.1.10] — 2026-10-03 — prepaid UI + watermark switch

### Fixed

- **Prepaid licences show the prepaid UI from the first launch.** A fresh install
  assumed "own API key" until the first Live, so Settings showed the Decart/fal key
  cards and no voucher box. `swap setup` now checks the licence with the server
  right away, and `swap gui` re-checks on launch and switches the controls live.
- **The watermark remover never runs on fal (Agent Q).** fal streams no badge, so
  removal could only paint over real pixels. Every prepaid session runs on fal.
- **The "Remove watermark" switch is honest.** It now applies mid-session instead
  of only when Live starts, and turning it off is saved — it used to come back ON
  at every launch.

## [0.1.9] — 2026-08-22 — honest metering

### Fixed

- **Billing now starts at the first frame.** The metering heartbeat waited a full
  interval (~10s) before its first check-in, and the server begins billing on that
  first tick — so the opening ~10 seconds of every managed session went unbilled
  while the provider charged from the handshake. The client now checks in the
  instant frames start, so metered time lines up with real streaming time.
- Pairs with a server-side fix (already live) that bills the final stretch between
  the last heartbeat and Stop, which was previously free. Together, a session's
  billed seconds now match what the compute provider actually charges.

## [0.1.8] — 2026-07-30 — managed onboarding fixes

Fixes found while switching a real user from BYOK to prepaid.

### Fixed

- **Opening ⚙ Settings on a managed licence crashed** (`TclError: window isn't
  packed`). The credit card was being packed *before* the Decart card right
  after that card had been hidden. Now packed into position before the key
  cards are hidden.
- **`swap redeem` on a fresh device failed** with "this device isn't registered
  — run `swap doctor` first". Redeem now registers the device itself (a validate)
  and retries once, so `swap setup → swap redeem` works with no `doctor` step.

### Changed

- The realtime backend formerly shown as **“Fal”** now reads **“Agent Q”** in
  the UI (internal value unchanged). The provider picker is **BYOK-only** — a
  managed/prepaid licence never shows it, since compute is supplied for them.

## [0.1.7] — 2026-07-30 — managed credit + Windows installer

The first release that carries the managed-credits work. Until now the only
published build (0.1.5) was bring-your-own-key; everything below shipped on
`main` but never reached PyPI. (0.1.6 was tagged but never published — its
release gate failed on two OpenCV-brittle tests, now fixed.)

### Added

- **Managed mode** — buy prepaid credit instead of holding a provider API key.
  `swap redeem CODE` claims a voucher; the GUI and `swap` show remaining credit
  as **minutes**, not tokens. Sessions are metered server-side against your
  balance, so a silent client can't run up the bill.
- **Self-serve licence entry in the GUI** — the licence key is now an editable
  field in ⚙ Settings, and a first launch with no key opens Settings straight
  away. This is what makes the Windows `.exe` self-sufficient: a customer with no
  Python (so no `swap setup`) can paste their key and redeem a voucher entirely
  in the window.
- **fal.ai as a switchable realtime engine** (`--provider fal`) alongside Decart,
  selectable before going Live.
- **DroidCam virtual-camera output** — the one virtual camera WhatsApp actually
  accepts, so the swapped feed shows up in a WhatsApp video call.
- **Windows `.exe`** on the [Releases page](https://github.com/BlAcQW/swap-cli/releases)
  — a double-click desktop build for people who don't have Python. Built by the
  new `build-windows.yml` workflow on each tag.

### Changed

- The licence is now enforced **before** a session starts, and revoking a licence
  takes effect immediately.
- Licence failures are shown in plain English instead of a raw server code.
- Managed customers never see the underlying vendor's name in the UI.

### Fixed

- **Crash on going Live (Windows `PermissionError: [WinError 32]`).** Config is
  written from several threads at once (licence check, credit refresh, and the
  Live worker's re-validate), and they raced on a single `config.toml.tmp`, so
  `os.replace` failed when the file was momentarily held by another writer — or
  by an antivirus/indexer. Writes are now serialised under a process lock, each
  uses a unique staging file, and the atomic replace retries briefly against
  transient locks.
- The machine id is now stable across restarts, so a single install no longer
  burns through its machine seats.

## [0.1.1] — 2026-06-XX — first PyPI release

First public release on PyPI. `pip install swap-cli` now works.

### Packaging

- Added PyPI classifiers, project URLs, keywords, author email.
- Bumped version 0.1.0 → 0.1.1.
- Added GitHub Actions workflows:
  - `release.yml` — tag-triggered publish to PyPI via Trusted Publishing (OIDC).
  - `ci.yml` — push/PR matrix tests across Ubuntu/macOS/Windows × Python 3.11/3.12.
- Verified base install is clean on Apple Silicon Mac (all deps have arm64 wheels).

### Documentation

- README: added "macOS users — read this first" callout at the top of the
  Install section pointing at python.org / `brew install python-tk@3.11`.
- README: new "macOS compatibility" section detailing per-feature support,
  install prereqs, and known limitations (Apple Silicon CPU is too slow
  for live RVC voice; Intel Mac is unsupported for voice).
- New `CHANGELOG.md` (this file).
- New `docs/RELEASING.md` documenting the tag → publish workflow.

### Notes

This release reflects the cumulative work through Sprint 14o. See the
Sprint Appendix below for the feature provenance and the commit log for
fine-grained changes.

### Sprint appendix (feature provenance)

| Sprint | What landed |
|---|---|
| 14a | SOLA crossfade for voice streaming (w-okada-inspired) |
| 14b.1–b.3 | Voice engine registry abstraction; RVC engine |
| 14c | Mac install hardening (rvc-python out of extras, Tcl/Tk check) |
| 14d | Install/engine UX hardening |
| 14e | Dropped OpenVoice; voice = RVC only |
| 14f | Curated voice catalog + auto-starter |
| 14g.0–g.5 | RVC cascade fixes (dataclass patch, deps, fork swap, CUDA torch) |
| 14h | Audio plumbing diagnostics |
| 14i | w-okada-inspired voice perf pass |
| 14j | Halved speak-to-hear latency |
| 14k | Virtual camera output (OBS Virtual Camera, no OBS app needed) |
| 14l | In-GUI Settings panel (rotate Decart key without CLI) |
| 14m | Decart reconnect timeout 20→45s + pyvirtualcam doctor visibility |
| 14n | OBS Virtual Camera detection via rglob (modern OBS layouts) |
| 14o | Refuse OBS Virtual Camera as input (feedback-loop prevention) |
| 14p | First PyPI release + Mac compat docs (this release) |

## [0.1.0] — internal

Pre-PyPI development versions. Not published.

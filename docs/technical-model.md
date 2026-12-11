# ROG-O-MATIC Technical Model
## Unified Architecture Specification for Autonomous Roguelike-Playing Agents

**Status:** Normative specification (v1.2 — reviewed against the delivered game files, captured frames, the game's own data files and the working bot; see Review Notes)
**Audience:** All AI agents contributing to this project. Implement against the contracts in this document; do not invent parallel structures.
**Date:** 2026-12-03


## Review notes (v1.0 → v1.1)

Every claim about Monster Lily was checked against (a) the delivered game folder and binary, (b) 1080p frames captured from the running bot, and (c) the working implementation. Tags: **[binary]**, **[capture]**, **[code]**, **[logic]**, **[unverified]**. H = would break an implementation, M = misleading, L = minor.

**Confirmed correct:** binary size and md5; Boomer = "numpad or vi keys to move"; the target settings profile; a START_EXAMINING command exists; engine namespace `baroquerl`; tcod/pygame bundle; Xvfb requirement is plausible.

| # | Sev | Where | Error | Correction |
|---|---|---|---|---|
| 1 | H | §4.2, §12.1, §12.4 | Text/tiles decoded "via the charmap + tileset PNG". The charmap is a flat list of 6,879 code points with **no ASCII**; the on-screen `@` matches no tile and no TTF rendering [binary][capture]. | Exact glyph-mask dictionary (10×12 at 3×), seeded from captures, learned from OCR; OCR only as fallback. |
| 2 | H | §12.3 vs §12.2 | "ASCII fallback, default off" contradicts "Icon Graphics off". ASCII mode **is** Icon Graphics Off [binary]. | One setting; the required profile is already ASCII. |
| 3 | H | §12.4 | "Player tile is among `monsters*.png`". Under the required profile the player is the `@` font glyph, always at column 25, row 12 [capture]. | `locate_player()` is a fixed cell. |
| 4 | H | §3, §12.3 | REST=`r`, WAIT=`.`, PICKUP=`,`. The binary's Boomer key literals are `t p v x g o z i ? m [tab/+] [space] [numpad]` [binary]; the bot uses space/g/i/p [code]. | Per-game key table, confirmed from in-game Help. |
| 5 | M | §12.1 | v1.0 said the option files live "in the game directory" and named `options.json`/`options-fullgame.json`. The directory is the per-user data dir `~/.local/share/Monster Lily/`, and the file is `options-fullgame.json` (my first review of this point wrongly searched for `options.json`) [capture]. | Location and schema documented in §12.1–12.2; seed it per actor. |
| 6 | H | §7.3 | Hash manifest includes `options*.json`, which the adapter edits: a new knowledge namespace on every settings change. md5 vs sha256 mismatch. | Content-only manifest, sha256, digest cached by (path, mtime, size). |
| 7 | H | §5.1, §8.1 | `screen_hash` over the grid alone repeats during REST/WAIT/fights: false loop alarms. | Hash includes vitals + messages. |
| 8 | H | §7.5 | "≥98 % over ≥600 samples" ignores sampling error and policy changes; a fully specific signature never repeats 600 times. | Wilson lower bound ≥0.95 (590/600 → 0.970), per policy version, 3-level signature fallback. |
| 9 | H | §3 | `Action` enum is not valid Python (`CUSTOM(key, meta)` inside an Enum; bare member names). | Valid enum + separate `CustomKey` dataclass. |
| 10 | M | §12.1 | "Onefile" binary, plus delivery history (6 parts, 3 archives). It is a standalone distribution (binary + ~100 `.so` + data dirs). | Rewritten; delivery history removed. |
| 11 | M | §12.2 | v1.0's "Fullscreen on" is **correct as an option** (`full_screen: true` exists); it simply has no row on the Settings screen. My v1.1 note calling it "not a setting" was wrong. The other 10 rows were missing from the table. | Full table + options-file key map; UI automation kept as verification. |
| 12 | M | §6.3, §12.4 | Examine called the highest-value source. The legend already lists glyph + name for every visible entity each frame [capture]. | Legend first, examine for descriptions. |
| 13 | M | §8.4 | 10 s unresponsive watchdog would kill the game during "Generating world…". | Known loading screens exempt up to 60 s. |
| 14 | M | §12 | Missing: start-up flow, death returns to main menu, Yes/No prompts that swallow keys, load screen [capture][code]. | New §12.5; `ANSWER_NO` action. |
| 15 | M | §12.1 | Three game instances under one HOME share options and saves. | Per-actor HOME/XDG_DATA_HOME for Family B too. |
| 16 | M | §9.2 | Steam root alone does not locate the game; libraries live in other folders. | Parse `libraryfolders.vdf` + `appmanifest_*.acf`. |
| 17 | M | §9.1 | Python ≥3.11 vs the project's `python:3.10-slim`; `Media.SoundPlayer` is WAV-only. | Align versions; MediaPlayer for other formats. |
| 18 | M | §6.2, §8.1 | Loop rule says 50× in one place and K=20/M=100 in another; reward scale (O(1)) differs from the bot (−200). | One rule; scale note (`VecNormalize`). |
| 19 | M | §7.2 | "No GPU required" vs the requirement to run OCR on a GPU; seeds "mandatory" for games without seed support. | GPU optional for OCR; seeds where supported. |
| 20 | L | §7.6 vs G4, §10 vs G10 | Chime order inconsistent; "default sounds shipped" contradicts "no routine without a folder". | Hold 15 s, then chime; no shipped sounds. |
| 21 | L | §11 | Rogue: `d` descends (it drops; `>` descends); "Brogurel"; Brogue `x` is explore, not examine; "AI labs lineage" unsupported. | Fixed. |
| 22 | L | §16 | "IMPALA vs replay-buffer RL" is a false dichotomy (IMPALA is on-policy). | PPO vs IMPALA. |
| 23 | L | §5.1 | Example grid 80×50, player (40,25). Monster Lily is 64×30, player (25,12). | Example updated; values are illustrative. |
| 24 | H | §8.4, §12.3 | Missing: stopping the game with `terminate(); wait()` hangs (SDL quit → save dialog), stalling every actor of a synchronous vector-env [code]. | Bounded stop: terminate → timeout → kill. |
| 25 | H | §12.3, §12.5 | Missing: Escape in gameplay leads to the "Overwrite last save?" confirmation; a random policy hits it within ~30 steps [code]. | Escape only when a menu is open; mid-run overwrite dialog → No. |


---

# 0. Rules of Engagement for Contributing Agents

These rules exist so that multiple AI agents can work on one project without diverging:

1. **Contract-first.** Code against the interfaces in §5 (`GameAdapter`, `ScreenState`, `Action`, `Policy`, `KnowledgeBase`). Never add a game-specific branch to core code; extend via adapters.
2. **One canonical model.** The `ScreenState` schema (§5.2) is the single interchange format between Perception, Policy, Memory, and Training. If a field is missing for a game, use `null`, never a parallel schema.
3. **Knowledge is versioned and hash-keyed.** All learned knowledge is keyed by `(game_id, content_hash)` (§7.3). A game update or mod silently invalidates nothing — it keys to a new namespace.
4. **The Safety Supervisor is non-negotiable.** No policy output reaches a game without passing through the loop-prevention layer (§8). This is a hard pipeline stage, not an optional wrapper.
5. **Training never blocks play.** The live player and the training fleet share the knowledge store, never the process.
6. **Cross-platform from day one.** No POSIX-only or Windows-only APIs in core code. Platform specifics live in `platform/` behind the `PlatformOps` interface (§9).
7. **Every adapter must be headless-capable.** Training containers run without a display where possible; graphical games use virtual framebuffer or offscreen rendering (§4.2).
8. **Log everything as JSONL.** Every episode, every decision, every retrain trigger is an append-only JSONL event. These logs are the ground truth for debugging multi-agent work.

---

# 1. Goals and Non-Goals

## 1.1 Goals

- **G1.** Play traditional roguelikes — Rogue, ADOM, Brogue, NetHack — unattended.
- **G2.** Play graphical-interface roguelikes — Cogmind, Monster Lily, Rogue Elements, Caves of Qud — unattended.
- **G3.** Learn how to play each game without hand-authored strategies: observation → action → outcome only.
- **G4.** Run an endless play cycle: **die → start again; win → hold victory screen 15 s → play victory chime → start again.** Forever, bounded only by disk/operator.
- **G5.** Never enter an endless loop (in-game stall, menu cycling, restart ping-pong).
- **G6.** Survive mods and undefined content: new monsters, items, tiles. If a challenge is demonstrably unwinnable with transferred knowledge (e.g., same monster kills the player in 590 of 600 near-identical encounters), automatically retrain — adapted fine-tune if transferable, from scratch if not (§7.5).
- **G7.** Run on Linux and Windows, driven from bash or CMD. One codebase.
- **G8.** Auto-detect the Steam install location and cache it.
- **G9.** Run a game from an arbitrary folder given as a CLI argument (testing environments, non-Steam copies).
- **G10.** Play reaction sounds (victory chime etc.) from a user-supplied folder; if no folder is supplied, the sound routine does not run — silently.
- **G11.** In training mode, run parallel Docker instances that share and distribute training games (§7.2).

## 1.2 Non-Goals

- No save-scumming, no memory inspection of game internals, no DLL injection. The bot is a **screen-and-input** player (the ROG-O-MATIC philosophy). Everything it knows arrives through the game's own output surface.
- No perfect play. The objective is robust, non-stalling, continuously improving play.
- No manual per-game scripting of strategies. Adapters encode *interface* facts (keys, menus, glyphs), never *strategy*.

## 1.3 Heuristic axiom

> The main controlled character is `@` or a smiley face. Every adapter must provide a `locate_player()` that resolves to a grid coordinate using this rule first, with game-specific fallbacks registered in the adapter config. This is the anchor of the whole perception stack.

---

# 2. System Overview

```
                        ┌────────────────────────────────────────────┐
                        │              ORCHESTRATOR                   │
                        │  (endless cycle: launch → play → terminal →  │
                        │   restart; CLI args; Steam cache; chime)      │
                        └──────┬───────────────────────┬─────────────┘
                               │                       │
              ┌────────────────▼─────────┐   ┌─────────▼────────────┐
              │     SAFETY SUPERVISOR     │   │   REACTION HOOKS      │
              │ (stall/loop watchdog)     │   │ (sounds dir, victory) │
              └────────────────┬─────────┘   └──────────────────────┘
                               │ action veto / restart command
              ┌────────────────▼─────────┐
              │        POLICY / BRAIN     │  ← reads KnowledgeBase
              │  (RL agent + heuristics)  │  ← writes transitions
              └──────┬──────────────▲────┘
                     │ ScreenState  │ reward/transition
              ┌──────▼──────────────┴────┐
              │      PERCEPTION           │
              │ (ASCII stream | pixels →  │
              │  canonical ScreenState)   │
              └──────┬──────────────▲────┘
                     │ raw frame    │ game-specific calibration
              ┌──────▼──────────────┴────┐
              │    GAME ADAPTER          │
              │  RogueAdapter,          │
              │  NethackAdapter,        │
              │  MonsterLilyAdapter,    │
              │  CogmindAdapter, ...    │
              └──────┬──────────────▲────┘
                     │ launch/IO    │
              ┌──────▼──────────────┴────┐
              │  PROCESS DRIVER          │
              │ (pty / window capture /  │
              │  virtual display)         │
              └──────────────────────────┘
   ══════════════ SHARED, TRAINING SIDE ══════════════
   KnowledgeBase (versioned)  ◄──  Distributed Trainer
   (facts, glyph registry,        (Docker fleet: actors +
    encounter stats, models)        learners, §7.2)
```

Pipeline invariant: **Raw frame → Adapter → ScreenState → Supervisor → Policy → Supervisor → Action → Adapter → game.** Every hop is logged.

---

# 3. Canonical Action Space

All games are mapped onto one action vocabulary. Adapters translate; the policy never sees a raw key.

```python
class Action(Enum):
    # movement (8-way + stay)
    MOVE_N = auto(); MOVE_S = auto(); MOVE_E = auto(); MOVE_W = auto()
    MOVE_NE = auto(); MOVE_NW = auto(); MOVE_SE = auto(); MOVE_SW = auto()
    WAIT = auto()               # pass one turn
    REST = auto()               # extended rest until interrupted
    AUTO_WALK = auto()          # auto-travel/explore if the game has it
    # interaction
    PICKUP = auto()             # deliberate pickup (auto-pickup is always disabled)
    EXAMINE = auto()            # enter examine mode targeting
    INVENTORY = auto(); EQUIP = auto(); USE = auto(); DROP = auto(); THROW = auto()
    # meta
    CONFIRM = auto(); CANCEL = auto()
    ANSWER_NO = auto()          # dismiss a Yes/No prompt with "No" (e.g. "Collect items automatically?")
    MENU_UP = auto(); MENU_DOWN = auto(); MENU_SELECT = auto()
    REPEAT = auto()             # repeat last action (for run-commands like '20s')

@dataclass(frozen=True)
class CustomKey:                # escape hatch, adapter-validated. An Enum member cannot carry a
    key: str                    # payload, so this is a separate type; the policy emits
    meta: dict                  # `Action | CustomKey`.
```

Default bindings are **adapter data, not universal facts**. Movement under the **Boomer** profile is "numpad or vi keys to move" (`h j k l y u b n`), confirmed in the Monster Lily binary. For the other commands the binary's Boomer key literals are exactly `t p v x g o z i ? m [tab/+] [space] [numpad]`; **there is no `r`, `.` or `,`**, so the v1.0 table (REST=`r`, WAIT=`.`, PICKUP=`,`) was wrong for this game. The working bot sends `space` (wait), `g` (pickup), `i` (inventory), `p` (pee) and `Escape` (cancel).

| Action | Monster Lily (Boomer) | Status |
|---|---|---|
| MOVE_* | `h j k l` / `y u b n` (arrow keys also work) | confirmed |
| WAIT | `space` | used by the bot; semantics unverified |
| PICKUP | `g` | `g` is in the binary's key set; used by the bot |
| INVENTORY | `i` | `i` is in the key set; used by the bot |
| EXAMINE | `x` (probable) | `x` is in the key set and a START_EXAMINING command exists; pairing unverified |
| REST | **not `r`** | unknown; read it from the in-game Help (`?`) |

Other games differ (e.g. in Rogue `r` reads a scroll and `>` descends). Each adapter must confirm its bindings from the game's own help screen on first integration and store them in its config.

---

# 4. Game Adapter Layer

## 4.1 Adapter interface (normative)

Every game implements this exactly. Pseudocode in Python; implementations may be any language behind a gRPC/JSON boundary, but the semantics are fixed.

```python
class GameAdapter(Protocol):
    id: str                      # "rogue", "nethack", "adom", "brogue",
                                 # "monster_lily", "cogmind", "qud", "rogue_elements"
    config_schema: dict          # JSON-schema of adapter config

    def launch(self, game_dir: Path, opts: LaunchOpts) -> ProcHandle
    def read_state(self) -> ScreenState          # blocking, frame-per-turn granularity
    def send(self, a: Action | list[Action])     # returns after game accepts input
    def terminal_state(self) -> TerminalState | None
        # TerminalState: PLAYING | DEAD | VICTORY | STUCK_MENU | CRASHED
    def calibrate(self) -> CalibrationResult
        # glyph table, window geometry, UI-language detection
    def shutdown(self, reason: str)
```

`LaunchOpts` carries: `display` (headless strategy), `seed`, `profile` (e.g., forced Boomer controls), `content_hash` of the game binaries (§7.3), and `content_warnings_locked` (Monster Lily mature-content flag — set once, never touched again, §12.2).

## 4.2 Two adapter families

**Family A — terminal stream games (Rogue, NetHack tty, ADOM, Brogue console builds).**
- Launch inside a `pty`; capture the character grid with a terminal emulator (e.g., `pyte`).
- ScreenState is read directly off the emulated grid — lossless, cheap, headless by construction. This is the reference family; Family B is a fallback that converts pixels into the same model.

**Family B — graphical/tileset games (Monster Lily, Cogmind, Caves of Qud GUI, NetHack GUI, Rogue Elements).**
- Capture the game window offscreen: Xvfb + `mss`/X composite on Linux; DXGI desktop duplication or window print on Windows. In training containers, always headless (Xvfb / Windows offscreen surface).
- Convert pixels to cells with an **exact glyph dictionary** when the game draws on a fixed pixel grid. Monster Lily draws 30×36 px cells at 1920×1080: a 10×12 logical glyph scaled 3× with nearest-neighbour, so every cell is described exactly by a 120-bit mask and looked up in a dictionary (mask → character): microseconds, no OCR, no misreads. The dictionary is seeded from verified captures and extended at run time (unknown mask → OCR that one row → vote; commit after 3 agreeing votes). Do **not** assume the game's tileset PNG + charmap can decode its text: for Monster Lily the charmap holds no ASCII and the ASCII glyphs match nothing in the tile sheet (§12.1). Games with real tile art fall back to template matching against the tileset. Unknown glyphs go to the glyph registry (§7.4).
- OCR is the **last resort**, used only for rows containing glyphs the dictionary does not know yet. Backends are pluggable (`OCR_BACKEND=auto|tesseract|easyocr`): Tesseract is CPU-only (it has no GPU support); EasyOCR runs on CUDA. Results are memoised on the crop's pixels.
- Gameplay invariant: do not resize/reposition the game window after calibration; adapters set window geometry at launch and verify it each frame.

## 4.3 Adapter calibration requirements

On every launch, `calibrate()` must:
1. Identify window/tile grid geometry (tile size, origin, grid dims) and store it in the run's calibration record.
2. Load or rebuild the glyph map (Family B) and validate it: render known strings (title screen text) and check they decode correctly; on mismatch, rebuild the tile-hash cache.
3. Detect UI language (at minimum English), because menus are matched by label.
4. Detect the player glyph and record its tile index / character.

Calibration failure ⇒ `TerminalState.CRASHED` ⇒ orchestrator restart with backoff (§8.4). Never proceed with uncalibrated perception.

---

# 5. Canonical Perception Model

## 5.1 ScreenState (normative schema)

```jsonc
{
  "frame_id": 10422,
  "game_id": "monster_lily",
  "content_hash": "sha256:…",         // of game binaries; drives knowledge namespace
  "tick": 812,
  "grid": {                            // null for pure-GUI panels
    "w": 64, "h": 30,
    "cells": [                         // row-major, w*h entries
      {"ch": "@", "glyph": 134, "fg": [255,255,255], "bg": null, "flags": ["player"]}
    ]
  },
  "player": {"x": 25, "y": 12, "symbol": "@", "glyph": 134},
  "vitals": {"hp": 17, "hp_max": 24, "level": 3, "xp": null, "hunger": null},
  "messages": ["The kobold hits you."],
  "overlays": {"menu": null, "targeting": false, "dialog": "Examine what?"},
  "floor_context": {"depth": 2, "branch": "Zone 2 / The Ward"},
  "examine_cache": [                   // populated by EXAMINE actions
    {"x": 41, "y": 24, "text": "kobold — small, green, hostile"}
  ],
  "screen_hash": "fnv:…",              // for loop detection
  "ts": "2026-12-03T18:22:01Z"
}
```

Rules: `grid` is null, never partial; missing fields are `null`, never absent. `screen_hash` is computed over **grid + overlays + vitals + message lines** (never `tick`, which always changes). A hash over the grid alone repeats legitimately while resting, searching or fighting in place and would raise false loop alarms (§8.1). It is the primary loop-detection signal.

## 5.2 Entity resolution

- Primary rule: the cell whose glyph is `@` or a smiley (per-adapter fallback list) is the player. Adapters declare their player-glyph candidates in config; the policy never hunts for the player itself.
- Everything else is an **anonymous entity** until the knowledge base assigns it an ID (§7.4). The bot does not need a name to act; it needs stable identity (`glyph + fg color + behavior signature`).

---

# 6. Policy / Brain

## 6.1 Architecture

Hybrid, deliberately pragmatic:

- **Perception encoder:** grid cells → compact embedding (CNN over glyph-ID plane + color planes; Family A can skip pixels entirely and embed the char grid).
- **Policy core:** distributed RL agent (IMPALA-style V-trace, details §7, optional at larger fleet sizes) with an LSTM/Transformer state. The working implementation is PPO (stable-baselines3, `SubprocVecEnv`, MLP policy on CPU).
- **Heuristic substrate (always on):** a small library of universal roguelike priors that are *interface-independent* and safe to hard-code:
  - prefer increasing explored area; never voluntarily re-enter a tile that killed the player last time unless knowledge says it changed;
  - flee when HP < adaptive threshold and a hostile is adjacent;
  - close doors / create chokepoints when outnumbered;
  - never rest with a visible hostile;
  - if HP not visible on screen, move until it is (calibration issue → flag it).
  Priors are weighted suggestions; RL overrides them with learned value. This gives zero-shot basic competence while learning fills the gap.

## 6.2 Reward shaping (defaults; adapter-adjustable)

| Event | Reward |
|---|---|
| Turn passed without damage | -0.01 (hurry up) |
| Damage taken | -damage_fraction_of_max |
| Enemy defeated | +1 (scaled to enemy threat estimate) |
| HP restored / good item gained | +0.5 |
| New area revealed | +0.1 per N cells |
| Depth/level increase | +2 |
| Death | -10 |
| Victory | +100 |
| `screen_hash` repetition (K=20 in M=100, §8.1) | -5 (anti-loop, mirrors supervisor) |

**Scale note.** Keep rewards O(1) or wrap the env in `VecNormalize`. The working bot uses much larger magnitudes (death -200 etc.); its first PPO logs show `value_loss` 18.7 and `explained_variance` 0.02, a critic struggling with the return scale.

## 6.3 Exploration of unknowns

Unknown glyphs/entities get an exploration bonus and, when adjacent, an **EXAMINE-first policy**: if the game exposes examine (probably `x` in Monster Lily, unverified; `;` or `/` elsewhere) and an unknown entity is visible, examining is preferred over engaging. Examine results are stored in `examine_cache` and feed the knowledge base. Where the interface already lists visible entities by name (Monster Lily's left-hand legend gives glyph + name every frame), read the name there first and use examine only for descriptions. Examine is the primary mechanism for handling modded/undefined content.

---

# 7. Learning, Distribution, and Adaptation

## 7.1 Knowledge Base (the shared brain)

One store (filesystem + SQLite index; Redis only for the hot training path), namespaced:

```
kb/
  <game_id>/<content_hash>/
    glyph_registry.json     # unknown glyph → embedding, first-seen, stats
    entity_stats.jsonl      # per behavior-signature: encounters, outcomes
    encounter_index/        # situation hashes → outcomes (for §7.5 counters)
    model/                  # checkpoints: policy.pt, encoder.pt, meta.json
    transfer_map.json       # what was carried over from other games/versions
  shared/
    cross_game_priors.json  # transferable heuristics (door tactics, kiting, etc.)
```

Everything is keyed by `content_hash` so mods/updates never corrupt prior knowledge and transfer is explicit (§7.5).

## 7.2 Parallel Docker training

- **Topology:** one `trainer` container (learner) + N `actor` containers, spawned by `docker-compose` or raw `docker run` from a single image. Actors run the full bot (adapter → perception → policy) against game instances inside their containers.
- **Distribution:** IMPALA-style. Actors push `(state, action, reward)` trajectories to a queue (Redis stream or shared-volume spool); the trainer consumes, computes V-trace updates, writes checkpoints to the shared volume; actors poll for new checkpoints (checksum-verified, atomic rename).
- **Sharing:** all containers mount the `kb/` volume read-write with file locks on JSONL appends; model files are immutable-by-hash (new checkpoint = new file, pointer swap), so no read-write race is possible.
- **Task distribution:** the orchestrator hands each actor a work item `(game_id, content_hash, seed, max_episodes)`; actors report progress as JSONL heartbeats. Crash of an actor ⇒ item re-queued by the orchestrator.
- **Headless:** actors set `SDL_VIDEODRIVER`/equivalents to dummy or Xvfb inside the container; the learner and MLP policy run on CPU; only the fallback OCR benefits from a GPU (EasyOCR/CUDA, §4.2).
- Deterministic seeds are used for replay where the game supports seeding (not verified for Monster Lily); the encounter-signature counters in §7.5 do not depend on them.

## 7.3 Content hashing

On every launch, adapters hash the files listed in the adapter's `hash_manifest` with **sha256** (for Monster Lily: the main binary, 50,010,072 bytes, md5 `4cebf37970cfb757ccbb56c034aa4f6e` for v1.1 as an informational cross-check, plus the tileset PNGs/charmap). The manifest lists **content only**: never options, controls, saves or score files, which the adapter itself edits and which change on every run (hashing them would create a new knowledge namespace whenever a setting changes). Cache the digest by `(path, mtime, size)` so a 50 MB binary is not re-hashed each episode. Hash change ⇒ new knowledge namespace + automatic transfer evaluation (§7.5). The hash is recorded in every ScreenState and every training sample.

## 7.4 Glyph registry and unknown-content handling

When Family-B perception meets a tile it cannot map:
1. Crop the tile, compute a perceptual hash + embedding, register in `glyph_registry.json` as `unknown#<n>`.
2. Prefer EXAMINE (if available) or non-hostile probing at range.
3. Track outcomes per unknown glyph: approach results, damage taken, kills, kills-by. After enough samples the unknown graduates to a known entity with a learned threat estimate.
4. Never hard-fail on unknown content. The worst legal behavior is "avoid and label".

## 7.5 Retraining triggers (the 590/600 rule)

Per-entity encounter ledger, keyed by **situation signature**:
`sig` is kept at three levels of coarseness and the coarsest level with enough samples is used, because a fully specific signature almost never repeats 600 times: L1 `hash(game_id, content_hash, entity_sig)`; L2 adds `depth, player_hp_bucket`; L3 adds `player_build_sig, local_topology_hash`.

Where `entity_sig` is stable identity for anonymous entities (glyph + color + movement/attack behavior fingerprint — no names required). Rule:

> **Within the samples of one policy version, if encounters with signature S reach n ≥ 600 and the 95 % Wilson lower bound of the failure rate is ≥ 0.95, the entity is classified UNWINNABLE-KNOWN** (590/600 deaths → lower bound 0.970 ✓; 285/300 → 0.919 ✗). A raw "≥ 98 %" threshold ignores sampling error and counts failures of earlier, weaker policies, so the counters reset whenever the policy changes. Trigger, in order:

1. **Transfer evaluation:** compare against all other games' and prior versions' knowledge for a behaviorally similar signature (embedding similarity). If a counter-strategy exists and was ≥80% effective there → **adapted fine-tune**: initialize from that checkpoint, target the new namespace, run focused training with adversarial encounter oversampling.
2. **If no transferable counter-strategy exists** (or adapted fine-tune fails to lift win-rate above 20% within a budget of B episodes) → **train from scratch** in the new namespace with encounter oversampling.
3. Either way, emit a `retrain_triggered` JSONL event with: signature, counts, decision (adapt|scratch), source checkpoint, and budget. The orchestrator keeps playing the rest of the game normally; retraining runs in the Docker fleet, not in the live loop.

Secondary trigger: a Wilson lower bound ≥ 0.85 over ≥ 300 samples raises the entity's threat prior and enforces avoidance in live play while training investigates.

## 7.6 Victory and defeat handling

- `TerminalState.DEAD` → log episode, emit `episode_end{outcome:death}`, orchestrator restarts the game with a fresh seed. No downtime target; restart is immediate.
- `TerminalState.VICTORY` → hold the victory screen for **15 s**, then emit the `victory` event (Reaction Hooks play the chime if a sound folder is configured), then restart — the same order as G4.
- The cycle runs forever; total elapsed-time and episode counters are the only things that grow.

---

# 8. The Safety Supervisor — "Must Never Enter an Endless Loop"

This is a hard pipeline stage with absolute veto. Four independent mechanisms; any one firing forces escalation.

## 8.1 Screen-hash repetition detector
Maintain a rolling window of `screen_hash` values (hash over grid + overlays + vitals + messages, §5.1). If the same hash occurs ≥ K times (default K=20) within M turns (default M=100), or the (hash, action) pair repeats ≥ 5 times consecutively, fire **Escalation 1**: inject a novel action drawn from a randomized disruption set (random move, CANCEL, REPEAT-breaker). Deliberate waiting (REST/WAIT while HP is below max, or while a status effect counts down) changes vitals and therefore the hash, so it does not trigger this detector.

## 8.2 Progress watch
Track monotonic progress signals: depth, XP, score, turn count, distinct screen_hashes per 100 turns. If **zero** distinct hashes and zero progress for T turns (default T=200), fire **Escalation 2**: force a menu-walk (CANCEL ×N, directional jiggle) then a random unexplored direction. If still stuck after another T turns, fire **Escalation 3**: terminate run, log `stall_terminator`, restart the game.

## 8.3 Action-storm guard
Cap the rate of identical actions (e.g., >30 identical moves in 40 turns ⇒ escalate). Prevents corridor-rubbing and door-bumping loops.

## 8.4 Process-level watchdog
- Game process unresponsive > 10 s (no new frame after input) → kill, restart, `crashed` event. Known loading screens are exempt for up to 60 s (Monster Lily shows "Generating world…" while a run or floor is created); the adapter reports them as `LOADING`, not as a stall.
- **Stopping the game must be bounded.** Monster Lily answers SIGTERM (an SDL quit event) with that save dialog instead of exiting, so `terminate(); wait()` can block forever, and in a synchronous vector-env one hung actor stalls the whole fleet. Use terminate → wait(≤3 s) → kill → wait(≤5 s) [code].
- Orchestrator itself supervised by a separate thin watchdog process (OS service / cron) that restarts the orchestrator if it dies. Restarts are **bounded with exponential backoff capped at 5 min**, and a global restart counter that, if it exceeds 50/hour for the same game, pauses that game for 1 hour and alerts via log — preventing restart ping-pong from being its own endless loop.

Escalations and their outcomes are logged; the trainer adds anti-loop shaping bonuses from these logs (§6.2).

---

# 9. Platform, Steam, and CLI

## 9.1 Cross-platform core

- Core in Python ≥3.11. (The existing Docker image is `python:3.10-slim`; align one or the other — stable-baselines3 supports both.) Monster Lily itself is a Nuitka-compiled Python/tcod/pygame app.
- Entry points: `run.sh` (bash) and `run.cmd` (CMD) — thin wrappers that locate Python, then exec `rogomatic orchestrate …`. All logic lives in Python; shell scripts contain zero game logic.
- Paths: `pathlib` everywhere; platform shims behind `PlatformOps` (process listing, registry/file-association reads, sound playback). Sound playback: prefer `ffplay`/SDL on Linux, a PowerShell fallback on Windows when no player exists (`Media.SoundPlayer` plays **WAV only**; for mp3/ogg/flac use `Windows.Media.Playback.MediaPlayer` or require a WAV chime).

## 9.2 Steam auto-detection with cache

Detection order (first hit wins), then **cache to disk**:

1. Explicit `--steam-dir` CLI arg (always overrides cache).
2. Windows: registry `HKCU/HKLM …\Steam` `SteamPath`; then `C:\Program Files (x86)\Steam`, `C:\Program Files\Steam`.
3. Linux: `~/.steam/steam`, `~/.local/share/Steam`, `~/.var/app/com.valvesoftware.Steam/.local/share/Steam` (Flatpak).
4. macOS (future): `~/Library/Application Support/Steam`.
5. **The game itself is rarely in the Steam folder.** Steam keeps games in "library folders" listed in `steamapps/libraryfolders.vdf`; locate the game by reading that file and the `appmanifest_<appid>.acf` of each library, then `steamapps/common/<installdir>`. Detecting only the Steam root is not enough.

Cache: `$XDG_CACHE_HOME/rogomatic/steam.json` on Linux, `%LOCALAPPDATA%\rogomatic\steam.json` on Windows. Contents: path, detection method, timestamp, and a validity check (steam.exe / steam binary exists). **On every startup, validate the cache before trusting it; if invalid, re-detect and rewrite.** Never crash when Steam is absent — games can come from `--game-dir` (§9.3).

## 9.3 CLI contract

```
run.sh|run.cmd orchestrate --game <id> [--game-dir PATH] [--steam] [--sounds-dir PATH]
      [--training N] [--seed S] [--profile boomer] [--headless] [--kb PATH]
      [--no-chime] [--max-episodes N] [--once]
```

- `--game-dir PATH`: run the game from this folder (testing). Mutually exclusive with `--steam` resolution; takes precedence if both given.
- `--sounds-dir PATH`: enable reaction sounds. Folder must contain `victory.*` (chime). **If the flag or the folder or the file is missing, the reaction routine simply does not run** — no error, no placeholder sound.
- `--training N`: launch the Docker fleet with N actors.
- Unknown game id → list registered adapters and exit 2. Every error path is a defined exit code (documented in `docs/exit_codes.md`).

---

# 10. Reaction Hooks (sounds)

- Triggered events: `victory` (chime: `victory.wav|mp3|ogg|flac` in sounds dir), `death` (optional `death.*`), `retrain_triggered` (optional `alert.*`).
- Playback is async, non-blocking, best-effort; failure to play is logged at debug level and never escalates.
- No default sounds are shipped (G10): with no sounds folder configured the sound routine does not run. Tests inject a fake player.

---

# 11. Adapter Notes — Traditional Roguelikes (Family A)

| Game | Launch | Notes |
|---|---|---|
| Rogue 5.4 | pty, binary from `--game-dir` | Pure ASCII; message line top; `>` descends stairs (`d` drops). Reference adapter — implement first. |
| NetHack | pty (`nethack` tty build) | Most complex text UI: menus, `--More--`, prompts. Adapter must implement a **prompt state machine** (expect-send for "Call it?", "Really attack?"). Map chars standard. GUI build falls back to Family B. |
| ADOM | pty | Stable ASCII layout; dialog-heavy; watch for configuration prompts on first run (answer via profile config, pre-seed ADOM config file in an isolated HOME). |
| Brogue | pty (console build) or Family B (graphical build) | Console build preferred; seed control via launch flags (CE). In Brogue CE `x` auto-explores — it is not an examine key; entities are inspected by hovering/sidebar, so confirm per version. |

Family A adapters must isolate the game config: launch with `HOME`/XDG redirected to a bot-owned directory so first-run prompts and save files never interact with a human's environment.

---

# 12. Adapter Notes — Monster Lily (primary Family B target)

Facts are tagged **[binary]** (strings/files of the delivered v1.1 build), **[capture]** (1080p frames from the running bot), **[code]** (the working bot) or **[unverified]**.

### 12.1 Binary, bundle and data

- Linux binary: Nuitka-compiled ELF x86-64, PIE, stripped, 50,010,072 bytes, md5 `4cebf37970cfb757ccbb56c034aa4f6e` (re-verified) [binary]. It is a **standalone distribution, not onefile**: the binary sits beside about a hundred shared libraries (Python extension modules, the SDL2 stack, libtcod, libsteam_api, audio libs) and the directories `baroquerl/`, `tcod/`, `pygame/`, `numpy/`, `share/`, `legal/`. The whole folder must be kept together. How the files were delivered (parts, archives) is not part of the spec. [binary]
- Engine namespace `baroquerl`; Python + tcod + pygame; title string `Monster Lily v1.1` [binary].
- `baroquerl/assets/tilesets/`: `mplus_j10r.png` (640×1296 px RGBA, 10×12 px tiles, 64 columns), `mplus_j10r_charmap.json` (a flat **list** of 6,879 Unicode code points in tile order, lowest code point 162, **no ASCII**), `monsters.png` / `monsters2.png` (192×160 creature sheets, used only when Icon Graphics is on), `PixelMplus12-Regular.ttf`. [binary]
- **ASCII glyphs cannot be decoded from these assets.** The on-screen `@` matches no tile in `mplus_j10r.png` (best 25/120 px mismatch) and no rendering of the TTF at any size/offset tried. Use the glyph dictionary (§4.2). [capture]
- A dummy SDL video driver is reported to abort; use Xvfb (Linux) or an offscreen window target (Windows) for capture. [unverified]
- Per-user data: the delivered folder contains no options file; the game writes them to `<XDG_DATA_HOME>/Monster Lily/` (`~/.local/share/Monster Lily/` on Linux, via `platformdirs.user_data_dir`) [capture of the directory]. Files seen there: `options-fullgame.json` (settings, schema in §12.2) and its `.back` copy, `high_score.jsonl` + `high_score_backup.jsonl`, `install_state.dat` (32 opaque bytes), `log/game.log` (one line per world: `Generated game with SEED <n>`, plus SDL/Steam lines) and a `README.txt` stating that the directory holds installation-specific data and should not be modified or shared. Seed only the options file, only in a private per-actor copy, and never touch `install_state.dat`, scores or saves. The world seed is logged but nothing shows it can be chosen at launch [capture][unverified].
- Because that state (options, saves, scores) is per HOME, **give every actor its own HOME/XDG_DATA_HOME**, for Family B as for Family A (§11). The current setup runs 3 game instances under one HOME, so they share one options file and one save slot.

### 12.2 Required settings profile

The 11 rows of the Settings screen, with the required target (all defaults except two) [capture]:

| Setting | Required | Default |
|---|---|---|
| SFX Volume / Music Volume / Brightness | 100 % | 100 % |
| Language | English | English |
| Scanlines | Off | Off |
| Controls | **Boomer** ("numpad or vi keys to move"; Zoomer is the alternative) | Boomer |
| Numpad 5 | **Rest** | Space |
| Auto Pickup | **Off** | Off |
| Mature Content | **Original** (also chosen by the first-run "Content Preference" prompt) | Original |
| VSync | Off | Off |
| Icon Graphics | **Off** (ASCII glyphs) | On |

Options file `options-fullgame.json` (values observed after the bot's UI pass; meanings marked *inferred* are deduced from the Settings rows, not documented) [capture]:

| Key | Value | Meaning |
|---|---|---|
| `music_volume`, `sfx_volume`, `brightness` | 100 | the three 100 % rows |
| `scanlines`, `vsync` | false | Scanlines Off, VSync Off |
| `language` | 1 | English *(inferred)* |
| `controls` | 1 | Boomer *(inferred)* |
| `kp5` | 35 | Numpad 5 = Rest; the code for Space is not known |
| `auto_pickup` | false | Auto Pickup Off |
| `icon_graphics` | false | Icon Graphics Off (ASCII glyphs) |
| `adult_ascii` | true | Mature Content: Original *(inferred)* |
| `selected_default` | true | the first-run Content Preference prompt has been answered *(inferred)* |
| `full_screen` | true | exists as a key but has **no row** on the Settings screen |
| `tips_seen`, `notifications_seen` | `{"1":1,"2":1,"3":1,"6":1}`, `[6, 4]` | which tutorial tips/notifications were already shown (suppresses pop-ups) *(inferred)* |

Mechanism: **seed the options file** in the actor's private data directory (implemented: `options-fullgame.template.json`, copied only if the actor's own copy does not exist) **and verify through the Settings screen** (closed-loop UI automation, implemented): read the 11 rows without OCR, press Left/Right until each equals its target, handle "Restart required", then verify. The UI pass stays as the safety net because the key meanings above are inferred. Numpad 5 is part of the target profile but has no effect on the bot, which sends keyboard keys only.

### 12.3 Controls and commands

- Boomer movement: `h j k l` and `y u b n` (arrow keys also work). Other bindings: §3 table (confirm via the in-game Help, `?`).
- Engine command names seen in the binary: ACTION, AUTO_WALK, CANCEL, PICKUP, SLEEP, WAIT_ONE_TURN, MAP, MENU_INVENTORY, MENU_WEAPON, START_THROW, START_FEISTY, START_EXAMINING, TAB, THROW, WHIP, PEE (do not map without in-game confirmation).
- **ASCII mode is Icon Graphics Off.** The game's own text says "Monster Lily now has Icon Graphics … You can switch back to ASCII via Settings" [binary]. The required profile is therefore already ASCII mode: creatures and items are font glyphs (`@` player, `s` snake, `%` item pile …), and `monsters*.png` are not used. There is no separate "ASCII fallback" flag.
- **Escape during gameplay is dangerous.** With no menu open it leads to the red "Overwrite last save?" confirmation (the Save-and-Quit path). Send Escape only when a menu/dialog is open; if the confirmation appears, answer **No** [capture][code; the exact dialog sequence is inferred from logs].

### 12.4 Perception specifics [capture]

- The screen is a **64×30 grid of 30×36 px cells** (10×12 logical glyph, 3× nearest-neighbour) for HUD, messages and map alike, so the glyph dictionary (§4.2) reads everything exactly.
- The map view is centred on the player: `@` is at column 25, row 12 in every capture, so `locate_player()` is a fixed cell (verify by decoding `@` there).
- Regions: right HUD columns 48–63, rows 1–13 (Hall, HP, LV, AC, Stealth, Noise, Arts); left status/legend columns 0–13, rows 3–13; message line rows 21–23; Yes/No dialogs near rows 20–27.
- **The left-hand legend lists every visible entity as `<glyph> <name>` each frame** (e.g. `s Snake`): the primary identity source for monsters and items. `examine` is only needed for descriptions. The Stealth value turns orange when a monster has noticed the player.
- Walls are drawn as line glyphs (treat as walls), lit floor as a coloured background without a glyph, unexplored cells as black.

### 12.5 Screen flow and prompts [capture][code]

- Start-up: `PRESS_ANY_KEY` → `FIRST_LAUNCH` ("Content Preference": Original Mode / Amos King Cut) → `MAIN_MENU` (Continue / New Game / Settings / Scores / Credit / Exit; Continue is greyed without a save) → `LOADING` ("Generating world…", transient) → `GAMEPLAY`.
- After death the game can return straight to the main menu. Any menu screen during an episode therefore **ends the episode** (treated as death); the death screen alone is not a reliable terminal signal.
- Yes/No dialogs over gameplay (e.g. "Collect items automatically?") swallow every key; detect the dialog (pink frame in the lower screen with two orange hotkey letters) and answer **No** before anything else.
- A red-framed "Overwrite last save?" dialog **during gameplay** is not an episode end: answer No and continue. (From the main menu, starting a New Game over an existing save legitimately needs Yes.)
- **Item menu** (hotkeys from the game's own button texts): after pressing an item's letter, `u` = Equip / Take / Fuse / Open, `d` = Drop (or Back), `t` = Throw, `r` = Remove, `x` = Destroy. Inventory work is therefore a transaction: open (`i`) → item letter → hotkey → answer any prompt → close. Equipping can fail with the red message "You lack the confidence to wear this" (level requirement).
- **Altar:** dropping an item on an altar asks "Offer your {item} to the God of Pantsu?" (Yes/No) and, if accepted, "The god is pleased by your offering." This prompt must **not** get the default "No": prompt answers depend on the prompt kind (collect-items → No; altar offer → Yes by default, configurable).
- **Feisty** is learned by using an item ("You've learned how to play feisty!"), i.e. through the inventory.
- The inventory may stay open while the policy works in it; it is closed by the policy (`CANCEL`) or, after a bounded number of steps (default 40), by the environment. The observation should tell the policy it is in the inventory and for how long.
- Unknown screens are saved as frames and can be taught (screen label registry: action `wait` or `key:<name>`) without a code change.

---

### 12.6 Inventory UI [capture]

- `i` opens a tabbed dialog on the right (columns 33-59): **Items | Equip | Brands** (switch with the `[tab/+]` key shown at the bottom). Each row is `<key> <icon> <name> [xN]`: the key is a **letter assigned by the game and different for every item** (e.g. `n` +2 Holy Lance, `e` Identify, `a` Steel Egg), digits in the Equip tab, letters again in Brands. Icons: `)` weapon, `[` armour, `?` scroll, `!` potion, `△` charm, `ö` stone, `÷` egg, `●` seed.
- Pressing an item's key opens its **detail dialog** on the left: name (`E` marks worn items), description, stats and a hotkey list. Weapons: `ATK [min,max]`, `HIT`, `USE` (energy type), `LVR` (level requirement, with red "Level too low" when above the player's level and the hint "Enchant to reduce level requirement"), `Brands (n/3)`. Armour: `AC`, `Gemstones (n/3)`. Charms/staffs: `Charges n/m`. Hotkeys: `u` Equip, `d` Drop, `r` Remove (worn), `x` Destroy, `h` Help.
- Rules given by the game's author/player: the inventory has a **maximum number of items**; items with a level requirement cannot be equipped below it; each enchantment lowers the requirement by 1 and raises weapon damage, armour AC and charm/staff recharge speed (by a percentage of the current rate).
- Both dialogs draw their text one logical pixel right/down of the global glyph grid; the glyph reader selects that sub-grid offset per region automatically.
- Hence item actions cannot use fixed keys: read the list, pick by name/stats, press that item's key, then the hotkey (v1.2's `EQUIP_BEST`, `DROP_WORST_ARMOR`, `USE_ITEM`).

# 13. Adapter Notes — Other Graphical Games (Family B)

- **Cogmind:** tileset-based, windowed; expose config to disable animations/frames if available for deterministic capture; large message log — map to `messages` with bounded window.
- **Caves of Qud:** mixed text/tile UI; many modal dialogs; requires the §8 supervisor's menu-walk and the §11 prompt state machine ported to pixels.
- **Rogue Elements** (if the target is the pygame/baroquerl-lineage build): same engine family as Monster Lily — reuse the baroquerl glyph/calibration code path wholesale; only the options profile and hash manifest differ.
- All Family B adapters share the `GlyphDecoder` (exact mask dictionary, with tileset template matching for games that have real tile art), `WindowCapture` and the OCR fallback (`OCRPanel`: Tesseract or EasyOCR on GPU); only per-game calibration + hash manifests are new work.

---

# 14. Repository Layout

```
rogomatic/
  run.sh  run.cmd
  rogomatic/
    orchestrator.py        # endless cycle, CLI, Steam cache
    supervisor.py          # §8
    hooks.py               # §10 reaction sounds
    platform/              # PlatformOps impls (win/nix)
    perception/
      screen_state.py      # §5 schema (pydantic, normative)
       glyph_decoder.py     # exact glyph-mask dictionary (+ tileset template matching)
       ocr_panel.py         # fallback OCR: tesseract (CPU) / easyocr (GPU), memoised
    adapters/
      base.py              # GameAdapter protocol §4.1
      terminal/rogue.py nethack.py adom.py brogue.py   # Family A
      graphical/monster_lily.py cogmind.py qud.py rogue_elements.py
      manifests/           # per-game: hash_manifest.json, options_profile.json
    policy/
      encoder.py policy.py priors.py rewards.py
    training/
      fleet.py             # docker actors/learner launcher
      kb.py                # knowledge base client
      transfer.py          # §7.5 adapted vs scratch decision
    kb/                    # runtime knowledge store (volume-mounted)
  docs/exit_codes.md adapters.md schemas/
  tests/
```

## Definition-of-done checklist for every adapter PR

1. Implements §4.1 fully; passes contract tests against recorded frames.
2. Declares `hash_manifest` and `options_profile`; profile enforcement tested by diffing options before/after launch (Monster Lily: §12.2 table).
3. `locate_player()` validated on ≥3 recorded sessions.
4. Headless launch works in a clean Docker container (Xvfb for Family B).
5. Emits JSONL events: `launch, calibrate, episode_start, episode_end, retrain_triggered, stall_terminator, crashed, victory`.
6. Supervisor tests: synthetic repeated-hash and zero-progress streams must trigger the documented escalations.

---

# 15. Implementation Order (multi-agent work plan)

1. **Foundation:** schemas (§5), `GameAdapter` protocol, JSONL logging, exit codes, `run.sh`/`run.cmd`, Steam cache (§9.2). *One agent; everything depends on it.*
2. **Supervisor:** §8, built against a mock adapter with scripted states. Can proceed in parallel with #1 once the ScreenState schema is frozen.
3. **Rogue terminal adapter + policy skeleton:** proves the full loop end-to-end (launch → perceive → act → die → restart) on the simplest Family A game.
4. **Reaction hooks + orchestrator polish:** chime folder contract, 15 s victory hold, restart pacing.
5. **Monster Lily adapter:** §12 — settings profile, glyph-dictionary decoder, screen-flow/prompt handling, legend-based entity identity, examine pipeline for descriptions. Runs against the real binary under Xvfb.
6. **Training fleet:** §7.2 Docker actors/learner, knowledge base, then §7.5 counters and the 590/600 retrain path.
7. **Remaining adapters** (NetHack, ADOM, Brogue, Cogmind, Qud, Rogue Elements) in priority order, each reusing #1–#6.
8. **Cross-game transfer evaluation:** measure whether priors actually transfer; tune §7.5 similarity thresholds with data.

---

# 16. Open Questions (resolve with data, not debate)

- Exact `options.json` location and key names for mature-content / icon-graphics / auto-pickup on Monster Lily v1.1 (probably the per-user data directory; the bot logs the path after the first verified settings pass).
- Whether Caves of Qud exposes any text-dump mode; if yes, a Family A path may beat pixels.
- ~~Which `monsters*.png` tile is the player~~ — moot: under the required ASCII profile the player is the `@` glyph at a fixed cell (§12.4).
- PPO (stable-baselines3, `SubprocVecEnv`) vs. IMPALA/V-trace for the training fleet at small sizes (N ≤ 8); decide after fleet benchmarks. (IMPALA is on-policy actor-critic, not a replay-buffer method.)

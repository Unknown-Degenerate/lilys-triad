# ROG-O-MATIC Technical Model

**v1.4 update (2026-12-10):** §3 actions, §12.10 locked descents, and a measured perception cost: map tiles behind the HUD were being OCR'd (about 370 ms per cold gameplay frame offline; about 100 ms after the fix). This replaces the "unaccounted 1.5 s" explanation in §6.6 only as far as perception goes; live per-step timing still has to be re-measured.

## Unified Architecture Specification for Autonomous Roguelike-Playing Agents

**Status:** Normative specification (v1.3 — v1.2 corrected and extended with what the first real training runs, 39 game screenshots and the patched bot showed; see the review notes and §2.1 for what is implemented and what is still specification)
**Audience:** All AI agents contributing to this project. Implement against the contracts in this document; do not invent parallel structures.
**Date:** 2026-12-08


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


## Review notes (v1.2 → v1.3)

Sources: the patched bot (code, 54 tests), the first real `worker` training run, and 39 screenshots of the running game (examine cards, altars, noise and pantsu prompts, inventory, a Windows desktop capture). Tags as before; **[run]** = observed in a real training run.

**Confirmed correct in v1.2:** the player is the `@` at screen column 25, row 12; the left-hand legend gives `<glyph> <name>` for visible entities; the Stealth value turns orange once a monster has noticed the player (the examine card says "Has not noticed you."); the altar offer prompt and its Yes answer; Escape in gameplay is dangerous; one HOME per actor; the target settings profile.

| # | Sev | Where | Error / gap | Correction |
|---|---|---|---|---|
| 26 | H | §4.2, §4.3, §12.4 | Every frame was assumed to be 1920×1080 with 30×36 px cells. Screenshots come from other displays: 2880×1800 with pure-black letterbox bars, and a desktop capture with a taskbar below the picture. A plain resize squashed the grid and decoded garbage [capture]. | `calibrate()` first finds the 16:9 game picture (pure-black bars; trim to 16:9 from the top-left so a taskbar is ignored) and only then applies the grid maths (§4.3 step 0). |
| 27 | H | §12.4, §12.5 | Dialog detection searched for a pink frame. The pink HP bar (same colour, ~16 % wide) joined the search at full HP, so every dialog below it, including the altar prayer dialog, was classified as plain gameplay [capture]. | A frame edge must be ≥ 25 % of the screen width; only long edges count (§12.5). |
| 28 | H | §12.5 | SETTINGS was recognised by "orange over a wide span". A crowd of alerted (orange) monsters matches, and SETTINGS is a terminal screen, so a fight with five Dolls ended the episode as a death [capture][code]. | The orange highlight must lie on one text row (< 10 % of the height) (§12.5). |
| 29 | H | §12.5 | Yes/No detection assumed a pink frame and read the question with OCR. Danger prompts use a **red** frame ("Pray to the god of noise?"), and OCR cannot read the red word, so the prompt was misfiled as the pantsu offer [capture]. | Pink or red frame; the question is read with the glyph reader, OCR only as fallback (§12.5). |
| 30 | H | §4.2 | "Exact dictionary: no OCR, no misreads" was overstated. The seed lacked `5 8 9 j Q Z ' - * =` and the purity bullet `●` was stored as the letter `a`; rows with an unknown glyph fell back to OCR [capture][run]. | Seed from screenshots with known text (`tools/harvest_glyphs.py`, which also reports mis-mapped glyphs); the learned dictionary is one shared, persistent, lock-protected file (§4.2). |
| 31 | H | §12.4 | Monsters were assumed to be letters. They are also digits (`3` Slime Girl, `4` Qarinah, `8` Protein Golem), a hash-shaped glyph (Shamir, Healer), `δ` Doll, `ç` Cordella, `@` Amos King, `?` Mimic. A hash-shaped glyph matched the "line glyph = wall" rule, and only letters received the alerted / lusted colour tag [capture]. | Entity identity comes from the legend plus a glyph-class table (§12.4, §12.11); the hash-shaped monster glyph is stored as `Ħ`. |
| 32 | M | §12.5 | One altar (Pantsu) was described. There are at least three demand types, one of them a death offering that must happen on the altar tile [capture]. | New §12.8. |
| 33 | M | §6.1, §6.2 | "MLP policy" and the reward table did not match the bot. | §6.1 rewritten; §6.2 adds the implemented table; new §6.4 (hierarchy), §6.5 (observation). |
| 34 | M | §2, §7, §8, §9, §10 | The document reads as if the orchestrator, supervisor, knowledge base, IMPALA fleet, retrain triggers, Steam cache and hooks exist. They do not [code]. | New §2.1 status matrix; spec sections stay normative but are marked as target. |
| 35 | M | §9 | torch's CPU math (QR, matmul) ran for 17+ minutes at 100 % of one core inside the container until thread / kernel settings were changed [run]. | New §9.4: startup probe in subprocesses with a timeout. |
| 36 | M | §6.2 | The scale note described a critic struggling with the return scale. | `VecNormalize` on rewards is implemented; death −200 stays. |
| 37 | M | §12.4 | Dialog geometry unspecified. The frame's own top / bottom rows are decoration glyphs the dictionary does not know and would trigger OCR on every dialog [code]. | Read only the rows inside the frame (§12.4). |
| 38 | M | §12.5 | Locked descents were not covered. They print **nothing** and do not react to the descend key until a crystal has been collected [user]. | New §12.10: behavioural detection. |
| 39 | L | §3 | The bot's real action set differs from the canonical one (and `DRINK` shared a key with `WAIT`). | §3 table of the implemented 13 actions. |
| 40 | L | §12.4 | HUD fields not listed: purity `●N` beside the HP bar, the 7-notch Noise bar. | §12.4, §12.9. |
| 41 | L | §12.6 | The `●` icon is both the seed icon in the inventory and the purity symbol elsewhere. | Noted in §12.6 / §12.9. |
| 42 | H | §12.8, §12.4 | The empty altar tile decoded as `#` (a wall) and the ring of ornaments as unknown `?` cells: stepping onto an altar was read as bumping into a wall (so no altar was ever "visited"), and the 3×3 zone was invisible [capture]. A kill counts on the tile or any of its 8 neighbours [user]. | Both glyphs taught from screenshots; zone deduced from the ring (§12.8). |

Remaining unverified items are collected in §16.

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

## 2.1 Implementation status (v1.3)

The sections below are the contract. This table says what exists. **Implemented** = in the repository and exercised in a real run or by tests; **partial** = part of the contract; **spec only** = nothing in the repository yet.

| Component | § | Status | Where |
|---|---|---|---|
| Monster Lily adapter (Family B): launch, bounded stop, per-actor HOME, settings seed + UI verification, prompts, inventory transactions | 12 | implemented | `roguebot/adapters/monster_lily_env.py`, `settings_reader.py`, `inventory_reader.py` |
| Exact glyph dictionary, shared and persistent; OCR fallback (Tesseract, optional EasyOCR) | 4.2 | implemented | `glyph_reader.py`, `ocr_backend.py`, `tools/harvest_glyphs.py` |
| Screen classification, dialogs, examine cards | 5, 12.5 | implemented | `screen_classifier.py`, `screen_parser.py`, `examine_reader.py` |
| Policy: recurrent PPO with CNN encoder | 6.1 | implemented | `train.py`, `gym_wrapper.py`, `roguebot/core/policy.py` |
| Goal hierarchy (manager and worker) | 6.4 | implemented, not yet trained on the real game beyond the first worker run | `roguebot/core/hierarchy.py` |
| Knowledge: monster stats, game knowledge, learned glyphs | 7.1 | partial: flat JSON files, no `content_hash` namespace | `monster_stats.json`, `game_knowledge.json`, `game_rules.json`, `data/` |
| Knowledge export / import bundle (hash-stamped) | 7.7 | implemented | `tools/export_knowledge.py`, `tools/import_knowledge.py` |
| Training: Docker, `SubprocVecEnv` (max 3 Xvfb displays), PPO | 7.2 | partial: one container, no IMPALA, no queue | `docker-compose.yml`, `rebuild_bots.sh` |
| Content hashing | 7.3 | spec only | |
| Retraining triggers (590/600) | 7.5 | spec only | |
| Safety supervisor | 8 | partial: bounded stop, terminal-screen episode end, prompt escalation, inventory force-close after 40 steps, 15,000-step episode cap; no hash-repetition or progress watch | `monster_lily_env.py` |
| Orchestrator, CLI, Steam detection, victory hold | 9 | spec only (`rebuild_bots.sh` is the launcher) | |
| Reaction hooks (sounds) | 10 | spec only | |
| Family A adapters, other Family B adapters | 11, 13 | not started | |
| JSONL event log | 0.8 | spec only (progress lines on stdout) | |
| CPU-math probe, throughput probe | 9.4, 6.6 | implemented | `roguebot/core/torch_env.py`, `[Perf]` log line |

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

**Implemented action set (v1.4, Monster Lily, 18 actions; additions: `13-16` diagonals `y u b n`, `17 THROW` = `t`, item letter, Enter; `DESCEND` sends `space` on a portal).** v1.3 base: `0 UP, 1 DOWN, 2 LEFT, 3 RIGHT` (arrow keys), `4 WAIT` (`space`), `5 DESCEND` (`>`), `6 PICKUP` (`g`), `7 PEE` (`p`), `8 OPEN_INV` (`i`), `9 CANCEL` (Escape, sent only while a menu or dialog is open), `10 USE_ITEM`, `11 EQUIP_BEST`, `12 DROP_WORST_ARMOR` (the last three are inventory transactions, §12.6). Praying at an altar is `WAIT` while standing on the altar tile (the game shows "[space]: Pray") [capture]. A separate `DRINK` action was removed: it sent the same key as `WAIT`. Yes/No dialogs are answered by the environment, not by the policy (§12.5).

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
- Convert pixels to cells with an **exact glyph dictionary** when the game draws on a fixed pixel grid. Monster Lily draws 30×36 px cells at 1920×1080: a 10×12 logical glyph scaled 3× with nearest-neighbour, so every cell is described exactly by a 120-bit mask and looked up in a dictionary (mask → character): about 20 ms for a full frame, no OCR for rows made of known glyphs. The dictionary is seeded from verified captures and extended at run time (unknown mask → OCR that one row → vote; commit after 3 agreeing votes). A seed is only as good as its labels: the first seed lacked the digits `5 8 9` and `j Q Z ' - * =`, and stored the purity bullet as `a`. The seed is therefore built with `tools/harvest_glyphs.py` from screenshots whose text is known (`tools/glyph_truth.json`), which also reports glyphs that decode to the wrong character. The learned part is **one file shared by all actors** (`data/glyphs_learned.json`, merged under a file lock at save time and reloaded when another actor writes), kept on a mounted volume so a rebuild does not discard it. Do **not** assume the game's tileset PNG + charmap can decode its text: for Monster Lily the charmap holds no ASCII and the ASCII glyphs match nothing in the tile sheet (§12.1). Games with real tile art fall back to template matching against the tileset. Unknown glyphs go to the glyph registry (§7.4).
- OCR is the **last resort**, used only for rows containing glyphs the dictionary does not know yet. Backends are pluggable (`OCR_BACKEND=auto|tesseract|easyocr`): Tesseract is CPU-only (it has no GPU support); EasyOCR runs on CUDA. Results are memoised on the crop's pixels.
- Gameplay invariant: do not resize/reposition the game window after calibration; adapters set window geometry at launch and verify it each frame.

## 4.3 Adapter calibration requirements

On every launch, `calibrate()` must:
0. **Locate the game picture.** The picture is 16:9; anything else in the capture (letterbox bars, a taskbar, window chrome) must be cut away before any grid maths. Bars are pure black while the game background is dark but not black, so columns / rows that are mostly pure black are bars; the box is then trimmed to 16:9 from its top-left corner (a lit taskbar below the picture is ignored). The result is resized to 1920×1080 (nearest neighbour) [capture].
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

## 5.3 Monster Lily ScreenState (implemented subset)

The bot's parser returns a dictionary that realises the schema above for one game. Fields present when the screen type allows:

| Field | Meaning |
|---|---|
| `screen_type` | `GAMEPLAY`, `INVENTORY`, `MODAL` (a bordered dialog: examine card, altar prayer), `YES_NO_PROMPT`, `OVERWRITE_SAVE`, `LOADING`, `DEATH`, `MAIN_MENU`, `SETTINGS`, `PRESS_ANY_KEY`, `FIRST_LAUNCH`, `INTRO`, `UNKNOWN` (not exhaustive) |
| `map` | the 27×12 window around the player as rows of strings; one cell is the glyph, with `_alerted` or `_lusted` appended for colour-coded entities (letters **and digits**) |
| `ui` | `hp, max_hp, level, floor, ac, detected, purity, noise, valid`. `valid` is false when the HUD could not be read: the numbers are defaults and must never be treated as a change |
| `statuses`, `message_log` | status icons; the last message lines (dialog borders may leak in as `\|`) |
| `enemy_legend` | `{glyph: name}` for what the left-hand legend lists |
| `modal_text`, `examine` | dialog text; for examine cards `{name, description, noticed, hp, atk[lo,hi], ac, hit, attacks[{name, special, type}], glyph}` (§12.7) |
| `prompt_kind`, `prompt_text` | for Yes/No dialogs: `collect_items`, `altar_offer`, `altar_noise`, `unknown` |

---

# 6. Policy / Brain

## 6.1 Architecture

Hybrid, deliberately pragmatic:

- **Perception encoder:** grid cells → compact embedding. Implemented: a small CNN over one binary plane per kind of thing (§6.5) plus an MLP over normalised scalars (`LilyExtractor`); Family A can skip pixels entirely and embed the char grid.
- **Policy core:** an LSTM actor-critic (memory of what was seen beyond the 27×12 window). Implemented: `RecurrentPPO` (sb3-contrib, LSTM 128) over `SubprocVecEnv`, rewards normalised with `VecNormalize`, CPU only, orthogonal weight initialisation off by default (§9.4); plain PPO with `--no-memory`. IMPALA-style V-trace (§7.2) remains the target for larger fleets.
- **Hierarchy:** a slow manager picks a goal, a fast worker plays the turns (§6.4).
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

**Scale note.** Keep rewards O(1) or wrap the env in `VecNormalize`. The bot keeps human-readable magnitudes (death −200) and normalises them with `VecNormalize` (implemented). The first PPO logs of the earlier MLP bot showed `value_loss` 18.7 and `explained_variance` 0.02, a critic struggling with the return scale.

**Implemented rewards (Monster Lily, v1.3).** All weights can be overridden with environment variables.

| Event | Reward |
|---|---|
| Each step | −0.05 |
| New deepest floor (same reading twice in a row, jump ≤ 2) | +25 |
| Newly known map cell (per-floor high-water mark) / stairs first seen on a floor | +0.02 / +1 |
| Level up / max HP up | +50 / +30 |
| HP lost | −10 × lost ⁄ max HP; −2 per adjacent alerted monster below 50 % HP |
| Detected / rash / purity status | −0.5 / −1 / +0.5 per step |
| Kneeling at an altar (≤ 3 per floor) / first time on an altar | +1 / +1 |
| "The goddess accepts the death of X" | +30 |
| "The god is pleased by your offering" / "Purity obtained" / "The entire floor rumbles!" | +5 / +3 / +2 |
| "The god rejects them!" | −1 |
| Enchantment total reaches a new high (never decreases, so it cannot be farmed) | scale × (new − best)^1.25 |
| Learned Feisty | +10 |
| Crystal picked up while the descent is locked (once per floor) / used on it | +3 / +5 |
| Fountain wait (≤ 3 per episode) / modal dialog / inventory open | +5 / −0.1 / −0.01 |
| Death (or any menu screen) | −200 |

Progress rewards are **high-water marks** (depth, exploration, enchantment) so that going back and forth earns nothing. An unreadable HUD never produces a reward or penalty.

## 6.3 Exploration of unknowns

Unknown glyphs/entities get an exploration bonus and, when adjacent, an **EXAMINE-first policy**: if the game exposes examine (probably `x` in Monster Lily, unverified; `;` or `/` elsewhere) and an unknown entity is visible, examining is preferred over engaging. Examine results are stored in `examine_cache` and feed the knowledge base. Implemented: whenever an examine card is on screen it is parsed (§12.7) and recorded in the monster book (`monster_stats.json` shipped, `data/monster_stats_learned.json` learned); the bot has no action that opens examine yet (the key is unverified, §16). Where the interface already lists visible entities by name (Monster Lily's left-hand legend gives glyph + name every frame), read the name there first and use examine only for descriptions. Examine is the primary mechanism for handling modded/undefined content.

## 6.4 Hierarchy: long-term strategy and moment-to-moment behaviour

A flat policy has to discover "heal first, then find the stairs, then equip what you picked up" from a −200 death and a +50 level-up. The hierarchy separates the two time scales:

- **Goals (six):** EXPLORE, DESCEND, LOOT, GEAR, RECOVER, ALTAR, with step budgets 96 / 64 / 48 / 12 / 64 / 48.
- **Worker (fast):** one recurrent policy over the primitive actions. The current goal and its age are in its observation. It is rewarded for progress on the goal in addition to the game reward.
- **Goal shaping.** Distance terms are potential differences, `scale × (φ_now − φ_before)`, so approaching and retreating nets zero; reaching the goal gives a bonus and ends it. DESCEND: distance to stairs, +5 when the floor increases, +3 when a crystal is used on a locked descent. LOOT: distance to items, +5 when the inventory grows. RECOVER: +5 × HP fraction gained, +2 at 90 %. GEAR: +3 when gear, enchantment or inventory size changes. ALTAR: distance to the altar, +3 when the bot has knelt, +5 when a death demand was accepted; while a death demand is pending and the bot has knelt, the distance is to a monster **inside the altar zone**, else to the altar, so monsters are fought where a kill counts.
- **Manager (slow):** chooses the next goal when the current one is reached, times out or is interrupted (HP below 30 % with an alerted monster adjacent). The default is `HeuristicManager`, readable rules in priority order: RECOVER below 40 % HP; one GEAR pass per change of the bag when calm; LOOT visible items when calm; ALTAR when an altar is within 8 cells and the bot has not prayed yet, or a death demand is pending; DESCEND when stairs are known, HP ≥ 60 %, ≥ 150 steps were spent on the floor and the descent is not locked (or a crystal is held); otherwise EXPLORE.
- **Training stages:** (1) the worker is trained with goals from the heuristic manager mixed with 30 % random goals so every skill is practised; (2) the worker is frozen and a PPO manager is trained on goal-level steps whose reward is the plain game reward, summed over the steps the worker played.
- The goal budgets, the descend rule and the shaping weights are starting values, not tuned.

## 6.5 Observation encoding (Monster Lily)

- `map`: 15 binary planes × 12 × 27 (unexplored, wall, floor, player, stairs, altar, fountain, item pile, item symbol, door, unknown, monster, alerted monster, lusted monster, other, altar ring). One plane per kind of thing; glyph codes are never fed as ordered numbers. Letters **and digits** are monsters; the alerted / lusted colour tags are kept.
- `vec`: 28 normalised scalars (HP fraction, max HP, level, floor, detected, rash, purity status, AC, in-inventory flag and streak, inventory fill, enchantment total, monster counts, steps on the floor, stairs / items / altar in view, purity count, has-knelt, death-demand pending, worst nearby hit as a fraction of HP, share of nearby monsters with unknown stats, noise level, descent locked, crystal held, monster inside an altar zone, standing on an altar), then the previous action (one-hot), the goal (one-hot) and the goal age.
- Non-gameplay screens keep showing the last known map.
- "Worst nearby hit" uses the monster book (§12.11): the legend name when available, else the glyph when it identifies one monster.

## 6.6 Throughput and training budget (measured)

First real `worker` run, 3 games, `RecurrentPPO`, 768 steps per iteration: 2,304 steps in 1,613 s, i.e. **1.43 steps/s overall** including start-up (the first reset verifies the settings and takes 1–4 minutes) [run]. Steady state is about 1.5–1.75 steps/s for all games together, 1.7–2.1 s per step per game. Projected: 100,000 steps ≈ 16–19 h; 1,000,000 ≈ 6.6–8.1 days; 2,000,000 ≈ 13–16 days.

The cost is the game step, not the network. Fixed key and screen-settle waits are about 0.2 s and reading a frame with the glyph dictionary about 20 ms, so about 1.5 s per step is spent elsewhere (OCR fallback, inventory scans after pickups, loading waits). The `[Perf]` log line (every 100 steps: ms per phase and OCR calls / cache hits) is the instrument; no adapter PR may claim a speed-up without it.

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

## 7.7 Knowledge export bundle (implemented)

The knowledge base can be handed to another model or bot as one bundle (`tools/export_knowledge.py`, `./rebuild_bots.sh export`):

| File | Content |
|---|---|
| `briefing.md` | the whole knowledge as text (about 9 KB) to put into a language model's context |
| `knowledge.json` | schema `monster-lily-knowledge/1`: rules and UI geometry (from `game_rules.json`, the source of truth), monsters (engine class list from the binary joined with examine-card stats by name), items, engine vocabulary, the bot's action / goal / reward spec, legacy data with its conflicts flagged, evidence index |
| `glyphs.json` | the glyph dictionary: 30-hex-digit mask → character, seed plus anything learned at run time, with the special characters explained |
| `evidence/` | optional: the screenshots and their ground-truth files |
| `MANIFEST.json` | sha256 and size of every file, the **content hash** (sha256 of the canonical `knowledge` + `glyphs`), counts, scrub result |

Properties: **deterministic** (same sources → same content hash; timestamps only in the manifest and not hashed), **tamper-evident** (the importer recomputes every hash), **scrubbed** (the exporter refuses to write machine- or person-specific strings such as home paths), **honest** (every rule carries a provenance tag, unknowns stay in `open_questions`, and legacy data that disagrees with the screenshots is exported with the conflict, not as fact). `tools/import_knowledge.py` verifies a bundle and merges glyphs and monster stats into another project's `data/` without overwriting what it already knows. This is the first step toward the content-hash-keyed namespaces of §7.3.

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

## 9.4 CPU math probe (platform)

Inside the training container, torch's CPU math (a QR decomposition, even a matrix multiply) once ran for 17+ minutes at 100 % of one core, and the stack dump showed the trainer inside `torch.nn.init.orthogonal_` [run]. Two defences are normative for any container that runs torch:

1. **Probe before importing torch.** A few operations (matmul, QR, conv) are timed in a *subprocess with a timeout* under up to four configurations: as configured; single-threaded math (`OMP_THREAD_LIMIT` removed, `OMP/MKL/OPENBLAS_NUM_THREADS=1`); the same plus AVX2-only kernels; the same plus portable kernels. The first configuration that finishes quickly is applied to the environment and cached (`data/torch_env.json`). If none works, exit with a message instead of hanging. `./rebuild_bots.sh probe` prints the whole table plus CPU model, flags and cgroup limit. On the reporting machine "single-threaded math" was the working configuration.
2. **Avoid the QR step.** Orthogonal weight initialisation is off by default.

Any long start-up phase must print what it is doing and repeat it every 30 s, and a stack dump (`SIGUSR1`, and every 90 s until training starts) must be available: a silent hang cost hours of diagnosis.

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
- Praying at an altar is `space` on the altar tile; the key that opens examine is still unverified (§16).
- Engine command names seen in the binary: ACTION, AUTO_WALK, CANCEL, PICKUP, SLEEP, WAIT_ONE_TURN, MAP, MENU_INVENTORY, MENU_WEAPON, START_THROW, START_FEISTY, START_EXAMINING, TAB, THROW, WHIP, PEE (do not map without in-game confirmation).
- **ASCII mode is Icon Graphics Off.** The game's own text says "Monster Lily now has Icon Graphics … You can switch back to ASCII via Settings" [binary]. The required profile is therefore already ASCII mode: creatures and items are font glyphs (`@` player, `s` snake, `%` item pile …), and `monsters*.png` are not used. There is no separate "ASCII fallback" flag.
- **Escape during gameplay is dangerous.** With no menu open it leads to the red "Overwrite last save?" confirmation (the Save-and-Quit path). Send Escape only when a menu/dialog is open; if the confirmation appears, answer **No** [capture][code; the exact dialog sequence is inferred from logs].

### 12.4 Perception specifics [capture]

- The screen is a **64×30 grid of 30×36 px cells** (10×12 logical glyph, 3× nearest-neighbour) for HUD, messages and map alike, so the glyph dictionary (§4.2) reads everything exactly.
- The map view is centred on the player: `@` is at column 25, row 12 in every capture, so `locate_player()` is a fixed cell (verify by decoding `@` there).
- Regions: right HUD columns 48–63, rows 1–13 (Hall, HP, LV, AC, Stealth, Noise, Arts); left status/legend columns 0–13, rows 3–13; message line rows 21–23; Yes/No dialogs near rows 20–27.
- **The left-hand legend lists every visible entity as `<glyph> <name>` each frame** (e.g. `s Snake`): the primary identity source for monsters and items. `examine` is only needed for descriptions. The Stealth value turns orange when a monster has noticed the player.
- Walls are drawn as line glyphs (treat as walls), lit floor as a coloured background without a glyph, unexplored cells as black. **A glyph that is not in the dictionary but fills its cell with long lines looks like a wall to the reader's line heuristic**; the hash-shaped monster glyph (Shamir, Healer) is therefore stored in the dictionary as `Ħ` so it is a monster, not a wall.
- **Entities are not only letters.** Seen: letters (`s b k j p F A V`), digits (`3` Slime Girl, `4` Qarinah, `8` Protein Golem), `δ` (Doll), `ç` (Cordella), a hash-shaped glyph (Shamir, Healer), `@` (Amos King, the same glyph as the player: only the fixed player cell is the player) and `?` (Mimic, the same glyph as unknown items and scroll icons). The legend row marks monsters with a green box around the glyph; altars (`_`) and items (e.g. "Unknown Toy") are listed without one. Colour tags: orange glyph = alerted, so alert detection must apply to every entity glyph, not only letters.
- **Map window.** The bot reads a 27×12 window (columns 12–38, rows 6–17) with the player at window index (13, 6).
- **Dialog geometry.** Examine cards occupy columns 4–49 from row 4 down; the monster's glyph is the highlighted cell at column 1, row 5. Altar and story dialogs sit at the bottom (rows 20–29). The frame's own top and bottom rows are decoration glyphs the dictionary does not know: read only the rows **inside** the frame, or every dialog triggers OCR.
- **Top bar (row 1):** `[hp bar] ●N` — N is the purity count; status icons follow. **Noise bar:** row 11 under the "Noise" label, 7 notches, `=` per filled notch (§12.9).

### 12.5 Screen flow and prompts [capture][code]

- Start-up: `PRESS_ANY_KEY` → `FIRST_LAUNCH` ("Content Preference": Original Mode / Amos King Cut) → `MAIN_MENU` (Continue / New Game / Settings / Scores / Credit / Exit; Continue is greyed without a save) → `LOADING` ("Generating world…", transient) → `GAMEPLAY`.
- After death the game can return straight to the main menu. Any menu screen during an episode therefore **ends the episode** (treated as death); the death screen alone is not a reliable terminal signal.
- Yes/No dialogs over gameplay swallow every key; detect the dialog (a **pink or red** frame in the lower screen with two orange hotkey letters) and answer before anything else. Danger prompts use the red frame ("Pray to the god of noise?"); its width (~56 % of the screen, bottom) tells it from the narrow "Overwrite last save?" box. Read the question with the glyph reader: OCR cannot read the red word. Answers depend on the prompt kind: collect-items → No; altar offer → Yes (`ALTAR_OFFER`); noise prayer → Yes only when HP ≥ 60 % (`ALTAR_NOISE`), because it wakes the whole floor; anything else → No.
- **Frame detection.** A dialog frame edge must be ≥ 25 % of the screen width. The pink HP bar at the top-left has the same colour and a full bar is about 16 % wide: with a lower threshold it joins the search and hides every dialog below it at full HP.
- **SETTINGS** is recognised by an orange highlight spanning label and value **on one text row** (< 10 % of the height). Without the row test, a crowd of alerted orange monsters is classified as SETTINGS, which is a terminal screen and ends the episode as a death.
- **Dialog text** (examine cards, altar prayers, story boxes) is read inside the frame with the glyph reader; the parser exposes `modal_text`, and `examine` when the layout of §12.7 matches.
- A red-framed "Overwrite last save?" dialog **during gameplay** is not an episode end: answer No and continue. (From the main menu, starting a New Game over an existing save legitimately needs Yes.)
- **Item menu** (hotkeys from the game's own button texts): after pressing an item's letter, `u` = Equip / Take / Fuse / Open, `d` = Drop (or Back), `t` = Throw, `r` = Remove, `x` = Destroy. Inventory work is therefore a transaction: open (`i`) → item letter → hotkey → answer any prompt → close. Equipping can fail with the red message "You lack the confidence to wear this" (level requirement).
- **Altars:** see §12.8. The pantsu offer prompt must **not** get the default "No": prompt answers depend on the prompt kind (above).
- **Feisty** is learned by using an item ("You've learned how to play feisty!"), i.e. through the inventory.
- The inventory may stay open while the policy works in it; it is closed by the policy (`CANCEL`) or, after a bounded number of steps (default 40), by the environment. The observation should tell the policy it is in the inventory and for how long.
- Unknown screens are saved as frames and can be taught (screen label registry: action `wait` or `key:<name>`) without a code change.

---

### 12.6 Inventory UI [capture]

- `i` opens a tabbed dialog on the right (columns 33-59): **Items | Equip | Brands** (switch with the `[tab/+]` key shown at the bottom). Each row is `<key> <icon> <name> [xN]`: the key is a **letter assigned by the game and different for every item** (e.g. `n` +2 Holy Lance, `e` Identify, `a` Steel Egg), digits in the Equip tab, letters again in Brands. Icons: `)` weapon, `[` armour, `?` scroll, `!` potion, `△` charm, `ö` stone, `÷` egg, `●` seed (the same glyph is the purity symbol in the top bar and in "Purity obtained ●1.").
- Pressing an item's key opens its **detail dialog** on the left: name (`E` marks worn items), description, stats and a hotkey list. Weapons: `ATK [min,max]`, `HIT`, `USE` (energy type), `LVR` (level requirement, with red "Level too low" when above the player's level and the hint "Enchant to reduce level requirement"), `Brands (n/3)`. Armour: `AC`, `Gemstones (n/3)`. Charms/staffs: `Charges n/m`. Hotkeys: `u` Equip, `d` Drop, `r` Remove (worn), `x` Destroy, `h` Help.
- Rules given by the game's author/player: the inventory has a **maximum number of items**; items with a level requirement cannot be equipped below it; each enchantment lowers the requirement by 1 and raises weapon damage, armour AC and charm/staff recharge speed (by a percentage of the current rate).
- Both dialogs draw their text one logical pixel right/down of the global glyph grid; the glyph reader selects that sub-grid offset per region automatically.
- Hence item actions cannot use fixed keys: read the list, pick by name/stats, press that item's key, then the hotkey (v1.2's `EQUIP_BEST`, `DROP_WORST_ARMOR`, `USE_ITEM`).

### 12.7 Examine card [capture]

A dialog with a pink frame at columns 4–49, rows from 4. Paragraphs are separated by blank rows:

```
NAME
description (one or two lines)
[Has not noticed you.]        <- absent once the monster is aware of the player
HP: n   ATK: [lo,hi]   AC: n   HIT: n
<attack name>                  (optional, repeated)
  [Type: Ranged]
  Special: <effect>
```

`HIT` is the number the card shows (its exact role in the hit roll is unknown). The monster's glyph is the highlighted cell in the left legend (column 1, row 5). The parser returns `{name, description, noticed, hp, atk, ac, hit, attacks, glyph}` and the environment records every card in the monster book. All 16 cards in the screenshot set parse exactly (tests).

### 12.8 Altars, demands and purity [capture]

An altar is the `_` glyph in the middle of a ring of 8 ornament glyphs; the legend lists it as "Altar". The 3×3 block is the altar's **zone**. The altar tile is hidden whenever something stands on it (the player, a monster), so the zone is deduced from the ring (a non-ring cell with at least 5 ring neighbours); the dictionary stores the ring ornament as the private-use character U+E000 and the altar tile as `_` (an empty altar tile otherwise reads as a wall: both were taught with `tools/learn_cells.py`). Standing on it shows "[space]: Pray / Altar to an ancient god." Pressing space gives `::You kneel to pray::` and a demand. Every accepted demand gives **purity**: the number after `●` in the top bar goes up by one and "Purity obtained ●1." appears.

| Demand text | Required action | Result messages |
|---|---|---|
| `*demanding voice* She yearns for death.` | A monster must die **inside the altar's 3×3 area: on the altar tile or on any of the 8 connected tiles** [user] (in the capture a bat stood on the altar and the player next to it). The demand stays pending when the player steps off the altar. | `The goddess accepts the death of Bat.` (dialog), then `Purity obtained ●1.` |
| `*creepy voice* A god desires underpants!` (God of Pantsu) | Drop a worn skirt on the altar and answer **Yes** to `Offer your Ragged Skirt to the God of Pantsu?` | accepted: `The god is pleased by your offering.`; rejected: `These underpants have not been used. The god rejects them!` |
| `*whisper* A god demands noise.` | Answer **Yes** to the red prompt `Pray to the god of noise?` | `The entire floor rumbles!` then `Purity obtained ●1.` The noise wakes the whole floor. |

A skirt is a body armour ("Ragged Skirt", AC 6 → 10 when worn); what makes it "used" is unknown (§16). The noise bar was empty when the prayer was accepted, so no noise level is required. Altar state is per floor.

### 12.9 Noise, stealth, purity [capture]

- **Stealth** (right HUD): a number, magenta; it becomes an orange `§` once a monster has noticed the player (`detected`).
- **Noise** (right HUD): a bar of 7 notches under the label; filled notches are orange `=`, empty ones dim `-`. The bot reads the count (0–7).
- **Purity**: `●N` in the top bar (row 1) next to the HP bar; the dot is the same glyph as the seed icon in the inventory.

### 12.10 Locked descents [user]

Some descents are locked. With the crystal carried (shown as `◆` in the top bar) the game asks "Use the crystal?"; after Yes, "The barrier fades!" and the portal offers `[space]: Descend`. A portal may then split (1 Ward, 2 Labs). "Labs N" restarts numbering. Without a crystal, a descent attempt changes nothing. Detection is therefore behavioural: pressing descend while standing on the stairs and seeing the screen stay exactly the same, twice in a row, sets a per-floor `locked` flag; any change on screen (a new floor, a moving monster) resets the count. While locked, `USE_ITEM` prefers a crystal, the manager chooses DESCEND only when a crystal is held (otherwise it loots and explores), and the observation carries the flag and "crystal held". A locked portal is drawn as a dim blue `>`.

### 12.11 Monster reference [capture]

From examine cards (the bot records further cards at run time). `AC` and `HIT` as printed on the card. A glyph is not unique to one monster: use the legend name first.

| Monster | Glyph | HP | ATK | AC | HIT | Notes |
|---|---|---|---|---|---|---|
| Moon | `p` | 6 | 2–3 | 1 | 3 | flies |
| Qarinah | `4` | 21 | 1–4 | 3 | 4 |  |
| Shamir | `Ħ` | 60 | 4–7 | 6 | 9 | cannot be transformed |
| Slime Girl | `3` | 16 | 1–4 | 3 | 2 | avoid direct hits |
| Snake | `s` | 7 | 1–4 | 1 | 1 | poison |
| Strong Fat | `F` | 50 | 8–12 | 2 | 3 | slow attacks; one hit can be 40% of a level-1 character's HP |
| Goodboye | `j` | 15 | 3–5 | 3 | 1 | fast |
| Kobold | `k` | 15 | 3–5 | 2 | 1 |  |
| Ahegao | `A` | 60 | 5–8 | 7 | 6 | flies; nearly blind |
| Amos King | `@` | 100 | 5–8 | 9 | 7 | boss; drops the Picture Book that teaches Feisty |
| Cordella | `ç` | 10 | 1–2 | 3 | 1 | comes with 5 Dolls (glyph δ) |
| Doll | `δ` | 1 | 1–1 | 0 | 12 | 1 HP but hit 12: dangerous in groups |
| Healer | `Ħ` | 10 | 1–2 | 3 | 0 | kill first: heals others |
| Mimic | `?` | 50 | 2–6 | 8 | 4 | looks like an item ('?' glyph) |
| Protein Golem | `8` | 330 | 5–9 | 10 | 10 | 330 HP: do not fight at low level |
| Ur-Vine | `V` | 50 | 2–4 | 15 | 4 | AC 15 |
| Bat | `b` | — | — | — | — | glyph from the legend only |

Other facts: Amos King drops the **Picture Book** that teaches Feisty [user]. Cordella arrives with five Dolls. A level-1 character has 30 HP, so one Strong Fat hit (8–12) can take up to 40 % of it.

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

## Implemented layout (v1.3)

```
rebuild_bots.sh  docker-compose.yml  Dockerfile  teacher.txt  README.md  CHANGES.md
train.py  watch.py  gym_wrapper.py
roguebot/adapters/   monster_lily_env.py  screen_parser.py  screen_classifier.py  glyph_reader.py  examine_reader.py
                     inventory_reader.py  enchant_tracker.py  knowledge_learner.py  settings_reader.py
                     controller.py  ocr_backend.py  discovery.py  glyph_seed.json
roguebot/core/       features.py  hierarchy.py  policy.py  monsters.py  torch_env.py
monster_stats.json  game_rules.json  game_knowledge.json  knowledge.json (legacy)  options-fullgame.template.json
tools/               harvest_glyphs.py  glyph_truth.json  learn_cells.py  cell_truth.json  export_knowledge.py  import_knowledge.py  label_screen.py  profile_frame.py  extract_game_knowledge.py
tests/               54 tests; tests/frames/shots holds 30 real screenshots
data/                glyphs_learned.json  monster_stats_learned.json  torch_env.json  (mounted volume, keep)
legacy/              superseded code
```

## Definition-of-done checklist for every adapter PR

1. Implements §4.1 fully; passes contract tests against recorded frames.
2. Declares `hash_manifest` and `options_profile`; profile enforcement tested by diffing options before/after launch (Monster Lily: §12.2 table).
3. `locate_player()` validated on ≥3 recorded sessions.
4. Headless launch works in a clean Docker container (Xvfb for Family B).
5. Emits JSONL events: `launch, calibrate, episode_start, episode_end, retrain_triggered, stall_terminator, crashed, victory`.
6. Supervisor tests: synthetic repeated-hash and zero-progress streams must trigger the documented escalations.
7. Perception tests on **real screenshots** from more than one display shape (letterboxed, with a taskbar), including a crowd of alerted monsters and a dialog at full HP (items 27, 28 above).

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

- ~~Exact `options.json` location and key names~~ — resolved (§12.1, §12.2).
- Whether Caves of Qud exposes any text-dump mode; if yes, a Family A path may beat pixels.
- ~~Which `monsters*.png` tile is the player~~ — moot: under the required ASCII profile the player is the `@` glyph at a fixed cell (§12.4).
- PPO (stable-baselines3, `SubprocVecEnv`) vs. IMPALA/V-trace for the training fleet at small sizes (N ≤ 8); decide after fleet benchmarks. (IMPALA is on-policy actor-critic, not a replay-buffer method.)
- What a locked staircase looks like on the map (glyph, colour), and whether collecting the crystal opens it by itself or it must be used on the stairs (§12.10).
- What makes a skirt "used" for the God of Pantsu (worn for how long, hit, or removed on the altar?) (§12.8).
- Which key opens examine and whether it costs a turn; until then the bot only learns from cards it sees.
- What purity is for (the top-bar count rises with every accepted demand).
- ~~Whether a death demand needs the kill on the altar tile itself or anywhere inside the ornament ring~~ — resolved: anywhere in the 3×3 area (§12.8).
- A full-frame capture of the real SETTINGS screen, to validate the one-row rule of §12.5 (only a cropped panel exists in the repository).
- Where the ~1.5 s per step goes (§6.6): read the `[Perf]` lines of a long run.
- The Picture Book drop from Amos King: item name, whether it is guaranteed.
- Whether the hierarchy beats the flat baseline (`flat` vs `worker` + `manager`) on depth reached per hour.

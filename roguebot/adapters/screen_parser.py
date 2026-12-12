import os
import hashlib
import cv2
import numpy as np
import re

from .screen_classifier import classify_static, pink_frame_box, yes_no_prompt
from .screen_labels import ScreenLabels
from .examine_reader import legend_glyph, parse_card
from .glyph_reader import GlyphReader
from .inventory_reader import InventoryReader
from .ocr_backend import get_ocr

KNOWLEDGE_BASE = {
    "statuses": ["Lust", "Zomb", "Stealth", "Noise", "Rash", "Purity", "Weak"],
    "entities": {
        "@": "player",
        "s": "snake",
        "ö": "gemstone",
        "f": "fountain",
        "%": "item_pile",
        ">": "descent_portal",
        "#": "wall",
        "+": "door",
        "{": "fountain_alt",
        "m": "Moon",
        "4": "Qarinah",
        "p": "unknown_p",
        "_": "altar",
        "\\": "altar_alt",
    },
}

# Tesseract can time out when 3 workers OCR at once; give it room.
OCR_TIMEOUT = 6


class MonsterLilyScreenParser:
    def __init__(self, discovery_manager, tileset_path="tileset.png"):
        self.discovery = discovery_manager
        from roguebot.platform.capture import ScreenGrabber
        self.grabber = ScreenGrabber()          # mss on Linux (X display) and Windows (game window / monitor)
        self.last_frame_hash = None
        self.last_state = None
        self.last_extra = {}

        self.ROI_UI_RIGHT = {"top": 100, "left": 1450, "width": 400, "height": 500}
        self.ROI_LEFT_HUD = {"top": 100, "left": 30, "width": 400, "height": 400}
        self.ROI_MESSAGE_LOG = {"top": 800, "left": 100, "width": 800, "height": 200}
        self.ROI_MAP = {"top": 200, "left": 150, "width": 1100, "height": 600}
        self.ROI_MODAL = {"top": 400, "left": 300, "width": 1300, "height": 300}
        self.ROI_DEATH = {"top": 700, "left": 400, "width": 1100, "height": 300}
        self.ROI_INVENTORY = {"top": 150, "left": 980, "width": 780, "height": 380}

        # Grid-aligned regions (the game draws on 30x36 px cells at 1920x1080).
        self.R_HUD_RIGHT = (1440, 36, 480, 468)     # cols 48-63, rows 1-13: Hall/HP/LV/AC/Stealth/Noise/Arts
        self.R_LEFT_HUD = (0, 108, 420, 396)        # cols 0-13, rows 3-13: statuses + legend
        self.R_MESSAGES = (120, 756, 1380, 108)     # rows 21-23: message line
        self.R_DEATH = (360, 756, 1260, 324)        # rows 21-29 (row 20 is still map)
        self.glyphs = GlyphReader()
        self.use_glyphs = os.environ.get("GLYPH_READER", "1") != "0"
        self.ocr = get_ocr()
        self._frame_cache = {}
        self.templates = {} if self.use_glyphs else self._load_tileset(tileset_path)

    def capture(self):
        from .glyph_reader import normalise
        return normalise(self.grabber.grab())   # any 16:9 picture (and letterboxed / taskbar captures) -> 1920x1080

    def _preprocess_for_ocr(self, image_roi, scale=2):
        """Faster OCR: grayscale, upscale 2x, and threshold."""
        gray = cv2.cvtColor(image_roi, cv2.COLOR_BGR2GRAY)
        scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        _, thresh = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def _extract_text(self, image_roi, psm=6, scale=2):
        """OCR fallback (GPU EasyOCR when available, else Tesseract), memoised by pixels."""
        if image_roi is None or image_roi.size == 0:
            return ""
        if not hasattr(self, "ocr"):
            self.ocr = get_ocr()
        return self.ocr.read(image_roi, psm, scale)

    def _read_text(self, frame, rect, psm=6):
        """Text of a grid-aligned rectangle (x, y, w, h).

        Fast path: exact glyph lookup (microseconds, no OCR). If any glyph is not in the
        dictionary yet, OCR just that rectangle and feed the result back so the
        dictionary learns the new glyphs. Cached per frame.
        """
        cache = self.__dict__.setdefault("_frame_cache", {})
        key = (rect, psm)
        if key in cache:
            return cache[key]
        x, y, w, h = rect
        if not hasattr(self, "glyphs"):
            self.glyphs = GlyphReader()
            self.use_glyphs = os.environ.get("GLYPH_READER", "1") != "0"
        text = None
        if self.use_glyphs:
            lines = []
            # HUD and message text sit on the global grid. Searching for a sub-grid offset there (as dialogs
            # need) locks onto the map tiles behind the text and garbles it.
            hud = rect in (self.R_LEFT_HUD, self.R_HUD_RIGHT, self.R_MESSAGES, self.R_DEATH)
            for row in self.glyphs.read_rows(frame, x, y, w, h, offset=(0, 0) if hud else None):
                if rect == self.R_LEFT_HUD:
                    row = self._legend_part(row)
                    if row is None:
                        continue
                if row["unknown"] == 0 or not self._looks_like_text(row):
                    lines.append(self.glyphs.row_text(row))
                    continue
                # Only this row has a glyph the dictionary does not know yet: OCR just the row
                px, py, pw = row["col0"] * 30, row["row"] * 36, row["ncols"] * 30
                line = " ".join(self._extract_text(frame[py:py + 36, px:px + pw], psm=7).split())
                self.glyphs.learn_row(row, line)
                lines.append(line or self.glyphs.row_text(row))
            text = "\n".join(lines)
        if text is None:
            text = self._extract_text(frame[y:y + h, x:x + w], psm=psm)
        cache[key] = text
        return text

    # The dungeon is drawn behind the HUD regions, so wall and floor tiles end up in the same
    # rows as the text. Sending those to Tesseract cost 0.5-0.9 s per step (see CHANGES.md).
    @staticmethod
    def _looks_like_text(row):
        """OCR is only worth it for a mostly-readable row with a few glyphs still unknown."""
        known = sum(1 for c in row["chars"] if c != "?" and c.isalnum())
        return known >= 3 and known >= row["unknown"]

    @staticmethod
    def _legend_part(row):
        """Cut a left-HUD row at the first wide gap; None when it is only map tiles."""
        if row["col0"] > 2:                       # statuses and legend start at column 0-2
            return None
        chars, gap, end = row["chars"], 0, len(row["chars"])
        for i, c in enumerate(chars):
            gap = gap + 1 if c == " " else 0
            if gap == 3:
                end = i - 2
                break
        keys = [(c, k) for c, k in row["keys"] if c < row["col0"] + end]
        return dict(row, chars=chars[:end], keys=keys, ncols=end,
                    unknown=sum(1 for c in chars[:end] if c == "?"), fg=row["fg"][:end])

    def _hud_text(self, frame):
        return self._read_text(frame, self.R_HUD_RIGHT)

    def _is_gameplay(self, frame):
        """Positive gameplay detection: the right-hand HUD shows HP / LV / Hall."""
        return re.search(r"(HP|LV|Hall|Labs|Ward)\s*:?\s*\d", self._hud_text(frame)) is not None

    def classify_screen(self, frame):
        """Return the screen type. Extra info (e.g. menu cursor) goes in self.last_extra."""
        self.last_extra = {}

        # 1. Cheap, OCR-free detection of the static menu screens
        #    (MAIN_MENU, OVERWRITE_SAVE, SETTINGS, PRESS_ANY_KEY, INTRO, BLANK).
        static = classify_static(frame)
        if static is not None:
            self.last_extra = {k: v for k, v in static.items() if k != "screen_type"}
            return static["screen_type"]

        height, width = frame.shape[:2]

        # 1b. "<question>? Yes or No" dialog over the game (e.g. "Collect items
        #     automatically?"). Must come before the gameplay check: the map and HUD are
        #     still visible behind it, but every key goes to the dialog.
        prompt = yes_no_prompt(frame)
        if prompt:
            x0, y0, x1, y1 = prompt["box"]
            # Exact glyph reading of the question rows (OCR cannot read the red word in "Pray to the god of
            # noise?"); inside rows only, the frame's own rows are decoration glyphs.
            gx, gy = x0 // 30 * 30, (y0 // 36 + 1) * 36
            text = self._read_text(frame, (gx, gy, (x1 + 29) // 30 * 30 - gx + 30, (y1 // 36 - y0 // 36 - 1) * 36))
            low = " ".join(re.sub(r"[^a-z ]", " ", text.lower()).split())
            if "crystal" in low:
                kind = "use_crystal"
            elif "pee right here" in low:
                kind = "pee"
            elif "collect" in low or "automatic" in low:
                kind = "collect_items"
            elif "noise" in low:
                kind = "altar_noise"          # "Pray to the god of noise?" (red frame)
            elif "offer" in low or "pantsu" in low or "god of" in low:
                kind = "altar_offer"          # "Offer your {item} to the God of Pantsu?"
            else:
                kind = "unknown"
            self.last_extra = {"prompt_kind": kind, "prompt_text": low}
            return "YES_NO_PROMPT"

        def crop(x1, y1, x2, y2):
            return frame[
                max(0, int(y1 * height)):min(height, int(y2 * height)),
                max(0, int(x1 * width)):min(width, int(x2 * width)),
            ]

        # 2. Death screen.
        death_text = self._read_text(frame, self.R_DEATH)
        if "YOU DIE" in death_text.upper():
            return "DEATH"

        # 3. Pink-outlined panels that are not the main menu.
        box = pink_frame_box(frame)
        if box:
            x0, y0, x1, y1 = box
            if x0 < 0.5 * width and (x1 - x0) / width >= 0.30:
                # Large left panel: the Content Preference screen.
                # An item list / detail pair also lands here: recognise it without OCR.
                if self._inventory_tabs(frame):
                    return "MODAL"
                if self._is_gameplay(frame):          # the HUD is visible: not the first-launch screen
                    return "MODAL"
                text = self._extract_text(crop(0.08, 0.18, 0.49, 0.76), psm=6).lower()
                text = " ".join(re.sub(r"[^a-z ]", " ", text).split())
                if "content" in text or "original mode" in text or "lighter" in text:
                    return "FIRST_LAUNCH"
                return "MODAL"
            if x0 >= 0.4 * width:
                if self._inventory_tabs(frame):
                    return "INVENTORY"
                return "MODAL"

        # 4. Positive identification of gameplay; anything else is UNKNOWN.
        if self._is_gameplay(frame):
            return "GAMEPLAY"

        # 5. Screens you taught with tools/label_screen.py
        if not hasattr(self, "labels"):
            self.labels = ScreenLabels()
        hit = self.labels.match(frame)
        if hit:
            self.last_extra = {"label_name": hit["label"], "label_action": hit["action"]}
            return "LABELED"
        return "UNKNOWN"

    def _inventory_tabs(self, frame):
        """True when the inventory list is open (exact glyph read, no OCR)."""
        if not hasattr(self, "_inv_probe"):
            self._inv_probe = InventoryReader(self.glyphs)
        return self._inv_probe.read_list(frame) is not None

    def parse_inventory(self, frame):
        """Parses inventory items, checking for level lock (red text)."""
        inv_crop = frame[
            self.ROI_INVENTORY["top"] : self.ROI_INVENTORY["top"] + self.ROI_INVENTORY["height"],
            self.ROI_INVENTORY["left"] : self.ROI_INVENTORY["left"] + self.ROI_INVENTORY["width"],
        ]

        text = self._extract_text(inv_crop, psm=6)
        lines = [line.strip() for line in text.split("\n") if line.strip()]

        hsv_inv = cv2.cvtColor(inv_crop, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])
        mask_red = cv2.inRange(hsv_inv, lower_red1, upper_red1) + cv2.inRange(
            hsv_inv, lower_red2, upper_red2
        )

        items = {}
        matched_lines = [
            line for line in lines if re.match(r"^([a-z])\s+[^\w\s]?\s*(.+)$", line)
        ]
        num_rows = max(len(matched_lines), 1)
        row_height = mask_red.shape[0] / num_rows

        for idx, line in enumerate(matched_lines):
            match = re.match(r"^([a-z])\s+[^\w\s]?\s*(.+)$", line)
            if match:
                key = match.group(1)
                name = match.group(2).strip()
                y_start = int(idx * row_height)
                y_end = int((idx + 1) * row_height)
                row_mask = mask_red[y_start:y_end, :]
                is_locked = cv2.countNonZero(row_mask) > 20
                items[key] = {"name": name, "locked": is_locked}

        return items

    def parse_status_and_legend(self, frame):
        text = self._read_text(frame, self.R_LEFT_HUD)
        lines = [line.strip() for line in text.split("\n") if line.strip()]

        active_statuses = []
        enemy_legend = {}
        # remember how far each legend row reaches: its letters must not be read as monsters on the map
        self._legend_ends = {}
        for r in self.glyphs.read_rows(frame, *self.R_LEFT_HUD, offset=(0, 0)):
            part = self._legend_part(r)
            if part is not None and self._looks_like_text(part):
                self._legend_ends[part["row"]] = part["col0"] + part["ncols"]

        if "Rash" in text:
            active_statuses.append("Rash")

        for line in lines:
            low = line.lower()
            for status in KNOWLEDGE_BASE["statuses"]:
                s_low = status.lower()
                # the status bar can clip the label ("Pois"), so accept a prefix of >= 4 letters
                if (s_low in low or (len(low) >= 4 and s_low.startswith(low))) and status not in active_statuses:
                    active_statuses.append(status)

            # legend rows are "<glyph> <name>"; anything else (status bars, clipped labels) is not
            if len(line) > 2 and line[1] == " ":
                glyph = line[0]
                name = line[2:].strip()
                if name and not any(st.lower() in name.lower() for st in KNOWLEDGE_BASE["statuses"]):
                    enemy_legend[glyph] = name

        return active_statuses, enemy_legend

    def parse_message_log(self, frame):
        text = self._read_text(frame, self.R_MESSAGES)
        return [line.strip() for line in text.split("\n") if line.strip()]

    def parse_ui(self, frame):
        # "valid" is False when the HUD could not be read: the numbers are then defaults and
        # the reward code must not treat them as real changes.
        ui_data = {"hp": 30, "max_hp": 30, "level": 1, "floor": 1, "detected": False, "ac": 10, "valid": False, "area": "Hall", "crystal": False, "bladder": False,
                   "purity": 0, "noise": 0}

        # Noise bar under the "Noise" label: 7 cells, filled ones are '=' (orange), empty ones '-'.
        for row in self.glyphs.read_rows(frame, 1500, 396, 420, 36):
            ui_data["noise"] = self.glyphs.row_text(row).count("=")

        # Top bar "[hp bar] ●N": N is the purity count (it goes 1 -> 2 when an altar accepts an offering).
        for row in self.glyphs.read_rows(frame, 0, 36, 960, 36):
            m = re.search(r"●\s*(\d+)", self.glyphs.row_text(row))
            if m:
                ui_data["purity"] = int(m.group(1))
            if "\u25c6" in self.glyphs.row_text(row):      # the carried crystal is shown in the top bar
                ui_data["crystal"] = True
            if "\u2666" in self.glyphs.row_text(row):      # yellow drop: the bladder is full enough to offer
                ui_data["bladder"] = True

        ui_text = self._hud_text(frame)          # same text _is_gameplay already read

        hp_match = re.search(r"HP:\s*(\d+)/(\d+)", ui_text)
        lv_match = re.search(r"LV:\s*(\d+)", ui_text)
        floor_match = re.search(r"(Hall|Labs|Ward)\s*(\d+)", ui_text)

        if hp_match:
            ui_data["valid"] = True
            ui_data["hp"] = int(hp_match.group(1))
            ui_data["max_hp"] = int(hp_match.group(2))
        if lv_match:
            ui_data["level"] = int(lv_match.group(1))
        if floor_match:
            ui_data["area"], ui_data["floor"] = floor_match.group(1), int(floor_match.group(2))
        ac_match = re.search(r"AC:\s*(-?\d+)", ui_text)
        if ac_match:
            ui_data["ac"] = int(ac_match.group(1))

        # The Stealth value (row 8, col 51-53) turns orange when something has noticed you.
        stealth = frame[288:324, 1530:1620]
        hsv = cv2.cvtColor(stealth, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([10, 100, 100]), np.array([25, 255, 255]))
        if cv2.countNonZero(mask) > 10:
            ui_data["detected"] = True

        return ui_data

    def _load_tileset(self, tileset_path="tileset.png"):
        """Slices the tileset image into 40x48 templates and builds a lookup dict."""
        # Ensure the path is relative to the project root, not the current script
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        full_path = os.path.join(root_dir, tileset_path)

        if not os.path.exists(full_path):
            print(f"[WARNING] Tileset not found at {tileset_path}. Map parsing will be blind.")
            return {}

        ts_img = cv2.imread(full_path)
        if ts_img is None:
            return {}

        cols = 16
        rows = 8
        char_w, char_h = 10, 12

        templates = {}
        char_list = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"

        char_idx = 0
        for r in range(rows):
            for c in range(cols):
                if char_idx >= len(char_list):
                    break

                y1, y2 = r * char_h, (r + 1) * char_h
                x1, x2 = c * char_w, (c + 1) * char_w
                sprite = ts_img[y1:y2, x1:x2]

                scaled_sprite = cv2.resize(sprite, (40, 48), interpolation=cv2.INTER_NEAREST)
                gray_sprite = cv2.cvtColor(scaled_sprite, cv2.COLOR_BGR2GRAY)

                char = char_list[char_idx]
                if char != " ":
                    templates[char] = gray_sprite

                char_idx += 1

        return templates

    def parse_map(self, frame):
        """27x16 window around the player (the game keeps the player at col 25, row 12)."""
        if self.use_glyphs:
            grid = self.glyphs.read_map(frame)
            for row, end in getattr(self, "_legend_ends", {}).items():
                if 4 <= row < 4 + len(grid):
                    for x in range(max(0, min(end - 12, len(grid[0])))):
                        grid[row - 4][x] = " "
            return grid
        return self._parse_map_templates(frame)

    def _parse_map_templates(self, frame):
        """Extracts the 2D grid using OpenCV template matching and color analysis."""
        map_crop = frame[
            self.ROI_MAP["top"] : self.ROI_MAP["top"] + self.ROI_MAP["height"],
            self.ROI_MAP["left"] : self.ROI_MAP["left"] + self.ROI_MAP["width"],
        ]

        cell_w, cell_h = 40, 48
        grid_h = map_crop.shape[0] // cell_h
        grid_w = map_crop.shape[1] // cell_w

        grid = [[" " for _ in range(grid_w)] for _ in range(grid_h)]
        map_gray = cv2.cvtColor(map_crop, cv2.COLOR_BGR2GRAY)

        # Ensure the frame isn't entirely black before running the grid loop
        if cv2.mean(map_gray)[0] < 5:
            return grid

        for y in range(grid_h):
            for x in range(grid_w):
                y1, y2 = y * cell_h, (y + 1) * cell_h
                x1, x2 = x * cell_w, (x + 1) * cell_w
                cell_bgr = map_crop[y1:y2, x1:x2]
                cell_gray = map_gray[y1:y2, x1:x2]

                if cv2.mean(cell_gray)[0] < 10:
                    continue

                best_char = " "
                best_score = 0.7

                for char, template in self.templates.items():
                    res = cv2.matchTemplate(cell_gray, template, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(res)

                    if max_val > best_score:
                        best_score = max_val
                        best_char = char

                if best_char != " ":
                    hsv_cell = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV)
                    _, _, v = cv2.split(hsv_cell)
                    mask = cv2.inRange(v, 50, 255)

                    if cv2.countNonZero(mask) > 10:
                        mean_hsv = cv2.mean(hsv_cell, mask=mask)
                        hue = mean_hsv[0]

                        if 10 <= hue <= 35:
                            grid[y][x] = f"{best_char}_alerted"
                            continue
                        elif 140 <= hue <= 170:
                            grid[y][x] = f"{best_char}_lusted"
                            continue

                    grid[y][x] = best_char

        return grid

    @staticmethod
    def _signature(frame):
        return hashlib.md5(cv2.resize(frame, (160, 90)).tobytes()).hexdigest()

    def frame_signature(self):
        """Cheap hash of the current screen (used to wait until a key press has been drawn)."""
        return self._signature(self.capture())

    def process_frame(self):
        frame = self.capture()
        self._frame_cache = {}

        # --- FAST CACHE CHECK ---
        # Resize frame to small size and hash it to see if the screen changed
        frame_hash = self._signature(frame)
        if frame_hash == self.last_frame_hash and self.last_state is not None:
            return self.last_state, frame
        self.last_frame_hash = frame_hash
        # -----------------------

        screen_type = self.classify_screen(frame)
        state = {"screen_type": screen_type, "timestamp": cv2.getTickCount()}
        state.update(self.last_extra)

        if screen_type == "GAMEPLAY":
            state["ui"] = self.parse_ui(frame)
            statuses, legend = self.parse_status_and_legend(frame)
            state["statuses"] = statuses
            state["enemy_legend"] = legend
            state["message_log"] = self.parse_message_log(frame)
            state["map"] = self.parse_map(frame)

        elif screen_type == "MODAL":
            # Read the dialog where it actually is (examine cards sit top-left, altar / story boxes at the
            # bottom): exact glyph lookup inside the pink frame, OCR only for rows with unseen glyphs.
            box = pink_frame_box(frame)
            if box:
                x0, y0, x1, y1 = box
                # Inside rows only: the frame's own top / bottom rows are decoration glyphs the dictionary
                # does not know, which would trigger OCR on every dialog.
                gx, gy = x0 // 30 * 30, (y0 // 36 + 1) * 36
                rect = (gx, gy, (x1 + 29) // 30 * 30 - gx + 30, (y1 // 36 - y0 // 36 - 1) * 36)
                state["modal_text"] = self._read_text(frame, rect)
                card = parse_card(state["modal_text"])
                if card:
                    card["glyph"] = legend_glyph(frame, self.glyphs)
                    state["examine"] = card
            else:
                state["modal_text"] = ""

        elif screen_type == "FIRST_LAUNCH":
            h, w = frame.shape[:2]
            modal_crop = frame[int(0.18*h):int(0.76*h), int(0.08*w):int(0.49*w)]
            state["modal_text"] = self._extract_text(modal_crop, psm=6)

        elif screen_type == "DEATH":
            state["death_details"] = self._extract_text(frame, psm=6)

        self.last_state = state
        return state, frame

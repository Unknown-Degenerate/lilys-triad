import cv2
import numpy as np
import os
import json

class TilesetParser:
    def __init__(self, tileset_path="tileset.png", json_path="knowledge.json", tile_size=16):
        self.tile_size = tile_size
        self.tileset_path = tileset_path
        self.json_path = json_path
        self.templates = {}
        self.knowledge = {}
        self.last_mtime = 0
        
        self.reload_knowledge()

    def reload_knowledge(self):
        if not os.path.exists(self.json_path):
            return
        with open(self.json_path, 'r', encoding='utf-8') as f:
            self.knowledge = json.load(f)
        self._load_tileset()

    def _load_tileset(self):
        if not os.path.exists(self.tileset_path):
            return
        img = cv2.imread(self.tileset_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        h, w = gray.shape
        cols, rows = w // self.tile_size, h // self.tile_size
        tileset_map = self.knowledge.get("tileset_map", [])
        self.templates = {}

        for r in range(rows):
            for c in range(cols):
                y1, y2 = r * self.tile_size, (r + 1) * self.tile_size
                x1, x2 = c * self.tile_size, (c + 1) * self.tile_size
                
                tile_img = gray[y1:y2, x1:x2]
                if np.mean(tile_img) > 200: continue # Skip magenta
                    
                _, thresh = cv2.threshold(tile_img, 100, 255, cv2.THRESH_BINARY_INV)
                
                char = "?"
                if r < len(tileset_map) and c < len(tileset_map[r]):
                    char = tileset_map[r][c]
                
                if char not in self.templates:
                    self.templates[char] = []
                self.templates[char].append(thresh)

    def _get_color_name(self, cell_img):
        """Extracts the dominant color of the non-background pixels."""
        # Convert to RGB
        rgb_img = cv2.cvtColor(cell_img, cv2.COLOR_BGR2RGB)
        
        # Find non-black pixels (brightness > 50)
        mask = np.mean(rgb_img, axis=2) > 50
        if not np.any(mask):
            return "none"
            
        # Get the average color of the bright pixels
        avg_color = np.mean(rgb_img[mask], axis=0)
        r, g, b = avg_color[0], avg_color[1], avg_color[2]
        
        # Map RGB to basic color names
        if r > 200 and g > 200 and b > 200: return "white"
        if r > 200 and g < 100 and b < 100: return "red"
        if r < 100 and g > 200 and b < 100: return "green"
        if r < 100 and g < 100 and b > 200: return "blue"
        if r > 200 and g < 100 and b > 200: return "pink" # Magenta/Pink
        if r > 200 and g > 150 and b < 100: return "yellow"
        if r > 100 and g > 50 and b < 50: return "brown"
        return "unknown"

    def match_tile(self, cell_img):
        # Hot-reload check
        try:
            mtime = os.path.getmtime(self.json_path)
            if mtime > self.last_mtime:
                print("[TilesetParser] Hot-reloading knowledge.json...")
                self.last_mtime = mtime
                self.reload_knowledge()
        except Exception:
            pass

        gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        
        best_match = " "
        best_score = float('inf')

        # 1. Match the SHAPE
        for char, template_list in self.templates.items():
            for template in template_list:
                score = np.mean((thresh.astype("float") - template.astype("float")) ** 2)
                if score < best_score:
                    best_score = score
                    best_match = char
                    
        if best_score > 5000: return "?" 
        
        # 2. Match the COLOR
        color = self._get_color_name(cell_img)
        
        # 3. Combine them (e.g., "*_red")
        combined_key = f"{best_match}_{color}"
        
        # Check if the combination exists in JSON. If not, fallback to just the char.
        if combined_key in self.knowledge.get("entities", {}):
            return combined_key
        elif best_match in self.knowledge.get("entities", {}):
            return best_match
            
        return combined_key # Return even if unknown, so bot logs it

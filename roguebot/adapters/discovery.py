import json
import os
import time
import cv2
from .log_images import images_enabled, save_image

class DiscoveryManager:
    def __init__(self, worker_id="bot0", output_dir="logs/discoveries"):
        # Append worker_id so 3 bots don't overwrite each other's files
        self.output_dir = os.path.join(output_dir, worker_id)
        os.makedirs(self.output_dir, exist_ok=True)
        self.known_hashes = set()
        self.worker_id = worker_id

    def log_unknown(self, image, reason, context=""):
        if not images_enabled():
            return False
        try:
            hash_val = cv2.img_hash.pHash(image)[0].tobytes()
        except Exception as e:
            print(f"[{self.worker_id}] [Discovery] Hashing failed: {e}")
            return False

        if hash_val in self.known_hashes:
            return False 
            
        self.known_hashes.add(hash_val)
        timestamp = int(time.time())
        filename = f"{self.output_dir}/unknown_{timestamp}_{reason}.png"
        
        save_image(filename, image)
        
        with open(f"{self.output_dir}/unknown_{timestamp}.json", "w") as f:
            json.dump({"reason": reason, "context": context, "timestamp": timestamp}, f)
        
        print(f"[{self.worker_id}] [Discovery] Saved unknown state to {filename}")
        return True

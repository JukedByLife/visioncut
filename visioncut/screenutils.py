# visioncut/capture.py
import os

import cv2
import mss
import numpy as np


class Capture:
    @staticmethod
    def region_to_file(region, output_path: str) -> None:
        """
        Captures a screen region and saves it to a file.
        Args:
            region: A tuple (x, y, width, height)
            output_path: Path to save the screenshot (e.g., 'Images/read_box.png')
        """
        x, y, w, h = region
        with mss.mss() as sct:
            monitor = {"top": y, "left": x, "width": w, "height": h}
            img = sct.grab(monitor)
            frame = np.array(img)[:, :, :3]  # Drop alpha channel
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, frame)

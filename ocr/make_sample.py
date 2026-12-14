"""Test üçün nümunə şəkil yaradır: samples/misallar.png"""

from pathlib import Path

import cv2
import numpy as np

PROBLEMS = ["12+7*3", "1/3+1/4", "2x+3=11", "(15-5)/2", "3x-4=2x+6"]


def main() -> None:
    height = 90 * len(PROBLEMS) + 40
    image = np.full((height, 700, 3), 255, dtype=np.uint8)  
    for i, text in enumerate(PROBLEMS):
        cv2.putText(image, text, (40, 80 + i * 90), cv2.FONT_HERSHEY_SIMPLEX,
                    1.8, (0, 0, 0), 3, cv2.LINE_AA)
    out = Path(__file__).parent / "samples" / "misallar.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), image)
    print(f"Yaradıldı: {out}")


if __name__ == "__main__":
    main()

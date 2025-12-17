import cv2
import numpy as np
import os

def create_dummy_video(filename, frames=100, width=112, height=112):
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(filename, fourcc, 30.0, (width, height))
    
    for i in range(frames):
        # Create a frame with some moving pattern
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.circle(frame, (i % width, i % height), 20, (255, 255, 255), -1)
        out.write(frame)
        
    out.release()
    print(f"Created {filename}")

if __name__ == "__main__":
    create_dummy_video("sample.avi")

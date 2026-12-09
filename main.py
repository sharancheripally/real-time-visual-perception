import argparse
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import pipeline

def main(source):
    detector = YOLO("yolo11n.pt")
    depth = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
    for r in detector.track(source=source, stream=True, persist=True, tracker="bytetrack.yaml"):
        rgb = cv2.cvtColor(r.orig_img, cv2.COLOR_BGR2RGB)
        d = np.asarray(depth(Image.fromarray(rgb))["depth"])
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]))
        frame = r.plot()
        for box in r.boxes.xyxy.int().tolist():
            x1,y1,x2,y2 = box
            patch = d[max(0,y1):y2,max(0,x1):x2]
            if patch.size:
                cv2.putText(frame, f"Relative depth: {np.median(patch):.0f}", (max(0,x1),max(15,y2)), 0,.45,(255,255,0),1)
        cv2.imshow("Perception", frame)
        if cv2.waitKey(1)&255 == ord("q"):
            break
    cv2.destroyAllWindows()

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source", default="0")
    a=p.parse_args()
    main(int(a.source) if a.source.isdigit() else a.source)

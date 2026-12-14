"""Benchmark YOLO26n-seg (predict + track) and SAM 2.1-b on the local GPU."""
import json, sys, time
import numpy as np, cv2, torch
from ultralytics import YOLO, SAM

LOCAL = sys.argv[1]
img = cv2.imread(sys.argv[2])
out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}

def timeit(fn, n=60, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    ms = float(np.median(ts) * 1000)
    return {"ms": round(ms, 1), "fps": round(1000 / ms, 1)}

m = YOLO(f"{LOCAL}/yolo26n-seg.pt")
for sz in (640, 1024, 1280):
    for half in (False, True):
        k = f"yolo26n-seg_{sz}_{'fp16' if half else 'fp32'}"
        out[k] = timeit(lambda: m.predict(img, imgsz=sz, half=half, retina_masks=False, verbose=False))
        print(k, out[k], flush=True)

# tracking (ByteTrack) on a sequence of shifted frames
frames = [np.roll(img, i * 4, axis=1) for i in range(80)]
mt = YOLO(f"{LOCAL}/yolo26n-seg.pt")
for f in frames[:10]:
    mt.track(f, imgsz=1024, half=True, persist=True, tracker="bytetrack.yaml", verbose=False)
torch.cuda.synchronize(); t = time.perf_counter()
for f in frames[10:]:
    mt.track(f, imgsz=1024, half=True, persist=True, tracker="bytetrack.yaml", verbose=False)
torch.cuda.synchronize()
ms = (time.perf_counter() - t) / 70 * 1000
out["yolo26n-seg_1024_fp16_bytetrack"] = {"ms": round(ms, 1), "fps": round(1000 / ms, 1)}
print("track", out["yolo26n-seg_1024_fp16_bytetrack"], flush=True)

sam = SAM(f"{LOCAL}/sam2.1_b.pt")
h, w = img.shape[:2]
boxes = [[w * 0.1, h * 0.1, w * 0.5, h * 0.6]]
out["sam2.1_b_1box"] = timeit(lambda: sam(img, bboxes=boxes, verbose=False), n=15, warm=3)
print("sam", out["sam2.1_b_1box"], flush=True)
out["vram_peak_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20)
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(json.dumps(out))

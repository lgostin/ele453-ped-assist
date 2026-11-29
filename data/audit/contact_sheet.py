"""Draw labeled boxes on random samples of a YOLO dataset -> one JPG grid.
  python data/audit/contact_sheet.py <data root>/baseline/raw/<source> out.jpg [n=16] [seed=0]
Baseline tool. Also reads the merged layout (<data root>/baseline/merged, filter with $env:SHEET_FILTER).
Used to eyeball each source before training (are these street buttons? pedestrian signals?)."""
import glob, os, random, sys
import cv2, numpy as np, yaml

root, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
y = yaml.safe_load(open(os.path.join(root, "data.yaml")))
names = y["names"]; names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
imgs = sorted(glob.glob(os.path.join(root, "*", "images", "*")) + glob.glob(os.path.join(root, "images", "*", os.environ.get("SHEET_FILTER", "") + "*")))
random.Random(seed).shuffle(imgs)
cols = (0, 255, 0), (0, 0, 255), (255, 128, 0), (255, 0, 255), (0, 255, 255), (128, 128, 255)
tiles = []
for p in imgs[:n]:
    im = cv2.imread(p)
    if im is None: continue
    im = cv2.resize(im, (320, 320)); H, W = im.shape[:2]
    lab = p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
    if os.path.exists(lab):
        for ln in open(lab):
            q = ln.split()
            if len(q) < 5: continue
            k = int(float(q[0])); cx, cy, w, h = map(float, q[1:5])
            x1, y1, x2, y2 = int((cx-w/2)*W), int((cy-h/2)*H), int((cx+w/2)*W), int((cy+h/2)*H)
            c = cols[k % len(cols)]
            cv2.rectangle(im, (x1, y1), (x2, y2), c, 2)
            cv2.putText(im, names[k][:14], (x1, max(y1-3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
    tiles.append(im)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
grid = cv2.vconcat([cv2.hconcat(tiles[i:i+4]) for i in range(0, len(tiles), 4)])
cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
print(out, len(imgs), "images total; classes:", names)

import os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
z=np.load(os.path.join(os.environ.get("META_DIFF_DATA_ROOT", "data"), "pathmnist", "pathmnist_64.npz"))
labels=["ADI","BACK","DEB","LYM","MUC","MUS","NORM","STR","TUM"]
canvas=Image.new("RGB",(9*132,160),"white"); draw=ImageDraw.Draw(canvas)
for i,name in enumerate(labels):
 idx=int(np.flatnonzero(z["test_labels"].reshape(-1)==i)[0]); im=Image.fromarray(z["test_images"][idx]).resize((128,128),Image.Resampling.NEAREST)
 canvas.paste(im,(i*132,0)); draw.text((i*132+4,136),f"{name} #{idx}",fill="black")
out=ROOT/"crc/audits/real_patch_sanity.png"; out.parent.mkdir(parents=True,exist_ok=True); canvas.save(out); print(out)

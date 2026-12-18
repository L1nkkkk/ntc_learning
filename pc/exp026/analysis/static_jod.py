"""Post hoc image-only check. Run after checking out the EXP-026 LFS pictures."""
from pathlib import Path
import csv
import hashlib
import json
import math
from importlib.metadata import version

import numpy as np
import pycvvdp
from PIL import Image
import torch

DATA = Path(__file__).resolve().parents[1]/"data"
STILLS = ("atrium", "weave", "fabric", "crest", "floor")
EXTRA = [("g2_full", "b0_full"), ("shift_xr2", "b0_full"), ("shift952", "b0_full"),
         ("shift_xr2", "g2_full"), ("shift952", "shift_xr2")]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def png(shot, arm, manifest):
    name = f"screenshots/{shot}/{arm}.png"
    path = DATA / name
    if digest(path.read_bytes()) != manifest["pictures"][name]:
        raise ValueError(f"Unexpected image hash for {name}. Check Git LFS checkout.")
    with Image.open(path) as im:
        assert im.mode == "RGB" and im.size == (1440, 810)
        return torch.tensor(np.asarray(im), dtype=torch.float32) / 255.


@torch.inference_mode()
def main():
    assert version("cvvdp") == "0.5.7"
    torch.set_num_threads(2)
    receipt = (DATA/"manifest.json").read_bytes().replace(b"\r\n", b"\n")
    assert digest(receipt) == "deaaf8dd505f6bb5b204205492d5d6b765d4c640e4f08a5cb8d78cd4627f3f72"
    manifest = json.loads(receipt)
    arms = manifest["run"]["recipe"]["modes"]
    rows = []
    metric = pycvvdp.cvvdp(display_name="standard_fhd", device=torch.device("cpu"), quiet=True)
    for shot in STILLS:
        images = {a:png(shot, a, manifest) for a in arms}
        for a, b in [*((a, "reference") for a in arms), *EXTRA]:
            value, _ = metric.predict(images[a], images[b], dim_order="HWC", frames_per_second=0)
            score = float(value.item())
            assert math.isfinite(score)
            if a == b:
                assert abs(score-10.) < 1e-3
            rows.append(dict(shot=shot, test=a, reference=b, jod=score,
                             ppd=metric.pix_per_deg, display="standard_fhd", width=1440, height=810))
            print(shot, a, b, round(score, 5), flush=True)
    with open(Path(__file__).with_name("static_jod.csv"),"w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for a,b in dict.fromkeys((x["test"],x["reference"]) for x in rows):
        vals = [x["jod"] for x in rows if x["test"]==a and x["reference"]==b]
        print("Mean", a, b, np.mean(vals), "ppd", metric.pix_per_deg)


if __name__ == "__main__":
    main()

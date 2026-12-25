"""Offline counterfactuals only. No Minecraft, scoring changes, or model updates."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from hunt_search import Relocate
from wood_exploration import lava_pixels

OUT = HERE / "native_128/course_hunt_04"


def read(seed):
    path = OUT / str(seed)
    rows = [json.loads(s) for s in (path / "trace.jsonl").read_text().splitlines()]
    with np.load(path / "frames.npz") as data:
        assert list(data["ticks"]) == [r["tick"] for r in rows]
        return rows, data["frames"]


def state(row):
    return dict(x=row["xyz"][0], z=row["xyz"][2], yaw=row["yaw"], pitch=row["pitch"])


def low(im):
    return ((im.reshape(64,2,64,2,3).sum((1,3))+2)//4).astype(np.uint8)


def observe(scan, row, veto_first):
    # Use the actual recorded bank verdict on the interrupted frame.
    # No prediction of what a different future trajectory would have seen.
    score = 0. if row["reject"] or (veto_first and row.get("bank")) else row["raw_score"]
    scan.watch(row["tick"],state(row),row["native_xy"][0],score)


def replay(rows, frames, i, veto_first):
    # Each window starts just after a rejected detection. Repopulate route history.
    scan = Relocate()
    for r in rows[:i-11]:
        s = state(r)
        pos = (s["x"],s["z"])
        if not scan.visited or math.dist(pos,scan.visited[-1])>=4:
            scan.visited.append(pos)
    for j in range(i-11,i+1):
        r = rows[j]
        observe(scan,r,veto_first)
        if not scan.active:
            assert j==i and not veto_first and len(scan.scan)==11
            return None
        image = low(frames[j])
        assert r["air"]==300 and lava_pixels(image)<10
        action,motion = scan.step(image,state(r),{})
        if j<i:
            assert action["action"]==r["action"]=="survey"
    assert scan.heading is not None
    result = dict(tick=rows[i]["tick"],heading=round(scan.heading,2),action=action["action"])
    # Continue only while emitted movements equal those actually recorded.
    # The first forward command ends the usable clip.
    for j in range(i+1,len(rows)):
        assert not motion["forward"] and np.allclose(motion["camera"],rows[j-1]["motion"]["camera"])
        r = rows[j]
        observe(scan,r,True)
        image = low(frames[j])
        assert scan.active and r["air"]==300 and lava_pixels(image)<10
        _,motion = scan.step(image,state(r),{})
        if motion["forward"]:
            result["first_forward"] = r["tick"]
            break
    return result


def scan_test():
    rows,frames = read(23)
    cycles = []
    for i,r in enumerate(rows):
        if not r.get("bank") or i<12 or not rows[i-12].get("bank"):
            continue
        if not all(q.get("roam") and q["action"]=="survey" for q in rows[i-11:i]):
            continue
        assert replay(rows,frames,i,False) is None
        cycles.append(replay(rows,frames,i,True))
    assert cycles
    start = cycles[0]["tick"]//4-11
    panel = Image.new("RGB",(6*132,2*159),"#182839")
    draw = ImageDraw.Draw(panel)
    for k in range(12):
        row = rows[start+k]
        x,y = 132*(k%6),159*(k//6)
        panel.paste(Image.fromarray(frames[start+k]),(x,y))
        chosen = abs(row["yaw"]-cycles[0]["heading"])<.1
        label = "new heading" if chosen else "bank veto" if row.get("bank") else "scan"
        color = "#7ef2a6" if chosen else "#ffb476" if row.get("bank") else "#d2e3ef"
        draw.text((x+1,y+129),f"t{row['tick']}   yaw {row['yaw']:.0f}",fill=color)
        draw.text((x+1,y+142),label,fill=color)
    panel.save(OUT/"23/scan.png")
    return dict(cycles=cycles,tail_actions=dict(Counter(r["action"] for r in rows[start:])),
                last_moving_tick=max(r["tick"] for r in rows if math.dist(r["xyz"],rows[-1]["xyz"])>.01))


def texture_test(seed):
    rows,frames = read(seed)
    last_bright = -100
    counts = Counter()
    for row,im in zip(rows,frames):
        if "fleece" not in row:
            last_bright = -100
            continue
        x0,y0,x1,y1 = row["fleece"]["box"]
        patch = im[y0:y1+1,x0:x1+1].astype(np.int16)
        grey = patch[:,:,0][(np.ptp(patch,2)==0)&(patch[:,:,0]>=95)]
        if len(grey) and np.percentile(grey,90)>=145:
            last_bright = row["tick"]
        if row["action"]=="center_fleece":
            counts["old"]+=1
            counts["bright_only"]+=int(len(grey)>0 and np.percentile(grey,90)>=145)
            counts["recent_bright"]+=int(row["tick"]-last_bright<=16)
    return dict(counts)


if __name__=="__main__":
    check = scan_test()
    check["texture"] = {seed:texture_test(seed) for seed in (307,401,607)}
    (OUT/"scan_check.json").write_text(json.dumps(check,indent=2),encoding="utf-8")
    print(check)

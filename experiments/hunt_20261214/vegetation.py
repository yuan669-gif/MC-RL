"""Reject vegetation around one native RGB peak. No access to world state."""
import numpy as np


def vegetation(im,x,y):
    if x<0 or y<0:
        return ''
    win = im[max(0,y-24):y+25,max(0,x-14):x+15].astype(np.int16)
    r,g,b = win.transpose(2,0,1)
    cy,cx = min(y,24),min(x,14)
    def around(rad):
        return np.s_[max(0,cy-rad):cy+rad+1,max(0,cx-rad):cx+rad+1]
    local,mid = around(5),around(10)
    # Bright magenta flowers and their stems. Require blue above red;
    # brown wool, pigs, and damage tint usually have red above blue.
    pink = (b>r+6)&(r>g+18)&(b>145)
    leaf = (g>1.09*r)&(g>1.2*b)&(g>14)
    if pink[local].sum()>=5 and leaf[mid].mean()>.20:
        return 'flower'
    spread = win.max(2)-win.min(2)
    # Bark has a long neutral column with nearly black bands. Check a
    # narrow vertical strip on either side of an edge-aligned peak.
    pale = (spread<=19)&(r>=78)
    ink = (spread<17)&(r<57)&(g<57)&(b<57)
    bark = pale|ink
    if pale[mid].sum()>42 and ink[mid].sum()>6 and bark[local].sum()>16:
        for k in range(max(0,cx-10),min(cx+8,win.shape[1]-3)):
            part = np.s_[:,k:k+4]
            if ((bark[part].sum(1)>=3).sum()>=29 and pale[part].sum()>60 and
                    ink[part].sum()>=9 and pale[part].sum(1).astype(bool).sum()>=18):
                return 'birch'
    # Reject a black/green leaf texture, allowing blue sky above it.
    sky = (b>g+13)&(g>r)&(b>118)
    dark = win.max(2)<23
    foliage = leaf|sky|dark
    if (foliage[local].mean()>.90 and foliage[mid].mean()>.76 and
            dark[mid].mean()>.10 and leaf[mid].mean()>.25):
        return 'leaves'
    return ''
